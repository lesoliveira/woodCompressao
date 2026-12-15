"""Mede latencia e memoria dos modelos exportados (export_for_device.py) no dispositivo.

So precisa do torch (mesma versao usada na exportacao). Cada modelo roda num processo separado,
para a memoria de um nao contaminar a do outro. Mede:
  - um patch (1 x 3 x 224 x 224) e uma foto inteira (--patches patches, como na avaliacao)
  - com 1 e com 4 threads
  - mediana e percentil 90 de --iters execucoes, depois de --warmup execucoes
  - memoria residente maxima do processo e o acrescimo dela por causa do modelo (MB), e temperatura da CPU (Raspberry Pi), se disponivel
  - potencia e energia por foto (Raspberry Pi 5), lidas do PMIC da placa com `vcgencmd pmic_read_adc`:
    um processo separado le a potencia sem parar; a media dentro da janela das --iters execucoes da foto
    vezes a mediana do tempo da foto da a energia por foto. Antes de tudo, --idle segundos parados dao a
    potencia de repouso, descontada na coluna photo_energy_dyn_j.
    A potencia e a soma corrente x tensao das trilhas do PMIC. Ela subestima o consumo na entrada USB-C
    (conversores e perifericos de fora), entao os valores absolutos sao estimativas; as diferencas entre
    modelos na mesma placa sao mais confiaveis. --pmic-correction a,b grava tambem a*W+b (calibracao contra
    um medidor externo, se houver).
    Requer o usuario no grupo video: sudo usermod -aG video $USER (e entrar de novo).

Uso, na pasta com os modelos:
  python bench_device.py --models device_models --out bench_rpi5.csv
  python bench_device.py --models device_models --out bench_rpi5_energy.csv --threads 4   # so 4 threads
"""
import argparse
import csv
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path


# ---------------------------------------------------------------- potencia pelo PMIC (Raspberry Pi 5)
def pmic_power_w():
    """Soma corrente x tensao das trilhas do PMIC. None se o vcgencmd nao existir ou nao tiver permissao."""
    try:
        out = subprocess.run(["vcgencmd", "pmic_read_adc"], capture_output=True, text=True, timeout=2).stdout
    except Exception:
        return None
    amps, volts = {}, {}
    for line in out.splitlines():
        line = line.strip()
        if "=" not in line:
            continue
        name, val = line.split()[0], line.split("=")[-1]
        try:
            x = float(val.rstrip("AV"))
        except ValueError:
            continue
        if name.endswith("_A"):
            amps[name[:-2]] = x
        elif name.endswith("_V"):
            volts[name[:-2]] = x
    rails = set(amps) & set(volts)
    if not rails:
        return None
    return sum(amps[r] * volts[r] for r in rails)


class PowerSampler:
    """Le a potencia continuamente numa thread do processo principal (o modelo roda em outro processo)."""

    def __init__(self, period=0.1):
        self.period, self.samples, self._stop = period, [], threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            w = pmic_power_w()
            if w is not None:
                self.samples.append((time.time(), w))
            time.sleep(self.period)

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self._stop.set()
        self.thread.join(timeout=5)

    def window(self, t0, t1):
        ws = [w for t, w in self.samples if t0 <= t <= t1]
        return (statistics.mean(ws), len(ws)) if ws else (float("nan"), 0)


def temp_c():
    p = Path("/sys/class/thermal/thermal_zone0/temp")
    try:
        return int(p.read_text()) / 1000
    except Exception:
        return float("nan")


def one(path, threads, patches, warmup, iters):
    import torch
    torch.backends.quantized.engine = "qnnpack"
    torch.set_num_threads(threads)
    torch.randn(1)                                   # inicializa o torch antes da medida de base
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    m = torch.jit.load(path).eval()
    res = {}
    with torch.inference_mode():
        for label, n in (("patch", 1), ("photo", patches)):
            x = torch.randn(n, 3, 224, 224)
            for _ in range(warmup):
                m(x)
            ts = []
            res[f"{label}_t0"] = time.time()
            for _ in range(iters):
                t0 = time.perf_counter()
                m(x)
                ts.append((time.perf_counter() - t0) * 1000)
            res[f"{label}_t1"] = time.time()
            ts.sort()
            res[f"{label}_ms_median"] = statistics.median(ts)
            res[f"{label}_ms_p90"] = ts[int(0.9 * (len(ts) - 1))]
    res["max_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    res["model_rss_mb"] = res["max_rss_mb"] - rss0     # acrescimo de memoria do modelo e da inferencia
    res["temp_c_end"] = temp_c()
    res["torch"] = torch.__version__
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="device_models")
    ap.add_argument("--out", default="bench_device.csv")
    ap.add_argument("--threads", nargs="+", type=int, default=[1, 4])
    ap.add_argument("--patches", type=int, default=12)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--cooldown", type=float, default=20, help="segundos de pausa entre modelos (temperatura)")
    ap.add_argument("--idle", type=float, default=30, help="segundos parados para medir a potencia de repouso")
    ap.add_argument("--no-power", action="store_true", help="nao mede potencia")
    ap.add_argument("--power-period", type=float, default=0.1,
                    help="intervalo entre leituras do PMIC (s); cada leitura gasta um pouco de CPU")
    ap.add_argument("--pmic-correction", default=None,
                    help="a,b: grava tambem a*W+b, calibracao do PMIC contra medidor externo")
    ap.add_argument("--one", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.one:
        print(json.dumps(one(args.one, args.threads[0], args.patches, args.warmup, args.iters)))
        return

    files = sorted(Path(args.models).glob("*.pt"))
    meta = {}
    mf = Path(args.models) / "manifest.csv"
    if mf.exists():
        meta = {r["file"]: r for r in csv.DictReader(open(mf))}
    cpu = platform.machine()
    try:
        model_line = [l for l in open("/proc/device-tree/model")][0].strip("\x00\n")
    except Exception:
        model_line = platform.platform()
    print(f"[info] {model_line} | {cpu} | {len(files)} modelos | threads {args.threads}")
    sampler, idle_w = None, float("nan")
    if not args.no_power:
        if pmic_power_w() is None:
            print("[aviso] sem leitura do PMIC (vcgencmd ausente ou sem permissao: sudo usermod -aG video $USER). "
                  "Seguindo sem energia.")
        else:
            sampler = PowerSampler(args.power_period).start()
            print(f"[info] medindo a potencia de repouso por {args.idle:.0f} s (nao use a placa)...")
            t0 = time.time()
            time.sleep(args.idle)
            idle_w, n_idle = sampler.window(t0, time.time())
            print(f"[info] repouso: {idle_w:.2f} W ({n_idle} leituras, "
                  f"{n_idle / args.idle:.1f} por segundo)")
    corr = tuple(float(v) for v in args.pmic_correction.split(",")) if args.pmic_correction else None
    rows = []
    for f in files:
        for th in args.threads:
            time.sleep(args.cooldown)
            t_start = temp_c()
            r = subprocess.run([sys.executable, __file__, "--one", str(f), "--threads", str(th),
                                "--patches", str(args.patches), "--warmup", str(args.warmup),
                                "--iters", str(args.iters)], capture_output=True, text=True)
            if r.returncode != 0:
                print(f"[erro] {f.name} ({th} threads): {r.stderr.strip().splitlines()[-1]}")
                continue
            res = json.loads(r.stdout.strip().splitlines()[-1])
            if sampler is not None:
                pw, npw = sampler.window(res["photo_t0"], res["photo_t1"])
                sec = res["photo_ms_median"] / 1000
                res.update(idle_power_w=idle_w, photo_power_w=pw, n_power_samples=npw,
                           photo_energy_j=pw * sec, photo_energy_dyn_j=(pw - idle_w) * sec)
                if corr:
                    res.update(photo_power_corr_w=corr[0] * pw + corr[1],
                               photo_energy_corr_j=(corr[0] * pw + corr[1]) * sec)
            for k in ("patch_t0", "patch_t1", "photo_t0", "photo_t1"):
                res.pop(k, None)
            m = meta.get(f.name, {})
            row = dict(file=f.name, backbone=m.get("backbone", ""), variant=m.get("variant", ""),
                       fp32_units=m.get("fp32_units", ""), file_mb=round(f.stat().st_size / 2 ** 20, 3),
                       threads=th, device=model_line, temp_c_start=t_start, **res)
            rows.append(row)
            print(f"{f.name:55s} {th}t | patch {res['patch_ms_median']:7.1f} ms | foto ({args.patches}) "
                  f"{res['photo_ms_median']:8.1f} ms | +{res['model_rss_mb']:5.0f} MB | "
                  f"{res['temp_c_end']:.0f} C"
                  + (f" | {res['photo_power_w']:.2f} W, {res['photo_energy_j']:.3f} J/foto "
                     f"({res['photo_energy_dyn_j']:.3f} J acima do repouso)" if 'photo_power_w' in res else ""))
            with open(args.out, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    if sampler is not None:
        sampler.stop()
    print(f"[ok] {args.out}")


if __name__ == "__main__":
    main()
