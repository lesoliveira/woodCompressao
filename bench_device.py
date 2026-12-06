"""Mede latencia e memoria dos modelos exportados (export_for_device.py) no dispositivo.

So precisa do torch (mesma versao usada na exportacao). Cada modelo roda num processo separado,
para a memoria de um nao contaminar a do outro. Mede:
  - um patch (1 x 3 x 224 x 224) e uma foto inteira (--patches patches, como na avaliacao)
  - com 1 e com 4 threads
  - mediana e percentil 90 de --iters execucoes, depois de --warmup execucoes
  - memoria residente maxima do processo e o acrescimo dela por causa do modelo (MB), e temperatura da CPU (Raspberry Pi), se disponivel

Uso, na pasta com os modelos:
  python bench_device.py --models device_models --out bench_rpi5.csv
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
import time
from pathlib import Path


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
            for _ in range(iters):
                t0 = time.perf_counter()
                m(x)
                ts.append((time.perf_counter() - t0) * 1000)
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
            m = meta.get(f.name, {})
            row = dict(file=f.name, backbone=m.get("backbone", ""), variant=m.get("variant", ""),
                       fp32_units=m.get("fp32_units", ""), file_mb=round(f.stat().st_size / 2 ** 20, 3),
                       threads=th, device=model_line, temp_c_start=t_start, **res)
            rows.append(row)
            print(f"{f.name:55s} {th}t | patch {res['patch_ms_median']:7.1f} ms | foto ({args.patches}) "
                  f"{res['photo_ms_median']:8.1f} ms | +{res['model_rss_mb']:5.0f} MB | "
                  f"{res['temp_c_end']:.0f} C")
            with open(args.out, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    print(f"[ok] {args.out}")


if __name__ == "__main__":
    main()
