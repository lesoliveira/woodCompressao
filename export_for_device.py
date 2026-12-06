"""Exporta os modelos para medir latencia no dispositivo (Raspberry Pi, celular).

Roda onde estao os checkpoints e as imagens (servidor). Para uma base e uma divisao, monta cada
variante e salva em TorchScript (torch.jit.trace), que o dispositivo carrega so com o torch:

  fp32       o modelo treinado
  int8_pt    INT8 padrao do backend (pesos por tensor)
  int8_pc    INT8 com pesos por canal
  fix        MobileNetV4: blocks.2 + blocks.3.0 em FP32 (correcao manual)
  auto       redes FX: a regra automatica (auto_mixed.py) com distorcao <= --tau, lida de
             <out>/auto_steps.csv para a divisao escolhida

Grava <dest>/<base>_<rede>_<variante>.pt e <dest>/manifest.csv (tamanho, unidades em FP32, versao
do torch). Confere cada modelo exportado contra o original numa entrada de exemplo.

Exemplo (BarkNet, divisao 0):
  python export_for_device.py --data ~/barknet_exp --dataset-name barknet \
      --cache ~/barknet_cache --short-side 768 --exif-transpose \
      --groups groups/barknet_groups.csv --group-split count --seed 0 --dest device_models \
      --runs results_barknet:mobilenet_v2,mobilenet_v3_large,efficientnet_lite0,resnet18 \
             results_barknet_mnv4v2:mobilenetv4_conv_small
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import auto_mixed as M
import exp2_ptq_ablation as A
import fsrood as F


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--layout", default="auto")
    ap.add_argument("--class-digits", type=int, default=2)
    ap.add_argument("--groups", default=None)
    ap.add_argument("--group-split", default="images")
    ap.add_argument("--dataset-name", required=True)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--short-side", type=int, default=672)
    ap.add_argument("--exif-transpose", action="store_true")
    ap.add_argument("--max-patches", type=int, default=12)
    ap.add_argument("--calib-images", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tau", type=float, default=0.02)
    ap.add_argument("--runs", nargs="+", required=True,
                    help="pasta_de_resultados:rede1,rede2 (a pasta tem ckpt/ e, para a regra, auto_steps.csv)")
    ap.add_argument("--dest", default="device_models")
    return ap.parse_args()


def auto_units(out, dataset, seed, name, tau):
    p = Path(out) / "auto_steps.csv"
    if not p.exists():
        return None
    st = pd.read_csv(p)
    st = st[(st.dataset == dataset) & (st.seed == seed) & (st.backbone == name)].sort_values("step")
    if st.empty:
        return None
    ok = st[st.distortion <= tau]
    row = ok.iloc[0] if len(ok) else st.loc[st.distortion.idxmin()]
    units = row.fp32_units if isinstance(row.fp32_units, str) else ""
    return [u for u in units.split("+") if u], float(row.distortion), int(row.step)


def main():
    args = parse()
    engine = F.pick_qengine("qnnpack")
    torch.set_num_threads(4)
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    classes, samples = F.discover(args.data, args.layout, args.class_digits)
    cache_map = F.build_cache(samples, args.data, args.cache or Path(args.data).resolve().parent / "cache",
                              args.short_side, exif_transpose=args.exif_transpose)
    groups = F.load_groups(args.groups, args.data, samples) if args.groups else None
    split = F.make_split(classes, samples, args.seed, 0.5, groups=groups, group_split=args.group_split)
    nk = len(split["known_classes"])
    perm = np.random.RandomState(args.seed).permutation(len(split["train"]))
    calib = [split["train"][i] for i in perm[:min(args.calib_images, len(perm))]]
    x = F.load_patches(cache_map[split["test_known"][0][0]], args.max_patches)
    print(f"[info] torch {torch.__version__} | {args.dataset_name} divisao {args.seed} | "
          f"{nk} especies conhecidas | exemplo com {x.shape[0]} patches")

    rows = []
    for spec in args.runs:
        out, names = spec.split(":")
        for name in names.split(","):
            ckpt = Path(out) / "ckpt" / f"{args.dataset_name}_{name}_seed{args.seed}_fp32.pt"
            if not ckpt.exists():
                print(f"[skip] sem {ckpt}")
                continue
            fp32 = F.build_model(name, nk, pretrained=False)
            fp32.load_state_dict(torch.load(ckpt, map_location="cpu"))
            fp32.eval()
            variants = {"fp32": (fp32, ""),
                        "int8_pt": (A.build_variant(fp32, name, "base", calib, cache_map, args, engine), ""),
                        "int8_pc": (A.build_variant(fp32, name, "pc", calib, cache_map, args, engine), "")}
            if name == "mobilenetv4_conv_small":
                variants["fix"] = (A.build_variant(fp32, name, "pc_fp32_b2_b30", calib, cache_map, args, engine),
                                   "blocks.2+blocks.3.0")
            if name in F.FX_MODELS:
                au = auto_units(out, args.dataset_name, args.seed, name, args.tau)
                if au is None:
                    print(f"[aviso] {name}: sem auto_steps.csv para esta divisao, variante auto pulada")
                else:
                    units, dist, step = au
                    mods = dict(M._units(fp32))
                    fm = [m for u in units for m in mods[u]]
                    qm = M._int8_with_fp32(fp32, A.qconfig_for("pc", engine), fm, calib, cache_map, args)
                    variants["auto"] = (qm, "+".join(units) or "nada")
                    print(f"  [auto] {name}: passo {step}, distorcao {dist:.4f}, FP32 = {'+'.join(units) or 'nada'}")
            for v, (m, units) in variants.items():
                m = m.eval()
                with torch.no_grad():
                    ref = m(x)
                    ts = torch.jit.freeze(torch.jit.trace(m, x[:1]).eval()) if v == "fp32" else torch.jit.trace(m, x[:1])
                    got = ts(x)
                ref = ref.dequantize() if ref.is_quantized else ref
                got = got.dequantize() if got.is_quantized else got
                diff = float((got - ref).abs().max())
                f = dest / f"{args.dataset_name}_{name}_{v}.pt"
                torch.jit.save(ts, str(f))
                rows.append(dict(file=f.name, dataset=args.dataset_name, seed=args.seed, backbone=name,
                                 variant=v, fp32_units=units, size_mb=round(F.model_size_mb(m), 3),
                                 file_mb=round(f.stat().st_size / 2 ** 20, 3), max_diff=diff,
                                 torch=torch.__version__))
                print(f"[ok] {f.name}: {rows[-1]['file_mb']:.2f} MB | diferenca maxima {diff:.2e}")
    with open(dest / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"[ok] {len(rows)} modelos em {dest}/ (manifest.csv). Versao do torch: {torch.__version__}")


if __name__ == "__main__":
    main()
