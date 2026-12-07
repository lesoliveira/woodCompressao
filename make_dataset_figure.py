"""Figura com exemplos das quatro bases (paper_cea/figs/datasets.jpg).

Uma linha por base, quatro especies por linha, a primeira imagem de cada especie, recorte
quadrado central. Rode onde estao as bases (servidor):

  python make_dataset_figure.py --macro ~/base --micro ~/base_micro --bark ~/bark --barknet ~/barknet_exp
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
# BarkNet: codigo da pasta -> especie (Carpentier et al., 2018)
BARKNET = {"BOP": "Betula papyrifera", "CHR": "Quercus rubra", "EPB": "Picea glauca", "PIR": "Pinus resinosa"}


def first_image(folder):
    fs = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in EXTS and not p.name.startswith("."))
    return fs[0]


def square(path, size, exif):
    im = Image.open(path)
    if exif:
        im = ImageOps.exif_transpose(im)
    im = im.convert("RGB")
    s = min(im.size)
    l, t = (im.width - s) // 2, (im.height - s) // 2
    return im.crop((l, t, l + s, t + s)).resize((size, size), Image.LANCZOS)


def macro(root):
    tax = {int(r["id"]): r["species"] for r in csv.DictReader(open("taxonomy/macro_taxonomy.csv"))}
    files = sorted(p for p in Path(root).iterdir() if p.suffix.lower() in EXTS)
    out = []
    for cid in (1, 2, 4, 10):
        f = next(p for p in files if int(p.stem[:2]) == cid)
        out.append((f, tax[cid]))
    return out


def micro(root):
    out = []
    for grp in ("Softwood", "Hardwood"):
        dirs = sorted(d for d in (Path(root) / grp).iterdir() if d.is_dir())
        for d in (dirs[1], dirs[len(dirs) // 2]):
            name = d.name.split(" ", 1)[1] if d.name[:3].isdigit() else d.name
            out.append((first_image(d), name))
    return out


def bark(root):
    out = []
    for pref in ("01-", "05-", "08-", "10-"):
        d = next(x for x in Path(root).iterdir() if x.name.startswith(pref))
        out.append((first_image(d), d.name.split("-", 1)[1].replace("_", " ").replace("  ", " ").strip()))
    return out


def barknet(root):
    return [(first_image(Path(root) / c), n) for c, n in BARKNET.items()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--macro", required=True)
    ap.add_argument("--micro", required=True)
    ap.add_argument("--bark", required=True)
    ap.add_argument("--barknet", required=True)
    ap.add_argument("--out", default="paper_cea/figs/datasets.jpg")
    ap.add_argument("--px", type=int, default=420)
    args = ap.parse_args()
    rows = [("Macro", macro(args.macro), False), ("Micro", micro(args.micro), False),
            ("AmzBark", bark(args.bark), True), ("BarkNet", barknet(args.barknet), True)]
    fig, axes = plt.subplots(4, 4, figsize=(7.0, 7.6))
    for r, (label, items, exif) in enumerate(rows):
        for c, (path, name) in enumerate(items):
            ax = axes[r, c]
            ax.imshow(square(path, args.px, exif))
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_xlabel(name, fontsize=7.5, style="italic", labelpad=2)
            print(f"{label:8s} {name:35s} {path}")
        axes[r, 0].set_ylabel(label, fontsize=9, fontweight="bold", labelpad=6)
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300, pil_kwargs={"quality": 88})
    print(f"[ok] {args.out}")


if __name__ == "__main__":
    main()
