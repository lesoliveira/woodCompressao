"""Grupos da base de cascas (Gama et al., Forests 2025): todas as imagens de uma mesma arvore
formam um grupo, para que treino, validacao e teste nunca compartilhem a mesma arvore.

Nome das imagens: MUN_ESP_R_ARVORE_DISP_SEQ (ex.: NM_01_R_4_C_2). O numero da arvore e unico
na base inteira. Grava groups/bark_groups.csv (file,group,species,municipality,tree,device).

    python make_bark_groups.py --data ../bark
"""
import argparse
import csv
from pathlib import Path

EXTS = {".jpg", ".jpeg", ".png"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../bark")
    ap.add_argument("--out", default="groups/bark_groups.csv")
    args = ap.parse_args()
    root = Path(args.data)
    rows = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in EXTS or p.name.startswith("."):
            continue
        f = p.stem.split("_")
        if len(f) != 6:
            raise SystemExit(f"nome fora do padrao: {p}")
        mun, sp, _, tree, dev, _ = f
        if p.parent.name[:2] != sp:
            raise SystemExit(f"codigo de especie diferente da pasta: {p}")
        rows.append(dict(file=str(p.relative_to(root)), group=f"tree{int(tree):03d}", species=sp,
                         municipality=mun, tree=int(tree), device=dev))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    trees = {(r["species"], r["tree"]) for r in rows}
    print(f"[ok] {len(rows)} imagens, {len({r['species'] for r in rows})} especies, {len(trees)} arvores -> {args.out}")


if __name__ == "__main__":
    main()
