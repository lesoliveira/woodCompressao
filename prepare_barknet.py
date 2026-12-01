"""Prepara a BarkNet 1.0 para o protocolo do artigo.

1. Le as imagens de <src>/<ESPECIE>/ (qualquer profundidade).
2. Descobre no nome do arquivo o campo com o numero da arvore (e, se houver, o do dispositivo).
   A deteccao e automatica e o resultado e mostrado. Se nao der para decidir, o script para e
   pede --tree-field.
3. Exclui as especies com poucas imagens (por padrao ERB, PEG e PID, como no artigo original,
   que usou 20 das 23 especies) e guarda no maximo --max-per-tree imagens por arvore, sorteadas
   com semente fixa.
4. Cria <dst>/<ESPECIE>/ com links simbolicos para as imagens escolhidas (nada e copiado) e grava
   o CSV de grupos (file,group,species,tree,device), com uma arvore por grupo.

Uso:
    python prepare_barknet.py --src ~/barknet --dst ~/barknet_exp            # so mostra o resumo
    python prepare_barknet.py --src ~/barknet --dst ~/barknet_exp --apply    # cria os links e o CSV
"""
import argparse
import collections
import csv
import os
import random
import re
import shutil
import statistics as st
import sys
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
KNOWN_DEVICES = re.compile(r"(nexus|s5|s7|galaxy|samsung|lumix|panasonic|dmc|ts5|ipad|iphone|cam)", re.I)


def fields_of(stem):
    # so o "_" separa campos: ha dispositivos com espaco no nome (ex.: "Nexus 5")
    return stem.split("_")


def detect_fields(files, species_of):
    """Escolhe o campo da arvore: em cada especie, varios valores distintos, cada um com varias
    imagens, e valores parecidos com numeros. Devolve (indice_arvore, indice_dispositivo, relatorio)."""
    split = {f: fields_of(f.stem) for f in files}
    nmax = collections.Counter(len(v) for v in split.values()).most_common(1)[0][0]
    report, cands = [], []
    for i in range(nmax):
        vals = {f: v[i] for f, v in split.items() if len(v) > i}
        if len(vals) < 0.95 * len(files):
            continue
        per_sp = collections.defaultdict(collections.Counter)
        for f, x in vals.items():
            per_sp[species_of[f]][x] += 1
        n_distinct = [len(c) for c in per_sp.values()]
        imgs_per = [n for c in per_sp.values() for n in c.values()]
        numeric = sum(x.isdigit() for x in vals.values()) / len(vals)
        width = st.median(len(x) for x in vals.values())
        # fracao dos valores que aparecem em uma unica especie: o numero da arvore e unico na base,
        # enquanto DAP, numero da foto e data se repetem entre especies
        sp_of_val = collections.defaultdict(set)
        for f, x in vals.items():
            sp_of_val[x].add(species_of[f])
        exclusive = sum(len(v) == 1 for v in sp_of_val.values()) / len(sp_of_val)
        glob_distinct = len(set(vals.values()))
        ex = list(dict.fromkeys(vals.values()))[:4]
        row = dict(field=i, distintos_por_especie=st.median(n_distinct), imagens_por_valor=st.median(imgs_per),
                   numerico=round(numeric, 2), distintos_total=glob_distinct, exclusivo=round(exclusive, 2),
                   exemplos=ex)
        report.append(row)
        # arvore: numero curto (datas e horas tem 6 a 8 digitos), varios valores por especie e
        # pelo menos 3 imagens por valor (a hora da foto tem 1 imagem por valor)
        if (numeric > 0.9 and width <= 5 and 5 <= row["distintos_por_especie"] <= 1000
                and 3 <= row["imagens_por_valor"] <= 300):
            cands.append(row)
    tree = None
    excl = [r for r in cands if r["exclusivo"] >= 0.9]
    if len(excl) == 1:
        tree = excl[0]["field"]
    elif len(cands) == 1:
        tree = cands[0]["field"]
    elif len(cands) > 1 and not excl:
        # numeros de arvore reiniciados em cada especie: o campo com mais valores distintos
        cands.sort(key=lambda r: -r["distintos_por_especie"])
        if cands[0]["distintos_por_especie"] >= 2 * cands[1]["distintos_por_especie"]:
            tree = cands[0]["field"]
    device = None
    for r in report:
        if r["distintos_total"] <= 8 and r["numerico"] < 0.5 and r["field"] != tree:
            vals = [fields_of(f.stem)[r["field"]] for f in files[:2000] if len(fields_of(f.stem)) > r["field"]]
            if sum(bool(KNOWN_DEVICES.search(v)) for v in vals) > 0.5 * len(vals):
                device = r["field"]
                break
    return tree, device, report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="pasta da BarkNet descompactada (uma subpasta por especie)")
    ap.add_argument("--dst", required=True, help="pasta de trabalho a criar, com links para as imagens usadas")
    ap.add_argument("--groups-out", default="groups/barknet_groups.csv")
    ap.add_argument("--exclude", nargs="*", default=["ERB", "PEG", "PID"],
                    help="especies excluidas (padrao: as tres pequenas que o artigo original excluiu)")
    ap.add_argument("--max-per-tree", type=int, default=10, help="0 = todas as imagens")
    ap.add_argument("--tree-field", type=int, default=None, help="indice do campo da arvore no nome (0 = primeiro)")
    ap.add_argument("--device-field", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--apply", action="store_true", help="cria os links e o CSV (sem isso, so mostra o resumo)")
    args = ap.parse_args()

    src = Path(args.src).expanduser().resolve()
    sp_dirs, skipped = [], []
    for d in sorted(src.iterdir()):
        if not d.is_dir() or d.name == "zips" or d.name.startswith("."):
            continue
        imgs = [p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]
        # pasta de especie: os nomes das imagens trazem o codigo da pasta (ex.: 20_BOJ_..._10.jpg)
        if (d / ".git").exists() or not imgs or sum(d.name in fields_of(p.stem) for p in imgs) < 0.5 * len(imgs):
            skipped.append(d.name)
            continue
        sp_dirs.append(d)
    if skipped:
        print(f"[aviso] pastas ignoradas (nao parecem ser de especie): {skipped}")
    files, species_of = [], {}
    for d in sp_dirs:
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMG_EXTS and not p.name.startswith("."):
                files.append(p)
                species_of[p] = d.name
    if not files:
        sys.exit(f"nenhuma imagem em {src}")
    print(f"[info] {len(files)} imagens em {len(sp_dirs)} pastas de especie: "
          + ", ".join(f"{d.name} ({sum(species_of[p] == d.name for p in files)})" for d in sp_dirs))
    print("[info] exemplos de nomes:", ", ".join(p.name for p in files[:: max(1, len(files) // 5)][:5]))

    tree_f, dev_f, report = detect_fields(files, species_of)
    print("\n[deteccao] campos do nome (separados por _):")
    for r in report:
        print(f"  campo {r['field']}: {r['distintos_por_especie']:.0f} valores distintos por especie, "
              f"{r['imagens_por_valor']:.0f} imagens por valor, {r['numerico']:.0%} numericos, "
              f"{r['exclusivo']:.0%} exclusivos de uma especie, ex.: {r['exemplos']}")
    if args.tree_field is not None:
        tree_f = args.tree_field
    if args.device_field is not None:
        dev_f = args.device_field
    if tree_f is None:
        sys.exit("\n[ERRO] nao consegui decidir qual campo e a arvore. Veja a tabela acima e rode de novo "
                 "com --tree-field N (e, se quiser, --device-field N).")
    print(f"\n[deteccao] arvore = campo {tree_f}"
          f"{'' if dev_f is None else f', dispositivo = campo {dev_f}'}")

    rows = []
    for p in files:
        f = fields_of(p.stem)
        sp = species_of[p]
        tree = f[tree_f] if len(f) > tree_f else "?"
        dev = f[dev_f] if dev_f is not None and len(f) > dev_f else ""
        rows.append(dict(path=p, species=sp, tree=tree, device=dev, group=f"{sp}_{tree}"))

    by_sp = collections.defaultdict(list)
    for r in rows:
        by_sp[r["species"]].append(r)
    print(f"\n{'especie':8s} {'imagens':>7s} {'arvores':>7s} {'img/arvore (min/med/max)':>26s}  dispositivos")
    for sp, rs in sorted(by_sp.items()):
        c = collections.Counter(r["group"] for r in rs)
        devs = dict(collections.Counter(r["device"] for r in rs)) if dev_f is not None else "-"
        flag = "  (excluida)" if sp in args.exclude else ""
        print(f"{sp:8s} {len(rs):7d} {len(c):7d} {min(c.values()):>10d}/{st.median(c.values()):.0f}/{max(c.values())}"
              f"{'':8s}  {devs}{flag}")

    rng = random.Random(args.seed)
    keep = []
    for sp, rs in sorted(by_sp.items()):
        if sp in args.exclude:
            continue
        trees = collections.defaultdict(list)
        for r in rs:
            trees[r["group"]].append(r)
        for g in sorted(trees):
            imgs = sorted(trees[g], key=lambda r: r["path"].name)
            if args.max_per_tree and len(imgs) > args.max_per_tree:
                imgs = sorted(rng.sample(imgs, args.max_per_tree), key=lambda r: r["path"].name)
            keep.extend(imgs)
    n_sp = len({r["species"] for r in keep})
    n_tr = len({r["group"] for r in keep})
    small = [sp for sp in {r["species"] for r in keep} if len({r["group"] for r in keep if r["species"] == sp}) < 5]
    print(f"\n[selecao] {len(keep)} imagens, {n_sp} especies, {n_tr} arvores "
          f"(no maximo {args.max_per_tree or 'todas'} imagens por arvore)")
    if small:
        print(f"[aviso] especies com menos de 5 arvores (a divisao 60/20/20 por arvore fica fragil): {sorted(small)}")
    if not args.apply:
        print("\n[simulacao] nada foi criado. Se a deteccao estiver certa, rode de novo com --apply.")
        return

    dst = Path(args.dst).expanduser().resolve()
    if dst.exists():
        if not (dst / ".barknet_links").exists():
            sys.exit(f"{dst} ja existe e nao foi criada por este script. Escolha outra pasta.")
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    (dst / ".barknet_links").touch()
    out_rows = []
    for r in keep:
        d = dst / r["species"]
        d.mkdir(exist_ok=True)
        name = r["path"].name
        if (d / name).exists():  # nomes repetidos em subpastas diferentes
            name = f"{r['path'].parent.name}__{name}"
        os.symlink(r["path"], d / name)
        out_rows.append(dict(file=f"{r['species']}/{name}", group=r["group"], species=r["species"],
                             tree=r["tree"], device=r["device"]))
    Path(args.groups_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.groups_out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    print(f"\n[ok] {len(out_rows)} links em {dst} e grupos em {args.groups_out}")


if __name__ == "__main__":
    main()
