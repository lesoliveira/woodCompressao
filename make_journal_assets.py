"""Figuras, tabelas e numeros do artigo de revista (paper_cea/), a partir dos CSVs do repositorio.

Uso:  python make_journal_assets.py   (grava em paper_cea/figs, paper_cea/tables e paper_cea/numbers.json)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

OUT = Path("paper_cea")
(OUT / "figs").mkdir(parents=True, exist_ok=True)
(OUT / "tables").mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})

DATASETS = ["macro", "micro", "bark", "barknet"]
DLABEL = {"macro": "Macro", "micro": "Micro", "bark": "AmzBark", "barknet": "BarkNet"}
NETS = ["mobilenet_v2", "mobilenet_v3_large", "efficientnet_lite0", "mobilenetv4_conv_small", "resnet18"]
NLABEL = {"mobilenet_v2": "MobileNetV2", "mobilenet_v3_large": "MobileNetV3", "efficientnet_lite0": "EfficientNet-Lite0",
          "mobilenetv4_conv_small": "MobileNetV4", "resnet18": "ResNet-18"}
NCOLOR = {"mobilenet_v2": "#4C78A8", "mobilenet_v3_large": "#F58518", "efficientnet_lite0": "#54A24B",
          "mobilenetv4_conv_small": "#B279A2", "resnet18": "#9D9D9D"}
BASE_DIR = {"macro": "results_macro", "micro": "results_micro", "bark": "results_bark", "barknet": "results_barknet"}
V4_DIR = {"macro": "results_macro_v2", "micro": "results_micro_v2", "bark": "results_bark_v2",
          "barknet": "results_barknet_mnv4v2"}
NUM = {}


def results(ds):
    a = pd.read_csv(f"{BASE_DIR[ds]}/results.csv")
    a = a[a.backbone != "mobilenetv4_conv_small"]          # MobileNetV4 vem da receita nova
    b = pd.read_csv(f"{V4_DIR[ds]}/results.csv")
    b = b[b.backbone == "mobilenetv4_conv_small"]
    r = pd.concat([a, b])
    return r[r.dataset == ds]


def ablation(ds, net):
    d = V4_DIR[ds] if net == "mobilenetv4_conv_small" else BASE_DIR[ds]
    p = Path(d) / "results_ablation.csv"
    if not p.exists():
        return pd.DataFrame()
    a = pd.read_csv(p)
    return a[(a.backbone == net) & (a.dataset == ds)]


def paired(r, net, variant, det, ref=None, abl=None):
    """Diferencas por divisao (pp) de acc e fpr95 contra o FP32 do results.csv."""
    f = r[(r.backbone == net) & (r.variant == "fp32") & (r.detector == det)].set_index("seed")
    src = abl if abl is not None else r
    v = src[(src.backbone == net) & (src.variant == variant) & (src.detector == det)].set_index("seed")
    s = v.index.intersection(f.index)
    return (v.acc[s] - f.acc[s]) * 100, (v.fpr95[s] - f.fpr95[s]) * 100


def pval(x):
    x = np.asarray(x)
    if len(x) < 5 or np.allclose(x, 0):
        return 1.0
    return float(wilcoxon(x).pvalue)


def cell(x, star=True):
    if len(x) == 0:
        return "--"
    m = float(np.mean(x))
    s = "$^{*}$" if star and pval(x) < 0.05 else ""
    return f"{m:+.1f}{s}"


# ---------------------------------------------------------------- Tabela: bases
def table_datasets():
    rows = []
    info = {"macro": ("Wood, macroscopic", "Lab. camera", 41, "--", 2942, 672),
            "micro": ("Wood, microscopic", "Lab. microscope", 112, "--", 2240, 768)}
    for n in ("bark", "barknet"):
        g = pd.read_csv(f"groups/{n}_groups.csv")
        dev = "Canon, iPhone 11" if n == "bark" else "Nexus 5, Galaxy S5/S7, Lumix"
        info[n] = ("Bark, field photos", dev, g.species.nunique(), g.group.nunique(), len(g), 768)
    for ds in DATASETS:
        r = results(ds)
        k = r[["n_known", "n_unknown", "n_test_known", "n_test_unknown"]].mean().round().astype(int)
        t, dev, sp, tr, im, ss = info[ds]
        rows.append(f"{DLABEL[ds]} & {t} & {dev} & {sp} & {tr} & {im:,} & {k.n_known}/{k.n_unknown} & "
                    f"{k.n_test_known:,}/{k.n_test_unknown:,} \\\\")
        NUM[f"data/{ds}"] = dict(species=int(sp), images=int(im), trees=tr, known=int(k.n_known),
                                 test_known=int(k.n_test_known), test_unknown=int(k.n_test_unknown))
    tex = r"""\begin{table*}[!htbp]
\centering
\caption{Datasets. Trees: number of individual trees, used to keep all images of a tree in the same partition. Known/unknown: species per split. Test: known/unknown test images per split (mean over the ten splits).}
\label{tab:datasets}
\small
\resizebox{\linewidth}{!}{%
\begin{tabular}{lllrrrrr}
\toprule
Dataset & Content & Acquisition & Species & Trees & Images & Known/unknown & Test images \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table*}
"""
    (OUT / "tables/datasets.tex").write_text(tex.replace(",", "{,}").replace("{,} ", ", ").replace("Nexus 5{,}", "Nexus 5,"))


# ---------------------------------------------------------------- Tabela principal
def table_main():
    lines = []
    for ds in DATASETS:
        r = results(ds)
        lines.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{DLABEL[ds]}}}}} \\\\")
        for net in NETS:
            if r[r.backbone == net].empty:
                continue
            f = r[(r.backbone == net) & (r.variant == "fp32")]
            acc = f[f.detector == "energy"].acc.mean() * 100
            fe = f[f.detector == "energy"].fpr95.mean() * 100
            out = [f"\\quad {NLABEL[net]}", f"{acc:.1f}", f"{fe:.1f}"]
            for var in ("ptq_int8", "ptq_int8_pc"):
                da, de = paired(r, net, var, "energy")
                _, dk = paired(r, net, var, "knn")
                out += [cell(da), cell(de), cell(dk)]
                NUM[f"main/{ds}/{net}/{var}"] = dict(dacc=float(da.mean()), denergy=float(de.mean()),
                                                     dknn=float(dk.mean()), p_energy=pval(de),
                                                     worse_energy=int((de > 0).sum()), n=int(len(de)))
            NUM[f"main/{ds}/{net}/fp32"] = dict(acc=float(acc), fpr_energy=float(fe))
            lines.append(" & ".join(out) + r" \\")
        lines.append(r"\addlinespace")
    tex = r"""\begin{table*}[!htbp]
\centering
\caption{FP32 reference and paired differences of the INT8 models (percentage points, mean over ten splits). $\Delta$Acc: closed-set accuracy. $\Delta$E and $\Delta$kNN: FPR@95 with the Energy and kNN detectors (positive = more unknown images accepted as known). $^{*}$: $p<0.05$, paired Wilcoxon test.}
\label{tab:main}
\small
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrr rrr rrr}
\toprule
 & \multicolumn{2}{c}{FP32} & \multicolumn{3}{c}{INT8, per-tensor weights} & \multicolumn{3}{c}{INT8, per-channel weights} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-9}
 & Acc & FPR@95 & $\Delta$Acc & $\Delta$E & $\Delta$kNN & $\Delta$Acc & $\Delta$E & $\Delta$kNN \\
\midrule
""" + "\n".join(lines[:-1]) + r"""
\bottomrule
\end{tabular}}
\end{table*}
"""
    (OUT / "tables/main.tex").write_text(tex)


# ---------------------------------------------------------------- Figura: delta FPR por base
def fig_deltas():
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.3), sharey=True)
    for ax, ds in zip(axes, DATASETS):
        r = results(ds)
        for i, net in enumerate(NETS):
            for j, (var, mk) in enumerate((("ptq_int8", "o"), ("ptq_int8_pc", "s"))):
                _, de = paired(r, net, var, "energy")
                if len(de) == 0:
                    continue
                y = i + (j - 0.5) * 0.28
                ax.errorbar(de.mean(), y, xerr=de.std() / np.sqrt(len(de)), fmt=mk, ms=4,
                            color=NCOLOR[net], mfc=NCOLOR[net] if j == 0 else "white", lw=0.8, capsize=0)
        ax.axvline(0, color="0.5", lw=0.6)
        ax.set_title(DLABEL[ds])
        ax.set_yticks(range(len(NETS)))
        ax.set_yticklabels([NLABEL[n] for n in NETS])
        ax.invert_yaxis()
        ax.set_xlabel(r"$\Delta$FPR@95, Energy (pp)")
        ax.grid(axis="x", color="0.92", lw=0.5)
    h = [plt.Line2D([], [], marker="o", color="0.3", ls="", label="per-tensor weights (default)"),
         plt.Line2D([], [], marker="s", color="0.3", mfc="white", ls="", label="per-channel weights")]
    fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "figs/deltas.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Tabela: pesos ou ativacoes
def table_mechanism():
    cfgs = [("abl_w_only_pt", "Weights only, per-tensor"), ("abl_w_only_pc", "Weights only, per-channel"),
            ("abl_a_only", "Activations only"), ("abl_pc", "Both (per-channel weights)")]
    lines = []
    for ds in ("bark", "barknet"):
        r = results(ds)
        lines.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{DLABEL[ds]}}}}} \\\\")
        for cfg, lab in cfgs:
            out = [f"\\quad {lab}"]
            for net in ("mobilenet_v3_large", "efficientnet_lite0", "mobilenetv4_conv_small"):
                ab = ablation(ds, net)
                da, de = paired(r, net, cfg, "energy", abl=ab)
                out += [cell(da), cell(de)]
                if len(de):
                    NUM[f"mech/{ds}/{net}/{cfg}"] = dict(dacc=float(da.mean()), denergy=float(de.mean()))
            lines.append(" & ".join(out) + r" \\")
        lines.append(r"\addlinespace")
    tex = r"""\begin{table}[!htbp]
\centering
\caption{Weights or activations? Paired differences against FP32 (pp, ten splits) when only the weights, only the activations, or both are quantized to INT8. E: FPR@95 with Energy. $^{*}$: $p<0.05$. --: not run.}
\label{tab:mechanism}
\small
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrrrr}
\toprule
 & \multicolumn{2}{c}{MobileNetV3} & \multicolumn{2}{c}{EfficientNet-Lite0} & \multicolumn{2}{c}{MobileNetV4} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
 & $\Delta$Acc & $\Delta$E & $\Delta$Acc & $\Delta$E & $\Delta$Acc & $\Delta$E \\
\midrule
""" + "\n".join(lines[:-1]) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    (OUT / "tables/mechanism.tex").write_text(tex)


# ---------------------------------------------------------------- Figura: estagios da MobileNetV4
def fig_stages():
    stages = ["stem", "b0", "b1", "b2", "b3", "b4", "head"]
    labels = ["stem", "stage 1", "stage 2", "stage 3", "stage 4", "stage 5", "head"]
    net = "mobilenetv4_conv_small"
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.2), sharey=False)
    for ax, ds in zip(axes, ("macro", "barknet")):
        r, ab = results(ds), ablation(ds, net)
        ab = ab[ab.seed.isin(range(5))]                 # divisoes 0 a 4: as que tem todos os estagios
        m_only, m_fix = [], []
        for st in stages:
            _, d1 = paired(r, net, f"abl_a_only_{st}", "energy", abl=ab)
            m_only.append((d1.mean(), d1.std() / np.sqrt(max(len(d1), 1)), len(d1)))
            NUM[f"stage/{ds}/a_only_{st}"] = dict(denergy=float(d1.mean()), n=int(len(d1)))
        _, dall = paired(r, net, "abl_a_only", "energy", abl=ab)
        x = np.arange(len(stages))
        ax.bar(x, [m[0] for m in m_only], yerr=[m[1] for m in m_only], color=NCOLOR[net], width=0.6,
               error_kw=dict(lw=0.6))
        if len(dall):
            ax.axhline(dall.mean(), color="0.3", ls="--", lw=0.8)
            ax.text(len(stages) - 0.5, dall.mean(), " all activations", va="bottom", ha="right", fontsize=7)
            NUM[f"stage/{ds}/a_only"] = dict(denergy=float(dall.mean()), n=int(len(dall)))
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=0)
        ax.set_ylabel(r"$\Delta$FPR@95, Energy (pp)")
        ax.set_title(f"{DLABEL[ds]} (splits 0-4): only one stage's activations in INT8")
        ax.axhline(0, color="0.5", lw=0.6)
    fig.tight_layout()
    fig.savefig(OUT / "figs/stages.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Tabela: correcoes da MobileNetV4
def auto_pick(ds, net, tau=0.02, steps_file="auto_steps.csv"):
    d = V4_DIR[ds] if net == "mobilenetv4_conv_small" else BASE_DIR[ds]
    st = pd.read_csv(f"{d}/{steps_file}")
    st = st[(st.backbone == net) & (st.dataset == ds)]
    picks = {}
    for s, g in st.groupby("seed"):
        g = g[g.step <= 5].sort_values("step")          # passos avaliados: auto_s0 ... auto_s5
        ok = g[g.distortion <= tau]
        row = ok.iloc[0] if len(ok) else g.iloc[-1]
        picks[s] = (int(row.step), float(row.size_mb), float(row.distortion))
    return picks


def auto_paired(ds, net, tau=0.02):
    r, ab = results(ds), ablation(ds, net)
    picks = auto_pick(ds, net, tau)
    da, de, dk, sz = [], [], [], []
    for det, acc_list, d_list in (("energy", da, de), ("knn", None, dk)):
        f = r[(r.backbone == net) & (r.variant == "fp32") & (r.detector == det)].set_index("seed")
        for s, (k, size, _) in picks.items():
            v = ab[(ab.variant == f"abl_auto_s{k}") & (ab.detector == det) & (ab.seed == s)]
            if v.empty:
                continue
            d_list.append((v.fpr95.iloc[0] - f.fpr95[s]) * 100)
            if acc_list is not None:
                acc_list.append((v.acc.iloc[0] - f.acc[s]) * 100)
                sz.append(size)
    return np.array(da), np.array(de), np.array(dk), np.array(sz), picks


def table_fix():
    net = "mobilenetv4_conv_small"
    rows = [("abl_pc", "Per-channel weights"),
            ("abl_pc_fp32_b2", "+ stage 3 FP32"),
            ("abl_pc_fp32_b2_b30", "+ stage 3, block 4.0 FP32"),
            ("auto", r"Automatic, $\tau=0.02$")]
    lines = []
    for key, lab in rows:
        out = [lab]
        for ds in DATASETS:
            r, ab = results(ds), ablation(ds, net)
            if key == "auto":
                da, de, dk, sz, _ = auto_paired(ds, net)
                size = sz.mean()
            elif key == "abl_pc":                          # INT8 por canal do Experimento 1 (todas as bases)
                da, de = paired(r, net, "ptq_int8_pc", "energy")
                _, dk = paired(r, net, "ptq_int8_pc", "knn")
                size = r[(r.backbone == net) & (r.variant == "ptq_int8_pc")].size_mb.mean()
            else:
                da, de = paired(r, net, key, "energy", abl=ab)
                _, dk = paired(r, net, key, "knn", abl=ab)
                v = ab[ab.variant == key]
                size = v.size_mb.mean() if len(v) else np.nan
            out += [f"{size:.1f}" if size == size else "--", cell(da), cell(de)]
            NUM[f"fix/{ds}/{key}"] = dict(size=float(size), dacc=float(np.mean(da)) if len(da) else None,
                                          denergy=float(np.mean(de)) if len(de) else None,
                                          dknn=float(np.mean(dk)) if len(dk) else None,
                                          worst_dacc=float(np.min(da)) if len(da) else None)
        lines.append(" & ".join(out) + r" \\")
    fp32 = np.mean([results(ds)[(results(ds).backbone == net) & (results(ds).variant == "fp32")].size_mb.mean()
                    for ds in DATASETS])
    NUM["fix/fp32_size"] = float(fp32)
    tex = r"""\begin{table*}[!htbp]
\centering
\caption{Protecting the activations of MobileNetV4 (block 4.0: first block of stage 4). Size: model size (MB, mean over splits, the FP32 model has FP32SIZE\,MB). $\Delta$Acc and $\Delta$E: paired differences against FP32 (pp, ten splits, E = FPR@95 with Energy). $^{*}$: $p<0.05$.}
\label{tab:fix}
\small
\resizebox{\linewidth}{!}{%
\begin{tabular}{l rrr rrr rrr rrr}
\toprule
 & \multicolumn{3}{c}{Macro} & \multicolumn{3}{c}{Micro} & \multicolumn{3}{c}{AmzBark} & \multicolumn{3}{c}{BarkNet} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}
 & MB & $\Delta$Acc & $\Delta$E & MB & $\Delta$Acc & $\Delta$E & MB & $\Delta$Acc & $\Delta$E & MB & $\Delta$Acc & $\Delta$E \\
\midrule
""".replace("FP32SIZE", f"{fp32:.1f}") + "\n".join(lines) + r"""
\bottomrule
\end{tabular}}
\end{table*}
"""
    (OUT / "tables/fix.tex").write_text(tex)


# ---------------------------------------------------------------- Figura: distorcao sem rotulo vs dano
def fig_rule():
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    allx, ally = [], []
    for net, dss, mk in (("mobilenetv4_conv_small", DATASETS, "o"), ("efficientnet_lite0", ("bark", "barknet"), "^")):
        for ds in dss:
            r, ab = results(ds), ablation(ds, net)
            d = V4_DIR[ds] if net == "mobilenetv4_conv_small" else BASE_DIR[ds]
            st = pd.read_csv(f"{d}/auto_steps.csv")
            st = st[(st.backbone == net) & (st.dataset == ds)]
            f = r[(r.backbone == net) & (r.variant == "fp32") & (r.detector == "energy")].set_index("seed")
            xs, ys = [], []
            for _, row in st.iterrows():
                v = ab[(ab.variant == f"abl_auto_s{int(row.step)}") & (ab.detector == "energy") & (ab.seed == row.seed)]
                if v.empty:
                    continue
                xs.append(row.distortion)
                ys.append((v.fpr95.iloc[0] - f.fpr95[row.seed]) * 100)
            ax.scatter(xs, ys, s=8, marker=mk, alpha=0.6, lw=0,
                       color={"macro": "#4C78A8", "micro": "#F58518", "bark": "#54A24B", "barknet": "#B279A2"}[ds],
                       label=f"{'MNv4' if net.startswith('mobilenetv4') else 'EffNet'}, {DLABEL[ds]}")
            allx += xs
            ally += ys
    from scipy.stats import spearmanr
    rho = spearmanr(allx, ally).statistic
    NUM["rule/spearman"] = float(rho)
    ax.set_xscale("log")
    ax.axvline(0.02, color="0.3", ls="--", lw=0.8)
    ax.axhline(0, color="0.5", lw=0.6)
    ax.text(0.021, ax.get_ylim()[1] * 0.92, r"$\tau=0.02$", fontsize=7)
    ax.set_xlabel("Feature distortion on unlabeled images (1 - cosine)")
    ax.set_ylabel(r"$\Delta$FPR@95, Energy (pp)")
    ax.legend(frameon=False, fontsize=6, ncol=1, loc="upper left", markerscale=1.5)
    fig.tight_layout()
    fig.savefig(OUT / "figs/rule.pdf")
    plt.close(fig)


def rule_other_nets():
    for ds in ("bark", "barknet"):
        net = "efficientnet_lite0"
        da, de, dk, sz, picks = auto_paired(ds, net)
        r = results(ds)
        _, dpc = paired(r, net, "ptq_int8_pc", "energy")
        NUM[f"rule/{ds}/{net}"] = dict(size=float(sz.mean()), dacc=float(da.mean()), denergy=float(de.mean()),
                                       denergy_pc=float(dpc.mean()),
                                       steps=float(np.mean([p[0] for p in picks.values()])))
        st = pd.read_csv(f"{BASE_DIR[ds]}/auto_steps.csv")
        m3 = st[(st.backbone == "mobilenet_v3_large") & (st.dataset == ds)]
        NUM[f"rule/{ds}/mobilenet_v3_large/distortion"] = float(m3.distortion.mean())
        v4 = pd.read_csv(f"{V4_DIR[ds]}/auto_steps.csv")
        v4 = v4[(v4.step == 0) & (v4.dataset == ds)]
        NUM[f"rule/{ds}/mobilenetv4_conv_small/distortion_s0"] = float(v4.distortion.mean())
        e0 = st[(st.backbone == net) & (st.step == 0) & (st.dataset == ds)]
        NUM[f"rule/{ds}/{net}/distortion_s0"] = float(e0.distortion.mean())
    for ds in ("macro", "micro"):
        v4 = pd.read_csv(f"{V4_DIR[ds]}/auto_steps.csv")
        NUM[f"rule/{ds}/mobilenetv4_conv_small/distortion_s0"] = float(v4[v4.step == 0].distortion.mean())
        s1 = v4[v4.step == 1].fp32_units.value_counts()
        NUM[f"rule/{ds}/first_step_units"] = s1.to_dict()
    for ds in ("bark", "barknet"):
        v4 = pd.read_csv(f"{V4_DIR[ds]}/auto_steps.csv")
        NUM[f"rule/{ds}/first_step_units"] = v4[v4.step == 1].fp32_units.value_counts().to_dict()


# ---------------------------------------------------------------- Tabela: Raspberry Pi
def table_rpi():
    b = pd.read_csv("results_barknet/bench_rpi5.csv")
    # energia: potencia media (PMIC) da rodada de energia x tempo da rodada de tempo (a leitura do PMIC
    # atrasa a inferencia, sobretudo em FP32, entao os tempos da rodada de energia nao sao usados)
    e = pd.read_csv("results_barknet/bench_rpi5_energy.csv")[["file", "threads", "photo_power_w", "idle_power_w"]]
    b = b.merge(e, on=["file", "threads"], how="left")
    b["energy_j"] = b.photo_power_w * b.photo_ms_median / 1000
    NUM["rpi/idle_w"] = float(e.idle_power_w.iloc[0])
    lines = []
    order = [("fp32", "FP32"), ("int8_pt", "INT8, per-tensor"), ("int8_pc", "INT8, per-channel"),
             ("fix", "INT8 + stage 3, block 4.0 FP32"), ("auto", r"INT8, automatic")]
    for net in NETS:
        sub = b[b.backbone == net]
        if sub.empty:
            continue
        fp = sub[sub.variant == "fp32"]
        best_fp32 = fp.photo_ms_median.min()
        for v, lab in order:
            s = sub[sub.variant == v]
            if s.empty:
                continue
            t1 = s[s.threads == 1].photo_ms_median.iloc[0]
            t4 = s[s.threads == 4].photo_ms_median.iloc[0]
            best = min(t1, t4)
            mem = s.model_rss_mb.max()
            spd = best_fp32 / best
            ej = s.energy_j.min()                          # configuracao de menor energia
            lines.append(f"{NLABEL[net] if v == 'fp32' else ''} & {lab} & {s.file_mb.iloc[0]:.1f} & {t1:.0f} & "
                         f"{t4:.0f} & {spd:.1f}$\\times$ & {mem:.0f} & {ej:.2f} \\\\")
            NUM[f"rpi/{net}/{v}"] = dict(file_mb=float(s.file_mb.iloc[0]), ms1=float(t1), ms4=float(t4),
                                         speedup=float(spd), mem=float(mem), energy_j=float(ej),
                                         power_w=float(s.loc[s.energy_j.idxmin(), "photo_power_w"]),
                                         energy_threads=int(s.loc[s.energy_j.idxmin(), "threads"]))
        lines.append(r"\addlinespace")
    NUM["rpi/device"] = b.device.iloc[0]
    NUM["rpi/temp_max"] = float(b.temp_c_end.max())
    tex = r"""\begin{table}[!htbp]
\centering
\caption{Cost on a Raspberry Pi 5 (PyTorch, QNNPACK). Time per photograph (12 patches of $224\times224$, median of 50 runs) with 1 and 4 threads. Speed-up: best FP32 time over the best time of the variant. Mem.: increase in resident memory when loading and running the model (MB). J: energy per photograph in the thread setting that uses the least energy, estimated from the board power read from its power-management chip in a separate run (Section~\ref{sec:device}). MobileNetV4 variants with FP32 parts are those of split 0 of BarkNet (block 4.0: first block of stage 4).}
\label{tab:rpi}
\small
\resizebox{\linewidth}{!}{%
\begin{tabular}{llrrrrrr}
\toprule
 & Variant & MB & 1 thr. (ms) & 4 thr. (ms) & Speed-up & Mem. & J \\
\midrule
""" + "\n".join(lines[:-1]) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    (OUT / "tables/rpi.tex").write_text(tex)


# ---------------------------------------------------------------- Limiar transferido
def threshold_numbers():
    t = pd.concat([pd.read_csv("results_threshold/threshold_transfer.csv"),
                   pd.read_csv("results_barknet/threshold/threshold_transfer.csv")])
    t = t[(t.detector == "energy")]
    for tgt in (0.90, 0.95, 0.99):
        x = t[(t.target == tgt) & (t.method == "transfer")]
        g = x.groupby(["dataset", "backbone", "variant"]).tpr.mean()
        for k, v in g.items():
            NUM[f"thr/{tgt}/{'/'.join(k)}"] = float(v)
    p = t[(t.target == 0.95) & (t.method.isin(["pool", "gmm_tpr", "gmm_valley"]))]
    for (m, pi), v in p.groupby(["method", "pi"]).tpr.agg(["mean", "std"]).iterrows():
        NUM[f"thr/recal/{m}/{pi}"] = dict(mean=float(v["mean"]), std=float(v["std"]))
    # figura: TPR obtida com o limiar do FP32, alvo 95%
    x = t[(t.target == 0.95) & (t.method == "transfer")]
    nets = ["mobilenet_v2", "mobilenet_v3_large", "efficientnet_lite0", "resnet18"]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 1.9), sharey=True)
    for ax, ds in zip(axes, DATASETS):
        for i, net in enumerate(nets):
            for j, var in enumerate(("ptq_int8", "ptq_int8_pc")):
                v = x[(x.dataset == ds) & (x.backbone == net) & (x.variant == var)].tpr
                if v.empty:
                    continue
                ax.bar(i + (j - 0.5) * 0.38, v.mean(), width=0.36, color=NCOLOR[net],
                       alpha=1.0 if j == 0 else 0.45, edgecolor=NCOLOR[net], lw=0.6)
        ax.axhline(95, color="0.3", ls="--", lw=0.8)
        ax.set_ylim(50, 100)
        ax.set_xticks(range(len(nets)))
        ax.set_xticklabels(["MNv2", "MNv3", "EffNet", "RN18"])
        ax.set_title(DLABEL[ds])
    axes[0].set_ylabel("TPR of known species (%)")
    h = [plt.Rectangle((0, 0), 1, 1, color="0.35", label="per-tensor"),
         plt.Rectangle((0, 0), 1, 1, color="0.35", alpha=0.45, label="per-channel")]
    fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.05))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "figs/threshold.pdf")
    plt.close(fig)


def fp32_recipe_numbers():
    rec = Path("results_recipe")
    # MobileNetV4 com a receita antiga (SGD) em macro e micro, para a discussao
    for ds in ("macro", "micro"):
        a = pd.read_csv(f"{BASE_DIR[ds]}/results.csv")
        a = a[(a.backbone == "mobilenetv4_conv_small") & (a.dataset == ds)]
        if a.empty:
            continue
        f = a[(a.variant == "fp32") & (a.detector == "energy")]
        NUM[f"v4old/{ds}"] = dict(acc=float(f.acc.mean() * 100), fpr=float(f.fpr95.mean() * 100))


def unwrap(name, size=r"\footnotesize", sep="3pt"):
    """Tira o resizebox de uma tabela que cabe com fonte menor (resizebox deixa a letra minuscula)."""
    f = OUT / "tables" / name
    t = f.read_text().replace("\\resizebox{\\linewidth}{!}{%\n\\begin{tabular}", "\\setlength{\\tabcolsep}{" + sep + "}\n\\begin{tabular}")
    t = t.replace("\\end{tabular}}", "\\end{tabular}").replace("\\small\n", size + "\n")
    f.write_text(t)



# ---------------------------------------------------------------- Figura: varredura do ponto de operacao
TPRS = [80, 85, 90, 95, 98, 99]
TPR_FILES = {"macro": "results_tpr_sweep/tpr_sweep.csv", "micro": "results_tpr_sweep/tpr_sweep.csv",
             "bark": "results_tpr_sweep/tpr_sweep.csv", "barknet": "results_barknet/tpr_sweep/tpr_sweep.csv"}


def fig_tpr(det="energy"):
    """Delta FPR (INT8 - FP32) em funcao do TPR do ponto de operacao, quatro bases, media +- erro padrao.
    MobileNetV4 fica de fora (receita nova so tem a varredura de AmzBark); ele esta nas tabelas."""
    nets = ["mobilenet_v2", "mobilenet_v3_large", "efficientnet_lite0", "resnet18"]
    fig, axes = plt.subplots(2, 2, figsize=(5.6, 3.9), sharey=True, sharex=True)
    x = np.arange(len(TPRS))
    for ax, ds in zip(axes.ravel(), DATASETS):
        t = pd.read_csv(TPR_FILES[ds])
        t = t[(t.detector == det) & (t.dataset == ds)]
        for net in nets:
            ref = t[(t.backbone == net) & (t.variant == "fp32")].set_index("seed")
            for v, ls, mfc in (("ptq_int8", "-", NCOLOR[net]), ("ptq_int8_pc", "--", "white")):
                q = t[(t.backbone == net) & (t.variant == v)].set_index("seed")
                s = sorted(set(q.index) & set(ref.index))
                if not s:
                    continue
                d = np.stack([(q.loc[s, f"fpr{p}"] - ref.loc[s, f"fpr{p}"]).to_numpy() * 100 for p in TPRS], 1)
                m, se = d.mean(0), d.std(0, ddof=1) / np.sqrt(len(s))
                ax.fill_between(x, m - se, m + se, color=NCOLOR[net], alpha=0.15, lw=0)
                ax.plot(x, m, ls=ls, color=NCOLOR[net], lw=1.0, marker="o", ms=3, mfc=mfc, mec=NCOLOR[net], mew=0.8)
                NUM[f"tpr/{ds}/{net}/{v}/{det}"] = dict(zip([f"fpr{p}" for p in TPRS], m.round(2).tolist()), n=len(s))
            fp = ref[[f"fpr{p}" for p in TPRS]].mean() * 100
            NUM[f"tpr/{ds}/{net}/fp32/{det}"] = fp.round(1).to_dict()
        ax.axhline(0, color="0.5", lw=0.6)
        ax.axvline(TPRS.index(95), color="0.8", lw=0.6, ls=":", zorder=0)
        ax.set_xticks(x)
        ax.set_xticklabels([str(p) for p in TPRS])
        ax.set_title(DLABEL[ds], loc="left")
        ax.grid(axis="y", color="0.92", lw=0.5)
        ax.set_axisbelow(True)
    for ax in axes[1]:
        ax.set_xlabel("TPR of the operating point (%)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\Delta$FPR (pp), Energy")
    h = [plt.Line2D([], [], color=NCOLOR[n], marker="o", ms=3, lw=1.0, label=NLABEL[n]) for n in nets]
    h += [plt.Line2D([], [], color="0.3", lw=1.0, label="per-tensor (default)"),
          plt.Line2D([], [], color="0.3", lw=1.0, ls="--", marker="o", ms=3, mfc="white", label="per-channel")]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.53, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(OUT / "figs/tpr_sweep.pdf")
    plt.close(fig)



# ---------------------------------------------------------------- Tabela S1: sensibilidade a tau
TAUS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.10]


def table_tau():
    """Regra aplicada com outros valores de tau (todos os passos ja foram avaliados): tamanho medio e
    Delta FPR@95 (Energy) pareado contra o FP32. Vai para o material suplementar."""
    cases = [("mobilenetv4_conv_small", ds) for ds in DATASETS] + \
            [("efficientnet_lite0", ds) for ds in ("bark", "barknet")]
    lines = []
    for tau in TAUS:
        cells = []
        for net, ds in cases:
            _, de, _, sz, _ = auto_paired(ds, net, tau)
            m = 0.0 if abs(de.mean()) < 0.05 else de.mean()
            cells.append(f"{sz.mean():.1f} & {m:+.1f}")
            NUM[f"tau/{net}/{ds}/{tau}"] = dict(mb=round(float(sz.mean()), 2), de=round(float(de.mean()), 2))
        lines.append(f"{tau:g} & " + " & ".join(cells) + r" \\")
    head = " & ".join(rf"\multicolumn{{2}}{{c}}{{{DLABEL[ds]}}}" for _, ds in cases)
    sub = " & ".join(["MB & $\\Delta$E"] * len(cases))
    cm = " ".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(cases)))
    tex = r"""\begin{table}[!htbp]
\centering
\caption{Sensitivity of the selection rule to the tolerance $\tau$. Mean model size (MB) and paired $\Delta$FPR@95 with Energy against FP32 (pp, ten splits). All steps of the rule were evaluated, so each row applies Algorithm~1 with a different $\tau$ to the same models. The paper uses $\tau=0.02$.}
\label{tab:tau}
\small
\resizebox{\linewidth}{!}{%
\begin{tabular}{l""" + "rr" * len(cases) + r"""}
\toprule
 & \multicolumn{8}{c}{MobileNetV4} & \multicolumn{4}{c}{EfficientNet-Lite0} \\
\cmidrule(lr){2-9} \cmidrule(lr){10-13}
$\tau$ & """ + head + r""" \\
""" + cm + "\n & " + sub + r""" \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    (OUT / "tables/tau.tex").write_text(tex)



# ---------------------------------------------------------------- Tabela: propriedades das redes
def table_nets():
    """Parametros (sem a camada de classificacao, que depende do numero de especies), MACs por patch de
    224x224, convolucoes depthwise, dimensao das features e modo de quantizacao. So arquitetura."""
    import torch
    import torch.nn as nn
    from torch.utils.flop_counter import FlopCounterMode
    import fsrood as F
    info = {"mobilenet_v2": ("torchvision", "eager", "SGD"), "mobilenet_v3_large": ("torchvision", "eager", "SGD"),
            "efficientnet_lite0": ("timm", "FX", "SGD"), "mobilenetv4_conv_small": ("timm", "FX", "AdamW"),
            "resnet18": ("torchvision", "eager", "SGD")}
    lines = []
    for n in ["mobilenet_v2", "mobilenet_v3_large", "efficientnet_lite0", "mobilenetv4_conv_small", "resnet18"]:
        m = F.build_model(n, 10, pretrained=False).eval()
        convs = [c for c in m.modules() if isinstance(c, nn.Conv2d)]
        dw = [c for c in convs if c.groups > 1 and c.groups == c.in_channels]
        head = [x for x in m.modules() if isinstance(x, nn.Linear)][-1]
        params = sum(p.numel() for p in m.parameters()) - sum(p.numel() for p in head.parameters())
        with FlopCounterMode(display=False) as fc:
            m(torch.randn(1, 3, 224, 224))
        lib, mode, opt = info[n]
        NUM[f"nets/{n}"] = dict(params_m=round(params / 1e6, 2), gmac=round(fc.get_total_flops() / 2e9, 3),
                                conv=len(convs), dw=len(dw), feat=head.in_features)
        lines.append(f"{NLABEL[n]} & {lib} & {mode} & {params / 1e6:.1f} & {fc.get_total_flops() / 2e9:.2f} & "
                     f"{len(dw)} / {len(convs)} & {head.in_features:,} & {opt} \\\\")
    tex = r"""\begin{table}[!htbp]
\centering
\caption{Networks. Parameters exclude the classification layer, whose size depends on the number of species. GMACs: billions of multiply-accumulate operations for one $224\times224$ patch. Depthwise: depthwise convolutions over all convolutions. Features: dimension of the penultimate layer used by kNN and Mahalanobis. Quant.: quantization mode, see Section~\ref{sec:quant}.}
\label{tab:nets}
\small
\resizebox{\linewidth}{!}{%
\begin{tabular}{lllrrcrl}
\toprule
Network & Library & Quant. & Params (M) & GMACs & Depthwise & Features & Optimizer \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    (OUT / "tables/nets.tex").write_text(tex)

if __name__ == "__main__":
    table_datasets()
    table_main()
    fig_deltas()
    fig_tpr()
    table_nets()
    table_tau()
    table_mechanism()
    fig_stages()
    table_fix()
    fig_rule()
    rule_other_nets()
    table_rpi()
    threshold_numbers()
    fp32_recipe_numbers()
    for name in ("mechanism.tex",):
        unwrap(name)
    unwrap("main.tex", sep="2.5pt")
    unwrap("fix.tex", size=r"\scriptsize", sep="2.5pt")
    json.dump(NUM, open(OUT / "numbers.json", "w"), indent=1, default=str)
    print(f"[ok] {len(NUM)} numeros, tabelas e figuras em {OUT}/")
