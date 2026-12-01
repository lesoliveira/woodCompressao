"""Figuras do relatorio sobre o limiar do FP32 no INT8 e a recalibracao sem rotulos."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.mixture import GaussianMixture

SC = Path(sys.argv[1] if len(sys.argv) > 1 else ".")   # pasta com results_*/scores
OUT = Path("results_threshold/figs"); OUT.mkdir(parents=True, exist_ok=True)
K, U, INK, MUT, GRID = "#2a78d6", "#eb6834", "#2b2b2a", "#8a8984", "#e6e5e0"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUT, "axes.linewidth": 0.6, "savefig.bbox": "tight", "savefig.dpi": 200})
ld = lambda ds, v: np.load(SC / f"results_{ds}/scores/{ds}_s0_mobilenet_v3_large_{v}.npz")


def hist(ax, k, u, bins, title):
    ax.hist(u, bins=bins, color=U, alpha=0.55, label="desconhecidas", density=True)
    ax.hist(k, bins=bins, color=K, alpha=0.55, label="conhecidas", density=True)
    ax.set_title(title, loc="left", color=INK); ax.set_yticks([])


# Figura 1: o deslocamento das conhecidas quebra o limiar do FP32
A, B = ld("macro", "fp32"), ld("macro", "ptq_int8")
ka, ua, kb, ub = A["known_energy"], A["unknown_energy"], B["known_energy"], B["unknown_energy"]
t32, t8 = np.quantile(ka, 0.05), np.quantile(kb, 0.05)
bins = np.linspace(min(ua.min(), ub.min()), max(ka.max(), kb.max()), 50)
fig, axs = plt.subplots(2, 1, figsize=(6.2, 3.6), sharex=True)
hist(axs[0], ka, ua, bins, "FP32")
hist(axs[1], kb, ub, bins, "INT8, pesos por tensor")
for ax in axs:
    ax.axvline(t32, color=INK, ls="--", lw=1)
axs[1].axvline(t8, color=INK, ls=":", lw=1.2)
axs[0].text(t32, axs[0].get_ylim()[1] * 0.92, f"  limiar do FP32\n  (TPR 95%)", color=INK, va="top", fontsize=7)
axs[1].text(t32, axs[1].get_ylim()[1] * 0.92, f"  mesmo limiar: TPR {np.mean(kb >= t32):.0%}", color=INK, va="top", fontsize=7)
axs[1].text(t8, axs[1].get_ylim()[1] * 0.55, f"limiar recalibrado  \n(TPR 95%)  ", color=INK, va="top", ha="right", fontsize=7)
axs[0].legend(frameon=False, loc="upper left", fontsize=7)
axs[1].set_xlabel("Escore de energia (maior = mais parecido com uma espécie conhecida)")
fig.savefig(OUT / "fig1_deslocamento.png"); plt.close(fig)


# Figura 2: por que o vale da mistura de gaussianas falha
def panel(ax, k, u, pi, title, rng):
    n_u = int(round(pi / (1 - pi) * len(k)))
    pool = np.r_[k, rng.choice(u, n_u, replace=False)]
    g = GaussianMixture(2, random_state=0).fit(pool.reshape(-1, 1))
    mu = g.means_.ravel(); lo, hi = sorted(mu)
    xs = np.linspace(pool.min(), pool.max(), 400)
    dens = np.exp(g.score_samples(xs.reshape(-1, 1)))
    tv = minimize_scalar(lambda t: float(np.exp(g.score_samples([[t]]))[0]), bounds=(lo, hi), method="bounded").x
    b = np.linspace(pool.min(), pool.max(), 45)
    ax.hist([k, pool[len(k):]], bins=b, stacked=True, color=[K, U], alpha=0.55, density=True,
            label=["conhecidas", "desconhecidas"])
    ax.plot(xs, dens, color=INK, lw=1.1, label="mistura de 2 gaussianas")
    t95 = np.quantile(k, 0.05)
    ax.axvline(t95, color=INK, ls=":", lw=1.2)
    ax.axvline(tv, color="#c0392b", ls="--", lw=1.1)
    ax.set_title(title, loc="left", color=INK); ax.set_yticks([])
    ax.text(0.98, 0.97, f"vale: TPR {np.mean(k >= tv):.0%}\nalvo: TPR 95%", transform=ax.transAxes, va="top",
            ha="right", fontsize=7, color=INK, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
    return ax


rng = np.random.default_rng(0)
Bk = ld("bark", "ptq_int8")
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.4))
panel(axs[0], kb, ub, 0.01, "Macro, 1% desconhecidas", rng)
panel(axs[1], kb, ub, 0.20, "Macro, 20% desconhecidas", rng)
panel(axs[2], Bk["known_energy"], Bk["unknown_energy"], 0.20, "Cascas, 20% desconhecidas", rng)
for ax in axs:
    ax.set_xlabel("Escore de energia, INT8")
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=K, alpha=0.55, label="conhecidas"), Patch(color=U, alpha=0.55, label="desconhecidas"),
                    Line2D([], [], color=INK, lw=1.1, label="mistura de 2 gaussianas"),
                    Line2D([], [], color="#c0392b", ls="--", label="limiar do vale (sem rótulos)"),
                    Line2D([], [], color=INK, ls=":", label="limiar correto para TPR 95%")],
           loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.1), fontsize=6.5)
fig.tight_layout(); fig.savefig(OUT / "fig2_vale.png"); plt.close(fig)


# Figura 3: resumo, TPR e FPR obtidos com alvo de 95%, media das 4 redes, energia, INT8 por tensor
g = pd.read_csv("results_threshold/threshold_transfer.csv")
g = g[(g.variant == "ptq_int8") & (g.detector == "energy")]
pis = [0.01, 0.05, 0.20, 0.50]
meths = [("oracle", "recalibrado com rótulos", INK, "-", "o"), ("transfer", "limiar do FP32", MUT, "--", "s"),
         ("pool", "quantil de todas as fotos", "#199e70", "-", "D"),
         ("gmm_tpr", "componente das conhecidas", "#6250d6", "-", "^"),
         ("gmm_valley", "vale (Viotto et al.)", "#c0392b", "--", "v")]
fig, axs = plt.subplots(2, 3, figsize=(7.4, 4.0), sharex=True)
for j, (ds, dl) in enumerate([("macro", "Macro"), ("micro", "Micro"), ("bark", "Cascas")]):
    for m, lab, c, ls, mk in meths:
        x = g[(g.dataset == ds) & (g.method == m) & ((g.target == 0.95) | g.target.isna())]
        y = x.groupby("pi")[["tpr", "fpr"]].mean().reindex(pis)
        for i, col in enumerate(["tpr", "fpr"]):
            axs[i, j].plot(range(4), y[col], ls=ls, color=c, marker=mk, ms=3, lw=1, label=lab)
    axs[0, j].axhline(95, color=GRID, lw=3, zorder=0)
    axs[0, j].set_title(dl, loc="left", color=INK)
    axs[0, j].set_ylim(20, 100)
    for i in range(2):
        axs[i, j].set_xticks(range(4)); axs[i, j].set_xticklabels(["1%", "5%", "20%", "50%"])
        axs[i, j].grid(axis="y", color=GRID, lw=0.5)
    axs[1, j].set_xlabel("Desconhecidas entre as fotos do campo")
axs[0, 0].set_ylabel("TPR obtido (%), alvo 95%")
axs[1, 0].set_ylabel("FPR obtida (%)")
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07), fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "fig3_resumo.png"); plt.close(fig)
print("[ok] figuras em", OUT)
