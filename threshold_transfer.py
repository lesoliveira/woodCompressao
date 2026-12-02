"""O limiar calibrado no FP32 continua valendo no modelo INT8? E da para recalibrar sem rotulos?

Para cada base, rede, semente e detector, a partir dos escores salvos (results_*/scores):
  - as imagens conhecidas de teste sao divididas ao meio, muitas vezes ao acaso: uma metade faz
    o papel do conjunto de calibracao, a outra o de fotos de campo;
  - as desconhecidas tambem sao divididas: uma parte entra no fluxo sem rotulo usado para
    recalibrar, o resto so na avaliacao;
  - o fluxo sem rotulo tem uma fracao pi de desconhecidas (1%, 5%, 20%, 50%).

Limiares comparados no modelo INT8, para TPR alvo de 90, 95 e 99%:
  oracle      quantil das conhecidas de calibracao do proprio INT8 (precisa de rotulos)
  transfer    o limiar do FP32, calibrado nas conhecidas do FP32 e usado sem mudanca no INT8
  pool        quantil do fluxo sem rotulo, como se todas as fotos fossem de conhecidas
  gmm_tpr     mistura de 2 gaussianas no fluxo sem rotulo: quantil da componente das conhecidas
  gmm_valley  mistura de 2 gaussianas: minimo da densidade entre as medias (Viotto et al., 2026).
              Nao tem TPR alvo: e um unico ponto por modelo.
Mede o TPR e a FPR obtidos nas fotos de campo (metade de avaliacao).

    python threshold_transfer.py --results results_macro results_micro results_bark
"""
import argparse
import glob
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import norm
from sklearn.mixture import GaussianMixture

NETS = "mobilenet_v3_large|mobilenet_v2|resnet18|efficientnet_lite0|mobilenetv4_conv_small"
TPRS = (0.90, 0.95, 0.99)
PIS = (0.01, 0.05, 0.20, 0.50)


def fit_gmm(x, seed):
    g = GaussianMixture(2, random_state=seed).fit(x.reshape(-1, 1))
    mu = g.means_.ravel()
    sd = np.sqrt(g.covariances_.ravel())
    w = g.weights_.ravel()
    k = int(np.argmax(mu))  # conhecidas: escore mais alto
    return g, mu, sd, w, k


def gmm_valley(g, mu):
    lo, hi = sorted(mu)
    f = lambda t: float(np.exp(g.score_samples(np.array([[t]])))[0])
    return minimize_scalar(f, bounds=(lo, hi), method="bounded").x


def rates(t, known, unknown):
    return float((known >= t).mean()), float((unknown >= t).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", default=["results_macro", "results_micro", "results_bark"])
    ap.add_argument("--int8", nargs="+", default=["ptq_int8", "ptq_int8_pc"])
    ap.add_argument("--detectors", nargs="+", default=["energy", "knn"])
    ap.add_argument("--reps", type=int, default=20, help="divisoes aleatorias por semente")
    ap.add_argument("--out", default="results_threshold")
    args = ap.parse_args()

    rows = []
    for res in args.results:
        for f32 in sorted(glob.glob(os.path.join(res, "scores", "*_fp32.npz"))):
            m = re.match(rf"(\w+?)_s(\d+)_({NETS})_fp32\.npz$", os.path.basename(f32))
            if not m:
                continue
            ds, seed, bb = m.group(1), int(m.group(2)), m.group(3)
            A = np.load(f32)
            for v in args.int8:
                fq = f32.replace("_fp32.npz", f"_{v}.npz")
                if not os.path.exists(fq):
                    continue
                B = np.load(fq)
                for d in args.detectors:
                    kA, uA, kB, uB = A[f"known_{d}"], A[f"unknown_{d}"], B[f"known_{d}"], B[f"unknown_{d}"]
                    nk, nu = len(kA), len(uA)
                    for r in range(args.reps):
                        rng = np.random.default_rng(1000 * seed + r)
                        pk = rng.permutation(nk)
                        cal, ev = pk[: nk // 2], pk[nk // 2:]
                        pu = rng.permutation(nu)
                        for pi in PIS:
                            n_pool_u = int(round(pi / (1 - pi) * len(cal)))
                            if n_pool_u >= nu // 2:
                                n_pool_u = nu // 2
                            pool_u, ev_u = pu[:n_pool_u], pu[n_pool_u:]
                            pool = np.r_[kB[cal], uB[pool_u]]
                            g, mu, sd, w, k = fit_gmm(pool, seed)
                            base = dict(dataset=ds, seed=seed, backbone=bb, variant=v, detector=d, rep=r, pi=pi)
                            tv = gmm_valley(g, mu)
                            tpr, fpr = rates(tv, kB[ev], uB[ev_u])
                            rows.append(dict(base, method="gmm_valley", target=np.nan, tpr=tpr, fpr=fpr))
                            for t in TPRS:
                                ths = {
                                    "fp32_own": (np.quantile(kA[cal], 1 - t), kA[ev], uA[ev_u]),
                                    "oracle": (np.quantile(kB[cal], 1 - t), kB[ev], uB[ev_u]),
                                    "transfer": (np.quantile(kA[cal], 1 - t), kB[ev], uB[ev_u]),
                                    "pool": (np.quantile(pool, 1 - t), kB[ev], uB[ev_u]),
                                    "gmm_tpr": (norm.ppf(1 - t, mu[k], sd[k]), kB[ev], uB[ev_u]),
                                }
                                for name, (th, kk, uu) in ths.items():
                                    tpr, fpr = rates(th, kk, uu)
                                    rows.append(dict(base, method=name, target=t, tpr=tpr, fpr=fpr))
    if not rows:
        raise SystemExit("nenhum par de escores FP32/INT8 encontrado")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "threshold_transfer_raw.csv.gz", index=False)
    g = (df.groupby(["dataset", "backbone", "variant", "detector", "pi", "method", "target"], dropna=False)
         [["tpr", "fpr"]].mean().mul(100).round(1).reset_index())
    g.to_csv(out / "threshold_transfer.csv", index=False)
    print(f"[ok] {len(df)} linhas -> {out}/threshold_transfer.csv")


if __name__ == "__main__":
    main()
