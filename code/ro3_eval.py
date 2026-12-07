# -*- coding: utf-8 -*-
"""
RO3: evaluation of the uncertainty attribution model.

1. Faithfulness (set-valued criterion). For every explained abstained case the
   top-k feature groups of a ranking are masked (replaced by background values,
   the same removal operator used to compute the attributions), and we record the
   resolution rate: the share of background replacements after which the
   class-conditional prediction set shrinks from {0,1} to a single label.
   Rankings compared:
     SHAP_A (+)    groups that raise ambiguity, largest first      (proposed)
     SHAP_R (+)    groups that raise abstention propensity          (proposed)
     |SHAP_p|      conventional attribution of the probability      (baseline)
     Random        20 random orders                                 (control)
   Paired Wilcoxon signed-rank tests with the matched-pairs rank-biserial effect size.

2. Stability under calibration resampling. 200 bootstrap calibration sets: the
   abstained subset changes, the global ranking (mean |SHAP_A| over abstained
   cases) is recomputed and compared with the reference by Kendall's tau.

3. Calibration-size ablation (--ablation). Calibration sets with n_pos positives
   (class ratio kept) are drawn 200 times per size. For each size: threshold sd,
   share of test cases whose abstention flips across draws, positive-class
   coverage, and agreement between the calibration-free target A and the
   calibration-dependent target R (computed from the same coalition evaluations).

Usage:  python ro3_eval.py --dataset diabetes --data ../data/diabetes_model.csv \
            --res ../results/diabetes --att ../results/ro2_diabetes --out ../results/ro3_diabetes [--ablation]
"""
import argparse
import json
import os
import pickle
import time

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import kendalltau, wilcoxon

from ro2_attribution import IDS, class_thresholds, feature_groups, kernel_shap_solve, sample_coalitions

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 200})
SEED = 42
K_MAX = 6
N_RANDOM = 20
B_STAB = 200
ABL_SIZES = (50, 100, 250, 500, 1000)
COL = {"SHAP_A (+)": "#C44E52", "SHAP_R (+)": "#4C72B0", "|SHAP_p|": "#8C8C8C", "Random": "black"}
LEGEND = {"SHAP_A (+)": r"SHAP$_A$ (+)", "SHAP_R (+)": r"SHAP$_R$ (+)", "|SHAP_p|": r"|SHAP$_p$|", "Random": "Random"}
NAMES = {"diabetes": "Diabetes", "oulad": "OULAD", "sepsis": "Sepsis", "sepsis_xhosp": "Sepsis A → B"}


def rank_biserial(x, y):
    d = x - y
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = np.argsort(np.argsort(np.abs(d))) + 1
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


class Model:
    def __init__(self, res):
        self.b = lgb.Booster(model_file=os.path.join(res, "lightgbm.txt"))
        pl = pickle.load(open(os.path.join(res, "platt_LightGBM.pkl"), "rb"))
        self.a, self.c = float(pl.coef_.ravel()[0]), float(pl.intercept_[0])

    def p(self, X):
        return expit(self.a * self.b.predict(X, raw_score=True) + self.c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(IDS))
    ap.add_argument("--data", required=True)
    ap.add_argument("--res", required=True)
    ap.add_argument("--att", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ablation", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    P = lambda f: os.path.join(a.out, f)
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    ids, target, split_col = IDS[a.dataset]
    df = pd.read_csv(a.data, low_memory=False)
    cols = [c for c in df.columns if c not in ids]
    X = df[cols].to_numpy(np.float32)
    y = df[target].to_numpy().astype(int)
    split = df[split_col].to_numpy()
    groups, G = feature_groups(cols)
    M = len(groups)
    model = Model(a.res)
    pred = pd.read_csv(os.path.join(a.res, "predictions.csv"), low_memory=False)
    p_all = pred["p_LightGBM"].to_numpy()

    r = np.load(os.path.join(a.att, "attributions.npz"), allow_pickle=True)
    phi, inst, is_abst = r["phi"], r["inst"], r["is_abst"]
    lo0, hi0, lohi, logit_pi = float(r["lo0"]), float(r["hi0"]), r["lohi"], float(r["logit_pi"])
    Bg = X[r["background_idx"]]
    ai = np.flatnonzero(is_abst)
    out = {"dataset": a.dataset, "n_abstained_explained": int(len(ai)), "n_groups": M}

    # ============================================================ 1. faithfulness
    def resolution(x, top):
        if len(top) == 0:
            pp = model.p(x[None, :])
        else:
            rows = np.repeat(x[None, :], len(Bg), 0)
            m = np.isin(G, top)
            rows[:, m] = Bg[:, m]
            pp = model.p(rows)
        return float(((pp < lo0) | (pp > hi0)).mean())

    rankings = {
        "SHAP_A (+)": lambda i: np.argsort(-phi[i, :, 1]),
        "SHAP_R (+)": lambda i: np.argsort(-phi[i, :, 2]),
        "|SHAP_p|": lambda i: np.argsort(-np.abs(phi[i, :, 0])),
    }
    res = {k: np.zeros((len(ai), K_MAX + 1)) for k in list(rankings) + ["Random"]}
    for n, i in enumerate(ai):
        x = X[inst[i]]
        base = resolution(x, [])
        for k in res:
            res[k][n, 0] = base
        for name, fn in rankings.items():
            o = fn(i)
            for k in range(1, K_MAX + 1):
                res[name][n, k] = resolution(x, o[:k])
        rr = np.zeros(K_MAX)
        for _ in range(N_RANDOM):
            o = rng.permutation(M)
            rr += [resolution(x, o[:k]) for k in range(1, K_MAX + 1)]
        res["Random"][n, 1:] = rr / N_RANDOM
    print(f"faithfulness done {time.time() - t0:.0f}s")

    curve = pd.DataFrame({k: v.mean(0) for k, v in res.items()}, index=range(K_MAX + 1))
    curve.index.name = "k"
    curve.round(4).to_csv(P("table_faithfulness_curve.csv"))
    tests = []
    for k_lab, getter in [("k=1", lambda v: v[:, 1]), ("k=3", lambda v: v[:, 3]),
                          ("k=5", lambda v: v[:, 5]), ("mean k=1..6", lambda v: v[:, 1:].mean(1))]:
        for comp in ["Random", "|SHAP_p|"]:
            for prop in ["SHAP_A (+)", "SHAP_R (+)"]:
                x_, y_ = getter(res[prop]), getter(res[comp])
                st = wilcoxon(x_, y_, zero_method="wilcox") if np.any(x_ != y_) else None
                tests.append({"at": k_lab, "proposed": prop, "comparator": comp,
                              "mean_proposed": x_.mean(), "mean_comparator": y_.mean(),
                              "diff": x_.mean() - y_.mean(),
                              "wilcoxon_p": st.pvalue if st else 1.0,
                              "rank_biserial": rank_biserial(x_, y_),
                              "share_better": float((x_ > y_).mean())})
    tests = pd.DataFrame(tests)
    tests.round(5).to_csv(P("table_faithfulness_tests.csv"), index=False)
    out["faithfulness"] = {"curve": curve.round(4).to_dict(),
                           "main_test": tests[(tests["at"] == "mean k=1..6")].round(5).to_dict("records")}

    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for k, c in COL.items():
        sd = res[k].std(0) / np.sqrt(len(ai))
        ax.errorbar(curve.index, curve[k], yerr=1.96 * sd, color=c, marker="o", ms=3, capsize=2,
                    ls=":" if k == "Random" else "-", label=LEGEND[k])
    ax.set_xlabel("k (top feature groups masked)")
    ax.set_ylabel("Resolution rate\n(set shrinks from {0,1} to one label)")
    ax.set_title(f"Faithfulness on abstained cases - {NAMES.get(a.dataset, a.dataset)} (n = {len(ai)})", fontsize=8.5)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(P("fig_faithfulness.png"), bbox_inches="tight"); plt.close(fig)

    # ============================================================ 2. stability, calibration resampling
    p_inst = p_all[inst]
    ref = np.abs(phi[is_abst, :, 1]).mean(0)
    taus, top5 = [], []
    for b in range(len(lohi)):
        m = (p_inst >= lohi[b, 0]) & (p_inst <= lohi[b, 1])
        g = np.abs(phi[m, :, 1]).mean(0)
        taus.append(kendalltau(ref, g)[0])
        top5.append(len(set(np.argsort(-ref)[:5]) & set(np.argsort(-g)[:5])))
    out["stability_bootstrap"] = {"B": len(lohi), "kendall_mean": float(np.mean(taus)),
                                  "kendall_p05": float(np.percentile(taus, 5)),
                                  "top5_same_share": float(np.mean(np.array(top5) == 5)),
                                  "note": "local SHAP_A is calibration-free by construction; only the abstained set changes"}
    print(f"stability done {time.time() - t0:.0f}s", out["stability_bootstrap"])

    # ============================================================ 3. calibration-size ablation
    if a.ablation:
        cal = np.flatnonzero(split == "calib")
        te = np.flatnonzero(split == "test")
        pc, yc, pt, yt = p_all[cal], y[cal], p_all[te], y[te]
        ratio = (yc == 0).sum() / (yc == 1).sum()
        # coalition evaluations for 100 abstained instances, reused for every size
        sub = ai[:100]
        Zc = sample_coalitions(M, 1024, np.random.default_rng(7))
        p_bg = model.p(Bg)
        Pco = []
        for i in sub:
            x = X[inst[i]]
            rows = np.where(Zc[:, G][:, None, :], x[None, None, :], Bg[None, :, :])
            Pco.append(model.p(rows.reshape(-1, X.shape[1])).reshape(len(Zc), len(Bg)))
        Pco = np.array(Pco)
        A_of = lambda q: -np.abs(logit(np.clip(q, 1e-9, 1 - 1e-9)) - logit_pi)
        phiA = np.array([kernel_shap_solve(Zc, A_of(Pco[j]).mean(1)[:, None], A_of(p_bg).mean(),
                                           A_of(np.array([p_inst[i]]))[0])[:, 0] for j, i in enumerate(sub)])

        def R_of(q, lh):
            lo, hi = np.sort(lh[:, 0]), np.sort(lh[:, 1])
            return (np.searchsorted(lo, q, side="right") - np.searchsorted(hi, q, side="left")) / len(lo)

        rows_out = []
        sizes = [s for s in ABL_SIZES if s < (yc == 1).sum()] + [int((yc == 1).sum())]
        for n_pos in sizes:
            n_neg = int(round(n_pos * ratio))
            lh, covp, abst = [], [], []
            for b in range(B_STAB):
                if n_pos == sizes[-1]:                      # full size: bootstrap
                    idx = rng.choice(len(cal), len(cal), replace=True)
                else:
                    idx = np.r_[rng.choice(np.flatnonzero(yc == 1), n_pos, replace=False),
                                rng.choice(np.flatnonzero(yc == 0), n_neg, replace=False)]
                lo, hi = class_thresholds(pc[idx], yc[idx], 0.10)
                lh.append((lo, hi))
                covp.append(float((pt[yt == 1] >= lo).mean()))   # label 1 in set iff p >= lo
                abst.append(float(((pt >= lo) & (pt <= hi)).mean()))
            lh = np.array(lh)
            Rt = ((pt[:, None] >= lh[None, :, 0]) & (pt[:, None] <= lh[None, :, 1])).mean(1)
            phiR = np.array([kernel_shap_solve(Zc, R_of(Pco[j].ravel(), lh).reshape(Pco[j].shape).mean(1)[:, None],
                                               R_of(p_bg, lh).mean(), R_of(np.array([p_inst[i]]), lh)[0])[:, 0]
                             for j, i in enumerate(sub)])
            cs = (phiA * phiR).sum(1) / np.maximum(np.linalg.norm(phiA, axis=1) * np.linalg.norm(phiR, axis=1), 1e-12)
            gA, gR = np.abs(phiA).mean(0), np.abs(phiR).mean(0)
            rows_out.append({"n_pos_calib": n_pos, "n_calib": n_pos + n_neg,
                             "thr_sd_lo": lh[:, 0].std(), "thr_sd_hi": lh[:, 1].std(),
                             "coverage_pos_mean": np.mean(covp), "coverage_pos_sd": np.std(covp),
                             "coverage_pos_p05": np.percentile(covp, 5),
                             "abstain_rate_mean": np.mean(abst), "abstain_rate_sd": np.std(abst),
                             "flip_share_test": float(((Rt > 0) & (Rt < 1)).mean()),
                             "cos_A_R_median": float(np.median(cs)), "cos_A_R_p10": float(np.percentile(cs, 10)),
                             "kendall_global_A_R": float(kendalltau(gA, gR)[0])})
            print(f"  ablation n_pos={n_pos} {time.time() - t0:.0f}s")
        abl = pd.DataFrame(rows_out)
        abl.round(4).to_csv(P("table_calibration_ablation.csv"), index=False)
        out["ablation"] = abl.round(4).to_dict("records")
        print(abl.round(3).to_string(index=False))

        fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.7))
        xs = abl.n_pos_calib
        axes[0].errorbar(xs, abl.coverage_pos_mean, yerr=abl.coverage_pos_sd, marker="o", color="#C44E52", capsize=2)
        axes[0].axhline(0.9, ls="--", color="black", lw=0.8)
        axes[0].set_ylabel("Positive-class coverage"); axes[0].set_title("(a) Coverage (target 0.90)", fontsize=8.5)
        axes[1].plot(xs, abl.flip_share_test * 100, marker="o", color="#4C72B0")
        axes[1].set_ylabel("Test cases whose abstention\nflips across draws (%)")
        axes[1].set_title("(b) Decision instability", fontsize=8.5)
        axes[2].plot(xs, abl.cos_A_R_median, marker="o", color="#8172B2", label="median")
        axes[2].plot(xs, abl.cos_A_R_p10, marker="s", ls="--", color="#8172B2", label="10th pct")
        axes[2].set_ylabel(r"cosine(SHAP$_A$, SHAP$_R$)"); axes[2].legend(fontsize=7, frameon=False)
        axes[2].set_title("(c) Agreement of the\ntwo proposed targets", fontsize=8.5)
        for ax in axes:
            ax.set_xscale("log"); ax.set_xlabel("Positives in calibration set")
        fig.suptitle(f"Calibration-size ablation - {a.dataset} (200 draws per size, α = 0.10)", fontsize=9, y=1.04)
        fig.tight_layout(); fig.savefig(P("fig_calibration_ablation.png"), bbox_inches="tight"); plt.close(fig)

    json.dump(out, open(P("ro3_summary.json"), "w"), indent=1, default=float)
    print(tests[tests["at"] == "mean k=1..6"].round(4).to_string(index=False))
    print(curve.round(3).to_string())
    print(f"[{a.dataset}] RO3 done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
