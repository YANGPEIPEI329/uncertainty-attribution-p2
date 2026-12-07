# -*- coding: utf-8 -*-
"""
RO2 analysis: what does attributing the abstention add over attributing the
prediction, and how much of the abstention explanation depends on the
calibration sample?

Usage:  python ro2_analysis.py --att ../results/ro2_diabetes --data ../data/diabetes_model.csv \
            --res ../results/diabetes --dataset diabetes
"""
import argparse
import json
import os
import pickle

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import kendalltau, spearmanr

from ro2_attribution import IDS, Targets, explain, feature_groups, sample_coalitions

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 200})
C = {"p": "#8C8C8C", "A": "#C44E52", "R": "#4C72B0"}
LAB = {"p": "SHAP of predicted probability (conventional)",
       "A": "SHAP of ambiguity score A (proposed)",
       "R": "SHAP of abstention propensity R (proposed)"}
TI = {"p": 0, "A": 1, "R": 2}


def cos(a, b):
    na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    return np.where((na > 0) & (nb > 0), (a * b).sum(-1) / np.maximum(na * nb, 1e-12), np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--att", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--res", required=True)
    ap.add_argument("--dataset", default="diabetes")
    a = ap.parse_args()
    P = lambda f: os.path.join(a.att, f)
    r = np.load(P("attributions.npz"), allow_pickle=True)
    phi, v1, inst, is_abst = r["phi"], r["v1"], r["inst"], r["is_abst"]
    groups = list(r["groups"]); M = len(groups)
    logit_pi = float(r["logit_pi"])
    z = logit(np.clip(v1[:, 0], 1e-9, 1 - 1e-9))      # calibrated log-odds of each instance
    side = np.where(z < logit_pi, "below", "above")    # side of the prevalence line
    Rv = v1[:, 2]
    out = {}

    ab = is_abst
    Pp, PA, PR = phi[ab, :, 0], phi[ab, :, 1], phi[ab, :, 2]

    # ------------------------------------------------ 1. global importance
    imp = pd.DataFrame({k: np.abs(phi[ab, :, i]).mean(0) for k, i in TI.items()}, index=groups)
    share = imp / imp.sum(0)
    share.round(4).to_csv(P("table_global_importance.csv"))
    rk = {}
    for x_, y_ in [("p", "A"), ("p", "R"), ("A", "R")]:
        rk[f"kendall_{x_}_{y_}"] = kendalltau(imp[x_], imp[y_])[0]
        rk[f"top5_overlap_{x_}_{y_}"] = len(set(imp[x_].nlargest(5).index) & set(imp[y_].nlargest(5).index))
    out["global"] = rk

    order = share["A"].sort_values(ascending=True).index[-15:]
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 3.8), sharey=True)
    for ax, k in zip(axes, ["p", "A", "R"]):
        ax.barh(range(len(order)), share.loc[order, k] * 100, color=C[k])
        ax.set_title({"p": "Predicted probability\n(conventional)", "A": "Ambiguity score A\n(proposed)",
                      "R": "Abstention propensity R\n(proposed)"}[k], fontsize=8.5)
        ax.set_xlabel("Share of mean |SHAP| (%)", fontsize=8)
    axes[0].set_yticks(range(len(order))); axes[0].set_yticklabels(order, fontsize=7.5)
    fig.suptitle(f"Global attribution on abstained cases (n = {ab.sum()}); ordered by A", fontsize=9, y=1.02)
    fig.tight_layout(); fig.savefig(P("fig_ro2_global.png"), bbox_inches="tight"); plt.close(fig)

    # ------------------------------------------------ 2. local agreement p vs A
    rho = np.array([spearmanr(np.abs(Pp[i]), np.abs(PA[i]))[0] for i in range(len(Pp))])
    top1 = (np.abs(Pp).argmax(1) == np.abs(PA).argmax(1))
    top3 = np.array([len(set(np.argsort(-np.abs(Pp[i]))[:3]) & set(np.argsort(-np.abs(PA[i]))[:3]))
                     for i in range(len(Pp))])
    signed = cos(PA, Pp)                               # direction: +1 same, -1 opposite
    sd = side[ab]
    out["local_p_vs_A"] = {
        "spearman_abs_median": float(np.median(rho)),
        "top1_same_share": float(top1.mean()),
        "top3_overlap_mean": float(top3.mean()),
        "signed_cosine_below_median": float(np.nanmedian(signed[sd == "below"])),
        "signed_cosine_above_median": float(np.nanmedian(signed[sd == "above"])),
        "share_below": float((sd == "below").mean()),
    }
    # how often does a feature play opposite roles for prediction and ambiguity?
    big = np.abs(PA) > 0.1 * np.abs(PA).sum(1, keepdims=True)
    opp = (np.sign(PA) != np.sign(Pp)) & big
    out["local_p_vs_A"]["share_major_features_with_opposite_sign"] = float(opp.sum() / big.sum())

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.9))
    ax = axes[0]
    zz = z[ab] - logit_pi
    ax.scatter(zz, signed, s=6, alpha=0.5, c=np.where(zz < 0, "#4C72B0", "#C44E52"))
    ax.axvline(0, color="black", lw=0.8); ax.axhline(0, color="grey", lw=0.6)
    ax.set_xlabel("logit p − logit π (position in the band)", fontsize=8)
    ax.set_ylabel(r"cosine(SHAP$_A$, SHAP$_p$)")
    ax.set_title("(a) Same features,\nopposite roles", fontsize=8.5)
    ax = axes[1]
    ax.hist(rho, bins=30, color="#C44E52", alpha=0.85)
    ax.set_xlabel(r"Spearman’s ρ, |SHAP$_A$| vs |SHAP$_p$| (per case)", fontsize=8)
    ax.set_ylabel("Abstained cases")
    ax.set_title(f"(b) Ranking agreement; top-1 same\nin {top1.mean():.0%} of cases", fontsize=8.5)
    fig.tight_layout(); fig.savefig(P("fig_ro2_p_vs_A.png"), bbox_inches="tight"); plt.close(fig)

    # ------------------------------------------------ 3. two case studies
    ai = np.flatnonzero(ab)
    lowc = ai[np.argmin(np.abs((z[ai] - logit_pi) + 0.4))]     # inside band, below the line
    highc = ai[np.argmin(np.abs((z[ai] - logit_pi) - 0.4))]    # inside band, above the line
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.4))
    cases = []
    for ax, ci, tt in [(axes[0], lowc, "below"), (axes[1], highc, "above")]:
        top = np.argsort(-np.abs(phi[ci, :, 1]))[:8][::-1]
        yy = np.arange(len(top))
        ax.barh(yy - 0.2, phi[ci, top, 0] / np.abs(phi[ci, :, 0]).sum(), 0.4, color=C["p"], label="SHAP of p")
        ax.barh(yy + 0.2, phi[ci, top, 1] / np.abs(phi[ci, :, 1]).sum(), 0.4, color=C["A"], label="SHAP of A")
        ax.axvline(0, color="black", lw=0.6)
        ax.set_yticks(yy); ax.set_yticklabels([groups[j] for j in top], fontsize=7)
        ax.set_xlabel("Normalised contribution", fontsize=8)
        ax.set_title(f"Case {int(inst[ci])}: p = {v1[ci, 0]:.3f}, R = {Rv[ci]:.2f}\n({tt} the prevalence line)",
                     fontsize=8)
        cases.append({"row": int(inst[ci]), "p": float(v1[ci, 0]), "A": float(v1[ci, 1]), "R": float(Rv[ci]),
                      "side": tt, "top_A": [[groups[j], float(phi[ci, j, 1]), float(phi[ci, j, 0])]
                                            for j in top[::-1]]})
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle("Local explanations of two deferred patients: + raises the quantity, - lowers it",
                 fontsize=9, y=1.02)
    fig.tight_layout(); fig.savefig(P("fig_ro2_cases.png"), bbox_inches="tight"); plt.close(fig)
    out["cases"] = cases

    # ------------------------------------------------ 4. calibration-induced variance
    pred = pd.read_csv(os.path.join(a.res, "predictions.csv"), low_memory=False)
    ids, target, split_col = IDS[a.dataset]
    sp = pd.read_csv(a.data, usecols=[split_col], low_memory=False)[split_col].to_numpy()
    pt = pred.loc[sp == "test", "p_LightGBM"].to_numpy()
    lohi = r["lohi"]
    R_test = ((pt[:, None] >= lohi[None, :, 0]) & (pt[:, None] <= lohi[None, :, 1])).mean(1)
    band_lo, band_hi = float(r["lo0"]), float(r["hi0"])
    out["calibration"] = {
        "test_share_R_eq_1": float((R_test == 1).mean()),
        "test_share_R_eq_0": float((R_test == 0).mean()),
        "test_share_unstable_0<R<1": float(((R_test > 0) & (R_test < 1)).mean()),
        "unstable_share_among_abstained_at_fixed_split": float(
            ((R_test > 0) & (R_test < 1))[(pt >= band_lo) & (pt <= band_hi)].mean()),
        "threshold_sd_lo": float(lohi[:, 0].std()), "threshold_sd_hi": float(lohi[:, 1].std()),
    }
    nA = PA / np.abs(PA).sum(1, keepdims=True)
    nR = PR / np.maximum(np.abs(PR).sum(1, keepdims=True), 1e-12)
    cAR = cos(PA, PR)
    Rab = Rv[ab]
    stable = Rab == 1
    out["calibration"].update({
        "cos_A_R_stable_median": float(np.nanmedian(cAR[stable])) if stable.any() else None,
        "cos_A_R_unstable_median": float(np.nanmedian(cAR[~stable])) if (~stable).any() else None,
        "n_stable": int(stable.sum()), "n_unstable": int((~stable).sum()),
    })
    dec = pd.DataFrame({"ambiguity_share": np.abs(nA).mean(0), "propensity_share": np.abs(nR).mean(0)},
                       index=groups)
    dec["delta"] = dec.propensity_share - dec.ambiguity_share
    dec["delta_unstable"] = (np.abs(nR[~stable]).mean(0) - np.abs(nA[~stable]).mean(0)) if (~stable).any() else np.nan
    dec.sort_values("delta", ascending=False).round(4).to_csv(P("table_decomposition.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.9), gridspec_kw={"width_ratios": [1.3, 1, 1.25]})
    ax = axes[0]
    cats = [(R_test == 0).mean(), ((R_test > 0) & (R_test < 1)).mean(), (R_test == 1).mean()]
    b = ax.bar(["none\n(R = 0)", "some", "all\n(R = 1)"],
               np.array(cats) * 100, color=["#8DA0CB", C["R"], "#FC8D62"])
    ax.bar_label(b, labels=[f"{c:.1%}" for c in cats], fontsize=7)
    ax.set_ylabel("Share of test cases (%)"); ax.tick_params(axis="x", labelsize=7)
    ax.set_xlabel("Calibration draws that defer the case", fontsize=7.5)
    ax.set_title(f"(a) {out['calibration']['test_share_unstable_0<R<1']:.1%} of test cases\nflip across calibration draws",
                 fontsize=8)
    ax = axes[1]
    ax.scatter(Rab + np.random.default_rng(0).normal(0, 0.005, len(Rab)), cAR, s=6, alpha=0.5, color=C["R"])
    ax.set_xlabel("R (jittered)"); ax.set_ylabel(r"cosine(SHAP$_A$, SHAP$_R$)")
    ax.set_title("(b) Agreement of the two\nproposed targets", fontsize=8)
    ax = axes[2]
    d = dec["delta_unstable" if (~stable).any() else "delta"].sort_values()
    sel = pd.concat([d.head(5), d.tail(5)])
    ax.barh(range(len(sel)), sel * 100, color=np.where(sel > 0, C["R"], C["A"]))
    ax.set_yticks(range(len(sel))); ax.set_yticklabels(sel.index, fontsize=7)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("Share in R minus share in A (pp)", fontsize=8)
    ax.set_title(f"(c) Share in R minus share in A\n({int((~stable).sum())} cases with 0 < R < 1)", fontsize=8)
    fig.tight_layout(); fig.savefig(P("fig_ro2_decomposition.png"), bbox_inches="tight"); plt.close(fig)

    # ------------------------------------------------ 5. convergence of KernelSHAP
    df = pd.read_csv(a.data, low_memory=False)
    cols = [c for c in df.columns if c not in ids]
    X = df[cols].to_numpy(np.float32)
    _, G = feature_groups(cols)
    booster = lgb.Booster(model_file=os.path.join(a.res, "lightgbm.txt"))
    platt = pickle.load(open(os.path.join(a.res, "platt_LightGBM.pkl"), "rb"))
    targets = Targets(booster, platt, logit_pi, lohi[:, 0], lohi[:, 1])
    Bg = X[r["background_idx"]]
    Zc2 = sample_coalitions(M, 1024, np.random.default_rng(12345))
    sub = np.flatnonzero(ab)[:100]
    phi2 = np.array([explain(X[inst[i]], Bg, G, Zc2, targets)[0] for i in sub])
    conv = {}
    for k, i in TI.items():
        a1, a2 = phi[sub, :, i], phi2[:, :, i]
        conv[k] = {"corr": float(np.corrcoef(a1.ravel(), a2.ravel())[0, 1]),
                   "rel_abs_diff": float(np.abs(a1 - a2).mean() / np.abs(a1).mean())}
    out["convergence_100cases_new_coalitions"] = conv

    json.dump(out, open(P("ro2_summary.json"), "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))
    print("\nglobal shares (abstained):\n", share.sort_values("A", ascending=False).head(12).round(3).to_string())
    print("\ndecomposition:\n", dec.sort_values("delta", ascending=False).round(4).to_string())


if __name__ == "__main__":
    main()
