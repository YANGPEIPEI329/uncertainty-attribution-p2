# -*- coding: utf-8 -*-
"""
RO3 cross-domain summary: does the uncertainty attribution model behave the same
way in a second clinical setting (sepsis, with a cross-hospital shift) and in a
non-clinical domain (OULAD)?

Usage:  python ro3_summary.py --results ../results
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import kendalltau
from sklearn.metrics import roc_auc_score

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 200})
RUNS = [  # label, RO1 results, RO2 attributions, RO3 evaluation, split column, explained split
    ("Diabetes", "diabetes", "ro2_diabetes", "ro3_diabetes", "split", "test"),
    ("OULAD", "oulad", "ro2_oulad", "ro3_oulad", "split", "test"),
    ("Sepsis, hospital A\n(in-distribution)", "sepsis_xhosp", "ro2_sepsis_xhosp_A", "ro3_sepsis_A", "split_xhosp", "calib"),
    ("Sepsis, hospital B\n(shifted)", "sepsis_xhosp", "ro2_sepsis_xhosp_B", "ro3_sepsis_B", "split_xhosp", "test"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="../results")
    a = ap.parse_args()
    R = lambda *p: os.path.join(a.results, *p)

    rows = []
    for lab, res, att, ev, sc, sp in RUNS:
        r = np.load(R(att, "attributions.npz"), allow_pickle=True)
        s2 = json.load(open(R(att, "ro2_summary.json")))
        s3 = json.load(open(R(ev, "ro3_summary.json")))
        pr = pd.read_csv(R(res, "predictions.csv"), low_memory=False)
        p = pr.loc[pr[sc] == sp, "p_LightGBM"].to_numpy()
        lo, hi, lp = float(r["lo0"]), float(r["hi0"]), float(r["logit_pi"])
        ab = (p >= lo) & (p <= hi)
        ft = pd.read_csv(R(ev, "table_faithfulness_tests.csv"))
        fc = pd.read_csv(R(ev, "table_faithfulness_curve.csv"), index_col=0)
        g = lambda prop, comp, col: ft[(ft["at"] == "mean k=1..6") & (ft.proposed == prop) &
                                       (ft.comparator == comp)][col].iloc[0]
        rows.append({
            "setting": lab.replace("\n", " "),
            "feature_groups": int(s3["n_groups"]),
            "abstain_rate": ab.mean(),
            "band_logit_low": logit(lo) - lp, "band_logit_high": logit(hi) - lp,
            "AUROC_A_for_abstention": roc_auc_score(ab, -np.abs(logit(p) - lp)),
            "kendall_global_p_vs_A": s2["global"]["kendall_p_A"],
            "top1_same_p_vs_A": s2["local_p_vs_A"]["top1_same_share"],
            "major_features_opposite_sign": s2["local_p_vs_A"]["share_major_features_with_opposite_sign"],
            "resolution_k3_SHAP_A": fc.loc[3, "SHAP_A (+)"],
            "resolution_k3_SHAP_R": fc.loc[3, "SHAP_R (+)"],
            "resolution_k3_SHAP_p": fc.loc[3, "|SHAP_p|"],
            "resolution_k3_random": fc.loc[3, "Random"],
            "rank_biserial_A_vs_random": g("SHAP_A (+)", "Random", "rank_biserial"),
            "rank_biserial_A_vs_p": g("SHAP_A (+)", "|SHAP_p|", "rank_biserial"),
            "wilcoxon_p_A_vs_p": g("SHAP_A (+)", "|SHAP_p|", "wilcoxon_p"),
            "stability_kendall_bootstrap": s3["stability_bootstrap"]["kendall_mean"],
            "stability_kendall_p05": s3["stability_bootstrap"]["kendall_p05"],
            "abstention_flips_across_calib_draws": s2["calibration"]["test_share_unstable_0<R<1"],
            "threshold_sd_low": s2["calibration"]["threshold_sd_lo"],
            "cos_A_R_median_stable": s2["calibration"]["cos_A_R_stable_median"],
            "kernelshap_repeat_corr_A": s2["convergence_100cases_new_coalitions"]["A"]["corr"],
        })
    t = pd.DataFrame(rows)
    t.round(4).to_csv(R("summary_ro3_consistency.csv"), index=False)
    print(t.round(3).T.to_string())

    # ---------------- faithfulness across settings
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    x = np.arange(len(t))
    for i, (k, c, nm) in enumerate([("resolution_k3_SHAP_A", "#C44E52", r"SHAP$_A$ (+), proposed"),
                                     ("resolution_k3_SHAP_R", "#4C72B0", r"SHAP$_R$ (+), proposed"),
                                     ("resolution_k3_SHAP_p", "#8C8C8C", r"|SHAP$_p$|, conventional"),
                                     ("resolution_k3_random", "#404040", "Random")]):
        b = ax.bar(x - 0.3 + 0.2 * i, t[k], 0.2, color=c, label=nm)
        ax.bar_label(b, labels=[f"{v:.2f}" for v in t[k]], fontsize=6, padding=1)
    ax.set_xticks(x); ax.set_xticklabels([l for l, *_ in RUNS], fontsize=7.5)
    ax.set_ylabel("Resolution rate after\nmasking the top-3 groups")
    ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper right")
    ax.set_ylim(0, max(t[["resolution_k3_SHAP_A", "resolution_k3_SHAP_R"]].max()) * 1.25)
    ax.set_title("Faithfulness of abstention explanations across domains and under shift", fontsize=9)
    fig.tight_layout(); fig.savefig(R("fig_summary_faithfulness.png"), bbox_inches="tight"); plt.close(fig)

    # ---------------- hospital A vs B: what drives abstention?
    rA = np.load(R("ro2_sepsis_xhosp_A", "attributions.npz"), allow_pickle=True)
    rB = np.load(R("ro2_sepsis_xhosp_B", "attributions.npz"), allow_pickle=True)
    groups = list(rA["groups"])
    sA = np.abs(rA["phi"][rA["is_abst"], :, 1]).mean(0); sA /= sA.sum()
    sB = np.abs(rB["phi"][rB["is_abst"], :, 1]).mean(0); sB /= sB.sum()
    ab = pd.DataFrame({"share_A": sA, "share_B": sB}, index=groups)
    ab["delta_B_minus_A"] = ab.share_B - ab.share_A
    ab = ab.sort_values("delta_B_minus_A")
    ab.round(4).to_csv(R("summary_sepsis_A_vs_B_attribution.csv"))
    tau = kendalltau(sA, sB)[0]
    top = list(dict.fromkeys(list(ab.index[:6]) + list(ab.index[-6:])))
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.4))
    ax = axes[0]
    ax.scatter(sA * 100, sB * 100, s=12, color="#4C72B0")
    lim = max(sA.max(), sB.max()) * 105
    ax.plot([0, lim], [0, lim], ":", color="grey")
    for gname in ab.index[-4:].tolist() + ab.index[:3].tolist():
        ax.annotate(gname, (ab.loc[gname, "share_A"] * 100, ab.loc[gname, "share_B"] * 100), fontsize=6.5,
                    xytext=(3, 2), textcoords="offset points")
    ax.set_xlabel(r"Share of |SHAP$_A$|, hospital A (%)"); ax.set_ylabel(r"Share of |SHAP$_A$|, hospital B (%)")
    ax.set_title(f"(a) Global abstention drivers, Kendall’s τ = {tau:.2f}", fontsize=8.5)
    ax = axes[1]
    d = ab.loc[top, "delta_B_minus_A"] * 100
    ax.barh(range(len(d)), d, color=np.where(d > 0, "#C44E52", "#4C72B0"))
    ax.set_yticks(range(len(d))); ax.set_yticklabels(d.index, fontsize=7)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("Share in B minus share in A (pp)")
    ax.set_title("(b) Largest shifts in what drives deferral", fontsize=8.5)
    fig.suptitle("Sepsis: explanations of abstention, hospital A (calibration) vs hospital B (shifted test)",
                 fontsize=9, y=1.03)
    fig.tight_layout(); fig.savefig(R("fig_summary_sepsis_shift.png"), bbox_inches="tight"); plt.close(fig)
    print(f"\nSepsis A vs B: Kendall tau of global SHAP_A = {tau:.3f}")
    print(ab.round(4).to_string())


if __name__ == "__main__":
    main()
