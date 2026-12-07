# -*- coding: utf-8 -*-
"""
Cross-dataset summary of RO1: the coverage gap along the graded imbalance series
and the comparison of uncertainty methods.

Usage:  python ro1_summary.py --results ../results
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 200})
DS = [("oulad", "OULAD\n1.3:1"), ("diabetes", "Diabetes\n7.8:1"),
      ("sepsis", "Sepsis\n18.4:1"), ("sepsis_xhosp", "Sepsis\nA → B")]
METHODS = [("MSP (LightGBM)", "MSP (LightGBM)", "#BDBDBD"),
           ("MSP (MLP)", "MSP / entropy (MLP)", "#8C8C8C"),
           ("MC Dropout (MLP)", "MC Dropout", "#55A868"),
           ("Deep Ensemble (MLP x5)", "Deep Ensemble", "#8172B2"),
           ("Conformal marginal (LightGBM)", "CP marginal", "#F4A582"),
           ("Conformal class-cond. (LightGBM)", "CP class-conditional", "#C44E52"),
           ("Random", "Random", "#404040")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="../results")
    a = ap.parse_args()
    R = lambda d, f: pd.read_csv(os.path.join(a.results, d, f))

    # ---------------- coverage summary (LightGBM, all alphas)
    rows = []
    for d, lab in DS:
        perf = R(d, "table_model_performance.csv")
        auc = perf[(perf.model == "LightGBM") & (perf.probabilities == "Platt-recalibrated")].AUC.iloc[0]
        t = R(d, "table_cp_resplits.csv")
        t = t[t.model == "LightGBM"]
        for _, r in t.iterrows():
            rows.append({"dataset": d, "label": lab.replace("\n", " "), "AUC_LightGBM": auc,
                         "alpha": r.alpha, "calibration": r.calibration,
                         "coverage": r.coverage_mean, "coverage_neg": r.coverage_neg_mean,
                         "coverage_pos": r.coverage_pos_mean, "coverage_pos_sd": r.coverage_pos_std,
                         "abstain_rate": r.abstain_rate_mean, "empty_rate": r.empty_rate_mean})
    cov = pd.DataFrame(rows)
    cov.round(4).to_csv(os.path.join(a.results, "summary_ro1_coverage.csv"), index=False)

    fig, axes = plt.subplots(1, 3, figsize=(6.3, 3.0), sharey=True)
    x = np.arange(len(DS))
    for ax, al in zip(axes, (0.05, 0.10, 0.20)):
        for mode, c, off, lab in [("marginal", "#F4A582", -0.2, "marginal"),
                                  ("class", "#C44E52", 0.2, "class-conditional")]:
            s = cov[(cov.alpha == al) & (cov.calibration == mode)].set_index("dataset").loc[[d for d, _ in DS]]
            b = ax.bar(x + off, s.coverage_pos, 0.38, yerr=s.coverage_pos_sd, color=c, capsize=2,
                       error_kw={"lw": 0.8}, label=f"{lab}")
            ax.bar_label(b, labels=[f"{v:.2f}" for v in s.coverage_pos], fontsize=6, padding=1)
        ax.axhline(1 - al, ls="--", color="black", lw=1)
        ax.set_xticks(x); ax.set_xticklabels([l for _, l in DS], fontsize=6.8)
        ax.set_title(f"Target coverage {1 - al:.0%}", fontsize=8.5)
    axes[0].set_ylabel("Coverage of the positive class"); axes[0].set_ylim(0, 1.1)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=7,
               frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Minority-class coverage along the imbalance series (LightGBM; dashed = target)",
                 fontsize=9, y=1.02)
    fig.tight_layout(); fig.savefig(os.path.join(a.results, "fig_summary_coverage_gap.png"),
                                    bbox_inches="tight"); plt.close(fig)

    # ---------------- uncertainty-method comparison
    rows = []
    for d, lab in DS:
        t = R(d, "table_uq_baselines.csv").set_index("method")
        for m, short, _ in METHODS:
            rows.append({"dataset": d, "method": short, "AURC_balanced": t.loc[m, "AURC_balanced"],
                         "AURC_error": t.loc[m, "AURC_error"], "error_AUROC": t.loc[m, "error_AUROC"],
                         "bal_err@40": t.loc[m, "bal_err@40"], "bal_err@100": t.loc[m, "bal_err@100"]})
    uq = pd.DataFrame(rows)
    uq.round(4).to_csv(os.path.join(a.results, "summary_ro1_uq.csv"), index=False)

    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    w = 0.8 / len(METHODS)
    for i, (m, short, c) in enumerate(METHODS):
        v = uq[uq.method == short].set_index("dataset").loc[[d for d, _ in DS], "AURC_balanced"]
        ax.bar(x - 0.4 + w * (i + 0.5), v, w, color=c, label=short)
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in DS], fontsize=7.5)
    ax.set_ylabel("AURC, balanced error (lower = better)"); ax.set_ylim(0, 0.55)
    ax.legend(fontsize=6.5, frameon=False, ncol=4, loc="upper left")
    ax.set_title("Selective-prediction quality of the uncertainty methods", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(a.results, "fig_summary_uq.png"), bbox_inches="tight")
    plt.close(fig)

    p = uq.pivot(index="method", columns="dataset", values="AURC_balanced")[[d for d, _ in DS]]
    p = p.loc[[s for _, s, _ in METHODS]]
    print("AURC (balanced error):\n", p.round(3).to_string())
    c10 = cov[cov.alpha == 0.10].pivot(index="calibration", columns="dataset",
                                       values="coverage_pos")[[d for d, _ in DS]]
    print("\npositive-class coverage at 90% target:\n", c10.round(3).to_string())
    ab = cov[(cov.alpha == 0.10) & (cov.calibration == "class")].set_index("dataset")
    print("\nabstention (class-cond, 90%):\n", ab.loc[[d for d, _ in DS], ["AUC_LightGBM", "abstain_rate"]].round(3).to_string())


if __name__ == "__main__":
    main()
