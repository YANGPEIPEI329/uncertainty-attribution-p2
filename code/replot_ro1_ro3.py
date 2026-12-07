# -*- coding: utf-8 -*-
"""Replot Figures 5.1, 5.2 and 5.11 from saved results, without rerunning the experiments.

The plotting code is that of ro1_run.py (reliability and class-wise coverage, Diabetes) and ro3_eval.py
(calibration-size ablation), with two changes for the final report: a 6.3-inch canvas, so that labels print at about
7 pt or more when the figure is placed at text width, and consistent notation (alpha -> α, sd -> SD,
SHAP_A -> SHAP with subscript A). Data are read from:
  results/diabetes/predictions.csv        (raw and Platt-recalibrated probabilities, test split)
  results/diabetes/table_cp_resplits.csv  (mean and SD over 100 grouped re-splits)
  results/ro3_diabetes/table_calibration_ablation.csv

Usage (from experiments/code): python replot_ro1_ro3.py <out dir>
Writes fig5-01_reliability.png, fig5-02_classwise_coverage.png, fig5-11_calibration_ablation.png."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 200})
COL = {"LR": "#4C72B0", "LightGBM": "#C44E52", "MLP": "#55A868"}
MODELS = ["LR", "LightGBM", "MLP"]
ALPHAS = (0.05, 0.10, 0.20)
W = 6.3
out = sys.argv[1]
os.makedirs(out, exist_ok=True)

# ---------------------------------------------------------------- Figure 5.1 reliability
pr = pd.read_csv("../results/diabetes/predictions.csv", low_memory=False)
te = (pr.split == "test").to_numpy()
y = pr.readmit_30.to_numpy()
fig, axes = plt.subplots(1, 3, figsize=(W, 2.5), sharey=True)
bins = np.linspace(0, 1, 11)
ymax = 0
for ax, name in zip(axes, MODELS):
    for p, ls, lab in [(pr[f"p_raw_{name}"].to_numpy(), "--", "class-weighted"),
                       (pr[f"p_{name}"].to_numpy(), "-", "recalibrated")]:
        pt, yt = p[te], y[te]
        idx = np.clip(np.digitize(pt, bins[1:-1]), 0, 9)
        keep = [b for b in range(10) if (idx == b).sum() > 30]
        mx = [pt[idx == b].mean() for b in keep]; my = [yt[idx == b].mean() for b in keep]
        ymax = max(ymax, max(my))
        ax.plot(mx, my, ls, marker="o", ms=3, color=COL[name], label=lab)
    ax.plot([0, 1], [0, 1], ":", color="grey", lw=0.8)
    ax.set_title(name, fontsize=9); ax.set_xlabel("Mean predicted probability", fontsize=8)
    ax.set_xlim(0, 1)
axes[0].set_ylim(0, min(1, ymax * 1.2 + 0.05))
axes[0].set_ylabel("Observed positive rate"); axes[0].legend(fontsize=7, frameon=False)
fig.suptitle("Reliability on the test split - Diabetes (30-day readmission)", fontsize=9, y=1.03)
fig.tight_layout(); fig.savefig(os.path.join(out, "fig5-01_reliability.png"), bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- Figure 5.2 class-wise coverage
agg = pd.read_csv("../results/diabetes/table_cp_resplits.csv")
fig, axes = plt.subplots(1, 3, figsize=(W, 2.9), sharey=True)
xs = np.arange(len(ALPHAS))
for ax, name in zip(axes, MODELS):
    s = agg[agg.model == name]
    for mode, mk, off in [("marginal", "o", -0.12), ("class", "s", 0.12)]:
        t = s[s.calibration == mode].sort_values("alpha")
        lab = "marginal" if mode == "marginal" else "class-conditional"
        ax.errorbar(xs + off - 0.05, t.coverage_pos_mean, yerr=t.coverage_pos_std, fmt=mk, color="#C44E52",
                    mfc="#C44E52" if mode == "class" else "white", ms=5, capsize=2, label=f"positive, {lab}")
        ax.errorbar(xs + off + 0.05, t.coverage_neg_mean, yerr=t.coverage_neg_std, fmt=mk, color="#4C72B0",
                    mfc="#4C72B0" if mode == "class" else "white", ms=5, capsize=2, label=f"negative, {lab}")
    for i, al in enumerate(ALPHAS):
        ax.hlines(1 - al, i - 0.3, i + 0.3, color="black", lw=1, ls="--")
    t = s[s.calibration == "marginal"].sort_values("alpha")
    for i, v in enumerate(t.coverage_pos_mean):
        ax.annotate(f"{v:.2f}", (i - 0.17, v), textcoords="offset points", xytext=(-20, -3),
                    fontsize=6.5, color="#C44E52")
    ax.set_xticks(xs); ax.set_xticklabels([f"{1 - al:.0%}" for al in ALPHAS])
    ax.set_xlabel("Target coverage (1 − α)"); ax.set_title(name, fontsize=9)
axes[0].set_ylabel("Empirical coverage within class"); axes[0].set_ylim(-0.05, 1.08)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.14))
fig.suptitle("Class-wise coverage, marginal vs class-conditional - Diabetes (30-day readmission)\n"
             "(mean ± SD over 100 re-splits; dashed = target)", fontsize=8.5, y=1.08)
fig.tight_layout(); fig.savefig(os.path.join(out, "fig5-02_classwise_coverage.png"), bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- Figure 5.11 calibration-size ablation
abl = pd.read_csv("../results/ro3_diabetes/table_calibration_ablation.csv")
fig, axes = plt.subplots(1, 3, figsize=(W, 2.7))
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
    ax.set_xscale("log"); ax.set_xlabel("Positives in calibration set", fontsize=8)
fig.suptitle("Calibration-size ablation - Diabetes (200 draws per size, α = 0.10)", fontsize=9, y=1.04)
fig.tight_layout(); fig.savefig(os.path.join(out, "fig5-11_calibration_ablation.png"), bbox_inches="tight")
plt.close(fig)
print("wrote Figures 5.1, 5.2 and 5.11 to", out)
