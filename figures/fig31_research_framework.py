# -*- coding: utf-8 -*-
"""Figure 3.1: research framework and phase structure (a schematic; no data).

Redrawn from the original image with three changes so that it matches the text of Chapter 3:
- Phase 2: 'assessment of probability calibration' -> Platt recalibration (Section 3.5);
- Evaluation: the distribution-shift line names hospital A and hospital B (Section 3.8, cross-hospital design);
- the data product, the Deferral Explainer (Section 3.12), is added beside the findings, since the pipeline
  ends in it (Section 3.2 text);
- Phase 4 (2026-12-07): the attribution is model-agnostic by design and evaluated with LightGBM (Section 3.7.1); comparing
  the two targets indicates, rather than isolates, the role of the calibration sample (Section 3.7.3).

Usage: python fig31_research_framework.py <out.png>"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.family": "DejaVu Sans"})
LIGHT, MID, DARK, EDGE = "#F2F2F2", "#E8E8E8", "#DCDCDC", "#222222"
FS = 10.5

# (title, body lines, fill, height in axis units)
BOXES = [
    ("PHASE 1  DATA PREPARATION",
     ["Diabetes 130-US Hospitals  |  PhysioNet/CinC Sepsis 2019  |  OULAD",
      "Cleaning, encoding, imputation; split into training / calibration / test"], LIGHT, 1.15),
    ("PHASE 2  PREDICTIVE MODELLING",
     ["Logistic regression (baseline)  |  LightGBM (primary)  |  MLP (for MC dropout and ensembles)",
      "Class weighting; Platt recalibration of the predicted probabilities"], LIGHT, 1.15),
    ("PHASE 3  CONFORMAL SELECTIVE PREDICTION   —   RO1",
     ["Split conformal calibration at α = 0.05, 0.10, 0.20",
      "Prediction set of size > 1  →  abstention (ambiguity rejection)",
      "Baselines: softmax confidence, predictive entropy, MC dropout, deep ensembles",
      "Outputs: marginal and class-conditional coverage, abstention rate, risk-coverage curves"], MID, 1.6),
    ("PHASE 4  UNCERTAINTY ATTRIBUTION MODEL   —   RO2",
     ["Attribution target redirected from the predicted probability to:",
      "(i) ambiguity score, independent of the calibration set",
      "(ii) smoothed abstention propensity, dependent on the calibration set",
      "Shapley estimation, model-agnostic by design; evaluated with LightGBM",
      "Comparing (ii) with (i) indicates the role of the calibration sample"], MID, 1.85),
    ("EVALUATION   —   RO3",
     ["Faithfulness: change in prediction set size after masking top-ranked features,",
      "against random masking and conventional SHAP (paired non-parametric tests, effect sizes)",
      "Stability: rank correlation of attributions across bootstrap calibration samples",
      "Distribution shift: train and calibrate on hospital A, test on hospital B"], LIGHT, 1.6),
    ("PHASE 5  CROSS-DOMAIN REPLICATION   —   RO3",
     ["Complete pipeline re-run without modification on OULAD",
      "Comparison of methodological conclusions and of substantive uncertainty drivers",
      "across the clinical and educational domains"], LIGHT, 1.4),
]
FINDINGS = ("FINDINGS", ["An explained abstention,", "a tested faithfulness criterion", "and a quantification of", "calibration-induced variance"])
PRODUCT = ("DATA PRODUCT: DEFERRAL EXPLAINER", ["Interactive web application; for each case:",
                                               "commit or defer, position in the abstention",
                                               "band, ambiguity vs conventional attribution"])

GAP, W, X0 = 0.55, 9.0, 0.5
fig_h_units = sum(b[3] for b in BOXES) + GAP * len(BOXES) + 1.8 + 0.2
fig, ax = plt.subplots(figsize=(10.0, fig_h_units * 1.0))
ax.set_xlim(0, 10); ax.set_ylim(0, fig_h_units); ax.axis("off")


def box(x, y_top, w, h, title, lines, fill, bold=False, title_bold=False, fs=FS):
    ax.add_patch(FancyBboxPatch((x, y_top - h), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=fill, ec=EDGE, lw=1.4))
    text = [title] + lines
    n = len(text); step = 0.235
    y0 = y_top - h / 2 + step * (n - 1) / 2
    for i, t in enumerate(text):
        ax.text(x + w / 2, y0 - i * step, t, ha="center", va="center", fontsize=fs,
                fontweight="bold" if (bold or (i == 0 and title_bold)) else "normal", color="#111111")


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=1.3, color=EDGE, mutation_scale=14))


y = fig_h_units - 0.1
for i, (title, lines, fill, h) in enumerate(BOXES):
    box(X0, y, W, h, title, lines, fill)
    y_bottom = y - h
    y = y_bottom - GAP
    if i < len(BOXES) - 1:
        arrow(5.0, y_bottom, 5.0, y)

# last row: findings and data product side by side, both fed by Phase 5
h_last, w_last = 1.5, 4.35
xl, xr = X0, X0 + W - w_last
box(xl, y, w_last, h_last, FINDINGS[0], FINDINGS[1], DARK, bold=True, fs=FS - 0.5)
box(xr, y, w_last, h_last, PRODUCT[0], PRODUCT[1], DARK, title_bold=True, fs=FS - 0.5)
ymid = y_bottom - GAP / 2
ax.plot([5.0, 5.0], [y_bottom, ymid], color=EDGE, lw=1.3)
ax.plot([xl + w_last / 2, xr + w_last / 2], [ymid, ymid], color=EDGE, lw=1.3)
arrow(xl + w_last / 2, ymid, xl + w_last / 2, y)
arrow(xr + w_last / 2, ymid, xr + w_last / 2, y)

fig.savefig(sys.argv[1], dpi=135, bbox_inches="tight", pad_inches=0.15, facecolor="white")
print("wrote", sys.argv[1])
