# -*- coding: utf-8 -*-
"""Figure 5.8 (Diabetes, calibration-induced variance) redrawn from the saved RO2 results with the plotting code of
experiments/code/ro2_analysis.py (section 4). Data and panels (a)-(b) are unchanged. Panel (c) now has a neutral title:
it shows the difference between the shares of the two targets for the cases whose deferral depends on the calibration
draw, rather than presenting that difference as a split into calibration-dependent and intrinsic contributions
(supervisor feedback, 2026-12-07).
Usage: python fig58_redraw.py <experiments dir> <out.png>"""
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
C = {"p": "#8C8C8C", "A": "#C44E52", "R": "#4C72B0"}


def cos(a, b):
    na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    return np.where((na > 0) & (nb > 0), (a * b).sum(-1) / np.maximum(na * nb, 1e-12), np.nan)


root, out = sys.argv[1], sys.argv[2]
r = np.load(os.path.join(root, "results", "ro2_diabetes", "attributions.npz"), allow_pickle=True)
phi, v1, is_abst = r["phi"], r["v1"], r["is_abst"]
groups = list(r["groups"])
Rv = v1[:, 2]
ab = is_abst
PA, PR = phi[ab, :, 1], phi[ab, :, 2]

pred = pd.read_csv(os.path.join(root, "results", "diabetes", "predictions.csv"), low_memory=False)
pt = pred.loc[pred["split"] == "test", "p_LightGBM"].to_numpy()
lohi = r["lohi"]
R_test = ((pt[:, None] >= lohi[None, :, 0]) & (pt[:, None] <= lohi[None, :, 1])).mean(1)

nA = PA / np.abs(PA).sum(1, keepdims=True)
nR = PR / np.maximum(np.abs(PR).sum(1, keepdims=True), 1e-12)
cAR = cos(PA, PR)
Rab = Rv[ab]
stable = Rab == 1
delta = pd.Series(np.abs(nR[~stable]).mean(0) - np.abs(nA[~stable]).mean(0), index=groups)
delta_all = pd.Series(np.abs(nR).mean(0) - np.abs(nA).mean(0), index=groups)
print(f"unstable deferred cases: {(~stable).sum()} of {len(Rab)}; max |delta| all = {delta_all.abs().max()*100:.2f} pp,"
      f" unstable = {delta.abs().max()*100:.2f} pp ({delta.abs().idxmax()}); test share 0<R<1 = "
      f"{((R_test > 0) & (R_test < 1)).mean():.4f}")

fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.9), gridspec_kw={"width_ratios": [1.3, 1, 1.25]})
ax = axes[0]
cats = [(R_test == 0).mean(), ((R_test > 0) & (R_test < 1)).mean(), (R_test == 1).mean()]
b = ax.bar(["none\n(R = 0)", "some", "all\n(R = 1)"],
           np.array(cats) * 100, color=["#8DA0CB", C["R"], "#FC8D62"])
ax.bar_label(b, labels=[f"{c:.1%}" for c in cats], fontsize=7)
ax.set_ylabel("Share of test cases (%)"); ax.tick_params(axis="x", labelsize=7)
ax.set_xlabel("Calibration draws that defer the case", fontsize=7.5)
ax.set_title(f"(a) {cats[1]:.1%} of test cases\nflip across calibration draws", fontsize=8)
ax = axes[1]
ax.scatter(Rab + np.random.default_rng(0).normal(0, 0.005, len(Rab)), cAR, s=6, alpha=0.5, color=C["R"])
ax.set_xlabel("R (jittered)"); ax.set_ylabel(r"cosine(SHAP$_A$, SHAP$_R$)")
ax.set_title("(b) Agreement of the two\nproposed targets", fontsize=8)
ax = axes[2]
d = delta.sort_values()
sel = pd.concat([d.head(5), d.tail(5)])
ax.barh(range(len(sel)), sel * 100, color=np.where(sel > 0, C["R"], C["A"]))
ax.set_yticks(range(len(sel))); ax.set_yticklabels(sel.index, fontsize=7)
ax.axvline(0, color="black", lw=0.6)
ax.set_xlabel("Share in R minus share in A (pp)", fontsize=8)
ax.set_title(f"(c) Share in R minus share in A\n({int((~stable).sum())} cases with 0 < R < 1)", fontsize=8)
fig.tight_layout(); fig.savefig(out, bbox_inches="tight"); plt.close(fig)
print("wrote", out)
