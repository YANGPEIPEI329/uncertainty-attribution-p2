# -*- coding: utf-8 -*-
"""Why Section 5.4.3 (5.9%) and Table 5.7, full row (5.2%) differ.

Both are the share of Diabetes test cases (19,867) whose deferral at alpha = 0.10 changes across 200 bootstrap
resamples of the same full calibration set (class-conditional thresholds). They come from two separate sets of
resamples: ro2_attribution.py (rng seed 42, first 200 draws) and the full-size row of the ablation in ro3_eval.py
(drawn later in a different random stream). This script replays the RO2 draws and repeats the calculation for
30 further independent sets of 200 resamples to show how much the share varies with the draws alone.

Usage (from experiments/code): python check_flip_share.py
Output (2026-12-07): RO2 replay 0.0589; 30 independent sets: min 0.0499, max 0.0736, mean 0.0617, sd 0.0051."""
import numpy as np
import pandas as pd

from ro2_attribution import class_thresholds

pr = pd.read_csv("../results/diabetes/predictions.csv", low_memory=False)
p, y, sp = pr.p_LightGBM.to_numpy(), pr.readmit_30.to_numpy(), pr.split.to_numpy()
cal, te = np.flatnonzero(sp == "calib"), np.flatnonzero(sp == "test")
pt = p[te]


def flip_share(rng, B=200):
    lh = np.array([class_thresholds(p[b], y[b], 0.10) for b in [rng.choice(cal, len(cal), replace=True)
                                                                for _ in range(B)]])
    R = ((pt[:, None] >= lh[None, :, 0]) & (pt[:, None] <= lh[None, :, 1])).mean(1)
    return float(((R > 0) & (R < 1)).mean())


print("RO2 replay (seed 42):", round(flip_share(np.random.default_rng(42)), 4))
vals = [flip_share(np.random.default_rng(s)) for s in range(1000, 1030)]
print(f"30 independent sets of 200 resamples: min {min(vals):.4f} max {max(vals):.4f} "
      f"mean {np.mean(vals):.4f} sd {np.std(vals):.4f}")
