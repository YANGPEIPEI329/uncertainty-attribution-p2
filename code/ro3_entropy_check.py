# -*- coding: utf-8 -*-
"""
Comparison with an existing uncertainty-explanation target: predictive entropy.

Explaining uncertainty with Shapley values usually takes predictive entropy as the
target (e.g. Watson et al., 2023). Entropy is maximal at p = 0.5, whereas the
class-conditional abstention band lies around the training prevalence pi. This script
measures, in exactly the settings of Table 5.8 (same model, same explained split,
same abstention band as ro3_summary.py), how well each candidate target identifies
the abstained cases:
    A = -|logit p - logit pi|      (the ambiguity score of this study)
    H = -p log p - (1-p) log(1-p)  (predictive entropy)
Entropy ranks committed positive predictions with p < 0.5 (cases above the band)
as more uncertain than the deferred cases, so the share of such cases is also reported.
It uses only the saved predictions and band limits; no new model is fitted.

Usage:  python ro3_entropy_check.py --results ../results
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

RUNS = [  # same settings as ro3_summary.py
    ("Diabetes", "diabetes", "ro2_diabetes", "split", "test"),
    ("OULAD", "oulad", "ro2_oulad", "split", "test"),
    ("Sepsis, hospital A (in-distribution)", "sepsis_xhosp", "ro2_sepsis_xhosp_A", "split_xhosp", "calib"),
    ("Sepsis, hospital B (shifted)", "sepsis_xhosp", "ro2_sepsis_xhosp_B", "split_xhosp", "test"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="../results")
    a = ap.parse_args()
    R = lambda *p: os.path.join(a.results, *p)
    rows = []
    for lab, res, att, sc, sp in RUNS:
        r = np.load(R(att, "attributions.npz"), allow_pickle=True)
        pr = pd.read_csv(R(res, "predictions.csv"), low_memory=False)
        p = pr.loc[pr[sc] == sp, "p_LightGBM"].to_numpy().astype(float)
        lo, hi, lp = float(r["lo0"]), float(r["hi0"]), float(r["logit_pi"])
        ab = (p >= lo) & (p <= hi)
        pc = np.clip(p, 1e-12, 1 - 1e-12)
        A = -np.abs(logit(pc) - lp)
        H = -(pc * np.log(pc) + (1 - pc) * np.log(1 - pc))
        rows.append({
            "setting": lab, "prevalence": 1 / (1 + np.exp(-lp)), "abstain_rate": ab.mean(),
            "median_p_abstained": np.median(p[ab]),
            "share_above_band_p_below_0.5": np.mean((p > hi) & (p < 0.5)),
            "AUROC_A_for_abstention": roc_auc_score(ab, A),
            "AUROC_entropy_for_abstention": roc_auc_score(ab, H),
            "spearman_A_entropy": spearmanr(A, H)[0],
        })
    t = pd.DataFrame(rows)
    t.round(4).to_csv(R("summary_entropy_vs_A.csv"), index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
