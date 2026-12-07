# -*- coding: utf-8 -*-
"""
Export what the deployed Deferral Explainer (Streamlit) needs to compute everything live:
the fitted LightGBM model and Platt parameters, the calibration-set probabilities and labels
(thresholds are recomputed for any target coverage), the 200 calibration bootstraps of RO2,
the background sample, the exact coalition sample used in RO2 (so live KernelSHAP reproduces the
report), and the 600 explained cases with readable values.

The random stream of ro2_attribution.py is replayed step by step; the replay is checked against the
stored cases and background indices, and the live attribution is checked against the stored one.

Usage:  python build_app_assets.py --root .. --out ../app/deferral-explainer/assets
"""
import argparse
import json
import os
import shutil

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score

from d5_build_data import NICE, SETS, readable
from ro2_attribution import (ALPHA, B_BOOT, IDS, N_BACKGROUND, N_COALITIONS, SEED, Targets, class_thresholds,
                             explain, feature_groups, sample_coalitions)
import lightgbm as lgb
import pickle

LOG1P = {"diabetes": ["num_procedures", "number_outpatient", "number_emergency", "number_inpatient"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="..")
    ap.add_argument("--out", default="../app/deferral-explainer/assets")
    a = ap.parse_args()
    R = lambda *p: os.path.join(a.root, *p)
    for name, cfg in SETS.items():
        key = "sepsis_xhosp" if name == "sepsis" else name
        ids, target, split_col = IDS[key]
        df = pd.read_csv(R(cfg["data"]), low_memory=False)
        pred = pd.read_csv(R(cfg["res"], "predictions.csv"), low_memory=False)
        cols = [c for c in df.columns if c not in ids]
        X = df[cols].to_numpy(np.float32)
        y = df[target].to_numpy().astype(int)
        split = df[split_col].to_numpy()
        p = pred["p_LightGBM"].to_numpy()
        groups, G = feature_groups(cols)
        M = len(groups)
        itr = np.flatnonzero(pred["inner"] == "inner_train")
        cal = np.flatnonzero(split == "calib")
        ex = np.flatnonzero(split == "test")
        logit_pi = float(logit(y[itr].mean()))

        # replay the random stream of ro2_attribution.main()
        rng = np.random.default_rng(SEED)
        lo0, hi0 = class_thresholds(p[cal], y[cal], ALPHA)
        boots = [rng.choice(cal, len(cal), replace=True) for _ in range(B_BOOT)]
        lohi = np.array([class_thresholds(p[b], y[b], ALPHA) for b in boots])
        abst = (p[ex] >= lo0) & (p[ex] <= hi0)
        pick_a = rng.choice(ex[abst], min(400, abst.sum()), replace=False)
        pick_c = rng.choice(ex[~abst], min(200, (~abst).sum()), replace=False)
        inst = np.concatenate([pick_a, pick_c])
        bg_idx = rng.choice(itr, N_BACKGROUND, replace=False)
        Zc = sample_coalitions(M, N_COALITIONS, rng)

        r = np.load(R("results", cfg["att"], "attributions.npz"), allow_pickle=True)
        assert np.array_equal(inst, r["inst"]) and np.array_equal(bg_idx, r["background_idx"]), name
        assert np.allclose(lohi, r["lohi"]), name

        booster = lgb.Booster(model_file=R(cfg["res"], "lightgbm.txt"))
        platt = pickle.load(open(R(cfg["res"], "platt_LightGBM.pkl"), "rb"))
        tg = Targets(booster, platt, logit_pi, lohi[:, 0], lohi[:, 1])
        for i in (0, 1, 450):                           # live attribution == stored attribution
            phi, _, _ = explain(X[inst[i]], X[bg_idx], G, Zc, tg)
            assert np.allclose(phi, r["phi"][i], atol=1e-6), (name, i)

        out = os.path.join(a.out, name)
        os.makedirs(out, exist_ok=True)
        shutil.copy(R(cfg["res"], "lightgbm.txt"), os.path.join(out, "model.txt"))
        vals = readable(name, a.root, cfg, groups, cols, X[inst], inst, G)
        np.savez_compressed(
            os.path.join(out, "data.npz"),
            X_cases=X[inst], case_id=inst.astype(np.int64), y_cases=y[inst],
            X_bg=X[bg_idx], p_cal=p[cal].astype(np.float64), y_cal=y[cal].astype(np.int8),
            lohi=lohi, Z=Zc, G=G.astype(np.int16))
        imp = pd.read_csv(R("results", cfg["att"], "table_global_importance.csv"), index_col=0)
        fc = pd.read_csv(R("results", cfg["ev"], "table_faithfulness_curve.csv"), index_col=0)
        cov = pd.read_csv(R("results", "summary_ro1_coverage.csv"))
        cv = cov[(cov.dataset == cfg["ro1"]) & (cov.alpha == 0.10)].set_index("calibration")
        json.dump({
            **{k: cfg[k] for k in ("label", "task", "pos", "neg", "unit")},
            "cols": cols, "groups": groups, "nice": [NICE.get(g, g.replace("_", " ")) for g in groups],
            "log1p_cols": LOG1P.get(name, []),
            "platt": [float(platt.coef_.ravel()[0]), float(platt.intercept_[0])],
            "logit_pi": logit_pi, "alpha_R": ALPHA, "n_boot": B_BOOT,
            "vals": vals,
            "auc": float(roc_auc_score(y[ex], p[ex])),   # unrounded, so the app shows the AUC of Table 5.1
            "cov_pos_marginal": float(cv.loc["marginal", "coverage_pos"]),
            "cov_pos_class": float(cv.loc["class", "coverage_pos"]),
            "global": {"group": imp.index.tolist(), "A": imp["A"].round(4).tolist(), "p": imp["p"].round(4).tolist()},
            "faith": {k: [round(float(v), 4) for v in fc[k].tolist()] for k in fc.columns},
        }, open(os.path.join(out, "meta.json"), "w"))
        print(f"{name}: {len(inst)} cases, {M} groups, {len(cols)} columns, calib {len(cal)}; replay and "
              f"attribution checks passed")


if __name__ == "__main__":
    main()
