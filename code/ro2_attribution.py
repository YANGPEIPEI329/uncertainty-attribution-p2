# -*- coding: utf-8 -*-
"""
RO2: the uncertainty attribution model.

The removal-based framework of Covert et al. (2021) is kept intact; only the
function being explained changes. For an instance x and a coalition S of feature
groups, the value is

    v_g(S) = E_b [ g( f(x_S, b_-S) ) ]          (interventional, background b)

where f is the recalibrated LightGBM probability and g selects the target:

  g = p        conventional attribution of the predicted probability (baseline)
  g = A        ambiguity score  A = -| logit p - logit pi |  (minus the absolute
               log-likelihood ratio; pi = training prevalence). It does not use the
               calibration set. Under class-conditional calibration the abstention
               region is a band of A, so A measures how deep inside the region the
               case lies.
  g = R        abstention propensity  R = share of B bootstrap draws of the
               calibration set under which the case is abstained ({0,1} set at
               alpha). It carries the calibration-sample dependence.
  g = logit    raw log-odds of the LightGBM booster; used only to validate the
               KernelSHAP implementation against TreeSHAP.

All targets are computed from ONE set of model evaluations per instance, so their
attributions differ only in g. Shapley values are estimated by KernelSHAP
(Lundberg & Lee, 2017) over feature GROUPS (all one-hot columns of a variable
form one player), with paired coalition sampling from the Shapley kernel and the
efficiency constraint imposed exactly.

Usage:
  python ro2_attribution.py --dataset diabetes --data ../data/diabetes_model.csv \
      --res ../results/diabetes --out ../results/ro2_diabetes
"""
import argparse
import json
import os
import pickle
import re
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit

SEED = 42
ALPHA = 0.10
B_BOOT = 200
N_BACKGROUND = 100
N_COALITIONS = 1024
N_ABSTAIN, N_COMMIT = 400, 200

IDS = {"diabetes": (["encounter_id", "patient_nbr", "readmit_30", "split"], "readmit_30", "split"),
       "oulad": (["id_student", "at_risk", "split"], "at_risk", "split"),
       "sepsis_xhosp": (["patient_id", "hospital", "meta_los_hours", "SepsisLabel", "split", "split_xhosp"],
                        "SepsisLabel", "split_xhosp"),
       "sepsis": (["patient_id", "hospital", "meta_los_hours", "SepsisLabel", "split", "split_xhosp"],
                  "SepsisLabel", "split")}
SEPSIS_SUFFIX = re.compile(r"_(mean|min|max|last|n|missing_rate|delta)$")


def feature_groups(cols):
    """One player per original variable: one-hot columns 'var=level' share a group;
    for the sepsis table, the summaries of one vital/lab (HR_mean, HR_n, ...) do too."""
    names = []
    for c in cols:
        if "=" in c:
            names.append(c.split("=")[0])
        else:
            names.append(SEPSIS_SUFFIX.sub("", c))
    groups = list(dict.fromkeys(names))
    return groups, np.array([groups.index(n) for n in names])


def sample_coalitions(M, n, rng):
    """Paired sampling from the Shapley kernel: size s with probability
    proportional to (M-1) / (s (M-s)), then a random subset and its complement.
    Under this sampling the regression weights are uniform."""
    s_vals = np.arange(1, M)
    w = (M - 1) / (s_vals * (M - s_vals))
    w /= w.sum()
    Z = np.zeros((n, M), dtype=bool)
    for i in range(0, n, 2):
        s = rng.choice(s_vals, p=w)
        idx = rng.choice(M, s, replace=False)
        Z[i, idx] = True
        if i + 1 < n:
            Z[i + 1] = ~Z[i]
    return Z


def kernel_shap_solve(Z, v, v0, v1):
    """Least squares with the efficiency constraint sum(phi) = v1 - v0 imposed by
    eliminating the last player. Z: [n, M] bool, v: [n, T] values for T targets."""
    Zf = Z.astype(float)
    delta = v1 - v0                                    # [T]
    y = (v - v0) - Zf[:, [-1]] * delta                 # [n, T]
    A = Zf[:, :-1] - Zf[:, [-1]]                       # [n, M-1]
    phi_head, *_ = np.linalg.lstsq(A, y, rcond=None)   # [M-1, T]
    phi_last = delta - phi_head.sum(0)
    return np.vstack([phi_head, phi_last])             # [M, T]


class Targets:
    def __init__(self, booster, platt, logit_pi, lo, hi):
        self.b, self.a = booster, float(platt.coef_.ravel()[0])
        self.c = float(platt.intercept_[0])
        self.logit_pi = logit_pi
        self.lo, self.hi = np.sort(lo), np.sort(hi)
        self.names = ["p", "A", "R", "logit"]

    def __call__(self, X):
        z_raw = self.b.predict(X, raw_score=True)
        z = self.a * z_raw + self.c                    # Platt: logit of calibrated p
        p = expit(z)
        A = -np.abs(z - self.logit_pi)
        # R(p) = #{b: lo_b <= p <= hi_b} / B = #{lo_b <= p}/B - #{hi_b < p}/B
        R = (np.searchsorted(self.lo, p, side="right") - np.searchsorted(self.hi, p, side="left")) / len(self.lo)
        return np.column_stack([p, A, R, z_raw])


def class_thresholds(p, y, alpha):
    q = {}
    for c in (0, 1):
        s = np.sort(p[y == 0]) if c == 0 else np.sort(1 - p[y == 1])
        k = int(np.ceil((len(s) + 1) * (1 - alpha)))
        q[c] = np.inf if k > len(s) else s[k - 1]      # as common._qhat: no finite threshold if n is too small
    return 1 - q[1], q[0]                              # abstain iff lo <= p <= hi


def explain(x, Bg, G, Zc, targets):
    """Values of all coalitions for one instance, then KernelSHAP for every target."""
    mask = Zc[:, G]                                    # [n_coal, n_cols]
    rows = np.where(mask[:, None, :], x[None, None, :], Bg[None, :, :])
    vals = targets(rows.reshape(-1, x.shape[0])).reshape(len(Zc), len(Bg), -1).mean(1)
    v0 = targets(Bg).mean(0)
    v1 = targets(x[None, :])[0]
    return kernel_shap_solve(Zc, vals, v0, v1), v0, v1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="diabetes", choices=list(IDS))
    ap.add_argument("--data", required=True)
    ap.add_argument("--res", required=True, help="RO1 results folder of this dataset")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_abstain", type=int, default=N_ABSTAIN)
    ap.add_argument("--n_commit", type=int, default=N_COMMIT)
    ap.add_argument("--n_coal", type=int, default=N_COALITIONS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--explain_split", default="test",
                    help="which split to draw instances from (calib = in-distribution cases for the A->B design)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    ids, target, split_col = IDS[a.dataset]

    df = pd.read_csv(a.data, low_memory=False)
    pred = pd.read_csv(os.path.join(a.res, "predictions.csv"), low_memory=False)
    cols = [c for c in df.columns if c not in ids]
    X = df[cols].to_numpy(np.float32)
    y = df[target].to_numpy().astype(int)
    split = df[split_col].to_numpy()
    p = pred["p_LightGBM"].to_numpy()
    booster = lgb.Booster(model_file=os.path.join(a.res, "lightgbm.txt"))
    platt = pickle.load(open(os.path.join(a.res, "platt_LightGBM.pkl"), "rb"))
    groups, G = feature_groups(cols)
    M = len(groups)

    itr = np.flatnonzero(pred["inner"] == "inner_train")
    cal = np.flatnonzero(split == "calib")
    te = np.flatnonzero(split == "test")
    logit_pi = float(logit(y[itr].mean()))

    # thresholds on the actual calibration set and on B bootstrap draws of it
    lo0, hi0 = class_thresholds(p[cal], y[cal], ALPHA)
    rng = np.random.default_rng(a.seed)
    boots = [rng.choice(cal, len(cal), replace=True) for _ in range(B_BOOT)]
    lohi = np.array([class_thresholds(p[b], y[b], ALPHA) for b in boots])
    targets = Targets(booster, platt, logit_pi, lohi[:, 0], lohi[:, 1])

    # sanity: the Targets() pipeline reproduces the stored calibrated probabilities
    chk = targets(X[te[:2000]])[:, 0]
    assert np.allclose(chk, p[te[:2000]], atol=1e-6), "model reload mismatch"

    # instances: abstained and committed cases at alpha, from the requested split
    ex = np.flatnonzero(split == a.explain_split)
    abst = (p[ex] >= lo0) & (p[ex] <= hi0)
    pick_a = rng.choice(ex[abst], min(a.n_abstain, abst.sum()), replace=False)
    pick_c = rng.choice(ex[~abst], min(a.n_commit, (~abst).sum()), replace=False)
    inst = np.concatenate([pick_a, pick_c])
    is_abst = np.r_[np.ones(len(pick_a), bool), np.zeros(len(pick_c), bool)]
    bg_idx = rng.choice(itr, N_BACKGROUND, replace=False)
    Bg = X[bg_idx]
    Zc = sample_coalitions(M, a.n_coal, rng)

    PHI = np.zeros((len(inst), M, 4)); V0 = None; V1 = np.zeros((len(inst), 4))
    for i, k in enumerate(inst):
        PHI[i], V0, V1[i] = explain(X[k], Bg, G, Zc, targets)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(inst)}  {time.time() - t0:.0f}s")

    np.savez_compressed(os.path.join(a.out, "attributions.npz"), phi=PHI, v0=V0, v1=V1, inst=inst,
                        is_abst=is_abst, y=y[inst], groups=np.array(groups), targets=np.array(targets.names),
                        lohi=lohi, lo0=lo0, hi0=hi0, logit_pi=logit_pi, background_idx=bg_idx)
    json.dump({"dataset": a.dataset, "alpha": ALPHA, "B_boot": B_BOOT, "n_background": N_BACKGROUND,
               "n_coalitions": a.n_coal, "n_groups": M, "groups": groups, "abstain_band_p": [lo0, hi0],
               "abstain_band_logit": [float(logit(lo0)), float(logit(hi0))], "logit_pi": logit_pi,
               "n_abstained_explained": int(is_abst.sum()), "n_committed_explained": int((~is_abst).sum()),
               "explain_split": a.explain_split, "abstain_rate_in_split": float(abst.mean()), "seed": a.seed,
               "runtime_s": round(time.time() - t0)},
              open(os.path.join(a.out, "run_info.json"), "w"), indent=1)
    print(f"[{a.dataset}] {len(inst)} instances x {M} groups x 4 targets in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
