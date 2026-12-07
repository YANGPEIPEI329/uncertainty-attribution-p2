# -*- coding: utf-8 -*-
"""
Build a per-patient tabular dataset from the PhysioNet/CinC Challenge 2019 files
using a FIXED prediction time, so that every patient is observed at the same point
of the ICU stay.

Usage
-----
    python build_sepsis_tabular.py --root . --predict-at 24 --window 24 --out sepsis_t24.csv

`--root` is the directory containing training_setA/ and training_setB/.

Why a fixed prediction time
---------------------------
An earlier version anchored the prediction time to sepsis onset for positive
patients and drew a matched hour for negatives. That design cannot be repaired by
resampling: septic patients develop sepsis late in the stay and stay longer, so the
positive class was observed at hour 48 of the stay on average while the negative
class was observed at hour 17. The hour of observation then reached an AUC of 0.805
on its own, and observation counts inherited that signal because they partly measure
duration. Length of stay is a consequence of the outcome, not a quantity available
at decision time, so any design in which it determines when we look is confounded.

Fixing the prediction time removes the confound by construction:

1. Every patient is assessed at the same hour of the ICU stay (--predict-at).
2. Features are computed over the fixed window of --window hours ending there.
3. Patients whose stay ends before the prediction time are excluded.
4. Patients who already met the sepsis criterion at or before the prediction time
   are excluded: for them the event has happened and no prediction is called for.
5. The label is whether the criterion is met at any later hour of the stay, or,
   with --horizon, within that many hours after the prediction time.

The Challenge labels are already shifted six hours ahead of onset, so a label of 1
at hour t means onset at t + 6. That shift is preserved, and no information after
the prediction time enters the features.

Length of stay is written as meta_los_hours for diagnostic use only. It must NOT be
used as a feature: it is not known at the prediction time.
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd

VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]
LABS = ["BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
        "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct",
        "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
        "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC",
        "Fibrinogen", "Platelets"]
STATIC = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime"]
TIME_VARYING = VITALS + LABS


def read_patient(path):
    df = pd.read_csv(path, sep="|")
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    pid = os.path.splitext(os.path.basename(path))[0]
    return pid, df


def summarise(df, t, window, pid, hospital, label):
    """Summarise hours [t - window, t) into one record."""
    w = df.iloc[max(0, t - window):t]
    rec = {"patient_id": pid, "hospital": hospital, "SepsisLabel": label,
           "meta_los_hours": len(df)}

    for c in STATIC:
        if c in w.columns:
            v = w[c].dropna()
            rec[c] = v.iloc[0] if len(v) else np.nan

    for c in TIME_VARYING:
        if c not in w.columns:
            continue
        s = w[c]
        obs = s.dropna()
        rec[f"{c}_mean"] = obs.mean() if len(obs) else np.nan
        rec[f"{c}_min"] = obs.min() if len(obs) else np.nan
        rec[f"{c}_max"] = obs.max() if len(obs) else np.nan
        rec[f"{c}_last"] = obs.iloc[-1] if len(obs) else np.nan
        rec[f"{c}_n"] = int(len(obs))
        rec[f"{c}_missing_rate"] = 1.0 - len(obs) / len(s)

    for c in VITALS:
        if c in w.columns:
            obs = w[c].dropna()
            rec[f"{c}_delta"] = (obs.iloc[-1] - obs.iloc[0]) if len(obs) >= 2 else np.nan

    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".",
                    help="directory containing training_setA and training_setB")
    ap.add_argument("--out", default="sepsis_tabular.csv")
    ap.add_argument("--predict-at", type=int, default=24, dest="predict_at",
                    help="hour of the ICU stay at which every patient is assessed")
    ap.add_argument("--window", type=int, default=24,
                    help="length in hours of the observation window ending there")
    ap.add_argument("--horizon", type=int, default=0,
                    help="if >0, count only onsets within this many hours after the "
                         "prediction time; 0 means any time later in the stay")
    args = ap.parse_args()

    T, WIN, HOR = args.predict_at, args.window, args.horizon

    files = []
    for name, tag in [("training_setA", "A"), ("training_setB", "B")]:
        found = sorted(glob.glob(os.path.join(args.root, name, "*.psv")))
        print(f"{name}: {len(found)} files")
        files += [(f, tag) for f in found]
    if not files:
        raise SystemExit("No .psv files found. Check --root.")

    records = []
    n_short = n_already = 0

    for i, (path, tag) in enumerate(files, 1):
        if i % 2000 == 0:
            print(f"  {i}/{len(files)}")
        pid, df = read_patient(path)

        if len(df) < T:                       # stay ends before the prediction time
            n_short += 1
            continue

        pos = np.flatnonzero(df["SepsisLabel"].values == 1)
        onset = int(pos[0]) if pos.size else None

        if onset is not None and onset < T:   # criterion already met: not a prediction
            n_already += 1
            continue

        if onset is None:
            label = 0
        elif HOR > 0:
            label = int(onset < T + HOR)
        else:
            label = 1

        records.append(summarise(df, T, WIN, pid, tag, label))

    out = pd.DataFrame(records)
    out.to_csv(args.out, index=False)

    n = len(out)
    p = int(out["SepsisLabel"].sum())
    print(f"\nexcluded {n_short} patients whose stay ends before hour {T}")
    print(f"excluded {n_already} patients who met the criterion at or before hour {T}")
    print(f"\nwrote {args.out}: {n} patients x {out.shape[1]} columns")
    print(f"prediction at hour {T}, window {WIN} h"
          + (f", horizon {HOR} h" if HOR else ", any later onset"))
    print(f"positive {p} ({p / n * 100:.2f}%)   imbalance ratio {(n - p) / p:.1f} : 1")
    print(out.groupby("hospital")["SepsisLabel"].agg(["size", "mean"]).round(4))

    # The window and the prediction hour are identical for every patient now, so the
    # only remaining difference is length of stay, which is metadata, not a feature.
    print("\nconfound check (los is metadata only, never a feature):")
    print(out.groupby("SepsisLabel")["meta_los_hours"].mean().round(1))


if __name__ == "__main__":
    main()
