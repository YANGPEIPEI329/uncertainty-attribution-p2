# -*- coding: utf-8 -*-
"""
Turn sepsis_t24.csv (one row per ICU patient, prediction at hour 24) into a
model-ready table with two partitions.

Usage:  python prep_sepsis.py --src sepsis_t24.csv --out sepsis_model.csv

Design decisions
----------------
1. Not features: patient_id (identifier), hospital (used only to define the
   cross-hospital partition) and meta_los_hours (length of stay is not known at
   hour 24; the build script marks it as diagnostic only).
2. Columns with more than 80% missing values are removed (Section 3.3): the
   mean/min/max/last summaries of EtCO2, Bilirubin_direct, TroponinI and
   Fibrinogen, and EtCO2_delta (17 columns). Their *_n and *_missing_rate
   columns are kept: they are complete and carry the informative-missingness
   signal identified in the EDA.
3. Unit1 / Unit2 (MICU / SICU) are missing for 38.7% of patients; they are
   recoded into one categorical attribute icu_unit = MICU / SICU / Unknown.
4. Remaining missing values are left as NaN. LightGBM handles them natively;
   LR and the MLP impute with the training-split median inside the pipeline.
5. Each patient appears once, so no grouping is needed.
   split        pooled A+B, stratified by label x hospital:
                train 45% / calib 35% / test 20%. The calibration share is
                larger than for the other datasets so that it holds at least
                500 septic patients (Section 3.3).
   split_xhosp  cross-hospital: train and calibrate on hospital A
                (train 60% / calib 40%), test on all of hospital B. This breaks
                exchangeability between calibration and test (Barber et al., 2023).
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="sepsis_t24.csv")
    ap.add_argument("--out", default="sepsis_model.csv")
    a = ap.parse_args()

    df = pd.read_csv(a.src)
    miss = df.isna().mean()
    drop_hi = miss[miss > 0.80].index.tolist()
    df = df.drop(columns=drop_hi)

    unit = np.select([df.Unit1 == 1, df.Unit2 == 1], ["MICU", "SICU"], "Unknown")
    df = df.drop(columns=["Unit1", "Unit2"])
    for u in ["MICU", "SICU", "Unknown"]:
        df[f"icu_unit={u}"] = (unit == u).astype(np.uint8)

    # ---- pooled partition, stratified by label x hospital
    strat = df.SepsisLabel.astype(str) + df.hospital
    idx = np.arange(len(df))
    tr, rest = train_test_split(idx, train_size=0.45, stratify=strat, random_state=SEED)
    cal, te = train_test_split(rest, train_size=0.35 / 0.55, stratify=strat.iloc[rest],
                               random_state=SEED)
    df["split"] = ""
    df.loc[tr, "split"], df.loc[cal, "split"], df.loc[te, "split"] = "train", "calib", "test"

    # ---- cross-hospital partition
    a_idx = np.flatnonzero(df.hospital == "A")
    a_tr, a_cal = train_test_split(a_idx, train_size=0.60, stratify=df.SepsisLabel.iloc[a_idx],
                                   random_state=SEED)
    df["split_xhosp"] = "test"
    df.loc[a_tr, "split_xhosp"], df.loc[a_cal, "split_xhosp"] = "train", "calib"

    df.to_csv(a.out, index=False)
    id_cols = ["patient_id", "hospital", "meta_los_hours", "SepsisLabel", "split", "split_xhosp"]
    print(f"dropped {len(drop_hi)} columns with >80% missing: {drop_hi}")
    print(f"wrote {a.out}: {len(df)} rows, {df.shape[1] - len(id_cols)} features")
    for s in ["split", "split_xhosp"]:
        print(df.groupby(s).SepsisLabel.agg(["size", "sum", "mean"]).round(4))


if __name__ == "__main__":
    main()
