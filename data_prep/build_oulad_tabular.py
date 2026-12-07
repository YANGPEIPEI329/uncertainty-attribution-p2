# -*- coding: utf-8 -*-
"""
Build a per-student tabular dataset from OULAD at a fixed cut-off point.

Usage
-----
    python build_oulad_tabular.py --root . --cutoff 30 --out oulad_tabular.csv

`--root` is the folder containing the seven OULAD csv files.
`--cutoff` is the day of the course presentation at which the prediction is made.
Day 0 is the start of the presentation; clicks and assessments after the cut-off
are discarded.

Design decisions (state these in Chapter 3):

1. Only activity strictly BEFORE the cut-off may enter the features. studentVle
   rows with date >= cutoff and studentAssessment rows submitted on or after the
   cut-off are dropped. Without this the label leaks: a student who withdraws on
   day 40 has no clicks after day 40, so "total clicks" would encode the outcome.

2. Students who had already unregistered before the cut-off are removed, not
   labelled. At the moment of prediction they are no longer at risk, so keeping
   them would inflate the positive class with cases that need no intervention.

3. The target is binary: Withdrawn or Fail = 1 (at risk), Pass or Distinction = 0.
   This matches the binary framing used for the clinical datasets.

4. The unit of analysis is the student-module-presentation triplet, so one student
   may appear more than once. The id_student column is kept so that partitioning
   can be grouped by student, preserving exchangeability in the same way as the
   patient-level grouping used for the diabetes data.

5. studentVle is read in chunks; the whole file will not fit comfortably in memory.
"""

import argparse
import os

import numpy as np
import pandas as pd

KEYS = ["code_module", "code_presentation", "id_student"]
CHUNK = 2_000_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--cutoff", type=int, default=30,
                    help="prediction day, counted from the start of the presentation")
    ap.add_argument("--out", default="oulad_tabular.csv")
    args = ap.parse_args()

    R = args.root
    cut = args.cutoff

    info = pd.read_csv(os.path.join(R, "studentInfo.csv"))
    reg = pd.read_csv(os.path.join(R, "studentRegistration.csv"))
    print(f"studentInfo: {info.shape[0]} rows, {info.id_student.nunique()} unique students")

    df = info.merge(reg, on=KEYS, how="left")

    # Recent pandas versions infer these columns as strings because most values are
    # blank. Force them to numeric so that the cut-off comparisons below work.
    for c in ["date_registration", "date_unregistration", "num_of_prev_attempts",
              "studied_credits"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # ---- rule 2: drop students who left before the prediction point
    left_early = df["date_unregistration"].notna() & (df["date_unregistration"] < cut)
    print(f"removed {int(left_early.sum())} students who unregistered before day {cut}")
    df = df[~left_early].copy()

    # ---- rule 3: binary target
    df["at_risk"] = df["final_result"].isin(["Withdrawn", "Fail"]).astype(int)

    # ---- clickstream features up to the cut-off
    print("aggregating studentVle in chunks ...")
    parts = []
    reader = pd.read_csv(os.path.join(R, "studentVle.csv"), chunksize=CHUNK)
    for k, ch in enumerate(reader, 1):
        ch["date"] = pd.to_numeric(ch["date"], errors="coerce")
        ch["sum_click"] = pd.to_numeric(ch["sum_click"], errors="coerce")
        ch = ch[ch["date"].notna() & (ch["date"] < cut)]
        if ch.empty:
            continue
        g = ch.groupby(KEYS).agg(
            clicks_total=("sum_click", "sum"),
            clicks_mean=("sum_click", "mean"),
            clicks_max=("sum_click", "max"),
            active_days=("date", "nunique"),
            events=("sum_click", "size"),
            first_day=("date", "min"),
            last_day=("date", "max"),
        )
        parts.append(g)
        print(f"  chunk {k}: {len(ch)} rows kept")

    if parts:
        vle = pd.concat(parts).groupby(level=KEYS).agg(
            clicks_total=("clicks_total", "sum"),
            clicks_mean=("clicks_mean", "mean"),
            clicks_max=("clicks_max", "max"),
            active_days=("active_days", "sum"),
            events=("events", "sum"),
            first_day=("first_day", "min"),
            last_day=("last_day", "max"),
        ).reset_index()
        # derived: how recently and how regularly the student engaged
        vle["days_since_last"] = cut - vle["last_day"]
        vle["clicks_per_active_day"] = vle["clicks_total"] / vle["active_days"].clip(lower=1)
        vle["engagement_rate"] = vle["active_days"] / max(cut, 1)
        df = df.merge(vle, on=KEYS, how="left")
    else:
        raise SystemExit("No clickstream rows before the cut-off; check --cutoff.")

    # students with no clicks at all before the cut-off: zero, not missing
    for c in ["clicks_total", "clicks_mean", "clicks_max", "active_days", "events",
              "clicks_per_active_day", "engagement_rate"]:
        df[c] = df[c].fillna(0)
    df["days_since_last"] = df["days_since_last"].fillna(cut)

    # ---- assessment features up to the cut-off
    sa = pd.read_csv(os.path.join(R, "studentAssessment.csv"))
    aa = pd.read_csv(os.path.join(R, "assessments.csv"))
    sa = sa.merge(aa, on="id_assessment", how="left")
    for c in ["date_submitted", "score", "is_banked"]:
        if c in sa.columns:
            sa[c] = pd.to_numeric(sa[c], errors="coerce")
    sa = sa[sa["date_submitted"].notna() & (sa["date_submitted"] < cut)]
    if len(sa):
        ag = sa.groupby(["code_module", "code_presentation", "id_student"]).agg(
            n_assessments=("score", "size"),
            score_mean=("score", "mean"),
            score_min=("score", "min"),
            score_last=("score", "last"),
            banked_any=("is_banked", "max"),
        ).reset_index()
        df = df.merge(ag, on=KEYS, how="left")
        df["n_assessments"] = df["n_assessments"].fillna(0)
        df["submitted_none"] = (df["n_assessments"] == 0).astype(int)
    else:
        print(f"note: no assessments submitted before day {cut}")

    drop = [c for c in ["final_result", "date_unregistration", "date_registration"]
            if c in df.columns]
    meta = df[["id_student"] + drop].copy()
    out = df.drop(columns=[c for c in drop if c != "date_registration"])

    out.to_csv(args.out, index=False)

    n, p = len(out), int(out["at_risk"].sum())
    print(f"\nwrote {args.out}: {n} rows x {out.shape[1]} columns  (cut-off day {cut})")
    print(f"at risk {p} ({p / n * 100:.2f}%)   imbalance ratio {(n - p) / p:.1f} : 1")
    print(f"unique students {out.id_student.nunique()} "
          f"({n - out.id_student.nunique()} duplicate registrations -> group by id_student)")
    print(out.groupby("code_module")["at_risk"].agg(["size", "mean"]).round(3))


if __name__ == "__main__":
    main()
