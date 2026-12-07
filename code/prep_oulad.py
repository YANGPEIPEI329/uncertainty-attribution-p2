# -*- coding: utf-8 -*-
"""
Turn oulad_cut30.csv (one row per student-module-presentation, prediction at
day 30) into a model-ready table.

Usage:  python prep_oulad.py --src oulad_cut30.csv --out oulad_model.csv

Design decisions
----------------
1. Not features: id_student (used only to group the partition) and
   code_presentation (the semester label: it identifies a cohort, not a student
   characteristic, and is not actionable for an early warning).
2. Ordinal encodings: highest_education (0 = No Formal quals ... 4 = Post
   Graduate), imd_band (deprivation decile 0 ... 9; "?" = missing),
   age_band (0 = 0-35, 1 = 35-55, 2 = 55+). Binary: gender_male, disability.
   One-hot: code_module (7), region (13).
3. banked_any is NaN when nothing was submitted before day 30 -> 0.
   Other NaN (score_* when nothing was submitted, first_day/last_day when there
   were no clicks, imd_band, date_registration) are left for the pipeline:
   LightGBM handles them natively, LR and the MLP use the training-split median.
   submitted_none already flags the no-submission case.
4. 2,697 rows belong to students with more than one registration, so the
   partition is grouped by id_student and stratified by the target:
   train 60% / calib 20% / test 20% (StratifiedGroupKFold, seed 42).
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
EDU = {"No Formal quals": 0, "Lower Than A Level": 1, "A Level or Equivalent": 2,
       "HE Qualification": 3, "Post Graduate Qualification": 4}
AGE = {"0-35": 0, "35-55": 1, "55<=": 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="oulad_cut30.csv")
    ap.add_argument("--out", default="oulad_model.csv")
    a = ap.parse_args()

    df = pd.read_csv(a.src)
    out = df[["id_student", "at_risk"]].copy()
    out["gender_male"] = (df.gender == "M").astype(int)
    out["disability"] = (df.disability == "Y").astype(int)
    out["highest_education"] = df.highest_education.map(EDU)
    out["age_band"] = df.age_band.map(AGE)
    out["imd_band"] = pd.to_numeric(df.imd_band.replace("?", np.nan).str.extract(r"^(\d+)")[0]) // 10
    num = ["num_of_prev_attempts", "studied_credits", "date_registration", "clicks_total",
           "clicks_mean", "clicks_max", "active_days", "events", "first_day", "last_day",
           "days_since_last", "clicks_per_active_day", "engagement_rate", "n_assessments",
           "score_mean", "score_min", "score_last", "submitted_none"]
    for c in num:
        out[c] = df[c]
    out["banked_any"] = df.banked_any.fillna(0)
    out = pd.concat([out, pd.get_dummies(df[["code_module", "region"]], prefix_sep="=",
                                         dtype=np.uint8)], axis=1)
    assert out[["highest_education", "age_band"]].notna().all().all()

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold = np.empty(len(out), dtype=int)
    for k, (_, idx) in enumerate(sgkf.split(out, out.at_risk, groups=out.id_student)):
        fold[idx] = k
    out["split"] = np.select([fold == 0, fold == 1], ["test", "calib"], "train")

    out.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(out)} rows, {out.shape[1] - 3} features")
    print("NaN share:", out.isna().mean()[lambda s: s > 0].round(3).to_dict())
    print(out.groupby("split").at_risk.agg(["size", "sum", "mean"]).round(4))
    g = out.groupby("split").id_student.apply(set)
    print("students shared between splits:",
          len(g["train"] & g["calib"]) + len(g["train"] & g["test"]) + len(g["calib"] & g["test"]))


if __name__ == "__main__":
    main()
