# -*- coding: utf-8 -*-
"""
Clean the Diabetes 130-US Hospitals data (Strack et al., 2014) into a table that
can be used directly for model training, conformal calibration and attribution.

Usage
-----
    python build_diabetes_tabular.py --raw diabetic_data.csv --outdir .

Outputs
-------
diabetes_clean.csv   one row per encounter, readable categories, raw counts,
                     plus patient_nbr / encounter_id / split / target.
diabetes_model.csv   the same rows, fully numeric: one-hot categories, log1p on
                     the zero-inflated counts, no missing values. Ready for
                     LightGBM, logistic regression and the MLP.

Standardisation is NOT applied here: it must be fitted on the training split
only, inside the modelling pipeline, otherwise information from the calibration
and test sets leaks into the scaler.

Design decisions (state these in Chapter 3)
-------------------------------------------
1. Missing-value codes. In the raw file "?" means missing. The string "None" in
   max_glu_serum and A1Cresult means the test was NOT PERFORMED; it is a valid,
   informative category, not a missing value. pandas reads "None" as NaN by
   default, which is why those two attributes appeared to be 94.75% and 83.28%
   missing in the exploratory analysis. Here they are kept, with "None" recoded
   as "NotMeasured".

2. Population. Encounters ending in death or hospice (discharge_disposition_id
   11, 13, 14, 19, 20, 21) are removed: those patients cannot be readmitted, so
   keeping them would add negatives that are structurally, not clinically,
   negative. The 3 encounters with gender "Unknown/Invalid" are also removed.

3. Target. readmitted == "<30" -> 1; ">30" and "NO" -> 0.

4. Dropped attributes.
   - weight (96.9% missing).
   - payer_code (39.6% missing; it is an insurance code, not a clinical
     attribute, and would invite attributions about payment status).
   - drug columns given to fewer than 1% of encounters (acetohexamide,
     chlorpropamide, tolbutamide, troglitazone, tolazamide, examide,
     citoglipton, miglitol, acarbose, nateglinide and the five combination
     drugs). Too rare for a stable Shapley estimate. Their information is kept
     in one binary flag, other_dm_med.
   - encounter_id and patient_nbr are identifiers: kept for traceability and
     group splitting, never used as features.

5. Recoding.
   - age bracket -> numeric midpoint (5, 15, ..., 95).
   - admission_type_id, discharge_disposition_id, admission_source_id ->
     clinically meaningful groups; the NULL / Not Available / Not Mapped codes
     become "Unknown". Levels with fewer than 50 encounters are folded into
     "Unknown" as well: one-hot columns that sparse give unstable Shapley values.
   - medical_specialty: missing -> "Missing"; 73 levels -> 10 groups.
   - diag_1/2/3: ICD-9 codes (700+ levels) -> the 9 disease groups of
     Strack et al. (2014), plus "Missing".
   - race: "?" -> "Unknown".
   - drugs: No / Steady / Up / Down kept as categories.

6. Transformation. number_outpatient, number_emergency, number_inpatient and
   num_procedures are zero-inflated and right-skewed; diabetes_model.csv holds
   log1p of these four. Trees are unaffected; LR and the MLP benefit.

7. Partition. One patient can have several encounters (about 70k patients for
   about 99k encounters). Splitting at encounter level would put the same
   patient in both the calibration and the test set and break exchangeability.
   The split is therefore grouped by patient_nbr and stratified by the target:
   train 60% / calibration 20% / test 20% (StratifiedGroupKFold, 5 folds,
   fold 0 = test, fold 1 = calibration, seed 42).
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42

DROP_DISCHARGE = {11, 13, 14, 19, 20, 21}          # expired / hospice

KEEP_DRUGS = ["metformin", "repaglinide", "glimepiride", "glipizide", "glyburide",
              "pioglitazone", "rosiglitazone", "insulin"]
RARE_DRUGS = ["nateglinide", "chlorpropamide", "acetohexamide", "tolbutamide",
              "acarbose", "miglitol", "troglitazone", "tolazamide", "examide",
              "citoglipton", "glyburide-metformin", "glipizide-metformin",
              "glimepiride-pioglitazone", "metformin-rosiglitazone",
              "metformin-pioglitazone"]

NUMERIC = ["time_in_hospital", "num_lab_procedures", "num_procedures",
           "num_medications", "number_outpatient", "number_emergency",
           "number_inpatient", "number_diagnoses"]
LOG1P = ["number_outpatient", "number_emergency", "number_inpatient", "num_procedures"]

ADMISSION_TYPE = {1: "Emergency", 2: "Urgent", 3: "Elective",
                  4: "Unknown", 7: "Unknown",      # newborn / trauma: 28 rows
                  5: "Unknown", 6: "Unknown", 8: "Unknown"}

DISCHARGE = {1: "Home",
             6: "HomeHealth", 8: "HomeHealth",
             3: "SNF",
             2: "OtherFacility", 4: "OtherFacility", 5: "OtherFacility",
             10: "OtherFacility", 15: "OtherFacility", 22: "OtherFacility",
             23: "OtherFacility", 24: "OtherFacility", 27: "OtherFacility",
             28: "OtherFacility", 29: "OtherFacility", 30: "OtherFacility",
             7: "LeftAMA",
             9: "Unknown", 12: "Unknown", 16: "Unknown", 17: "Unknown",  # 49 rows
             18: "Unknown", 25: "Unknown", 26: "Unknown"}

ADMISSION_SOURCE = {1: "Referral", 2: "Referral", 3: "Referral",
                    7: "Emergency",
                    4: "Transfer", 5: "Transfer", 6: "Transfer", 10: "Transfer",
                    18: "Transfer", 22: "Transfer", 25: "Transfer", 26: "Transfer",
                    8: "Unknown", 11: "Unknown", 12: "Unknown", 13: "Unknown",
                    14: "Unknown", 19: "Unknown", 23: "Unknown", 24: "Unknown",  # 20 rows
                    9: "Unknown", 15: "Unknown", 17: "Unknown", 20: "Unknown",
                    21: "Unknown"}


def specialty_group(s):
    if pd.isna(s):
        return "Missing"
    if s in ("InternalMedicine", "Emergency/Trauma", "Family/GeneralPractice",
             "Cardiology", "Nephrology"):
        return s.replace("/", "_")
    if "Surgery" in s or s == "Surgeon":
        return "Surgery"
    if "Orthopedics" in s:
        return "Orthopedics"
    if s.startswith("Radiolog"):
        return "Radiology"
    return "Other"


def icd9_group(code):
    """ICD-9 grouping of Strack et al. (2014), Table 2."""
    if pd.isna(code):
        return "Missing"
    code = str(code)
    if code[0] in ("V", "E"):
        return "Other"
    try:
        v = float(code)
    except ValueError:
        return "Other"
    if 390 <= v <= 459 or int(v) == 785:
        return "Circulatory"
    if 460 <= v <= 519 or int(v) == 786:
        return "Respiratory"
    if 520 <= v <= 579 or int(v) == 787:
        return "Digestive"
    if int(v) == 250:
        return "Diabetes"
    if 800 <= v <= 999:
        return "Injury"
    if 710 <= v <= 739:
        return "Musculoskeletal"
    if 580 <= v <= 629 or int(v) == 788:
        return "Genitourinary"
    if 140 <= v <= 239:
        return "Neoplasms"
    return "Other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="diabetic_data.csv")
    ap.add_argument("--outdir", default=".")
    args = ap.parse_args()

    # ---- 1. read: only "?" is missing; "None" is a category
    df = pd.read_csv(args.raw, na_values=["?"], keep_default_na=False, low_memory=False)
    log = [f"raw: {df.shape[0]} encounters x {df.shape[1]} columns, "
           f"{df.patient_nbr.nunique()} patients"]
    assert df.encounter_id.is_unique

    # ---- 2. population
    n0 = len(df)
    df = df[~df.discharge_disposition_id.isin(DROP_DISCHARGE)]
    log.append(f"removed {n0 - len(df)} expired / hospice encounters")
    n0 = len(df)
    df = df[df.gender != "Unknown/Invalid"]
    log.append(f"removed {n0 - len(df)} encounters with gender Unknown/Invalid")
    df = df.reset_index(drop=True)

    # ---- 3. target
    out = pd.DataFrame({"encounter_id": df.encounter_id, "patient_nbr": df.patient_nbr})
    out["readmit_30"] = (df.readmitted == "<30").astype(int)

    # ---- 5. recoding
    out["race"] = df.race.fillna("Unknown")
    out["gender_male"] = (df.gender == "Male").astype(int)
    out["age"] = df.age.str.extract(r"\[(\d+)-")[0].astype(int) + 5
    out["admission_type"] = df.admission_type_id.map(ADMISSION_TYPE).fillna("Unknown")
    out["discharge_disposition"] = df.discharge_disposition_id.map(DISCHARGE).fillna("Unknown")
    out["admission_source"] = df.admission_source_id.map(ADMISSION_SOURCE).fillna("Unknown")
    out["medical_specialty"] = df.medical_specialty.map(specialty_group)
    for c in NUMERIC:
        out[c] = df[c].astype(int)
    for c in ["diag_1", "diag_2", "diag_3"]:
        out[c] = df[c].map(icd9_group)
    out["diag_1"] = out["diag_1"].replace("Missing", "Other")    # only 20 rows
    out["max_glu_serum"] = df.max_glu_serum.replace("None", "NotMeasured")
    out["A1Cresult"] = df.A1Cresult.replace("None", "NotMeasured")
    for c in KEEP_DRUGS:
        out[c] = df[c]
    out["other_dm_med"] = (df[RARE_DRUGS] != "No").any(axis=1).astype(int)
    out["change"] = (df.change == "Ch").astype(int)
    out["diabetesMed"] = (df.diabetesMed == "Yes").astype(int)
    log.append("dropped: weight, payer_code, " + ", ".join(RARE_DRUGS)
               + " (rare drugs folded into other_dm_med)")

    # ---- 7. grouped, stratified partition
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold = np.empty(len(out), dtype=int)
    for k, (_, idx) in enumerate(sgkf.split(out, out.readmit_30, groups=out.patient_nbr)):
        fold[idx] = k
    out["split"] = np.select([fold == 0, fold == 1], ["test", "calib"], "train")

    assert out.isna().sum().sum() == 0, "unexpected missing values"

    # ---- readable table
    os.makedirs(args.outdir, exist_ok=True)
    p_clean = os.path.join(args.outdir, "diabetes_clean.csv")
    out.to_csv(p_clean, index=False)

    # ---- model-ready table
    m = out.copy()
    for c in LOG1P:
        m[c] = np.log1p(m[c])
    cat = ["race", "admission_type", "discharge_disposition", "admission_source",
           "medical_specialty", "diag_1", "diag_2", "diag_3",
           "max_glu_serum", "A1Cresult"] + KEEP_DRUGS
    m = pd.get_dummies(m, columns=cat, prefix_sep="=", dtype=np.uint8)
    p_model = os.path.join(args.outdir, "diabetes_model.csv")
    m.to_csv(p_model, index=False)

    # ---- summary
    n, p = len(out), int(out.readmit_30.sum())
    log.append(f"final: {n} encounters, {out.patient_nbr.nunique()} patients")
    log.append(f"positive {p} ({p / n * 100:.2f}%)   imbalance ratio {(n - p) / p:.1f} : 1")
    log.append(f"{p_clean}: {out.shape[1]} columns "
               f"({out.shape[1] - 4} features + encounter_id, patient_nbr, readmit_30, split)")
    log.append(f"{p_model}: {m.shape[1]} columns ({m.shape[1] - 4} numeric features)")
    s = out.groupby("split").readmit_30.agg(["size", "sum", "mean"])
    log.append("split:\n" + s.round(4).to_string())
    pats = out.groupby("split").patient_nbr.apply(set)
    overlap = (len(pats["train"] & pats["calib"]) + len(pats["train"] & pats["test"])
               + len(pats["calib"] & pats["test"]))
    log.append(f"patients shared between splits: {overlap}")
    print("\n".join(log))


if __name__ == "__main__":
    main()
