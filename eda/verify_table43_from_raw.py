# -*- coding: utf-8 -*-
"""Independent check of Table 4.3 from the raw PhysioNet/CinC 2019 hourly files (training_setA = hospital A,
training_setB = hospital B), without using sepsis_t24.csv.

Cohort (Section 3.3.2, as in data_prep/build_sepsis_tabular.py): the stay has at least 24 hourly rows
and SepsisLabel is 0 in the first 24 rows. Window: the first 24 hourly rows. Absent: the attribute has no observation in the window.
AUC for hospital: symmetric AUC (max(AUC, 1 - AUC)) of the attribute's missing rate in the window for
separating hospital B from hospital A.

Usage:  python verify_table43_from_raw.py --raw <folder holding training_setA and training_setB> [--t24 sepsis_t24.csv]
If --t24 is given, the per-patient missing rates are also compared with the table used in the report."""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

LABS = ["HCO3", "Chloride", "BaseExcess", "TroponinI", "Lactate"]
REPORT = {  # Table 4.3 as printed in the report
    "HCO3": (2.9, 98.0, 95.1, 0.974), "Chloride": (2.9, 91.6, 88.7, 0.945),
    "BaseExcess": (37.7, 97.3, 59.6, 0.801), "TroponinI": (97.6, 68.4, 29.1, 0.646),
    "Lactate": (63.0, 76.2, 13.2, 0.569)}


def load(folder, hosp):
    rows = []
    for f in sorted(glob.glob(os.path.join(folder, "*.psv"))):
        d = pd.read_csv(f, sep="|", usecols=["SepsisLabel"] + LABS)
        if len(d) < 24:
            continue
        w = d.iloc[:24]
        if w.SepsisLabel.max() == 1:
            continue
        r = {"patient_id": os.path.basename(f)[:-4], "hospital": hosp}
        for v in LABS:
            r[f"{v}_missing_rate"] = w[v].isna().mean()
            r[f"{v}_absent"] = w[v].isna().all()
        rows.append(r)
    return pd.DataFrame(rows)


ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True)
ap.add_argument("--t24")
a = ap.parse_args()
df = pd.concat([load(os.path.join(a.raw, "training_setA"), "A"), load(os.path.join(a.raw, "training_setB"), "B")])
print("cohort:", df.hospital.value_counts().to_dict(), "(report: A 15,645, B 14,735)")
hb = (df.hospital == "B").astype(int)
ok = True
for v in LABS:
    pa = 100 * df.loc[df.hospital == "A", f"{v}_absent"].mean()
    pb = 100 * df.loc[df.hospital == "B", f"{v}_absent"].mean()
    auc = roc_auc_score(hb, df[f"{v}_missing_rate"]); auc = max(auc, 1 - auc)
    got = (round(float(pa), 1), round(float(pb), 1), round(float(abs(pb - pa)), 1), round(float(auc), 3))
    match = got == REPORT[v]; ok &= match
    print(f"{v:<11} raw {got}  report {REPORT[v]}  {'OK' if match else 'DIFFERENT'}")
if a.t24:
    t = pd.read_csv(a.t24, usecols=["patient_id", "hospital"] + [f"{v}_missing_rate" for v in LABS])
    t["patient_id"] = t.patient_id.astype(str)
    m = df.merge(t, on=["patient_id", "hospital"], suffixes=("_raw", "_t24"))
    print(f"patients matched with sepsis_t24.csv: {len(m)} of {len(df)} raw / {len(t)} t24")
    for v in LABS:
        print(f"  {v:<11} max |missing rate raw - t24| = "
              f"{np.abs(m[f'{v}_missing_rate_raw'] - m[f'{v}_missing_rate_t24']).max():.2e}")
print("ALL MATCH" if ok else "SOME VALUES DIFFER")
