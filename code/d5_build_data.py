# -*- coding: utf-8 -*-
"""
Precompute the data behind the Deferral Explainer demo (Data Product).

Everything shown in the demo comes from the fitted models and the RO2/RO3
outputs; nothing is simulated. For each dataset: the 600 explained cases
(400 abstained + 200 committed), their readable feature values, p / A / R,
the prediction set at alpha = .05/.10/.20, SHAP of A and of p per feature group,
and a what-if: the resolution rate after masking the top-k groups (k = 1..5)
ranked by SHAP_A (+) and by |SHAP_p|.

Usage:  python d5_build_data.py --root .. --out ../demo/demo_data.json
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score

from ro2_attribution import IDS, class_thresholds, feature_groups
from ro3_eval import Model

K = 5
SETS = {
    "diabetes": dict(label="Diabetes 130-US", task="30-day readmission", pos="readmitted < 30 days",
                     neg="not readmitted", unit="encounter", data="data/diabetes_model.csv",
                     res="results/diabetes", att="ro2_diabetes", ev="ro3_diabetes", split="split",
                     calib="calib", ro1="diabetes"),
    "sepsis": dict(label="PhysioNet Sepsis (hospital B)", task="sepsis onset after ICU hour 24",
                   pos="develops sepsis", neg="no sepsis", unit="ICU patient", data="data/sepsis_model.csv",
                   res="results/sepsis_xhosp", att="ro2_sepsis_xhosp_B", ev="ro3_sepsis_B",
                   split="split_xhosp", calib="calib", ro1="sepsis_xhosp"),
    "oulad": dict(label="OULAD", task="fail or withdraw (day 30)", pos="fails / withdraws",
                  neg="passes", unit="student", data="data/oulad_model.csv", res="results/oulad",
                  att="ro2_oulad", ev="ro3_oulad", split="split", calib="calib", ro1="oulad"),
}
NICE = {
    "number_inpatient": "Prior inpatient visits", "number_emergency": "Prior emergency visits",
    "number_outpatient": "Prior outpatient visits", "discharge_disposition": "Discharged to",
    "time_in_hospital": "Length of stay (days)", "num_lab_procedures": "Lab tests this stay",
    "num_procedures": "Procedures this stay", "num_medications": "Medications this stay",
    "number_diagnoses": "Diagnoses recorded", "diag_1": "Primary diagnosis", "diag_2": "Secondary diagnosis",
    "diag_3": "Additional diagnosis", "medical_specialty": "Admitting specialty", "age": "Age (band midpoint)",
    "admission_type": "Admission type", "admission_source": "Admission source", "A1Cresult": "HbA1c result",
    "max_glu_serum": "Glucose serum test", "diabetesMed": "On diabetes medication", "change": "Medication changed",
    "other_dm_med": "Other (rare) diabetes drug", "gender_male": "Sex", "race": "Race",
    "HospAdmTime": "Hours from hospital to ICU admission", "icu_unit": "ICU unit", "Resp": "Respiratory rate",
    "HR": "Heart rate", "Temp": "Temperature", "SBP": "Systolic BP", "DBP": "Diastolic BP", "MAP": "Mean arterial BP",
    "O2Sat": "O2 saturation", "FiO2": "Fraction of inspired O2", "WBC": "White cell count", "BUN": "Blood urea nitrogen",
    "Hgb": "Haemoglobin", "Hct": "Haematocrit", "PTT": "Partial thromboplastin time", "AST": "AST (liver enzyme)",
    "clicks_total": "VLE clicks (total)", "clicks_mean": "Clicks per event", "clicks_max": "Max clicks in a day",
    "active_days": "Active days", "events": "VLE events", "first_day": "First active day", "last_day": "Last active day",
    "days_since_last": "Days since last activity", "clicks_per_active_day": "Clicks per active day",
    "engagement_rate": "Share of days active", "n_assessments": "Assessments submitted", "score_mean": "Mean score",
    "score_min": "Lowest score", "score_last": "Latest score", "submitted_none": "Nothing submitted",
    "studied_credits": "Credits studied", "num_of_prev_attempts": "Previous attempts",
    "date_registration": "Registered (days before start)", "highest_education": "Highest education",
    "imd_band": "Deprivation decile (IMD)", "age_band": "Age band", "code_module": "Module", "region": "Region",
    "disability": "Declared disability", "banked_any": "Banked assessment",
    "score": "Assessment scores", "clicks": "Clicks (per event, best day)",
    "days_since": "Days since last activity",
}
EDU = ["No formal quals", "Below A level", "A level", "HE qualification", "Postgraduate"]


def fmt(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "missing"
    if isinstance(v, (float, np.floating)):
        return f"{v:.0f}" if abs(v - round(v)) < 1e-9 else f"{v:.1f}"
    return str(v)


def readable(name, root, cfg, groups, cols, X, inst, G):
    """Human-readable value of every feature group for every row."""
    n = X.shape[0]
    out = [[None] * len(groups) for _ in range(n)]
    if name == "diabetes":
        c = pd.read_csv(os.path.join(root, "data", "diabetes_clean_for_demo.csv")).iloc[inst].reset_index(drop=True)
        for j, g in enumerate(groups):
            vals = c[g].tolist()
            if g == "gender_male":
                vals = ["male" if v == 1 else "female" for v in vals]
            elif g in ("change", "diabetesMed", "other_dm_med"):
                vals = ["yes" if v == 1 else "no" for v in vals]
            for i in range(n):
                out[i][j] = fmt(vals[i])
        return out
    df = pd.DataFrame(X, columns=cols)
    for j, g in enumerate(groups):
        members = [c for c in cols if c == g or c.startswith(g + "=") or c.startswith(g + "_")]
        onehot = [c for c in members if "=" in c]
        if onehot:
            lab = df[onehot].to_numpy().argmax(1)
            for i in range(n):
                out[i][j] = onehot[lab[i]].split("=", 1)[1]
            continue
        if name == "sepsis" and f"{g}_n" in cols and f"{g}_last" not in cols:
            cnt = df[f"{g}_n"].to_numpy()
            for i in range(n):
                out[i][j] = "not measured in 24 h" if cnt[i] == 0 else f"{int(cnt[i])} measurements"
            continue
        if name == "sepsis" and f"{g}_n" in cols:
            last, cnt = df[f"{g}_last"].to_numpy(), df[f"{g}_n"].to_numpy()
            for i in range(n):
                out[i][j] = "not measured in 24 h" if cnt[i] == 0 else f"last {fmt(float(last[i]))} ({int(cnt[i])} obs)"
            continue
        mem = [c for c, gi in zip(cols, G) if gi == j]
        if len(mem) > 1:                                # e.g. score_mean / score_min / score_last
            for i in range(n):
                out[i][j] = ", ".join(f"{c[len(g) + 1:]} {fmt(float(df[c].iloc[i]))}" for c in mem)
            continue
        v = df[mem[0]].to_numpy()
        for i in range(n):
            x = float(v[i])
            if name == "sepsis" and g == "Gender":
                out[i][j] = "male" if x == 1 else "female"
            elif name == "oulad" and g == "highest_education" and not np.isnan(x):
                out[i][j] = EDU[int(x)]
            elif name == "oulad" and g == "imd_band" and not np.isnan(x):
                out[i][j] = f"{int(x) * 10}-{int(x) * 10 + 10}%"
            elif name == "oulad" and g == "age_band" and not np.isnan(x):
                out[i][j] = ["under 35", "35-55", "55+"][int(x)]
            elif name == "oulad" and g in ("gender_male", "disability", "submitted_none", "banked_any"):
                out[i][j] = ("male" if x == 1 else "female") if g == "gender_male" else ("yes" if x == 1 else "no")
            else:
                out[i][j] = fmt(x)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="..")
    ap.add_argument("--out", default="../demo/demo_data.json")
    a = ap.parse_args()
    R = lambda *p: os.path.join(a.root, *p)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    payload = {}
    for name, cfg in SETS.items():
        ids, target, split_col = IDS["sepsis_xhosp" if name == "sepsis" else name]
        df = pd.read_csv(R(cfg["data"]), low_memory=False)
        cols = [c for c in df.columns if c not in ids]
        X = df[cols].to_numpy(np.float32)
        y = df[target].to_numpy().astype(int)
        split = df[split_col].to_numpy()
        groups, G = feature_groups(cols)
        model = Model(R(cfg["res"]))
        p_all = pd.read_csv(R(cfg["res"], "predictions.csv"), low_memory=False)["p_LightGBM"].to_numpy()
        r = np.load(R("results", cfg["att"], "attributions.npz"), allow_pickle=True)
        phi, inst, is_abst, v1 = r["phi"], r["inst"], r["is_abst"], r["v1"]
        lp = float(r["logit_pi"])
        Bg = X[r["background_idx"]]
        cal = np.flatnonzero(split == "calib")
        bands = {}
        for al in (0.05, 0.10, 0.20):
            lo, hi = class_thresholds(p_all[cal], y[cal], al)
            bands[f"{al:.2f}"] = [float(logit(lo) - lp), float(logit(hi) - lp)]
        lo0, hi0 = float(r["lo0"]), float(r["hi0"])

        def resolution(x, top):
            rows = np.repeat(x[None, :], len(Bg), 0)
            m = np.isin(G, top)
            rows[:, m] = Bg[:, m]
            pp = model.p(rows)
            return float(((pp < lo0) | (pp > hi0)).mean())

        vals = readable(name, a.root, cfg, groups, cols, X[inst], inst, G)
        cases = []
        for n_, i in enumerate(range(len(inst))):
            row = int(inst[i])
            oA = np.argsort(-phi[i, :, 1]); oP = np.argsort(-np.abs(phi[i, :, 0]))
            wA = wP = None
            if is_abst[i]:
                wA = [round(resolution(X[row], oA[:k]), 3) for k in range(1, K + 1)]
                wP = [round(resolution(X[row], oP[:k]), 3) for k in range(1, K + 1)]
            cases.append({
                "id": row, "y": int(y[row]), "p": round(float(v1[i, 0]), 4),
                "z": round(float(logit(np.clip(v1[i, 0], 1e-9, 1 - 1e-9)) - lp), 4),
                "R": round(float(v1[i, 2]), 3), "abst": bool(is_abst[i]),
                "phiA": [round(float(v), 5) for v in phi[i, :, 1]],
                "phiP": [round(float(v), 5) for v in phi[i, :, 0]],
                "vals": vals[i], "whatA": wA, "whatP": wP,
            })
        # dataset-level context from RO1 / RO3
        cov = pd.read_csv(R("results", "summary_ro1_coverage.csv"))
        cv = cov[(cov.dataset == cfg["ro1"]) & (cov.alpha == 0.10)].set_index("calibration")
        fc = pd.read_csv(R("results", cfg["ev"], "table_faithfulness_curve.csv"), index_col=0)
        imp = pd.read_csv(R("results", cfg["att"], "table_global_importance.csv"), index_col=0)
        payload[name] = {
            **{k: cfg[k] for k in ("label", "task", "pos", "neg", "unit")},
            "groups": groups, "nice": [NICE.get(g, g.replace("_", " ")) for g in groups],
            "bands": bands, "logit_pi": lp, "prevalence": float(1 / (1 + np.exp(-lp))),
            "auc": float(roc_auc_score(y[split == "test"], p_all[split == "test"])),  # unrounded, as in Table 5.1
            "cov_pos_marginal": float(cv.loc["marginal", "coverage_pos"]),
            "cov_pos_class": float(cv.loc["class", "coverage_pos"]),
            "abstain_rate": float(cv.loc["class", "abstain_rate"]),
            "faith": {k: [round(float(v), 3) for v in fc[k].tolist()] for k in fc.columns},
            "global": {"A": imp["A"].round(4).tolist(), "p": imp["p"].round(4).tolist()},
            "cases": cases,
        }
        print(f"{name}: {len(cases)} cases, {len(groups)} groups")
    json.dump(payload, open(a.out, "w"), separators=(",", ":"))
    print(f"wrote {a.out}: {os.path.getsize(a.out) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
