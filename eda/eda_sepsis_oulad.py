# -*- coding: utf-8 -*-
"""
Exploratory analysis of the secondary (sepsis) and educational (OULAD) datasets, and
the cross-dataset comparison of Chapter 4.

Regenerates, from the analysis tables of Sections 3.3.2 and 3.3.3:
    fig_sepsis_label_shift.png      Figure 4.7  cohort size and prevalence by hospital
    fig_sepsis_documentation.png    Figure 4.8  laboratory documentation rates (a) and
                                                hospital-separating AUC of every feature (b)
    fig_oulad_cutoff.png            Figure 4.9  effect of the prediction cut-off (days 20/30/60)
    table_sepsis_divergence.csv     Table 4.3   documentation divergence for five laboratory values
    table_dataset_comparison.csv    Table 4.4   properties of the three datasets
    eda_secondary_summary.json      every number quoted in Sections 4.2 to 4.4

Definitions
-----------
* A laboratory value is "absent" for a patient when it has no observation in the first
  24 hours (its *_mean summary is missing).
* Table 4.3 "AUC for hospital": AUC of the attribute's missing rate for separating
  hospital A from hospital B, reported as max(AUC, 1 - AUC).
* Figure 4.8(b): the same separation AUC for each of the 201 features that enter the
  model, built as in experiments/code/prep_sepsis.py (Section 3.3.2): the 17 summaries
  that are more than 80 per cent missing are removed and Unit1/Unit2 are recoded into
  the three indicators icu_unit=MICU/SICU/Unknown. The AUC is computed on the patients
  for whom the feature is observed.
* "Strongest univariate AUC": the largest max(AUC, 1 - AUC) of a single numerical
  feature for the outcome. For Diabetes it is taken over the eight counts of Table 4.2,
  for sepsis over all numerical features (observed values) and for OULAD over all
  numerical features of the day-30 table.
* Figure 4.9(b) draws the strongest univariate AUC on Diabetes as a dashed reference line.

Usage
-----
    python eda_sepsis_oulad.py --sepsis sepsis_t24.csv --oulad-dir <folder with oulad_cut20/30/60.csv>
                               --diabetes diabetes_clean.csv --out .
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "figure.dpi": 200,
})
C_A, C_B, C_BAR, C_HIST = "#4C72B0", "#C44E52", "#6E7B8B", "#55A868"

SEPSIS_META = ["patient_id", "hospital", "SepsisLabel", "meta_los_hours"]
LABS_FIG = ["HCO3", "Chloride", "BaseExcess", "TroponinI", "Lactate", "FiO2", "WBC", "Glucose"]
LABS_TABLE = ["HCO3", "Chloride", "BaseExcess", "TroponinI", "Lactate"]
DIABETES_COUNTS = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
                   "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
OULAD_TARGET, OULAD_IDS = "at_risk", ["id_student"]
MISSING_LIMIT = 0.80          # Section 3.3.2: summaries above this share are not model features


def sym_auc(y, x):
    """max(AUC, 1 - AUC) on the rows where x is observed; None if undefined."""
    m = x.notna()
    if m.sum() == 0 or pd.Series(y)[m].nunique() < 2:
        return None
    a = roc_auc_score(np.asarray(y)[m.values], x[m])
    return float(max(a, 1 - a))


def strongest(df, y, cols):
    best = max(((sym_auc(y, df[c]), c) for c in cols if df[c].dtype != object),
               key=lambda t: -1 if t[0] is None else t[0])
    return round(best[0], 3), best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sepsis", default="sepsis_t24.csv")
    ap.add_argument("--oulad-dir", default=".")
    ap.add_argument("--diabetes", default="diabetes_clean.csv")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    P = lambda f: os.path.join(a.out, f)
    res = {}

    # ------------------------------------------------------------------ sepsis
    s = pd.read_csv(a.sepsis)
    y = s["SepsisLabel"]
    hb = (s["hospital"] == "B").astype(int)
    by_h = s.groupby("hospital")["SepsisLabel"].agg(["size", "mean"])
    res["sepsis"] = {
        "patients": int(len(s)), "positive_pct": round(100 * y.mean(), 2),
        "imbalance": round((1 - y.mean()) / y.mean(), 1),
        "hospital": {h: {"patients": int(r["size"]), "positive_pct": round(100 * r["mean"], 2)}
                     for h, r in by_h.iterrows()},
    }

    # Figure 4.7
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.6))
    ax = axes[0]
    b = ax.bar(["System A", "System B"], by_h["size"].values, color=C_BAR, width=0.5)
    ax.bar_label(b, labels=[f"{v:,}" for v in by_h["size"].values], fontsize=8, padding=2)
    ax.set_ylim(0, by_h["size"].max() * 1.2); ax.set_ylabel("Patients")
    ax.set_title("(a) Cohort size", fontsize=9)
    ax = axes[1]
    b = ax.bar(["System A", "System B"], 100 * by_h["mean"].values, color=[C_B, C_A], width=0.5)
    ax.bar_label(b, labels=[f"{100 * v:.2f}%" for v in by_h["mean"].values], fontsize=8, padding=2)
    ax.axhline(100 * y.mean(), color="black", ls="--", lw=1)
    ax.set_ylim(0, 100 * by_h["mean"].max() * 1.25); ax.set_ylabel("Sepsis within the stay (%)")
    ax.set_title("(b) Outcome prevalence differs by system", fontsize=9)
    fig.suptitle("Label shift between the two hospital systems", fontsize=9, y=1.02)
    fig.tight_layout(); fig.savefig(P("fig_sepsis_label_shift.png"), bbox_inches="tight"); plt.close(fig)

    # documentation rates and Table 4.3
    def absent(v, h):
        return 100 * s.loc[s["hospital"] == h, f"{v}_mean"].isna().mean()
    rows = []
    for v in LABS_TABLE:
        pa, pb = absent(v, "A"), absent(v, "B")
        rows.append({"Attribute": v, "Absent, hospital A (%)": round(pa, 1),
                     "Absent, hospital B (%)": round(pb, 1), "Difference (pp)": round(abs(pb - pa), 1),
                     "AUC for hospital": round(sym_auc(hb, s[f"{v}_missing_rate"]), 3)})
    t43 = pd.DataFrame(rows)
    t43.to_csv(P("table_sepsis_divergence.csv"), index=False)
    res["sepsis"]["table_4_3"] = rows

    # hospital-separating AUC over the model features
    feats = [c for c in s.columns if c not in SEPSIS_META and s[c].dtype != object]
    dropped = [c for c in feats if s[c].isna().mean() > MISSING_LIMIT]
    m = s[[c for c in feats if c not in dropped and c not in ("Unit1", "Unit2")]].copy()
    unit = np.select([s.Unit1 == 1, s.Unit2 == 1], ["MICU", "SICU"], "Unknown")
    for u in ["MICU", "SICU", "Unknown"]:
        m[f"icu_unit={u}"] = (unit == u).astype(np.uint8)
    assert m.shape[1] == 201, m.shape          # "201 features", Section 3.3.2
    aucs = pd.Series({c: sym_auc(hb, m[c]) for c in m.columns}).dropna()
    res["sepsis"]["hospital_auc"] = {
        "features": int(len(aucs)), "dropped_over_80pct_missing": len(dropped),
        "above_0_70": int((aucs > 0.70).sum()), "top5": aucs.sort_values(ascending=False).head(5).round(3).to_dict()}

    # Figure 4.8
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.9), gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axes[0]
    x = np.arange(len(LABS_FIG)); w = 0.4
    ax.bar(x - w / 2, [absent(v, "A") for v in LABS_FIG], w, color=C_A, label="System A")
    ax.bar(x + w / 2, [absent(v, "B") for v in LABS_FIG], w, color=C_B, label="System B")
    ax.set_xticks(x); ax.set_xticklabels(LABS_FIG, rotation=35, ha="right", fontsize=7.5)
    ax.set_ylim(0, 112); ax.set_ylabel("Not recorded in 24 h (%)")
    ax.legend(fontsize=7.5, frameon=False, ncol=2, loc="upper right")
    ax.set_title("(a) Laboratory documentation by system", fontsize=9)
    ax = axes[1]
    ax.hist(aucs.values, bins=np.arange(0.5, 1.0001, 0.025), color=C_HIST, edgecolor="white")
    ax.axvline(0.5, color="black", lw=1)
    ax.text(0.97, 0.92, f"{int((aucs > 0.70).sum())} features above 0.70", transform=ax.transAxes,
            ha="right", fontsize=7.5)
    ax.set_xlabel("AUC for separating system A from B"); ax.set_ylabel("Features")
    ax.set_title(f"(b) Distribution across the {len(aucs)} model features", fontsize=9)
    fig.suptitle("Covariate shift: the hospital system is recoverable from the features", fontsize=9, y=1.02)
    fig.tight_layout(); fig.savefig(P("fig_sepsis_documentation.png"), bbox_inches="tight"); plt.close(fig)

    sep_auc, sep_feat = strongest(s, y, feats)
    res["sepsis"]["strongest_univariate_auc"] = {"auc": sep_auc, "feature": sep_feat}

    # ------------------------------------------------------------------ OULAD
    cut = {}
    for day in (20, 30, 60):
        o = pd.read_csv(os.path.join(a.oulad_dir, f"oulad_cut{day}.csv"))
        yo = o[OULAD_TARGET]
        num = [c for c in o.select_dtypes("number").columns if c not in [OULAD_TARGET] + OULAD_IDS]
        auc, feat = strongest(o, yo, num)
        cut[day] = {"records": int(len(o)), "at_risk_pct": round(100 * yo.mean(), 2),
                    "at_risk_raw": float(100 * yo.mean()),        # unrounded, for the figure label
                    "imbalance": round((1 - yo.mean()) / yo.mean(), 1),
                    "strongest_univariate_auc": auc, "feature": feat,
                    "no_assessment_pct": round(100 * o["submitted_none"].mean(), 1)}
    res["oulad"] = cut

    # ------------------------------------------------------------------ Diabetes reference
    d = pd.read_csv(a.diabetes, low_memory=False)
    yd = d["readmit_30"]
    d_auc, d_feat = strongest(d, yd, DIABETES_COUNTS)
    res["diabetes"] = {"records": int(len(d)), "positive_pct": round(100 * yd.mean(), 2),
                       "imbalance": round((1 - yd.mean()) / yd.mean(), 1),
                       "strongest_univariate_auc": d_auc, "feature": d_feat}

    # Figure 4.9
    days = [20, 30, 60]; lab = [f"Day {d_}" for d_ in days]
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.6))
    ax = axes[0]
    b = ax.bar(lab, [cut[d_]["records"] for d_ in days], color=C_BAR, width=0.6)
    ax.bar_label(b, labels=[f"{cut[d_]['records']:,}" for d_ in days], fontsize=7.5, padding=2)
    ax.set_ylim(0, 36000); ax.set_ylabel("Records retained")
    ax2 = ax.twinx()
    rates = [cut[d_]["at_risk_raw"] for d_ in days]   # format once, avoid double rounding
    ax2.plot(lab, rates, color=C_B, marker="o")
    for i, r in enumerate(rates):
        ax2.annotate(f"{r:.1f}%", (i, r), textcoords="offset points", xytext=(0, -12), ha="center",
                     fontsize=7, color=C_B)
    ax2.set_ylim(30, 52); ax2.set_ylabel("At-risk rate (%)", color=C_B)
    ax2.tick_params(axis="y", colors=C_B); ax2.grid(False); ax2.spines["right"].set_visible(True)
    ax.set_title("(a) Cohort size and class balance", fontsize=9)
    ax = axes[1]
    b = ax.bar(lab, [cut[d_]["strongest_univariate_auc"] for d_ in days], color=C_A, width=0.6)
    ax.bar_label(b, labels=[f"{cut[d_]['strongest_univariate_auc']:.3f}" for d_ in days], fontsize=7.5, padding=2)
    ax.axhline(d_auc, color=C_B, ls="--", lw=1)
    ax.set_ylim(0.5, 0.8); ax.set_ylabel("Best univariate AUC")
    ax.set_title("(b) Strongest single-feature signal", fontsize=9)
    ax = axes[2]
    b = ax.bar(lab, [cut[d_]["no_assessment_pct"] for d_ in days], color=C_BAR, width=0.6)
    ax.bar_label(b, labels=[f"{cut[d_]['no_assessment_pct']:.1f}%" for d_ in days], fontsize=7.5, padding=2)
    ax.set_ylim(0, 72); ax.set_ylabel("No assessment submitted (%)")
    ax.set_title("(c) Availability of grade evidence", fontsize=9)
    fig.suptitle("Effect of the prediction cut-off on the educational dataset", fontsize=9, y=1.03)
    fig.tight_layout(); fig.savefig(P("fig_oulad_cutoff.png"), bbox_inches="tight"); plt.close(fig)

    # ------------------------------------------------------------------ Table 4.4
    t44 = pd.DataFrame({
        "Property": ["Records", "Positive class (%)", "Imbalance ratio", "Strongest univariate AUC",
                     "Distribution shift"],
        "Diabetes": [f"{res['diabetes']['records']:,}", f"{res['diabetes']['positive_pct']:.2f}",
                     f"{res['diabetes']['imbalance']:.1f}:1", f"{d_auc:.3f}", "Not examined"],
        "Sepsis": [f"{res['sepsis']['patients']:,}", f"{res['sepsis']['positive_pct']:.2f}",
                   f"{res['sepsis']['imbalance']:.1f}:1", f"{sep_auc:.3f}", "Two hospital systems"],
        "Educational (day 30)": [f"{cut[30]['records']:,}", f"{cut[30]['at_risk_pct']:.2f}",
                                 f"{cut[30]['imbalance']:.1f}:1", f"{cut[30]['strongest_univariate_auc']:.3f}",
                                 "Not examined"],
        "Bearing on study": ["Calibration set size", "Coverage gap (RQ1)", "Graded series",
                             "Ambiguous region (RQ2)", "Stability (RQ3)"],
    })
    t44.to_csv(P("table_dataset_comparison.csv"), index=False)

    json.dump(res, open(P("eda_secondary_summary.json"), "w"), indent=1, default=str)
    print(json.dumps(res, indent=1, default=str))
    print(t43.to_string(index=False)); print(t44.to_string(index=False))


if __name__ == "__main__":
    main()
