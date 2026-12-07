# -*- coding: utf-8 -*-
"""
Exploratory analysis of the CLEANED Diabetes 130-US Hospitals table.

Replaces the P1 EDA, which was computed on the raw 101,766 encounters while the
text reported the 99,343-encounter working set, and which treated the "None"
code of max_glu_serum / A1Cresult ("test not performed") as missing.

Usage
-----
    python eda_diabetes_clean.py --clean diabetes_clean.csv --raw diabetic_data.csv --out .
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.metrics import roc_auc_score

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "figure.dpi": 200,
})
C_NEG, C_POS, C_BAR, C_NM = "#4C72B0", "#C44E52", "#6E7B8B", "#DD8452"

NUM = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
       "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
CAT = ["race", "gender_male", "age", "admission_type", "discharge_disposition",
       "admission_source", "medical_specialty", "diag_1", "diag_2", "diag_3",
       "max_glu_serum", "A1Cresult", "metformin", "repaglinide", "glimepiride",
       "glipizide", "glyburide", "pioglitazone", "rosiglitazone", "insulin",
       "other_dm_med", "change", "diabetesMed"]


def cramers_v(x, y):
    t = pd.crosstab(x, y)
    chi2 = chi2_contingency(t, correction=False)[0]
    n = t.values.sum()
    return float(np.sqrt(chi2 / (n * (min(t.shape) - 1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", default="diabetes_clean.csv")
    ap.add_argument("--raw", default="diabetic_data.csv")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    P = lambda f: os.path.join(a.out, f)

    df = pd.read_csv(a.clean)
    raw = pd.read_csv(a.raw, na_values=["?"], keep_default_na=False, low_memory=False)
    y = df["readmit_30"]
    res = {"n": len(df), "patients": int(df.patient_nbr.nunique()),
           "pos": int(y.sum()), "pos_rate": round(float(y.mean()) * 100, 2),
           "imbalance": round(float((1 - y).sum() / y.sum()), 2)}

    # ---- Table 1: descriptive statistics
    d = df[NUM].describe(percentiles=[.25, .5, .75]).T
    d["skew"] = df[NUM].skew()
    tab1 = d[["mean", "std", "50%", "25%", "75%", "min", "max", "skew"]].round(2)
    tab1.to_csv(P("table_descriptive.csv"))

    # ---- Fig 1: target before / after recoding (cleaned population)
    lvl = raw.set_index("encounter_id").loc[df.encounter_id, "readmitted"].values
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.6))
    vc = pd.Series(lvl).value_counts().reindex(["NO", ">30", "<30"])
    b = axes[0].bar(["No\nreadmission", "Readmitted\n>30 days", "Readmitted\n<30 days"],
                    vc.values, color=[C_BAR, C_BAR, C_POS], width=0.6)
    axes[0].bar_label(b, labels=[f"{v:,}" for v in vc.values], fontsize=8, padding=2)
    axes[0].set_ylabel("Encounters"); axes[0].set_title("(a) Original three-level outcome", fontsize=9)
    axes[0].tick_params(axis="x", labelsize=7); axes[0].set_ylim(0, vc.max() * 1.18)
    vals = [int((1 - y).sum()), int(y.sum())]
    b = axes[1].bar(["Negative\n(no early readmission)", "Positive\n(readmission <30d)"], vals,
                    color=[C_NEG, C_POS], width=0.5)
    axes[1].bar_label(b, labels=[f"{v:,}\n({v / len(y) * 100:.2f}%)" for v in vals], fontsize=8, padding=2)
    axes[1].set_ylabel("Encounters"); axes[1].set_title("(b) Binary target used in this study", fontsize=9)
    axes[1].tick_params(axis="x", labelsize=7.5); axes[1].set_ylim(0, max(vals) * 1.25)
    fig.tight_layout(); fig.savefig(P("fig_class.png"), bbox_inches="tight"); plt.close(fig)
    res["three_level"] = vc.to_dict()

    # ---- Fig 2: missing vs not-measured (raw attributes, cleaned population)
    r = raw[raw.encounter_id.isin(df.encounter_id)]
    miss = r.isna().mean() * 100
    nm = pd.Series({c: (r[c] == "None").mean() * 100 for c in ["max_glu_serum", "A1Cresult"]})
    rows = pd.DataFrame({"missing": miss, "not_measured": 0.0})
    rows.loc[nm.index, "not_measured"] = nm
    rows = rows[(rows.missing > 0) | (rows.not_measured > 0)]
    rows = rows.assign(tot=rows.sum(axis=1)).sort_values("tot", ascending=False)
    rows.round(2).to_csv(P("table_missing.csv"))
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    yy = np.arange(len(rows))
    ax.barh(yy, rows.missing, color=[C_POS if v > 35 else C_BAR for v in rows.missing], height=0.62,
            label='Missing ("?")')
    ax.barh(yy, rows.not_measured, left=rows.missing, color=C_NM, height=0.62,
            label='Test not performed ("None") - kept as category')
    for i, (m_, n_) in enumerate(zip(rows.missing, rows.not_measured)):
        ax.text(m_ + n_ + 1, i, f"{m_ + n_:.2f}%", va="center", fontsize=7.5)
    ax.set_yticks(yy); ax.set_yticklabels(rows.index, fontsize=8); ax.invert_yaxis()
    ax.set_xlim(0, 112); ax.set_xlabel("Share of encounters (%)")
    ax.legend(fontsize=7, loc="lower right", frameon=False)
    ax.set_title("Missing values versus tests not performed", fontsize=9)
    fig.tight_layout(); fig.savefig(P("fig_missing.png"), bbox_inches="tight"); plt.close(fig)

    # ---- Fig 3: numeric distributions
    fig, axes = plt.subplots(2, 4, figsize=(6.3, 3.2))
    for ax, c in zip(axes.ravel(), NUM):
        v = df[c]
        ax.hist(v.clip(upper=v.quantile(0.995)), bins=25, color=C_NEG, alpha=0.85,
                edgecolor="white", linewidth=0.3)
        ax.set_title(f"{c}\n(skew {v.skew():.2f})", fontsize=7); ax.tick_params(labelsize=6.5)
        ax.set_yticks([])
    fig.suptitle("Univariate distributions of the numerical attributes", fontsize=9, y=1.02)
    fig.tight_layout(); fig.savefig(P("fig_numeric.png"), bbox_inches="tight"); plt.close(fig)

    # ---- Fig 4: readmission rate across categorical levels
    base = y.mean() * 100
    show = [("age", "Age (midpoint)"), ("A1Cresult", "HbA1c result"),
            ("insulin", "Insulin"), ("discharge_disposition", "Discharge disposition")]
    fig, axes = plt.subplots(1, 4, figsize=(6.3, 2.7), sharey=True)
    for ax, (c, t) in zip(axes, show):
        g = df.groupby(c).readmit_30.agg(["mean", "size"])
        if c != "age":
            g = g.sort_values("size", ascending=False)
        ax.bar(range(len(g)), g["mean"] * 100, color=C_NEG, width=0.65)
        ax.axhline(base, ls="--", color=C_POS, lw=1)
        ax.set_xticks(range(len(g)))
        ax.set_xticklabels([str(i) for i in g.index], rotation=60, ha="right", fontsize=6.5)
        ax.set_title(t, fontsize=8)
    axes[0].set_ylabel("Readmitted <30 days (%)")
    fig.suptitle(f"Early-readmission rate by level (dashed = overall {base:.2f}%)", fontsize=9, y=1.02)
    fig.tight_layout(); fig.savefig(P("fig_cat_rates.png"), bbox_inches="tight"); plt.close(fig)

    # ---- Table 2 + Fig 5: class-conditional separation
    sep = []
    for c in NUM:
        p_, n_ = df.loc[y == 1, c], df.loc[y == 0, c]
        sp = np.sqrt(((p_.var(ddof=1) * (len(p_) - 1)) + (n_.var(ddof=1) * (len(n_) - 1)))
                     / (len(p_) + len(n_) - 2))
        sep.append([c, p_.mean(), n_.mean(), (p_.mean() - n_.mean()) / sp, roc_auc_score(y, df[c])])
    sep = pd.DataFrame(sep, columns=["attribute", "mean_pos", "mean_neg", "cohen_d", "auc"]) \
        .sort_values("auc", ascending=False).round(3)
    sep.to_csv(P("table_separation.csv"), index=False)
    four = sep.attribute.head(4).tolist()
    fig, axes = plt.subplots(1, 4, figsize=(6.3, 2.4))
    for ax, c in zip(axes, four):
        hi = df[c].quantile(0.99)
        bins = np.arange(0, hi + 2) - 0.5 if hi < 30 else 25
        for lab, col, nm_ in [(0, C_NEG, "Negative"), (1, C_POS, "Positive")]:
            ax.hist(df.loc[y == lab, c].clip(upper=hi), bins=bins, density=True, alpha=0.55,
                    color=col, label=nm_)
        a_ = sep.set_index("attribute").loc[c, "auc"]
        ax.set_title(f"{c}\nAUC = {a_:.3f}", fontsize=7.5); ax.tick_params(labelsize=6.5)
        ax.set_yticks([])
    axes[0].legend(fontsize=6.5, frameon=False)
    fig.suptitle("Class-conditional distributions of the four most separating attributes", fontsize=9, y=1.05)
    fig.tight_layout(); fig.savefig(P("fig_overlap.png"), bbox_inches="tight"); plt.close(fig)

    # ---- Fig 6: Spearman correlation
    corr = df[NUM].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(NUM))); ax.set_xticklabels(NUM, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(NUM))); ax.set_yticklabels(NUM, fontsize=7); ax.grid(False)
    for i in range(len(NUM)):
        for j in range(len(NUM)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if abs(corr.iloc[i, j]) > 0.6 else "black")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    ax.set_title("Spearman correlation among the numerical attributes", fontsize=9)
    fig.tight_layout(); fig.savefig(P("fig_corr.png"), bbox_inches="tight"); plt.close(fig)
    off = corr.where(~np.eye(len(NUM), dtype=bool)).abs().stack()
    res["max_spearman"] = {"pair": list(off.idxmax()), "rho": round(float(off.max()), 3)}

    # ---- Table 3: Cramer's V
    cv = pd.Series({c: cramers_v(df[c], y) for c in CAT}).sort_values(ascending=False).round(3)
    cv.rename("cramers_v").to_csv(P("table_cramers_v.csv"))

    res["strongest_auc"] = sep.iloc[0][["attribute", "auc", "cohen_d"]].to_dict()
    res["cramers_v_top5"] = cv.head(5).to_dict()
    json.dump(res, open(P("eda_summary.json"), "w"), indent=1, default=str)
    print(json.dumps(res, indent=1, default=str))
    print("\n", tab1.to_string(), "\n\n", sep.to_string(index=False), "\n\n", cv.head(10).to_string())
    print("\n", rows.round(2).to_string())


if __name__ == "__main__":
    main()
