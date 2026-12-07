# -*- coding: utf-8 -*-
"""
RO1 for any of the study datasets.

Part A  Models and conformal coverage
  1. Fit LR, LightGBM and MLP with class weighting (Section 3.5).
  2. Platt recalibration on a grouped inner hold-out of the TRAINING split, so the
     conformal calibration set is never touched.
  3. Split conformal prediction, marginal vs class-conditional, alpha = .05/.10/.20,
     on the fixed split and on 100 random grouped re-splits of calibration + test.

Part B  Uncertainty baselines and selective prediction (Section 3.6.3)
  MSP, predictive entropy, MC Dropout (T = 50) and a 5-member Deep Ensemble are
  compared with conformal prediction. Every method is a pair (decision, uncertainty):
  cases are retained from least to most uncertain, giving a risk-coverage curve.
  For conformal prediction the uncertainty is min(p_0, p_1) of the conformal
  p-values, which reproduces the abstention order of the alpha sweep exactly.

Usage:  python ro1_run.py --dataset diabetes|sepsis|sepsis_xhosp|oulad --data <csv> --out <dir>
"""
import argparse
import json
import os
import pickle
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from common import (ALPHAS, SEED, Platt, aurc, class_conditional_pvalues,
                    conformal_thresholds, discrimination, entropy, fit_lgbm, fit_lr,
                    fit_mlp, inner_split, mlp_mc_dropout, prediction_sets,
                    risk_coverage, set_metrics)

CONFIG = {
    "diabetes": dict(target="readmit_30", group="patient_nbr", split="split",
                     ids=["encounter_id", "patient_nbr", "readmit_30", "split"],
                     label="Diabetes (30-day readmission)"),
    "sepsis": dict(target="SepsisLabel", group="patient_id", split="split",
                   ids=["patient_id", "hospital", "meta_los_hours", "SepsisLabel", "split", "split_xhosp"],
                   label="Sepsis (pooled hospitals)"),
    "sepsis_xhosp": dict(target="SepsisLabel", group="patient_id", split="split_xhosp",
                         ids=["patient_id", "hospital", "meta_los_hours", "SepsisLabel", "split", "split_xhosp"],
                         label="Sepsis (train/calibrate A, test B)"),
    "oulad": dict(target="at_risk", group="id_student", split="split",
                  ids=["id_student", "at_risk", "split"],
                  label="OULAD (fail/withdraw, day 30)"),
}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 200})
COL = {"LR": "#4C72B0", "LightGBM": "#C44E52", "MLP": "#55A868"}
R_RESPLITS = 100
N_ENSEMBLE = 5
T_MC = 50
COV_GRID = (0.2, 0.4, 0.6, 0.8, 1.0)


def marginal_pvalues(p_cal, y_cal, p):
    s_cal = np.sort(np.where(y_cal == 1, 1 - p_cal, p_cal))
    out = np.empty((len(p), 2))
    for c, st in ((0, p), (1, 1 - p)):
        out[:, c] = (1 + len(s_cal) - np.searchsorted(s_cal, st, side="left")) / (len(s_cal) + 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(CONFIG))
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = CONFIG[a.dataset]
    os.makedirs(a.out, exist_ok=True)
    P = lambda f: os.path.join(a.out, f)
    t0 = time.time()

    df = pd.read_csv(a.data, low_memory=False)
    feats = [c for c in df.columns if c not in cfg["ids"]]
    X = df[feats].to_numpy(np.float32)
    y = df[cfg["target"]].to_numpy().astype(int)
    g = df[cfg["group"]].to_numpy()
    tr_all = np.flatnonzero(df[cfg["split"]] == "train")
    cal = np.flatnonzero(df[cfg["split"]] == "calib")
    te = np.flatnonzero(df[cfg["split"]] == "test")
    itr, iva = inner_split(g[tr_all], y[tr_all])
    itr, iva = tr_all[itr], tr_all[iva]
    print(f"[{a.dataset}] {len(feats)} features | inner-train {len(itr)}, inner-val {len(iva)}, "
          f"calib {len(cal)} ({y[cal].sum()} pos), test {len(te)} ({y[te].sum()} pos)")

    # ================================================================ Part A
    models, info = {}, {}
    models["LR"], info["LR"] = fit_lr(X[itr], y[itr], g[itr])
    models["LightGBM"], info["LightGBM"], lgbm = fit_lgbm(X[itr], y[itr], g[itr], X[iva], y[iva])
    models["MLP"], info["MLP"], (net, sc) = fit_mlp(X[itr], y[itr], X[iva], y[iva])
    print("models fitted", {k: v for k, v in info.items()}, f"{time.time() - t0:.0f}s")

    raw, calp, perf = {}, {}, []
    for name, f in models.items():
        p_all = f(X)
        platt = Platt().fit(p_all[iva], y[iva])
        pickle.dump(platt.lr, open(P(f"platt_{name}.pkl"), "wb"))
        raw[name], calp[name] = p_all, platt(p_all)
        for kind, p in [("class-weighted", p_all), ("Platt-recalibrated", calp[name])]:
            perf.append({"model": name, "probabilities": kind,
                         **{k: round(v, 4) for k, v in discrimination(y[te], p[te]).items()}})
    perf = pd.DataFrame(perf)
    perf.to_csv(P("table_model_performance.csv"), index=False)
    print(perf.to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.5), sharey=True)
    bins = np.linspace(0, 1, 11)
    ymax = 0
    for ax, name in zip(axes, models):
        for p, ls, lab in [(raw[name], "--", "class-weighted"), (calp[name], "-", "recalibrated")]:
            pt, yt = p[te], y[te]
            idx = np.clip(np.digitize(pt, bins[1:-1]), 0, 9)
            keep = [b for b in range(10) if (idx == b).sum() > 30]
            mx = [pt[idx == b].mean() for b in keep]; my = [yt[idx == b].mean() for b in keep]
            ymax = max(ymax, max(my))
            ax.plot(mx, my, ls, marker="o", ms=3, color=COL[name], label=lab)
        ax.plot([0, 1], [0, 1], ":", color="grey", lw=0.8)
        ax.set_title(name, fontsize=9); ax.set_xlabel("Mean predicted probability", fontsize=8)
        ax.set_xlim(0, 1)
    axes[0].set_ylim(0, min(1, ymax * 1.2 + 0.05))
    axes[0].set_ylabel("Observed positive rate"); axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle(f"Reliability on the test split - {cfg['label']}", fontsize=9, y=1.03)
    fig.tight_layout(); fig.savefig(P("fig_reliability.png"), bbox_inches="tight"); plt.close(fig)

    rows = []
    for name in models:
        p = calp[name]
        for alpha in ALPHAS:
            for mode in ("marginal", "class"):
                q = conformal_thresholds(p[cal], y[cal], alpha, mode)
                rows.append({"model": name, "alpha": alpha, "target": 1 - alpha, "calibration": mode,
                             "q0": q[0], "q1": q[1], **set_metrics(prediction_sets(p[te], q), y[te])})
    fixed = pd.DataFrame(rows)
    fixed["gap_pos"] = fixed["target"] - fixed["coverage_pos"]
    fixed.round(4).to_csv(P("table_cp_fixed_split.csv"), index=False)

    # re-splits: within the calibration+test pool. For the cross-hospital design the
    # calibration side must stay in hospital A and the test side in hospital B, so
    # each side is resampled within its own pool (bootstrap of patients).
    rng = np.random.default_rng(SEED)
    rep = []
    for r in range(R_RESPLITS):
        if a.dataset == "sepsis_xhosp":
            c_ = rng.choice(cal, len(cal), replace=True)
            t_ = rng.choice(te, len(te), replace=True)
        else:
            pool = np.concatenate([cal, te])
            ga, gb = next(GroupShuffleSplit(1, test_size=0.5, random_state=SEED + r)
                          .split(pool, y[pool], g[pool]))
            c_, t_ = pool[ga], pool[gb]
        for name in models:
            p = calp[name]
            for alpha in ALPHAS:
                for mode in ("marginal", "class"):
                    q = conformal_thresholds(p[c_], y[c_], alpha, mode)
                    rep.append({"rep": r, "model": name, "alpha": alpha, "calibration": mode,
                                **set_metrics(prediction_sets(p[t_], q), y[t_])})
    rep = pd.DataFrame(rep)
    rep.to_csv(P("cp_resplits_raw.csv"), index=False)
    keys = ["coverage", "coverage_neg", "coverage_pos", "abstain_rate", "empty_rate",
            "avg_set_size", "singleton_acc"]
    agg = rep.groupby(["model", "alpha", "calibration"])[keys].agg(["mean", "std"])
    agg.columns = [f"{k}_{s}" for k, s in agg.columns]
    agg = agg.reset_index()
    agg["target"] = 1 - agg["alpha"]
    agg["gap_pos_mean"] = agg["target"] - agg["coverage_pos_mean"]
    agg.round(4).to_csv(P("table_cp_resplits.csv"), index=False)
    fmt = lambda k: agg[f"{k}_mean"].map("{:.3f}".format) + " (" + agg[f"{k}_std"].map("{:.3f}".format) + ")"
    rep_tab = agg[["model", "alpha", "calibration"]].copy()
    for k in ["coverage", "coverage_neg", "coverage_pos", "abstain_rate", "empty_rate", "singleton_acc"]:
        rep_tab[k] = fmt(k)
    rep_tab.to_csv(P("table_ro1_report.csv"), index=False)
    print(rep_tab[rep_tab.model == "LightGBM"].to_string(index=False))

    # coverage figure
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.9), sharey=True)
    xs = np.arange(len(ALPHAS))
    for ax, name in zip(axes, models):
        s = agg[agg.model == name]
        for mode, mk, off in [("marginal", "o", -0.12), ("class", "s", 0.12)]:
            t = s[s.calibration == mode].sort_values("alpha")
            lab = "marginal" if mode == "marginal" else "class-conditional"
            ax.errorbar(xs + off - 0.05, t.coverage_pos_mean, yerr=t.coverage_pos_std, fmt=mk, color="#C44E52",
                        mfc="#C44E52" if mode == "class" else "white", ms=5, capsize=2, label=f"positive, {lab}")
            ax.errorbar(xs + off + 0.05, t.coverage_neg_mean, yerr=t.coverage_neg_std, fmt=mk, color="#4C72B0",
                        mfc="#4C72B0" if mode == "class" else "white", ms=5, capsize=2, label=f"negative, {lab}")
        for i, al in enumerate(ALPHAS):
            ax.hlines(1 - al, i - 0.3, i + 0.3, color="black", lw=1, ls="--")
        t = s[s.calibration == "marginal"].sort_values("alpha")
        for i, v in enumerate(t.coverage_pos_mean):
            ax.annotate(f"{v:.2f}", (i - 0.17, v), textcoords="offset points", xytext=(-20, -3),
                        fontsize=6.5, color="#C44E52")
        ax.set_xticks(xs); ax.set_xticklabels([f"{1 - al:.0%}" for al in ALPHAS])
        ax.set_xlabel("Target coverage (1 − α)"); ax.set_title(name, fontsize=9)
    axes[0].set_ylabel("Empirical coverage within class"); axes[0].set_ylim(-0.05, 1.08)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=6.8, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(f"Class-wise coverage, marginal vs class-conditional - {cfg['label']}\n"
                 "(mean ± SD over 100 re-splits; dashed = target)", fontsize=8.5, y=1.06)
    fig.tight_layout(); fig.savefig(P("fig_ro1_coverage.png"), bbox_inches="tight"); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6), sharey=True)
    for ax, name in zip(axes, models):
        s = agg[agg.model == name]
        labels, sing, both, emp = [], [], [], []
        for al in ALPHAS:
            for mode in ("marginal", "class"):
                t = s[(s.alpha == al) & (s.calibration == mode)].iloc[0]
                labels.append(f"{1 - al:.0%}\n{'marg' if mode == 'marginal' else 'class'}")
                both.append(t.abstain_rate_mean); emp.append(t.empty_rate_mean)
                sing.append(1 - t.abstain_rate_mean - t.empty_rate_mean)
        xx = np.arange(len(labels))
        ax.bar(xx, sing, color="#8DA0CB", label="singleton (commit)")
        ax.bar(xx, both, bottom=sing, color="#FC8D62", label="{0,1} (abstain)")
        ax.bar(xx, emp, bottom=np.array(sing) + np.array(both), color="#B3B3B3", label="empty")
        ax.set_xticks(xx); ax.set_xticklabels(labels, fontsize=6.5); ax.set_title(name, fontsize=9)
    axes[0].set_ylabel("Share of test cases")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"Prediction-set composition - {cfg['label']}", fontsize=9, y=1.02)
    fig.tight_layout(); fig.savefig(P("fig_ro1_sets.png"), bbox_inches="tight"); plt.close(fig)

    # ================================================================ Part B
    # MC Dropout on the fitted MLP
    Pmc = mlp_mc_dropout(net, sc, X[te], T=T_MC)
    # Deep Ensemble: N independently initialised MLPs (seeds 0..N-1)
    Pde = []
    for k in range(N_ENSEMBLE):
        f_k, _, _ = fit_mlp(X[itr], y[itr], X[iva], y[iva], seed=k)
        Pde.append(f_k(X[te]))
    Pde = np.array(Pde)
    print(f"MC Dropout + Deep Ensemble done {time.time() - t0:.0f}s")

    yt = y[te]
    methods = {}
    for name in ("LightGBM", "MLP"):
        pr = raw[name][te]                        # class-weighted: threshold 0.5 is the balanced decision
        methods[f"MSP ({name})"] = (pr >= 0.5, 1 - np.maximum(pr, 1 - pr))
        methods[f"Entropy ({name})"] = (pr >= 0.5, entropy(pr))
    pm = Pmc.mean(0)
    methods["MC Dropout (MLP)"] = (pm >= 0.5, entropy(pm))
    methods["MC Dropout MI (MLP)"] = (pm >= 0.5, entropy(pm) - entropy(Pmc).mean(0))
    pe = Pde.mean(0)
    methods["Deep Ensemble (MLP x5)"] = (pe >= 0.5, entropy(pe))
    methods["Deep Ensemble MI (MLP x5)"] = (pe >= 0.5, entropy(pe) - entropy(Pde).mean(0))
    for name in ("LightGBM", "MLP"):
        pc = calp[name]
        for lab, fn in [("class-cond.", class_conditional_pvalues), ("marginal", marginal_pvalues)]:
            pv = fn(pc[cal], y[cal], pc[te])
            methods[f"Conformal {lab} ({name})"] = (pv.argmax(1), pv.min(1))
    methods["Random"] = (raw["LightGBM"][te] >= 0.5, np.random.default_rng(SEED).random(len(te)))

    for m, (pred, unc) in methods.items():
        bad = int(np.isnan(np.asarray(unc, dtype=float)).sum())
        if bad:
            print(f"WARNING {m}: {bad} NaN uncertainty values")
    res, curves = [], {}
    for m, (pred, unc) in methods.items():
        pred = np.asarray(pred).astype(int)
        err = pred != yt
        e_aurc, b_aurc = aurc(unc, pred, yt)
        _, e_g, b_g = risk_coverage(unc, pred, yt, COV_GRID)
        row = {"method": m, "AURC_error": e_aurc, "AURC_balanced": b_aurc,
               "error_AUROC": roc_auc_score(err, unc) if 0 < err.mean() < 1 else np.nan,
               "unc_correct": unc[~err].mean(), "unc_wrong": unc[err].mean()}
        for c, e_, b_ in zip(COV_GRID, e_g, b_g):
            row[f"bal_err@{int(c * 100)}"] = b_
            row[f"err@{int(c * 100)}"] = e_
        res.append(row)
        curves[m] = risk_coverage(unc, pred, yt)
    res = pd.DataFrame(res)
    res.round(4).to_csv(P("table_uq_baselines.csv"), index=False)
    print(res[["method", "AURC_balanced", "AURC_error", "error_AUROC", "bal_err@40", "bal_err@100"]]
          .round(4).to_string(index=False))

    show = [("MSP (MLP)", "#8C8C8C", "-"), ("MC Dropout (MLP)", "#55A868", "-"),
            ("Deep Ensemble (MLP x5)", "#8172B2", "-"), ("Conformal class-cond. (MLP)", "#C44E52", "-"),
            ("Conformal marginal (MLP)", "#C44E52", ":"), ("MSP (LightGBM)", "#8C8C8C", "--"),
            ("Conformal class-cond. (LightGBM)", "#DD8452", "--"), ("Random", "black", ":")]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), sharex=True)
    for m, c, ls in show:
        cov, e, b = curves[m]
        st = int(0.05 * len(cov))
        axes[0].plot(cov[st:], b[st:], ls, color=c, lw=1.2, label=m)
        axes[1].plot(cov[st:], e[st:], ls, color=c, lw=1.2)
    axes[0].set_ylabel("Balanced error on retained cases"); axes[1].set_ylabel("Error on retained cases")
    for ax in axes:
        ax.set_xlabel("Coverage (share of cases retained)")
    axes[0].set_title("(a) balanced error (primary)", fontsize=8.5)
    axes[1].set_title("(b) plain error", fontsize=8.5)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=6.5,
               frameon=False, bbox_to_anchor=(0.5, -0.16))
    fig.suptitle(f"Risk-coverage curves - {cfg['label']}", fontsize=9, y=1.02)
    fig.tight_layout(); fig.savefig(P("fig_risk_coverage.png"), bbox_inches="tight"); plt.close(fig)

    # ================================================================ save
    out = df[[c for c in cfg["ids"] if c in df.columns]].copy()
    for name in models:
        out[f"p_raw_{name}"] = raw[name]; out[f"p_{name}"] = calp[name]
    out["inner"] = ""
    out.loc[itr, "inner"] = "inner_train"; out.loc[iva, "inner"] = "inner_val"
    out.to_csv(P("predictions.csv"), index=False)
    lgbm.booster_.save_model(P("lightgbm.txt"))
    torch.save(net.state_dict(), P("mlp_state.pt"))
    pickle.dump(sc, open(P("mlp_scaler.pkl"), "wb"))
    json.dump({"dataset": a.dataset, "features": feats, "model_info": info,
               "n": {"inner_train": len(itr), "inner_val": len(iva), "calib": len(cal), "test": len(te),
                     "calib_pos": int(y[cal].sum()), "test_pos": int(y[te].sum())},
               "runtime_s": round(time.time() - t0)}, open(P("run_info.json"), "w"), indent=1, default=str)
    print(f"[{a.dataset}] done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
