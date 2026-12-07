# -*- coding: utf-8 -*-
"""
Shared building blocks for the P2 experiments: model fitting, post-hoc
probability calibration, split conformal prediction (marginal and
class-conditional) and the metrics reported under RO1.

All three datasets go through the same functions, so that the cross-domain
comparison under RO3 differs only in the data.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def scaler():
    """Median imputation + standardisation, fitted on training data only.
    A no-op imputation for tables without missing values (Diabetes)."""
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())

SEED = 42
ALPHAS = (0.05, 0.10, 0.20)


# ---------------------------------------------------------------- data split
def inner_split(groups, y, frac=0.15, seed=SEED):
    """Grouped hold-out inside the training split. Used for early stopping and
    post-hoc calibration, so the conformal calibration set stays untouched."""
    gss = GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
    tr, va = next(gss.split(np.zeros(len(y)), y, groups))
    return tr, va


# ---------------------------------------------------------------- calibration
def ece(y, p, bins=15):
    """Expected calibration error, equal-width bins on the positive-class probability."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


class Platt:
    """Logistic recalibration on the logit of the raw score. Class weighting
    shifts predicted probabilities upward; this maps them back to frequencies."""

    def fit(self, p, y):
        z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1)).reshape(-1, 1)
        self.lr = LogisticRegression(C=1e6, max_iter=1000).fit(z, y)
        return self

    def __call__(self, p):
        z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1)).reshape(-1, 1)
        return self.lr.predict_proba(z)[:, 1]


# ---------------------------------------------------------------- models
def fit_lr(X, y, groups, Cs=(0.01, 0.1, 1.0)):
    """Class-weighted logistic regression; C chosen by grouped 5-fold CV AUC."""
    best, best_auc = None, -1
    for C in Cs:
        aucs = []
        for tr, va in GroupKFold(5).split(X, y, groups):
            sc = scaler().fit(X[tr])
            m = LogisticRegression(C=C, class_weight="balanced", max_iter=3000)
            m.fit(sc.transform(X[tr]), y[tr])
            aucs.append(roc_auc_score(y[va], m.predict_proba(sc.transform(X[va]))[:, 1]))
        if np.mean(aucs) > best_auc:
            best, best_auc = C, np.mean(aucs)
    sc = scaler().fit(X)
    m = LogisticRegression(C=best, class_weight="balanced", max_iter=3000).fit(sc.transform(X), y)
    predict = lambda Z: m.predict_proba(sc.transform(Z))[:, 1]
    return predict, {"C": best, "cv_auc": round(best_auc, 4)}


def fit_lgbm(X, y, groups, Xva, yva,
             grid=({"num_leaves": 15, "min_child_samples": 100},
                   {"num_leaves": 31, "min_child_samples": 50},
                   {"num_leaves": 63, "min_child_samples": 50})):
    """Class-weighted LightGBM. The tree shape is chosen by grouped 5-fold CV AUC;
    the number of trees by early stopping on the inner validation split."""
    pos_w = (y == 0).sum() / max((y == 1).sum(), 1)
    base = dict(learning_rate=0.03, n_estimators=2000, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.8, reg_lambda=1.0, scale_pos_weight=pos_w,
                random_state=SEED, verbose=-1, n_jobs=2, metric="auc")
    best, best_auc = None, -1
    for g in grid:
        aucs = []
        for tr, va in GroupKFold(5).split(X, y, groups):
            m = lgb.LGBMClassifier(**base, **g)
            m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], eval_metric="auc",
                  callbacks=[lgb.early_stopping(100, verbose=False)])
            aucs.append(roc_auc_score(y[va], m.predict_proba(X[va])[:, 1]))
        if np.mean(aucs) > best_auc:
            best, best_auc = g, np.mean(aucs)
    m = lgb.LGBMClassifier(**base, **best)
    m.fit(X, y, eval_set=[(Xva, yva)], eval_metric="auc",
          callbacks=[lgb.early_stopping(100, verbose=False)])
    predict = lambda Z: m.predict_proba(Z)[:, 1]
    return predict, {**best, "n_trees": int(m.best_iteration_), "cv_auc": round(best_auc, 4)}, m


class MLP(nn.Module):
    """Two hidden layers, ReLU, dropout 0.1 (Section 3.5.3). Dropout is kept so
    that the same network supports Monte Carlo Dropout under RO1."""

    def __init__(self, d, h=(128, 64), p=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h[0]), nn.ReLU(), nn.Dropout(p),
                                 nn.Linear(h[0], h[1]), nn.ReLU(), nn.Dropout(p),
                                 nn.Linear(h[1], 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit_mlp(X, y, Xva, yva, seed=SEED, epochs=60, patience=6, bs=512, lr=1e-3):
    torch.manual_seed(seed); np.random.seed(seed)
    sc = scaler().fit(X)
    Xt = torch.tensor(sc.transform(X), dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    Xv = torch.tensor(sc.transform(Xva), dtype=torch.float32)
    net = MLP(X.shape[1])
    pos_w = torch.tensor((y == 0).sum() / max((y == 1).sum(), 1), dtype=torch.float32)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    g = torch.Generator().manual_seed(seed)
    best, best_state, wait, ep_best = -1, None, 0, 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), bs):
            b = perm[i:i + bs]
            opt.zero_grad(); lossf(net(Xt[b]), yt[b]).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            auc = roc_auc_score(yva, torch.sigmoid(net(Xv)).numpy())
        if auc > best:
            best, wait, ep_best = auc, 0, ep + 1
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(best_state); net.eval()

    def predict(Z):
        with torch.no_grad():
            return torch.sigmoid(net(torch.tensor(sc.transform(Z), dtype=torch.float32))).numpy()
    return predict, {"epochs": ep_best, "val_auc": round(best, 4)}, (net, sc)


def discrimination(y, p):
    return {"AUC": roc_auc_score(y, p), "AUPRC": average_precision_score(y, p),
            "Brier": brier_score_loss(y, p), "ECE": ece(y, p)}


# ---------------------------------------------------------------- conformal
def _qhat(scores, alpha):
    """Split-conformal quantile: the ceil((n+1)(1-alpha))-th smallest score."""
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return np.inf
    return np.sort(scores)[k - 1]


def conformal_thresholds(p_cal, y_cal, alpha, mode):
    """Non-conformity s(x, y) = 1 - p_y(x) (LAC score).
    mode='marginal'  : one threshold from all calibration points.
    mode='class'     : one threshold per class (Sadinle et al., 2019)."""
    s = np.where(y_cal == 1, 1 - p_cal, p_cal)       # 1 - prob of the true label
    if mode == "marginal":
        q = _qhat(s, alpha)
        return {0: q, 1: q}
    return {c: _qhat(s[y_cal == c], alpha) for c in (0, 1)}


def prediction_sets(p, q):
    """Boolean matrix [n, 2]: column c is True if label c is in the set."""
    return np.column_stack([p <= q[0],            # 1 - p_0 = p      <= q0
                            1 - p <= q[1]])       # 1 - p_1 = 1 - p  <= q1


def set_metrics(S, y):
    size = S.sum(1)
    cover = S[np.arange(len(y)), y]
    single = size == 1
    pred = S[:, 1].astype(int)                    # the label of a singleton
    return {
        "coverage": cover.mean(),
        "coverage_neg": cover[y == 0].mean(),
        "coverage_pos": cover[y == 1].mean(),
        "abstain_rate": (size == 2).mean(),       # both labels = ambiguity rejection
        "empty_rate": (size == 0).mean(),         # neither label (reported separately)
        "singleton_rate": single.mean(),
        "avg_set_size": size.mean(),
        "singleton_acc": (pred[single] == y[single]).mean() if single.any() else np.nan,
        "abstain_rate_pos": (size[y == 1] == 2).mean(),
        "abstain_rate_neg": (size[y == 0] == 2).mean(),
    }


def mlp_mc_dropout(net, sc, Z, T=50, seed=SEED):
    """Monte Carlo Dropout: keep dropout active at inference, T stochastic passes.
    Returns the [T, n] matrix of positive-class probabilities."""
    torch.manual_seed(seed)
    net.train()                                    # dropout on
    x = torch.tensor(sc.transform(Z), dtype=torch.float32)
    with torch.no_grad():
        P = torch.stack([torch.sigmoid(net(x)) for _ in range(T)]).numpy()
    net.eval()
    return P


def entropy(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)   # float64: 1-1e-12 rounds to 1 in float32
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


# ---------------------------------------------------------------- conformal p-values
def class_conditional_pvalues(p_cal, y_cal, p):
    """Mondrian (class-conditional) conformal p-values for both labels.
    p_y(x) = (1 + #{calibration points of class y with score >= s(x, y)}) / (n_y + 1),
    with s(x, y) = 1 - P(y | x). Label y is in the set at level alpha iff p_y > alpha,
    so the set is {0,1} iff min(p_0, p_1) > alpha: ranking test cases by
    min(p_0, p_1) reproduces the abstention order of the alpha sweep exactly."""
    out = np.empty((len(p), 2))
    for c in (0, 1):
        sc = np.sort(np.where(c == 1, 1 - p_cal[y_cal == c], p_cal[y_cal == c]))
        st = 1 - p if c == 1 else p
        n_ge = len(sc) - np.searchsorted(sc, st, side="left")
        out[:, c] = (1 + n_ge) / (len(sc) + 1)
    return out


# ---------------------------------------------------------------- selective prediction
def risk_coverage(unc, pred, y, grid=None):
    """Retain the least uncertain cases first. For each coverage level return the
    error rate and the balanced error rate (mean of the two per-class error rates)
    on the retained cases. Balanced error is the primary risk under imbalance:
    plain error rewards a method that keeps only majority-class cases."""
    order = np.argsort(unc, kind="stable")
    err = (pred[order] != y[order]).astype(float)
    pos = (y[order] == 1).astype(float)
    n = len(y)
    k = np.arange(1, n + 1)
    c_err = np.cumsum(err)
    c_pos, c_neg = np.cumsum(pos), k - np.cumsum(pos)
    c_err_pos = np.cumsum(err * pos)
    c_err_neg = c_err - c_err_pos
    with np.errstate(invalid="ignore", divide="ignore"):
        bal = 0.5 * (np.where(c_pos > 0, c_err_pos / c_pos, np.nan)
                     + np.where(c_neg > 0, c_err_neg / c_neg, np.nan))
    cov = k / n
    if grid is None:
        return cov, c_err / k, bal
    idx = np.clip(np.ceil(np.asarray(grid) * n).astype(int) - 1, 0, n - 1)
    return cov[idx], (c_err / k)[idx], bal[idx]


def aurc(unc, pred, y, min_cov=0.1):
    """Area under the risk-coverage curve over coverage [min_cov, 1], for plain
    and balanced error. min_cov avoids the noisy start of the curve."""
    cov, e, b = risk_coverage(unc, pred, y)
    m = cov >= min_cov
    w = 1 / m.sum()
    return float(np.nansum(e[m]) * w), float(np.nansum(b[m]) * w)
