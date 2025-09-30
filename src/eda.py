from __future__ import annotations
import os
from typing import List, Dict
import numpy as np
import pandas as pd

def _iqr_outlier_share(s: pd.Series) -> float:
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0: return 0.0
    lo, hi = q1 - 1.5*iqr, q3 + 1.5*iqr
    return ((s < lo) | (s > hi)).mean()

def _psi_from_quantiles(train_vals: np.ndarray, test_vals: np.ndarray, buckets: int = 10) -> float:
    train_vals, test_vals = np.asarray(train_vals), np.asarray(test_vals)
    if np.nanstd(train_vals) == 0: return 0.0
    qs = np.linspace(0, 1, buckets + 1)
    cuts = np.unique(np.nanquantile(train_vals, qs))
    if cuts.size < 3:
        lo, hi = np.nanmin(train_vals), np.nanmax(train_vals)
        if lo == hi: return 0.0
        cuts = np.linspace(lo, hi, buckets + 1)

    def _props(v, edges):
        inds = np.digitize(v, edges[1:-1])
        total = np.isfinite(v).sum()
        if total == 0: return np.full(edges.size-1, 1.0/(edges.size-1))
        counts = np.bincount(inds[np.isfinite(v)], minlength=edges.size-1)
        return counts / total

    ep, ap = _props(train_vals, cuts), _props(test_vals, cuts)
    eps = 1e-10
    return float(np.sum((ep - ap) * np.log((ep + eps) / (ap + eps))))

def run_eda(train: pd.DataFrame, test: pd.DataFrame, id_col: str, target_col: str, report_path="eda_report.md") -> Dict:
    out = {}

    # Schema & Missing
    n_train, n_test = len(train), len(test)
    dup_train, dup_test = train.duplicated().sum(), test.duplicated().sum()
    miss_train, miss_test = train.isna().sum(), test.isna().sum()

    # Features
    features = [c for c in train.columns if c not in {id_col, target_col}]
    num_cols = [c for c in features if pd.api.types.is_numeric_dtype(train[c])]
    non_num  = sorted(set(features) - set(num_cols))

    # Target
    target_desc = train[target_col].describe()
    target_counts = train[target_col].value_counts().sort_index()

    # Distributions
    skew = train[num_cols].skew().to_dict()
    outliers = {c: _iqr_outlier_share(train[c].dropna()) for c in num_cols}

    # Associations
    pearson = train[num_cols].corrwith(train[target_col], method="pearson").abs().sort_values(ascending=False)
    spearman = train[num_cols].corrwith(train[target_col], method="spearman").abs().sort_values(ascending=False)

    # Drift
    psi = {c: _psi_from_quantiles(train[c], test[c]) for c in num_cols}
    psi_top = dict(sorted(psi.items(), key=lambda x: -x[1])[:10])

    # Recommendations
    recs = []
    if any(abs(v) >= 1.0 for v in skew.values()):
        recs.append("Highly skewed features → keep PowerTransformer.")
    if non_num:
        recs.append(f"Non-numeric cols {non_num} excluded.")
    if (miss_train > 0).any() or (miss_test > 0).any():
        recs.append("Missing values detected → median imputation works.")
    if any(v > 0.2 for v in psi.values()):
        recs.append("Some features drifted (PSI > 0.2).")

    # Save Markdown
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# EDA Report\n\n")
        f.write(f"- Train rows: {n_train}, Test rows: {n_test}\n")
        f.write(f"- Duplicates: train={dup_train}, test={dup_test}\n")
        f.write(f"- Non-numeric features: {non_num}\n\n")
        f.write("## Target Distribution\n")
        f.write(str(target_desc) + "\n\n")
        f.write("Counts:\n" + str(target_counts) + "\n\n")
        f.write("## Recommendations\n")
        for r in recs: f.write(f"- {r}\n")

    return {
        "rows": (n_train, n_test),
        "non_numeric": non_num,
        "skew": skew,
        "outliers": outliers,
        "pearson_top": pearson.head(10).to_dict(),
        "spearman_top": spearman.head(10).to_dict(),
        "psi_top": psi_top,
        "recs": recs,
    }
