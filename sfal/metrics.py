"""Measures (Section 4.4): selection quality, agreement, errors, and paired tests."""
from itertools import combinations

import numpy as np
from scipy.stats import wilcoxon

from . import config as C


def selection_scores(selected, truth):
    """precision, recall, F1 and exact recovery of a selected set against the true set."""
    sel = np.asarray(selected, bool)
    real = np.asarray(truth) != 0
    tp = int((sel & real).sum())
    k, s = int(sel.sum()), int(real.sum())
    return dict(kept=k,
                precision=tp / k if k else 0.0,
                recall=tp / s if s else 0.0,
                F1=2 * tp / (k + s) if (k + s) else 1.0,
                exact=float(np.array_equal(sel, real)))


def coef_rmse(coef, beta):
    return float(np.sqrt(np.mean((np.asarray(coef) - beta) ** 2)))


def test_rmse(coef, intercept, X, y):
    return float(np.sqrt(np.mean((y - X @ coef - intercept) ** 2)))


def mean_jaccard(selected_sets):
    """Mean pairwise Jaccard overlap of a list of boolean selection vectors."""
    sets = [np.asarray(s, bool) for s in selected_sets]
    vals = []
    for a, b in combinations(sets, 2):
        u = (a | b).sum()
        vals.append((a & b).sum() / u if u else 1.0)
    return float(np.mean(vals)) if vals else np.nan


def evaluate(fit, beta, X_test=None, y_test=None):
    """One row of metrics for a fitted method (dict with coef and intercept)."""
    sel = np.abs(fit["coef"]) > C.SELECT_TOL
    row = selection_scores(sel, beta) if beta is not None else dict(kept=int(sel.sum()))
    if beta is not None:
        row["coef_RMSE"] = coef_rmse(fit["coef"], beta)
    if X_test is not None:
        row["test_RMSE"] = test_rmse(fit["coef"], fit["intercept"], X_test, y_test)
    if "q" in fit:
        row["q"] = fit["q"]
    return row


# ---------------------------------------------------------------------------
def holm(pvalues):
    """Holm (1979) step-down adjusted p-values."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def bootstrap_ci(diff, n_boot=5000, level=0.95, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(diff, float)
    means = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def paired_tests(df, group_col, metric="F1", method="SFAL", baselines=None):
    """Wilcoxon signed-rank test of `method` vs each baseline within each group,
    Holm-corrected over the baselines, with bootstrap 95% CI of the mean difference.

    df: long table with columns [group_col, 'dataset', 'method', metric].
    """
    import pandas as pd
    baselines = baselines or C.SPARSE_BASELINES
    rows = []
    for g, sub in df.groupby(group_col, sort=False):
        wide = sub.pivot(index="dataset", columns="method", values=metric)
        block = []
        for b in baselines:
            d = (wide[method] - wide[b]).dropna().to_numpy()
            if np.allclose(d, 0):
                p = 1.0
            else:
                p = float(wilcoxon(d, zero_method="wilcox").pvalue)
            lo, hi = bootstrap_ci(d)
            block.append(dict(**{group_col: g}, comparison=f"{method} vs {b}",
                              baseline=b, n=len(d), mean_diff=float(d.mean()),
                              ci_low=lo, ci_high=hi, p_value=p))
        adj = holm([r["p_value"] for r in block])
        for r, a in zip(block, adj):
            r["p_holm"] = float(a)
            r["significant_0.05"] = bool(a < 0.05 and r["mean_diff"] > 0)
        rows += block
    return pd.DataFrame(rows)
