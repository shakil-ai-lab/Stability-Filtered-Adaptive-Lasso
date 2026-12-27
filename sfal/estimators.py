"""Stability-Filtered Adaptive Lasso (SFAL) and the baselines of Section 4.2.

All penalized fits use standardized predictors and a centred response, and the
scikit-learn objective (1/2n)||y - Xb||^2 + alpha * penalty, as in equation (1).
Coefficients are returned on the original scale of X.

The adaptive Lasso (equation 2) is solved through the usual change of variables:
with weights w_j, put Z~_j = Z_j / w_j, solve a plain Lasso for b~, and set
b_j = b~_j / w_j.

Public estimators (scikit-learn style: fit / predict / coef_ / intercept_):
    OLS, LassoCV, Lasso1SE, LassoBIC, ElasticNetCV, AdaptiveLasso,
    StabilitySelection, SFAL
``fit_all_methods`` fits all eight on one dataset while sharing the expensive
cross-validation steps; the experiments use it.
"""
import warnings

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import enet_path
from sklearn.model_selection import KFold

from . import config as C

warnings.filterwarnings("ignore", category=ConvergenceWarning)

_CD = dict(max_iter=100_000, tol=1e-9)   # coordinate-descent settings


# ============================================================================
# Building blocks
# ============================================================================
def standardize(X, y):
    """Return Z, centred y, column means, column sds, mean of y."""
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    ym = y.mean()
    return (X - mu) / sd, y - ym, mu, sd, ym


def to_original(b_std, mu, sd, ym):
    b = b_std / sd
    return b, ym - mu @ b


def ridge_coef(Z, yc, lam):
    """Ridge on standardized data with a mean-scale penalty:
    argmin (1/n)||yc - Zb||^2 + lam ||b||^2  ->  (Z'Z + n lam I)^-1 Z'yc.
    Using the mean scale means the same lam can be reused on half-samples."""
    n, p = Z.shape
    return np.linalg.solve(Z.T @ Z + n * lam * np.eye(p), Z.T @ yc)


def adaptive_weights(b_ridge, gamma=C.GAMMA):
    return 1.0 / np.maximum(np.abs(b_ridge), 1e-12) ** gamma


def alpha_grid(Z, yc, l1_ratio=1.0, n_alphas=C.N_ALPHAS, eps=C.ALPHA_EPS):
    """Decreasing log grid from the smallest penalty that sets every coefficient to zero."""
    amax = np.max(np.abs(Z.T @ yc)) / (len(yc) * l1_ratio)
    amax = max(amax, 1e-12)
    return np.logspace(np.log10(amax), np.log10(amax * eps), n_alphas)


def path(Z, yc, alphas, l1_ratio=1.0):
    """Coefficients (p x len(alphas)) along a penalty path, warm-started."""
    return enet_path(Z, yc, l1_ratio=l1_ratio, alphas=np.asarray(alphas, float), **_CD)[1]


def lasso_at(Z, yc, alpha):
    return path(Z, yc, [alpha])[:, 0]


def ols_refit(X, y, selected):
    """Least squares on the selected columns (with intercept) to remove shrinkage bias."""
    coef = np.zeros(X.shape[1])
    idx = np.flatnonzero(selected)
    if idx.size == 0:
        return coef, float(y.mean())
    A = np.column_stack([np.ones(len(y)), X[:, idx]])
    sol = np.linalg.lstsq(A, y, rcond=None)[0]
    coef[idx] = sol[1:]
    return coef, float(sol[0])


def folds(n, n_folds=C.N_FOLDS, seed=0):
    return list(KFold(n_folds, shuffle=True, random_state=seed).split(np.zeros(n)))


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------
def ridge_cv(X, y, fold_list, grid=C.RIDGE_GRID):
    """Step 1 of Algorithm 1: choose the ridge penalty by K-fold CV."""
    grid = np.asarray(grid)
    err = np.zeros((len(fold_list), len(grid)))
    for k, (tr, va) in enumerate(fold_list):
        Z, yc, mu, sd, ym = standardize(X[tr], y[tr])
        Zva = (X[va] - mu) / sd
        # one SVD gives the whole ridge path
        U, s, Vt = np.linalg.svd(Z, full_matrices=False)
        Uty = U.T @ yc
        n = len(tr)
        for j, lam in enumerate(grid):
            b = Vt.T @ (s / (s ** 2 + n * lam) * Uty)
            err[k, j] = np.mean((y[va] - ym - Zva @ b) ** 2)
    return float(grid[np.argmin(err.mean(0))])


def cv_errors(X, y, alphas, fold_list, l1_ratio=1.0, ridge_lam=None):
    """Validation MSE (folds x alphas). With ridge_lam, the adaptive weights are
    re-estimated inside each training fold (step 2 of Algorithm 1)."""
    err = np.zeros((len(fold_list), len(alphas)))
    for k, (tr, va) in enumerate(fold_list):
        Z, yc, mu, sd, ym = standardize(X[tr], y[tr])
        w = np.ones(X.shape[1])
        if ridge_lam is not None:
            w = adaptive_weights(ridge_coef(Z, yc, ridge_lam))
        B = path(Z / w, yc, alphas, l1_ratio) / w[:, None]     # standardized-scale coefs
        pred = ym + ((X[va] - mu) / sd) @ B
        err[k] = np.mean((y[va][:, None] - pred) ** 2, axis=0)
    return err


def pick_alpha(alphas, err, rule="min"):
    """rule='min': lowest mean CV error. rule='1se': largest penalty whose
    error is within one standard error of the minimum."""
    mean = err.mean(0)
    best = int(np.argmin(mean))
    if rule == "1se":
        se = err.std(0, ddof=1) / np.sqrt(err.shape[0])
        ok = np.flatnonzero(mean <= mean[best] + se[best])
        best = int(ok.min())          # grid is decreasing: smallest index = largest alpha
    return float(alphas[best])


# ---------------------------------------------------------------------------
# Resampling (steps 3-4 of Algorithm 1)
# ---------------------------------------------------------------------------
def half_sample_frequencies(X, y, alpha, n_pairs=C.N_PAIRS, seed=0, ridge_lam=None):
    """Selection frequency of each feature over 2B complementary half-samples.

    Each half is standardized on its own. With ridge_lam, ridge weights are
    re-estimated in every half (SFAL); without it, plain Lasso fits are used
    (stability selection). The penalty is sqrt(2)*alpha because the suitable
    Lasso penalty scales with 1/sqrt(n) and each half has n/2 rows.
    Returns (frequencies, q = mean number of features selected per half).
    """
    n, p = X.shape
    rng = np.random.default_rng(seed)
    h = n // 2
    counts = np.zeros(p)
    sizes = []
    a = np.sqrt(2.0) * alpha
    for _ in range(n_pairs):
        perm = rng.permutation(n)
        for idx in (perm[:h], perm[h:2 * h]):
            Z, yc, *_ = standardize(X[idx], y[idx])
            w = np.ones(p)
            if ridge_lam is not None:
                w = adaptive_weights(ridge_coef(Z, yc, ridge_lam))
            sel = np.abs(lasso_at(Z / w, yc, a)) > C.SELECT_TOL
            counts += sel
            sizes.append(sel.sum())
    return counts / (2 * n_pairs), float(np.mean(sizes))


def select_by_frequency(freq, tau):
    return freq >= tau - 1e-12


# ============================================================================
# Estimators
# ============================================================================
class _Base(BaseEstimator, RegressorMixin):
    def predict(self, X):
        return np.asarray(X) @ self.coef_ + self.intercept_

    @property
    def selected_(self):
        return np.abs(self.coef_) > C.SELECT_TOL

    def _finish(self, b_std, mu, sd, ym):
        self.coef_, self.intercept_ = to_original(b_std, mu, sd, ym)
        return self


class OLS(_Base):
    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.coef_, self.intercept_ = ols_refit(X, y, np.ones(X.shape[1], bool))
        return self


class LassoCV(_Base):
    """Lasso with the penalty chosen by K-fold CV ('min' or '1se' rule)."""
    rule = "min"

    def __init__(self, n_folds=C.N_FOLDS, random_state=0):
        self.n_folds, self.random_state = n_folds, random_state

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        Z, yc, mu, sd, ym = standardize(X, y)
        alphas = alpha_grid(Z, yc)
        err = cv_errors(X, y, alphas, folds(len(y), self.n_folds, self.random_state))
        self.alpha_ = pick_alpha(alphas, err, self.rule)
        return self._finish(lasso_at(Z, yc, self.alpha_), mu, sd, ym)


class Lasso1SE(LassoCV):
    rule = "1se"


class LassoBIC(_Base):
    """Lasso with the penalty minimizing BIC = n log(RSS/n) + log(n) * df, df = non-zeros."""

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        Z, yc, mu, sd, ym = standardize(X, y)
        alphas = alpha_grid(Z, yc)
        B = path(Z, yc, alphas)
        self.alpha_, b = _bic_choice(Z, yc, alphas, B)
        return self._finish(b, mu, sd, ym)


def _bic_choice(Z, yc, alphas, B):
    n = len(yc)
    rss = np.sum((yc[:, None] - Z @ B) ** 2, axis=0)
    df = np.sum(np.abs(B) > C.SELECT_TOL, axis=0)
    bic = n * np.log(np.maximum(rss, 1e-300) / n) + np.log(n) * df
    j = int(np.argmin(bic))
    return float(alphas[j]), B[:, j]


class ElasticNetCV(_Base):
    """Elastic Net; L1 share and penalty chosen jointly by CV. The penalty grid is
    rescaled for each L1 share (largest penalty = max|X'y| / (n * l1_ratio))."""

    def __init__(self, l1_ratios=tuple(C.ENET_L1_RATIOS), n_folds=C.N_FOLDS, random_state=0):
        self.l1_ratios, self.n_folds, self.random_state = l1_ratios, n_folds, random_state

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        Z, yc, mu, sd, ym = standardize(X, y)
        fl = folds(len(y), self.n_folds, self.random_state)
        best = (np.inf, None, None)
        for r in self.l1_ratios:
            alphas = alpha_grid(Z, yc, l1_ratio=r)
            m = cv_errors(X, y, alphas, fl, l1_ratio=r).mean(0)
            j = int(np.argmin(m))
            if m[j] < best[0]:
                best = (m[j], r, alphas[j])
        _, self.l1_ratio_, self.alpha_ = best
        b = path(Z, yc, [self.alpha_], self.l1_ratio_)[:, 0]
        return self._finish(b, mu, sd, ym)


class AdaptiveLasso(_Base):
    """Adaptive Lasso with ridge weights (steps 1-2 of Algorithm 1, then one fit)."""

    def __init__(self, n_folds=C.N_FOLDS, random_state=0):
        self.n_folds, self.random_state = n_folds, random_state

    def _tune(self, X, y):
        fl = folds(len(y), self.n_folds, self.random_state)
        self.ridge_lambda_ = ridge_cv(X, y, fl)
        Z, yc, mu, sd, ym = standardize(X, y)
        w = adaptive_weights(ridge_coef(Z, yc, self.ridge_lambda_))
        alphas = alpha_grid(Z / w, yc)
        err = cv_errors(X, y, alphas, fl, ridge_lam=self.ridge_lambda_)
        self.alpha_ = pick_alpha(alphas, err)
        self.weights_ = w
        return Z, yc, mu, sd, ym, w

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        Z, yc, mu, sd, ym, w = self._tune(X, y)
        return self._finish(lasso_at(Z / w, yc, self.alpha_) / w, mu, sd, ym)


class StabilitySelection(_Base):
    """Stability selection (complementary pairs) with plain Lasso fits at
    sqrt(2) * alpha_CV, threshold tau, then an OLS refit."""

    def __init__(self, tau=C.PAPER_TAU["StabilitySelection"], n_pairs=C.N_PAIRS,
                 n_folds=C.N_FOLDS, random_state=0):
        self.tau, self.n_pairs, self.n_folds, self.random_state = tau, n_pairs, n_folds, random_state

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.alpha_ = LassoCV(self.n_folds, self.random_state).fit(X, y).alpha_
        self.frequencies_, self.q_ = half_sample_frequencies(
            X, y, self.alpha_, self.n_pairs, self.random_state)
        self.coef_, self.intercept_ = ols_refit(X, y, select_by_frequency(self.frequencies_, self.tau))
        return self


class SFAL(_Base):
    """Stability-Filtered Adaptive Lasso (Algorithm 1).

    1. ridge penalty by K-fold CV
    2. adaptive-Lasso penalty alpha by K-fold CV, weights learned inside each fold
    3. B random splits into two halves; in each half standardize, re-estimate the
       ridge weights and solve the adaptive Lasso with penalty sqrt(2)*alpha
    4. selection frequencies over the 2B halves
    5. keep features with frequency >= tau
    6. refit OLS on the kept features

    Attributes: coef_, intercept_, selected_, frequencies_, q_, alpha_, ridge_lambda_.
    """

    def __init__(self, tau=C.PAPER_TAU["SFAL"], n_pairs=C.N_PAIRS, n_folds=C.N_FOLDS,
                 random_state=0):
        self.tau, self.n_pairs, self.n_folds, self.random_state = tau, n_pairs, n_folds, random_state

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        ada = AdaptiveLasso(self.n_folds, self.random_state)
        ada._tune(X, y)
        self.alpha_, self.ridge_lambda_ = ada.alpha_, ada.ridge_lambda_
        self.frequencies_, self.q_ = half_sample_frequencies(
            X, y, self.alpha_, self.n_pairs, self.random_state, ridge_lam=self.ridge_lambda_)
        self.coef_, self.intercept_ = ols_refit(X, y, select_by_frequency(self.frequencies_, self.tau))
        return self


# ============================================================================
# All methods on one dataset, sharing the cross-validation work
# ============================================================================
def fit_all_methods(X, y, seed=0, taus=None, n_pairs=C.N_PAIRS):
    """Fit the eight methods of Table 1. Returns
    {method: dict(coef, intercept[, frequencies, q, alpha])}.

    Results equal fitting each estimator class separately with random_state=seed;
    only repeated work (folds, Lasso CV, ridge CV) is shared.
    """
    taus = taus or C.PAPER_TAU
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, p = X.shape
    fl = folds(n, C.N_FOLDS, seed)
    Z, yc, mu, sd, ym = standardize(X, y)
    out = {}

    coef, b0 = ols_refit(X, y, np.ones(p, bool))
    out["OLS"] = dict(coef=coef, intercept=b0)

    # plain Lasso: one CV gives both the 'min' and '1se' choices
    alphas = alpha_grid(Z, yc)
    err = cv_errors(X, y, alphas, fl)
    a_min, a_1se = pick_alpha(alphas, err, "min"), pick_alpha(alphas, err, "1se")
    for name, a in (("Lasso-CV", a_min), ("Lasso-1SE", a_1se)):
        b, c = to_original(lasso_at(Z, yc, a), mu, sd, ym)
        out[name] = dict(coef=b, intercept=c, alpha=a)

    a_bic, b_bic = _bic_choice(Z, yc, alphas, path(Z, yc, alphas))
    b, c = to_original(b_bic, mu, sd, ym)
    out["Lasso-BIC"] = dict(coef=b, intercept=c, alpha=a_bic)

    best = (np.inf, None, None)
    for r in C.ENET_L1_RATIOS:
        ag = alpha_grid(Z, yc, l1_ratio=r)
        m = cv_errors(X, y, ag, fl, l1_ratio=r).mean(0)
        j = int(np.argmin(m))
        if m[j] < best[0]:
            best = (m[j], r, ag[j])
    b, c = to_original(path(Z, yc, [best[2]], best[1])[:, 0], mu, sd, ym)
    out["Elastic Net"] = dict(coef=b, intercept=c, alpha=best[2], l1_ratio=best[1])

    # adaptive Lasso (steps 1-2 shared with SFAL)
    lam = ridge_cv(X, y, fl)
    w = adaptive_weights(ridge_coef(Z, yc, lam))
    ag = alpha_grid(Z / w, yc)
    a_ada = pick_alpha(ag, cv_errors(X, y, ag, fl, ridge_lam=lam))
    b, c = to_original(lasso_at(Z / w, yc, a_ada) / w, mu, sd, ym)
    out["Adaptive Lasso"] = dict(coef=b, intercept=c, alpha=a_ada)

    # resampling methods (same half-sample splits for both: same seed)
    f_ss, q_ss = half_sample_frequencies(X, y, a_min, n_pairs, seed)
    b, c = ols_refit(X, y, select_by_frequency(f_ss, taus["StabilitySelection"]))
    out["Stability Selection"] = dict(coef=b, intercept=c, frequencies=f_ss, q=q_ss, alpha=a_min)

    f_sf, q_sf = half_sample_frequencies(X, y, a_ada, n_pairs, seed, ridge_lam=lam)
    b, c = ols_refit(X, y, select_by_frequency(f_sf, taus["SFAL"]))
    out["SFAL"] = dict(coef=b, intercept=c, frequencies=f_sf, q=q_sf, alpha=a_ada)
    return out


def resampling_frequencies(X, y, seed=0, n_pairs=C.N_PAIRS):
    """Only the two frequency vectors (used for threshold tuning on development data)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    fl = folds(len(y), C.N_FOLDS, seed)
    Z, yc, *_ = standardize(X, y)
    alphas = alpha_grid(Z, yc)
    a_min = pick_alpha(alphas, cv_errors(X, y, alphas, fl))
    lam = ridge_cv(X, y, fl)
    w = adaptive_weights(ridge_coef(Z, yc, lam))
    ag = alpha_grid(Z / w, yc)
    a_ada = pick_alpha(ag, cv_errors(X, y, ag, fl, ridge_lam=lam))
    return {"StabilitySelection": half_sample_frequencies(X, y, a_min, n_pairs, seed)[0],
            "SFAL": half_sample_frequencies(X, y, a_ada, n_pairs, seed, ridge_lam=lam)[0]}
