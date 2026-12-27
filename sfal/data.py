"""Data used in the study (Section 4.1).

* simulate()          grouped-correlation design of the earlier project; with
                      sigma=1, k_true=1 and seed 1000+r it reproduces the public
                      benchmark files exactly (same random draw order).
* load_benchmark()    the 75 public datasets with their original 80/20 split.
* development_sets()  240 datasets used only to choose the thresholds.
* stress_sets()       10 settings x 50 datasets, each with 2,000 fresh test rows.
* semi_synthetic()    real predictors (Diabetes, Wine, Breast Cancer) with a
                      simulated response whose true features are known.
"""
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine
from sklearn.model_selection import train_test_split

from . import config as C

FEATURES = [f"X{i}" for i in range(1, C.P + 1)]


def true_beta(k_true=1):
    """One (or k) real feature(s) at the start of each group of six."""
    beta = np.zeros(C.P)
    for g, c in enumerate(C.GROUP_COEFS):
        beta[g * C.GROUP_SIZE: g * C.GROUP_SIZE + k_true] = c
    return beta


def make_X(n, rho, rng):
    """Five groups of six predictors; correlation rho inside a group, 0 between groups."""
    X = np.zeros((n, C.P))
    for g in range(C.P // C.GROUP_SIZE):
        shared = rng.normal(0, 1, n)
        for j in range(C.GROUP_SIZE):
            X[:, g * C.GROUP_SIZE + j] = (np.sqrt(rho) * shared
                                          + np.sqrt(1 - rho) * rng.normal(0, 1, n))
    return X


def simulate(n=200, rho=0.9, sigma=1.0, seed=0, k_true=1, n_test=0):
    """Return dict(X, y, beta[, X_test, y_test]). Test rows come from the same generator."""
    rng = np.random.default_rng(seed)
    beta = true_beta(k_true)
    X = make_X(n, rho, rng)
    y = C.INTERCEPT + X @ beta + rng.normal(0, sigma, n)
    out = dict(X=X, y=y, beta=beta)
    if n_test:
        Xt = make_X(n_test, rho, rng)
        out.update(X_test=Xt, y_test=C.INTERCEPT + Xt @ beta + rng.normal(0, sigma, n_test))
    return out


# ---------------------------------------------------------------------------
def benchmark_path(condition, r):
    return C.BENCH_DIR / f"{condition}_correlation" / f"{condition}_{r}.csv"


def load_benchmark():
    """Yield one dict per public dataset: name, condition, rho, train/test split, truth."""
    beta = true_beta(1)
    for condition, rho in C.BENCH_LEVELS.items():
        for r in range(1, 26):
            df = pd.read_csv(benchmark_path(condition, r))
            X, y = df[FEATURES].to_numpy(), df["Y"].to_numpy()
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2,
                                                  random_state=C.BENCH_SPLIT_SEED)
            yield dict(dataset=f"{condition}_{r}", condition=condition, rho=rho,
                       X=Xtr, y=ytr, X_test=Xte, y_test=yte, beta=beta,
                       seed=C.BENCH_SEED0 + r - 1)


def verify_benchmark(tol=1e-9):
    """Check that simulate() reproduces every public benchmark file. Returns max abs diff."""
    worst = 0.0
    for condition, rho in C.BENCH_LEVELS.items():
        for r in range(1, 26):
            df = pd.read_csv(benchmark_path(condition, r))
            s = simulate(200, rho, 1.0, seed=C.BENCH_SEED0 + r - 1)
            d = max(np.abs(df[FEATURES].to_numpy() - s["X"]).max(),
                    np.abs(df["Y"].to_numpy() - s["y"]).max())
            worst = max(worst, d)
    if worst > tol:
        raise AssertionError(f"generator differs from benchmark files by {worst:g}")
    return worst


def development_sets():
    i = 0
    for rho in C.DEV_RHOS:
        for n in C.DEV_NS:
            for sigma in C.DEV_SIGMAS:
                for r in range(C.DEV_REPS):
                    seed = C.DEV_SEED0 + i
                    d = simulate(n, rho, sigma, seed)
                    d.update(dataset=f"dev_{i}", rho=rho, n=n, sigma=sigma, seed=seed)
                    i += 1
                    yield d


def stress_sets():
    for s, (name, change) in enumerate(C.STRESS_SETTINGS):
        par = {**C.STRESS_REFERENCE, **change}
        for r in range(C.STRESS_REPS):
            seed = C.STRESS_SEED0 + 1000 * s + r
            d = simulate(par["n"], par["rho"], par["sigma"], seed, par["k_true"],
                         n_test=C.STRESS_N_TEST)
            d.update(dataset=f"stress_{s}_{r}", setting=name, seed=seed, **par)
            yield d


# ---------------------------------------------------------------------------
def real_predictors(name):
    """Standardized real predictor matrix and its feature names."""
    loader = {"Diabetes": load_diabetes, "Wine": load_wine,
              "Breast cancer": load_breast_cancer}[name]
    b = loader()
    X = np.asarray(b.data, dtype=float)
    X = (X - X.mean(0)) / X.std(0)
    return X, list(b.feature_names)


def semi_synthetic():
    """Real correlation structure, simulated response with signal-to-noise variance ratio 4.

    For each repetition: choose k true features at random, give them coefficients
    of size 1-3 with random sign, and set the noise so Var(X beta) / sigma^2 = 4.
    """
    for d_i, (name, k) in enumerate(C.SEMI_DATASETS.items()):
        X, names = real_predictors(name)
        n, p = X.shape
        for r in range(C.SEMI_REPS):
            seed = C.SEMI_SEED0 + 1000 * d_i + r
            rng = np.random.default_rng(seed)
            beta = np.zeros(p)
            idx = rng.choice(p, k, replace=False)
            beta[idx] = rng.uniform(1, 3, k) * rng.choice([-1, 1], k)
            signal = X @ beta
            sigma = np.sqrt(signal.var() / C.SEMI_SNR)
            y = signal + rng.normal(0, sigma, n)
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=seed)
            yield dict(dataset=f"{name}_{r}", source=name, X=Xtr, y=ytr, X_test=Xte,
                       y_test=yte, beta=beta, seed=seed, feature_names=names)


def diabetes_outcome():
    b = load_diabetes(scaled=False)
    return np.asarray(b.data, float), np.asarray(b.target, float), list(b.feature_names)
