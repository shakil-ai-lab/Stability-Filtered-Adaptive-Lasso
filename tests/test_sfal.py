"""Correctness checks. Run with:  python -m pytest -q tests"""
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import ElasticNet, Lasso

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sfal import SFAL, AdaptiveLasso, StabilitySelection, data, fit_all_methods  # noqa: E402
from sfal import estimators as E  # noqa: E402
from sfal.metrics import holm, mean_jaccard, selection_scores  # noqa: E402


def test_generator_reproduces_benchmark_files():
    assert data.verify_benchmark() == 0.0


def test_path_matches_sklearn_lasso_and_enet():
    d = data.simulate(150, 0.9, 1.0, seed=7)
    Z, yc, *_ = E.standardize(d["X"], d["y"])
    for a in (0.01, 0.1, 0.5):
        ref = Lasso(alpha=a, fit_intercept=False, tol=1e-10, max_iter=10**6).fit(Z, yc).coef_
        assert np.allclose(E.lasso_at(Z, yc, a), ref, atol=1e-6)
        ref = ElasticNet(alpha=a, l1_ratio=0.5, fit_intercept=False, tol=1e-10,
                         max_iter=10**6).fit(Z, yc).coef_
        assert np.allclose(E.path(Z, yc, [a], 0.5)[:, 0], ref, atol=1e-6)


def test_weighted_lasso_change_of_variables():
    """min (1/2n)||y-Zb||^2 + a*sum w|b|  solved via Z/w equals a direct check of the KKT conditions."""
    d = data.simulate(200, 0.5, 1.0, seed=3)
    Z, yc, *_ = E.standardize(d["X"], d["y"])
    w = E.adaptive_weights(E.ridge_coef(Z, yc, 0.01))
    a = 0.05
    b = E.lasso_at(Z / w, yc, a) / w
    g = Z.T @ (yc - Z @ b) / len(yc)            # gradient of the loss
    act = np.abs(b) > 1e-8
    assert np.allclose(g[act], a * w[act] * np.sign(b[act]), atol=1e-5)
    assert np.all(np.abs(g[~act]) <= a * w[~act] + 1e-5)


def test_fit_all_matches_individual_estimators():
    d = data.simulate(200, 0.9, 1.0, seed=11)
    fits = fit_all_methods(d["X"], d["y"], seed=5)
    for name, est in (("SFAL", SFAL(random_state=5)),
                      ("Stability Selection", StabilitySelection(random_state=5)),
                      ("Adaptive Lasso", AdaptiveLasso(random_state=5))):
        est.fit(d["X"], d["y"])
        assert np.allclose(est.coef_, fits[name]["coef"]), name


def test_sfal_recovers_truth_under_high_correlation():
    d = data.simulate(200, 0.9, 1.0, seed=1000, n_test=500)
    m = SFAL(random_state=0).fit(d["X"], d["y"])
    assert set(np.flatnonzero(m.selected_)) == set(np.flatnonzero(d["beta"]))
    assert m.frequencies_.shape == (30,)
    assert np.sqrt(np.mean((m.predict(d["X_test"]) - d["y_test"]) ** 2)) < 1.3


def test_metrics():
    truth = np.array([1, 0, 0, 2.0])
    s = selection_scores(np.array([1, 1, 0, 1], bool), truth)
    assert s["precision"] == pytest.approx(2 / 3) and s["recall"] == 1 and s["exact"] == 0
    assert s["F1"] == pytest.approx(0.8)
    assert mean_jaccard([np.array([1, 1, 0], bool), np.array([1, 0, 0], bool)]) == 0.5
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
