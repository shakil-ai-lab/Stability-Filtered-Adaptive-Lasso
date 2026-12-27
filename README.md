# Stability-Filtered Adaptive Lasso (SFAL)

Code for the paper *Stability-Filtered Adaptive Lasso: Reliable Feature Selection
under Multicollinearity* (Shakil Ur Rehman, ITU Lahore, 2026).
The paper is in [`paper/`](paper/) as [PDF](paper/SFAL_Research_Paper.pdf) and [Word](paper/SFAL_Research_Paper.docx).

When predictors are strongly correlated, the Lasso predicts well but keeps many
irrelevant features. SFAL re-estimates ridge-based adaptive weights inside 100
half-samples, fits an adaptive Lasso in each, keeps features selected in at least
75% of the fits, and refits least squares on them.

This repository extends the earlier group project
[regularization-methods-cs587-itu](https://github.com/shakil-ai-lab/regularization-methods-cs587-itu),
whose 75 public benchmark datasets are included in `data/benchmark/`.

## Quick start

```bash
pip install -r requirements.txt
python examples/quickstart.py        # SFAL vs Lasso-CV on one simulated dataset
python -m pytest -q tests            # correctness checks
python run_all.py                    # every table and figure of the paper
```

`python run_all.py 2 3` runs only some steps. Set `SFAL_JOBS=4` to limit the number of cores.

Using SFAL on your own data:

```python
from sfal import SFAL
model = SFAL(tau=0.75, n_pairs=50, random_state=0).fit(X, y)
model.selected_        # boolean mask of kept features
model.frequencies_     # selection frequency of every feature (the "doubt" signal)
model.coef_, model.intercept_, model.predict(X_new)
```

## Repository layout

```
paper/                    SFAL_Research_Paper.pdf and .docx
sfal/                     the method and the study's building blocks
  config.py               every constant of the study (B, tau grid, seeds, settings)
  data.py                 benchmark loader, generator, development / stress / semi-synthetic data
  estimators.py           SFAL (Algorithm 1) and the baselines; fit_all_methods()
  metrics.py              precision, recall, F1, exact recovery, Jaccard, RMSE,
                          Wilcoxon + Holm + bootstrap CI
  runner.py               parallel evaluation of all methods on many datasets
  plots.py                Figures 1-4
experiments/
  01_tune_threshold.py    Sec. 4.3: thresholds chosen on 240 development datasets, then frozen
  02_benchmark.py         Sec. 5.1 + 5.5: Table 1, Figures 1, 2, 4, paired tests
  03_stress_tests.py      Sec. 5.2: Table 2, Figure 3 (10 settings x 50 datasets)
  04_semi_synthetic.py    Sec. 5.3: Table 3 (Diabetes, Wine, Breast Cancer predictors)
  05_real_diabetes.py     Sec. 5.4: real Diabetes outcome, 50 random splits
data/benchmark/           75 public datasets of the earlier project + ground truth
results/                  created by run_all.py
  frozen_thresholds.json  thresholds fixed on development data
  raw/                    one row per dataset x method (+ selection frequencies)
  tables/                 every table as .csv and .md
  figures/                fig1 ... fig4 (.png)
tests/test_sfal.py        solver, change of variables, generator and metric checks
examples/quickstart.py
run_all.py
```

## How the paper maps to the code

| Paper | Code |
|---|---|
| Eq. (1) Lasso, standardized X, centred y | `estimators.standardize`, `estimators.path` |
| Eq. (2) adaptive Lasso, `w_j = 1/|beta_ridge_j|` | `ridge_coef`, `adaptive_weights`; solved as a Lasso on `Z / w` |
| Eq. (3) selection frequencies over 2B halves | `half_sample_frequencies` |
| Algorithm 1, steps 1-6 | `class SFAL` (`fit_all_methods` shares the CV work) |
| Step 2: weights learned inside each CV fold | `cv_errors(..., ridge_lam=...)` |
| Step 3: `sqrt(2) * lambda` in each half | `half_sample_frequencies` |
| Sec. 4.2 baselines | `OLS`, `LassoCV`, `Lasso1SE`, `LassoBIC`, `ElasticNetCV`, `AdaptiveLasso`, `StabilitySelection` |
| Sec. 4.3 threshold without leakage | `experiments/01_tune_threshold.py` writes `results/frozen_thresholds.json` |
| Sec. 4.4 Wilcoxon + Holm + bootstrap CI | `metrics.paired_tests` |
| M&B bound guide, average features per half `q` | stored as column `q` in the raw results |

## Implementation choices

These are details the paper leaves open. Each one is fixed in `sfal/config.py` or `sfal/estimators.py`.

* **Solver.** The paper used a small C coordinate-descent routine that agreed with
  scikit-learn to about 1e-6. This code calls scikit-learn's coordinate descent
  (`enet_path`) directly, with `tol=1e-9`, so it needs no compiler.
  `tests/test_sfal.py` checks agreement with `Lasso` and `ElasticNet` to 1e-6 and
  checks the KKT conditions of the weighted problem.
* **Ridge penalty.** Ridge uses a mean-scale penalty, `(1/n)||y - Zb||^2 + lam||b||^2`.
  `lam` is chosen by 5-fold CV on a 50-point grid from 1e-4 to 1e2, and the same
  `lam` is reused inside CV folds and half-samples.
* **Penalty grid.** There are 100 values, log-spaced from `max|Z'y|/n` down to
  1e-3 times that. For Elastic Net the grid is divided by the L1 share (the usual
  rescaling), and the L1 share and penalty are chosen jointly by CV.
* **Stability selection** uses plain Lasso fits at `sqrt(2) * lambda_CV` on the
  same half-sample splits as SFAL, so the two differ only in the adaptive weights.
* **Adaptive Lasso** (the baseline) has no OLS refit. Stability selection and
  SFAL do.
* **Lasso-BIC**: `n log(RSS/n) + log(n) * df`, where df is the number of non-zero coefficients.
* **Stress test with three true features per group.** The first three members of
  each group get that group's coefficient (3, 2, -2, 1.5, -3).
* **Semi-synthetic data.** Predictors are standardized. The true coefficients
  have size U(1, 3) with a random sign. The noise is set so that
  Var(X beta)/sigma^2 = 4, and each repetition uses an 80/20 split.
* **Figure 1** uses `high_1`, a fixed choice that is not the most striking
  dataset (change it with `--fig1-dataset`).
* **Seeds.** Benchmark seeds are 1000-1024 (the original files), development data
  start at 500000, stress tests at 200000 and semi-synthetic data at 300000.
  CV folds and half-sample splits use each dataset's own seed.

`data.verify_benchmark()` checks that the generator reproduces every public
benchmark file exactly. Step 0 of `run_all.py` runs this check.

## Results of this implementation

See `results/tables/*.md` after running. Numbers can differ slightly from the
paper because of the implementation choices above. The conclusions are the same;
see `RESULTS.md`.
