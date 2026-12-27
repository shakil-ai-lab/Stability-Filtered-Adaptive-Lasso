# Results of this implementation compared with the paper

These numbers come from `python run_all.py` (4.5 min on 6 cores). All tables
are in `results/tables/` and all figures in `results/figures/`.

## Threshold tuning (Sec. 4.3): 240 development datasets

| | Paper | This code |
|---|---|---|
| SFAL threshold (mean F1) | 0.75 (0.957) | **0.75** (0.945) |
| Stability selection threshold (mean F1) | 0.90 (0.940) | **0.95** (0.933) |

The tuning procedure picked 0.95 for stability selection, not 0.90. Following the
paper's no-leakage rule, the value found by tuning is frozen and used below. At
0.90, stability selection's development F1 is 0.931.

## Benchmark at rho = 0.9 (Table 1)

| Method | Kept (paper / code) | F1 | Exact | Jaccard | Coef. RMSE | Test RMSE |
|---|---|---|---|---|---|---|
| Lasso-CV | 13.8 / 13.6 | 0.55 / 0.56 | 0% / 0% | 0.42 / 0.42 | 0.128 / 0.126 | 1.020 / 1.021 |
| Adaptive Lasso | 6.3 / 5.6 | 0.91 / 0.95 | 60% / 60% | 0.76 / 0.84 | 0.053 / 0.042 | 1.003 / 0.999 |
| Stability Selection | 5.6 / 5.2 | 0.95 / 0.98 | 72% / 80% | 0.86 / 0.94 | 0.060 / 0.043 | 1.002 / 0.998 |
| **SFAL** | 5.4 / **5.1** | 0.97 / **0.99** | 88% / **92%** | 0.92 / **0.96** | 0.049 / **0.040** | 0.998 / **0.996** |

* Over all 75 datasets, Lasso-CV keeps 13.3 features with F1 0.57, and SFAL keeps 5.2 with F1 0.99. SFAL misses no true feature (paper: 13.5 / 0.57 against 5.3 / 0.98).
* Average features per half-sample q at rho 0.9: 6.5 for SFAL and 13.2 for the Lasso (paper: 6.9 / 13.4).
* SFAL's F1 is higher than Lasso-CV, 1SE, BIC and Elastic Net at every level (Holm p <= 0.01). It is also higher than adaptive Lasso at every level (p <= 0.022).
* Against stability selection the difference is not significant at any level (rho 0.9: +0.008, p = 0.22). The paper reports p = 0.057.
* Threshold sensitivity (Figure 4): across tau from 0.50 to 1.00, SFAL's F1 ranges from 0.975 to 1.00 and stability selection's from 0.67 to 1.00.

## Stress tests (Table 2)

| Setting | F1 SFAL (paper / code) | Recall SFAL | RMSE Lasso-CV | RMSE SFAL |
|---|---|---|---|---|
| Reference | 0.99 / 1.00 | 1.00 / 1.00 | 1.04 / 1.04 | 1.02 / 1.02 |
| n = 50 | 0.86 / 0.89 | 0.82 / 0.84 | 1.24 / 1.20 | 1.84 / 1.73 |
| sigma = 3 | 0.86 / 0.89 | 0.84 / 0.87 | 3.11 / 3.12 | 3.32 / 3.31 |
| rho = 0.99 | 0.86 / 0.86 | 0.80 / 0.79 | 1.04 / 1.04 | 1.80 / 1.85 |
| 3 true per group | 1.00 / 1.00 | 1.00 / 1.00 | 1.06 / 1.07 | 1.04 / 1.04 |

SFAL has much higher F1 than Lasso-CV in every setting. It is significantly
better than both adaptive Lasso and stability selection in 6 of the 10 settings,
as in the paper, but not the same six:

* In both: Reference, n = 500, rho = 0.95, 3 true per group.
* Only in the paper: n = 100 and sigma = 2. In this code SFAL equals stability selection there.
* Only in this code: n = 50 and 3 true with sigma = 3.

The failure pattern is the same as in the paper. At n = 50, sigma = 3 and
rho = 0.99, recall falls to between 0.79 and 0.87, and SFAL predicts worse than
Lasso-CV.

## Semi-synthetic data (Table 3)

| Predictors | F1 SFAL (paper / code) | Exact | Test RMSE SFAL vs Lasso-CV |
|---|---|---|---|
| Diabetes | 0.96 / 0.96 | 76% / 80% | 1.698 vs 1.704 |
| Wine | 0.94 / 0.98 | 76% / 90% | 1.662 vs 1.672 |
| Breast cancer | 0.84 / 0.85 | 28% / 30% | 2.309 vs 2.271 (SFAL worse, as in the paper) |

SFAL has the highest F1 on all three designs. The paper says every paired
comparison is significant. Here 16 of 18 are. On Diabetes and Wine, SFAL is
+0.02 and +0.01 above stability selection (with tau = 0.95), and Holm p is
0.34 and 0.23.

## Real diabetes outcome (Sec. 5.4)

| | Paper | This code |
|---|---|---|
| Kept by SFAL / Lasso-CV | 6.0 / 8.6 | 5.6 / 8.5 |
| Test RMSE SFAL / Lasso-CV | 55.03 / 54.79 | 55.00 / 54.75 |
| Kept in every split | sex, bmi, bp, s5 | sex, bmi, bp, s5 |
| Jaccard between splits, SFAL / Lasso-CV | 0.70 / 0.82 | 0.73 / 0.82 |

The conclusion matches the paper: four stable predictors, and the blood-serum
variables s1 to s6 should be reported as a group.

## Summary

The main claims reproduce:

* SFAL removes nearly all irrelevant features without losing true ones.
* Coefficient error falls by about two thirds at rho 0.9.
* SFAL is much less sensitive to the threshold than stability selection.
* It fails in the same places: n = 50, sigma = 3 and rho = 0.99.

The claim that is weaker here is SFAL's advantage over plain stability
selection. With the tuned threshold of 0.95, stability selection is close to
SFAL on the benchmark and on Diabetes and Wine. This supports the paper's own
reading in Sec. 5.5 that SFAL's benefit is "less about a higher peak and more
about not needing a finely tuned threshold".
