"""Fixed settings of the study (Sections 3-4 of the paper).

Every experiment imports its constants from here, so a single change is
applied everywhere and the published numbers stay reproducible.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
BENCH_DIR = DATA_DIR / "benchmark"
RESULTS_DIR = ROOT / "results"
RAW_DIR = RESULTS_DIR / "raw"
TABLE_DIR = RESULTS_DIR / "tables"
FIG_DIR = RESULTS_DIR / "figures"
FROZEN_FILE = RESULTS_DIR / "frozen_thresholds.json"

# ---- Algorithm 1 -----------------------------------------------------------
N_PAIRS = 50                 # B: complementary pairs of half-samples (2B = 100 fits)
N_FOLDS = 5                  # cross-validation folds (ridge and Lasso penalties)
N_ALPHAS = 100               # Lasso penalty grid (finer than the earlier project)
ALPHA_EPS = 1e-3             # smallest penalty = ALPHA_EPS * largest penalty
RIDGE_GRID = [10 ** (-4 + 6 * i / 49) for i in range(50)]   # mean-scale ridge penalties
GAMMA = 1.0                  # adaptive weight exponent: w_j = 1 / |beta_ridge_j|^GAMMA
SELECT_TOL = 1e-8            # |coef| above this counts as selected

# Thresholds reported in the paper (Section 4.3). The tuning script writes the
# values it finds to results/frozen_thresholds.json; later experiments use that
# file and fall back to these only if tuning has not been run.
PAPER_TAU = {"SFAL": 0.75, "StabilitySelection": 0.90}
TAU_GRID = [round(0.50 + 0.05 * i, 2) for i in range(11)]   # 0.50 ... 1.00

ENET_L1_RATIOS = [0.2, 0.5, 0.8, 0.95]

# ---- Data -----------------------------------------------------------------
P = 30
GROUP_SIZE = 6
GROUP_COEFS = [3.0, 2.0, -2.0, 1.5, -3.0]
INTERCEPT = 5.0
BENCH_LEVELS = {"low": 0.1, "moderate": 0.5, "high": 0.9}
BENCH_SEED0 = 1000           # seeds of the public benchmark files (1000 ... 1024)
BENCH_SPLIT_SEED = 42        # original 80/20 split

# Development data used only to choose thresholds (seeds not used elsewhere)
DEV_RHOS = [0.1, 0.5, 0.9]
DEV_NS = [100, 200]
DEV_SIGMAS = [1.0, 3.0]
DEV_REPS = 20                # 3 x 2 x 2 x 20 = 240 datasets
DEV_SEED0 = 500_000

# Stress tests: changes from the reference setting n=200, rho=0.9, sigma=1
STRESS_REPS = 50
STRESS_N_TEST = 2000
STRESS_SEED0 = 200_000
STRESS_SETTINGS = [
    ("Reference",        dict()),
    ("n = 50",           dict(n=50)),
    ("n = 100",          dict(n=100)),
    ("n = 500",          dict(n=500)),
    ("sigma = 2",        dict(sigma=2.0)),
    ("sigma = 3",        dict(sigma=3.0)),
    ("rho = 0.95",       dict(rho=0.95)),
    ("rho = 0.99",       dict(rho=0.99)),
    ("3 true per group", dict(k_true=3)),
    ("3 true, sigma = 3", dict(k_true=3, sigma=3.0)),
]
STRESS_REFERENCE = dict(n=200, rho=0.9, sigma=1.0, k_true=1)

# Semi-synthetic data: real predictors, simulated response with known truth
SEMI_DATASETS = {"Diabetes": 3, "Wine": 3, "Breast cancer": 5}   # number of true features
SEMI_REPS = 50
SEMI_SNR = 4.0               # Var(signal) / Var(noise)
SEMI_SEED0 = 300_000

# Real diabetes outcome
REAL_SPLITS = 50

# Methods in display order; the six sparse baselines are compared with SFAL.
METHODS = ["OLS", "Lasso-CV", "Lasso-1SE", "Lasso-BIC", "Elastic Net",
           "Adaptive Lasso", "Stability Selection", "SFAL"]
SPARSE_BASELINES = ["Lasso-CV", "Lasso-1SE", "Lasso-BIC", "Elastic Net",
                    "Adaptive Lasso", "Stability Selection"]


def frozen_thresholds():
    """Thresholds fixed on development data (or the paper's values if not tuned yet)."""
    if FROZEN_FILE.exists():
        d = json.loads(FROZEN_FILE.read_text())
        return {"SFAL": d["SFAL"], "StabilitySelection": d["StabilitySelection"]}
    print(f"[config] {FROZEN_FILE.name} not found: using the paper's thresholds {PAPER_TAU}. "
          "Run experiments/01_tune_threshold.py to fix them on development data.")
    return dict(PAPER_TAU)
