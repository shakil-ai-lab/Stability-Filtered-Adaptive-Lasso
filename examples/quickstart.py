"""Use SFAL on your own data in a few lines.

    python examples/quickstart.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfal import SFAL, LassoCV  # noqa: E402
from sfal.data import simulate  # noqa: E402

d = simulate(n=200, rho=0.9, sigma=1.0, seed=42)        # 30 predictors, 5 real (X1, X7, X13, X19, X25)
X, y = d["X"], d["y"]

lasso = LassoCV(random_state=0).fit(X, y)
sfal = SFAL(tau=0.75, random_state=0).fit(X, y)

names = np.array([f"X{j + 1}" for j in range(X.shape[1])], dtype=object)
print("Lasso-CV keeps:", list(names[lasso.selected_]))
print("SFAL keeps:    ", list(names[sfal.selected_]))
print("\nSFAL selection frequencies (out of 100 half-samples):")
for j in np.argsort(-sfal.frequencies_)[:10]:
    flag = "  <- kept" if sfal.selected_[j] else ""
    print(f"  {names[j]:>4}: {sfal.frequencies_[j]:.2f}{flag}")
print("\nRefitted coefficients:", dict(zip(names[sfal.selected_], sfal.coef_[sfal.selected_].round(3).tolist())))
print("Features with frequency between 0.4 and 0.75 are ones the data cannot separate:",
      list(names[(sfal.frequencies_ >= 0.4) & (sfal.frequencies_ < 0.75)]) or "none")
