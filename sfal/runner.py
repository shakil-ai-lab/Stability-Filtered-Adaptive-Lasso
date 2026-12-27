"""Run every method on a collection of datasets in parallel and collect tidy results."""
import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import config as C
from .estimators import fit_all_methods
from .metrics import evaluate

META_KEYS = ("dataset", "condition", "rho", "n", "sigma", "k_true", "setting", "source", "seed")


def n_jobs():
    return int(os.environ.get("SFAL_JOBS", -1))


def _one(d, taus):
    fits = fit_all_methods(d["X"], d["y"], seed=d["seed"], taus=taus)
    meta = {k: d[k] for k in META_KEYS if k in d}
    rows, freqs = [], []
    for m in C.METHODS:
        r = evaluate(fits[m], d.get("beta"), d.get("X_test"), d.get("y_test"))
        rows.append({**meta, "method": m, **r})
        if "frequencies" in fits[m]:
            for j, f in enumerate(fits[m]["frequencies"]):
                freqs.append({**meta, "method": m, "feature": j + 1, "frequency": f,
                              "true": bool(d["beta"][j] != 0) if d.get("beta") is not None else None})
        # keep selected sets for agreement (Jaccard) measures
        rows[-1]["selected"] = "".join("1" if abs(c) > C.SELECT_TOL else "0" for c in fits[m]["coef"])
    return rows, freqs


def run(datasets, taus, label=""):
    datasets = list(datasets)
    t0 = time.time()
    print(f"[{label}] {len(datasets)} datasets x {len(C.METHODS)} methods ...", flush=True)
    out = Parallel(n_jobs=n_jobs(), verbose=0)(delayed(_one)(d, taus) for d in datasets)
    rows = [r for o in out for r in o[0]]
    freqs = [f for o in out for f in o[1]]
    print(f"[{label}] done in {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(freqs)


def selected_matrix(strings):
    return [np.array([c == "1" for c in s]) for s in strings]


def save(df, name, folder=None):
    folder = folder or C.RAW_DIR
    folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(folder / name, index=False)
    return folder / name
