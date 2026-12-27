"""Section 4.3: choose the thresholds on 240 development datasets, then freeze them.

Development data (rho 0.1/0.5/0.9, n 100/200, sigma 1/3, 20 each) use seeds
that no other experiment uses. For every dataset the selection frequencies of
SFAL and of stability selection are computed once; each threshold in
0.50, 0.55, ..., 1.00 is then scored by mean F1. The best value per method is
written to results/frozen_thresholds.json and used by every later script.
"""
import json

from _common import C, pd, write_table
from joblib import Parallel, delayed

from sfal import data
from sfal.estimators import resampling_frequencies, select_by_frequency
from sfal.metrics import selection_scores
from sfal.runner import n_jobs, save


def _one(d):
    f = resampling_frequencies(d["X"], d["y"], seed=d["seed"])
    rows = []
    for method, freq in f.items():
        for tau in C.TAU_GRID:
            s = selection_scores(select_by_frequency(freq, tau), d["beta"])
            rows.append(dict(dataset=d["dataset"], rho=d["rho"], n=d["n"], sigma=d["sigma"],
                             method=method, tau=tau, F1=s["F1"]))
    return rows


def main():
    sets = list(data.development_sets())
    print(f"[tune] {len(sets)} development datasets ...", flush=True)
    rows = Parallel(n_jobs=n_jobs())(delayed(_one)(d) for d in sets)
    df = pd.DataFrame([r for rr in rows for r in rr])
    save(df, "threshold_tuning_raw.csv")

    table = df.groupby(["tau", "method"])["F1"].mean().unstack("method")
    write_table(table, "threshold_tuning")
    best = {m: float(table[m].idxmax()) for m in table.columns}
    frozen = {**best, "mean_F1": {m: float(table[m].max()) for m in table.columns},
              "n_development_datasets": len(sets)}
    C.FROZEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    C.FROZEN_FILE.write_text(json.dumps(frozen, indent=2))
    print(table.round(3).to_string())
    print(f"[tune] frozen thresholds: SFAL tau={best['SFAL']:.2f} "
          f"(F1 {table['SFAL'].max():.3f}), stability selection tau={best['StabilitySelection']:.2f} "
          f"(F1 {table['StabilitySelection'].max():.3f})  (paper: 0.75 / 0.90)")


if __name__ == "__main__":
    main()
