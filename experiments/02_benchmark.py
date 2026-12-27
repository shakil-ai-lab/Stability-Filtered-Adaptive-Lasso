"""Sections 5.1 and 5.5: the 75 public benchmark datasets.

Outputs
  results/raw/benchmark_results.csv          one row per dataset x method
  results/raw/benchmark_frequencies.csv      SFAL / stability-selection frequencies
  results/tables/table1_benchmark_rho0.9     Table 1
  results/tables/benchmark_all_levels        same measures at rho 0.1 / 0.5 / 0.9
  results/tables/benchmark_tests             Wilcoxon + Holm + bootstrap CI on F1
  results/tables/threshold_sensitivity       F1 vs tau at rho 0.9 (Figure 4)
  results/figures/fig1, fig2, fig4
"""
import argparse

import numpy as np
from _common import C, method_order, pd, summarize, write_table

from sfal import data, plots
from sfal.estimators import select_by_frequency
from sfal.metrics import paired_tests, selection_scores
from sfal.runner import run, save


def threshold_curve(freqs, condition="high"):
    """Mean F1 at each tau on one correlation level, from the stored frequencies."""
    f = freqs[freqs.condition == condition]
    out = {}
    for method, key in (("SFAL", "SFAL"), ("Stability Selection", "StabilitySelection")):
        sub = f[f.method == method]
        vals = []
        for tau in C.TAU_GRID:
            scores = [selection_scores(select_by_frequency(g.sort_values("feature").frequency.to_numpy(), tau),
                                       g.sort_values("feature")["true"].to_numpy())["F1"]
                      for _, g in sub.groupby("dataset")]
            vals.append(np.mean(scores))
        out[key] = vals
    return pd.DataFrame(out, index=pd.Index(C.TAU_GRID, name="tau"))


def main(fig1_dataset="high_1"):
    taus = C.frozen_thresholds()
    res, freqs = run(data.load_benchmark(), taus, "benchmark")
    save(res, "benchmark_results.csv")
    save(freqs, "benchmark_frequencies.csv")

    summ = method_order(summarize(res, "condition"))
    write_table(summ, "benchmark_all_levels")
    t1 = summ.xs("high", level="condition")[
        ["kept", "precision", "recall", "F1", "exact", "jaccard", "coef_RMSE", "test_RMSE"]]
    print("\nTable 1 (rho = 0.9):\n", write_table(t1, "table1_benchmark_rho0.9").to_string())

    tests = paired_tests(res, "condition")
    write_table(tests.set_index(["condition", "comparison"]), "benchmark_tests", floatfmt=4)
    print("\nPaired tests on F1 (SFAL minus baseline):\n",
          tests[["condition", "baseline", "mean_diff", "ci_low", "ci_high", "p_holm"]].round(4).to_string())

    q = res[res.condition == "high"].groupby("method")["q"].mean().dropna()
    print("\nMean features per half-sample at rho 0.9 (q):", q.round(1).to_dict())
    overall = res.groupby("method")[["kept", "F1"]].mean()
    print("All 75 datasets:", overall.loc[["Lasso-CV", "SFAL"]].round(2).to_dict("index"))

    # Figure 1: frequencies on one rho = 0.9 dataset (fixed choice, not cherry-picked)
    f1 = freqs[freqs.dataset == fig1_dataset].sort_values("feature")
    ss, sf = f1[f1.method == "Stability Selection"], f1[f1.method == "SFAL"]
    plots.fig1_frequencies(ss.frequency.to_numpy(), sf.frequency.to_numpy(),
                           sf["true"].to_numpy(), taus["StabilitySelection"], taus["SFAL"],
                           dataset=f"{fig1_dataset}, \u03c1 = 0.9")
    plots.fig2_f1_bars(summ)

    curve = threshold_curve(freqs)
    write_table(curve, "threshold_sensitivity")
    plots.fig4_threshold(C.TAU_GRID, curve["SFAL"], curve["StabilitySelection"],
                         taus["SFAL"], taus["StabilitySelection"])
    print("\nThreshold sensitivity (rho 0.9):\n", curve.round(3).to_string())
    print(f"Figures written to {C.FIG_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig1-dataset", default="high_1")
    main(ap.parse_args().fig1_dataset)
