"""Section 5.2: stress tests (10 settings x 50 datasets, 2,000 fresh test rows each).

Outputs
  results/raw/stress_results.csv
  results/tables/table2_stress         Table 2 (F1 of four methods, SFAL recall, test RMSE)
  results/tables/stress_all            every measure for every method
  results/tables/stress_tests          Wilcoxon + Holm on F1, per setting
  results/figures/fig3_stress_precision_recall.png
"""
from _common import C, method_order, pd, summarize, write_table

from sfal import data, plots
from sfal.metrics import paired_tests
from sfal.runner import run, save


def main():
    taus = C.frozen_thresholds()
    res, _ = run(data.stress_sets(), taus, "stress")
    save(res, "stress_results.csv")

    summ = method_order(summarize(res, "setting"))
    write_table(summ, "stress_all")

    order = [s for s, _ in C.STRESS_SETTINGS]
    get = lambda m, c: summ.xs(m, level="method")[c].reindex(order)  # noqa: E731
    t2 = pd.DataFrame({"F1 Lasso-CV": get("Lasso-CV", "F1"),
                       "F1 Adaptive": get("Adaptive Lasso", "F1"),
                       "F1 Stability": get("Stability Selection", "F1"),
                       "F1 SFAL": get("SFAL", "F1"),
                       "Recall SFAL": get("SFAL", "recall"),
                       "Exact SFAL": get("SFAL", "exact"),
                       "RMSE Lasso-CV": get("Lasso-CV", "test_RMSE"),
                       "RMSE SFAL": get("SFAL", "test_RMSE")})
    print("\nTable 2:\n", write_table(t2, "table2_stress", floatfmt=2).to_string())

    tests = paired_tests(res, "setting")
    write_table(tests.set_index(["setting", "comparison"]), "stress_tests", floatfmt=4)
    both = (tests[tests.baseline.isin(["Adaptive Lasso", "Stability Selection"])]
            .groupby("setting", sort=False)["significant_0.05"].all())
    print("\nSFAL significantly better than BOTH of its parts in:",
          [s for s, ok in both.items() if ok])

    plots.fig3_precision_recall(summ)
    print(f"Figure written to {C.FIG_DIR}")


if __name__ == "__main__":
    main()
