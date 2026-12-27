"""Section 5.3: real predictors (Diabetes, Wine, Breast Cancer) with a simulated
response whose true features are known (50 repetitions each, SNR 4).

Outputs
  results/raw/semi_synthetic_results.csv
  results/tables/table3_semi_synthetic
  results/tables/semi_synthetic_tests
"""
from _common import C, method_order, summarize, write_table

from sfal import data
from sfal.metrics import paired_tests
from sfal.runner import run, save

SHOW = ["Lasso-CV", "Adaptive Lasso", "Stability Selection", "SFAL"]


def main():
    taus = C.frozen_thresholds()
    res, _ = run(data.semi_synthetic(), taus, "semi-synthetic")
    save(res, "semi_synthetic_results.csv")

    # the true set changes between repetitions, so between-dataset Jaccard is not meaningful
    summ = method_order(summarize(res, "source", with_jaccard=False))
    t3 = summ[summ.index.get_level_values("method").isin(SHOW)][
        ["kept", "precision", "recall", "F1", "exact", "test_RMSE"]]
    print("\nTable 3:\n", write_table(t3, "table3_semi_synthetic").to_string())
    write_table(summ, "semi_synthetic_all")

    tests = paired_tests(res, "source")
    write_table(tests.set_index(["source", "comparison"]), "semi_synthetic_tests", floatfmt=4)
    print("\nLargest Holm-adjusted p per dataset:",
          tests.groupby("source")["p_holm"].max().round(4).to_dict())


if __name__ == "__main__":
    main()
