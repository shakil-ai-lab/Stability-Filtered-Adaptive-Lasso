"""Section 5.4: the real Diabetes outcome (Efron et al., 2004), 50 random 80/20 splits.

The true features are unknown, so only prediction, the number kept, how often
each predictor is kept, and agreement between splits (mean pairwise Jaccard)
are reported.

Outputs
  results/raw/real_diabetes_results.csv
  results/tables/real_diabetes_summary
  results/tables/real_diabetes_selection_frequency
"""
import numpy as np
from _common import C, method_order, pd, write_table
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split

from sfal import data
from sfal.estimators import fit_all_methods
from sfal.metrics import mean_jaccard, test_rmse
from sfal.runner import n_jobs, save


def _one(r, X, y, taus):
    tr, te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=r)
    fits = fit_all_methods(X[tr], y[tr], seed=r, taus=taus)
    return [dict(split=r, method=m, kept=int((np.abs(f["coef"]) > C.SELECT_TOL).sum()),
                 test_RMSE=test_rmse(f["coef"], f["intercept"], X[te], y[te]),
                 selected=(np.abs(f["coef"]) > C.SELECT_TOL).astype(int).tolist())
            for m, f in fits.items()]


def main():
    taus = C.frozen_thresholds()
    X, y, names = data.diabetes_outcome()
    print(f"[real] diabetes outcome, {C.REAL_SPLITS} splits ...", flush=True)
    rows = Parallel(n_jobs=n_jobs())(delayed(_one)(r, X, y, taus) for r in range(C.REAL_SPLITS))
    df = pd.DataFrame([x for rr in rows for x in rr])
    save(df.assign(selected=df.selected.map(lambda s: "".join(map(str, s)))), "real_diabetes_results.csv")

    g = df.groupby("method", sort=False)
    summ = pd.DataFrame({"kept": g.kept.mean(), "test_RMSE": g.test_RMSE.mean(),
                         "test_RMSE_sd": g.test_RMSE.std(),
                         "jaccard": g.selected.apply(lambda s: mean_jaccard([np.array(v, bool) for v in s]))})
    summ.loc["OLS", "jaccard"] = np.nan
    summ = method_order(summ)
    print("\n", write_table(summ, "real_diabetes_summary").to_string())

    freq = pd.DataFrame({m: np.mean(np.vstack(s.selected.to_list()), axis=0)
                         for m, s in g}, index=pd.Index(names, name="feature"))
    write_table(freq[[m for m in C.METHODS if m in freq]], "real_diabetes_selection_frequency", 2)
    sf = freq["SFAL"].sort_values(ascending=False)
    print("\nShare of splits in which SFAL kept each predictor:\n", sf.round(2).to_string())
    print("Kept in every split:", list(sf[sf >= 1].index))


if __name__ == "__main__":
    main()
