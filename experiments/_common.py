"""Shared helpers for the experiment scripts (puts the project root on sys.path)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sfal import config as C  # noqa: E402
from sfal.metrics import mean_jaccard  # noqa: E402
from sfal.runner import selected_matrix  # noqa: E402

COLS = ["kept", "precision", "recall", "F1", "exact", "coef_RMSE", "test_RMSE"]


def summarize(df, by, with_jaccard=True):
    """Mean of each measure per group and method (+ Jaccard agreement of selected sets)."""
    cols = [c for c in COLS + ["q"] if c in df]
    s = df.groupby([by, "method"], sort=False)[cols].mean()
    if with_jaccard:
        s["jaccard"] = df.groupby([by, "method"], sort=False)["selected"].apply(
            lambda x: mean_jaccard(selected_matrix(x)))
        s.loc[s.index.get_level_values("method") == "OLS", "jaccard"] = np.nan
    return s


def write_table(df, name, floatfmt=3):
    """Save a table as CSV and as Markdown (for the report)."""
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TABLE_DIR / f"{name}.csv")
    out = df.copy()
    for c in out.columns:
        if c == "exact" or c.startswith("exact"):
            out[c] = (100 * out[c]).round(0).astype("Int64").astype(str) + "%"
        elif pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].round(floatfmt)
    (C.TABLE_DIR / f"{name}.md").write_text(to_markdown(out), encoding="utf-8")
    return out


def to_markdown(df):
    """Markdown table without the optional 'tabulate' dependency."""
    d = df.reset_index() if not isinstance(df.index, pd.RangeIndex) else df
    head = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    for _, r in d.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    return "\n".join(lines) + "\n"


def method_order(df, level="method"):
    order = {m: i for i, m in enumerate(C.METHODS)}
    return df.sort_index(level=level, key=lambda idx: idx.map(lambda m: order.get(m, 99)),
                         sort_remaining=False)
