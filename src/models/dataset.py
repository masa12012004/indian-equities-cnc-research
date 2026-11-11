"""Phase 4 — training dataset from the Phase 2 feature store.

Loads the `features` table (point-in-time, one row per symbol/date), and exposes
the feature matrix, the two targets, sample weights and the date/group vectors
the validators need.

Targets:
  * y_bin   — triple-barrier upper-barrier-first (tb_label == 1), the classifier
              target that feeds meta-labelling and calibrated probabilities.
  * y_rank  — forward 21d residual return, the continuous target for rank-IC and
              cross-sectional selection.
Sample weights = López de Prado label uniqueness (overlapping labels otherwise
inflate CV scores — the single biggest trap here).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.ingest import store

META_COLS = {"symbol", "date", "available_at", "tb_label", "fwd_ret_21",
             "fwd_resid_21", "uniqueness", "year"}


def load(min_uniqueness: float = 0.0) -> dict:
    con = store.connect(read_only=True)
    cols = [r[1] for r in con.execute("PRAGMA table_info('features')").fetchall()]
    df = con.execute("SELECT * FROM features WHERE tb_label IS NOT NULL "
                     "AND fwd_resid_21 IS NOT NULL").df()
    con.close()

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "symbol"]).reset_index(drop=True)
    feature_cols = [c for c in cols if c not in META_COLS]

    X = df[feature_cols].astype("float32")
    y_bin = (df["tb_label"] == 1).astype("int8").to_numpy()
    y_rank = df["fwd_resid_21"].astype("float32").to_numpy()
    fwd = df["fwd_ret_21"].astype("float32").to_numpy()
    w = df["uniqueness"].fillna(df["uniqueness"].median()).astype("float32").to_numpy()
    dates = df["date"].to_numpy()
    symbols = df["symbol"].to_numpy()

    return {"X": X, "y_bin": y_bin, "y_rank": y_rank, "fwd": fwd, "w": w,
            "dates": dates, "symbols": symbols, "feature_cols": feature_cols,
            "n": len(df)}
