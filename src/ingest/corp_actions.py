"""Phase 1 — corporate-action handling.

IIFL's daily history is already adjusted for splits and bonuses (verified: a
known 1:1 bonus produces no price discontinuity), so the store's `close` is the
ADJUSTED series the backtester needs for returns. This module therefore does
NOT re-apply splits; instead it:

  1. VERIFIES adjustment integrity — scans for residual split/bonus-like
     overnight jumps (a clean fractional ratio at a large gap) that would betray
     an unadjusted series slipping through, and flags them for the quality report.
  2. Documents the limitations honestly for the gate:
       - unadjusted series: NOT available free from IIFL (would need NSE bhavcopy);
         tradability checks therefore use the adjusted price as an approximation.
       - ordinary dividends: not adjusted in IIFL's series and not modelled here.

A flagged jump is not necessarily an error — a genuine ±25% single-day move
exists — so these are surfaced for review, not silently "corrected".
"""

from __future__ import annotations

import duckdb
import numpy as np

# Overnight |return| above this is treated as a candidate corporate-action /
# data discontinuity worth flagging.
JUMP_THRESHOLD = 0.25
# Common split/bonus ratios; an overnight price multiple near one of these is
# split-like rather than a real move.
COMMON_RATIOS = [2, 3, 4, 5, 10, 1.5, 2.5, 1.2, 1.1, 1.25, 6, 8]


def verify_adjustment(con: duckdb.DuckDBPyConnection) -> "pd.DataFrame":
    """Return a frame of suspected residual split/bonus discontinuities:
    (symbol, date, prev_close, close, overnight_ret, nearest_ratio, ratio_err)."""
    df = con.execute("""
        SELECT symbol, date, close,
               lag(close) OVER (PARTITION BY symbol ORDER BY date) AS prev_close
        FROM ohlcv
    """).df()
    df = df.dropna(subset=["prev_close"])
    df = df[df["prev_close"] > 0]
    df["overnight_ret"] = df["close"] / df["prev_close"] - 1.0
    flagged = df[df["overnight_ret"].abs() >= JUMP_THRESHOLD].copy()
    if flagged.empty:
        flagged["nearest_ratio"] = []
        flagged["ratio_err"] = []
        return flagged[["symbol", "date", "prev_close", "close",
                        "overnight_ret", "nearest_ratio", "ratio_err"]]

    ratios = np.array(COMMON_RATIOS, dtype=float)
    # price multiple in either direction (split down or reverse-split up)
    mult = np.where(flagged["overnight_ret"].values < 0,
                    flagged["prev_close"].values / flagged["close"].values,
                    flagged["close"].values / flagged["prev_close"].values)
    idx = np.abs(np.subtract.outer(mult, ratios)).argmin(axis=1)
    flagged["nearest_ratio"] = ratios[idx]
    flagged["ratio_err"] = np.abs(mult - ratios[idx]) / ratios[idx]
    return flagged[["symbol", "date", "prev_close", "close",
                    "overnight_ret", "nearest_ratio", "ratio_err"]].reset_index(drop=True)
