"""Phase 1 gate — reconcile our price series against an independent free source.

WHY THIS IS A RETURN TEST, NOT A LEVEL TEST
-------------------------------------------
Our series is split/bonus adjusted. Yahoo's `auto_adjust=True` close is split
AND dividend adjusted. Those two conventions differ by a multiplicative factor
that grows with cumulative dividends, so a dividend payer will always show
"ours > yahoo" at the level — GAIL at 7%, GULFOILLUB at 3.9% — even when both
series are perfectly correct. Gating on level agreement therefore fails the
project for a documented modelling choice rather than for a data defect.

Any adjustment convention is a *constant multiplicative rescale* of the level
series over a window containing no corporate action. Daily returns are invariant
to that rescale. So:

    return agreement   -> the data is right           (this is what GATES)
    level ratio        -> which convention is in use  (diagnostic only)

A ratio pinned near 1.00 means identical conventions; a ratio drifting slowly
above 1 means dividends; a ratio sitting at a clean 2.0 or 0.5 means one series
applied a split the other did not — a real bug, and one the old level test
buried among the dividend noise (see IRISDOREME at exactly 2.00x).

Network-dependent and best-effort: if Yahoo is unreachable the check is reported
as SKIPPED rather than failing the gate spuriously.
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

RETURN_TOLERANCE = 0.01   # 1% max abs daily-return difference — the real gate
LEVEL_TOLERANCE = 0.02    # 2% level agreement — reported, not gated
WINDOW_DAYS = 45          # calendar days of overlap to compare returns over
MIN_OVERLAP = 8           # need this many shared bars for the test to mean anything


def reconcile_sample(con: duckdb.DuckDBPyConnection, n: int = 20,
                     seed: int = 7) -> pd.DataFrame:
    try:
        import yfinance as yf
    except ImportError:
        return pd.DataFrame({"status": ["SKIPPED: yfinance not installed"]})

    # sample recent dates (last ~3y) so Yahoo reliably has the bars
    sample = con.execute(f"""
        SELECT symbol, date, close AS our_close
        FROM ohlcv
        WHERE date >= (SELECT max(date) FROM ohlcv) - INTERVAL 3 YEAR
        USING SAMPLE {max(n * 3, 30)} ROWS (reservoir, {seed})
    """).df()
    if sample.empty:
        return pd.DataFrame({"status": ["SKIPPED: no rows to sample"]})

    rows = []
    for sym in sample["symbol"].drop_duplicates():
        if len(rows) >= n:
            break
        anchor = pd.to_datetime(sample[sample["symbol"] == sym].iloc[0]["date"])
        start = (anchor - pd.Timedelta(days=WINDOW_DAYS)).date()
        end = (anchor + pd.Timedelta(days=WINDOW_DAYS)).date()

        ours = con.execute("""
            SELECT date, close FROM ohlcv
            WHERE symbol = ? AND date BETWEEN ? AND ? ORDER BY date
        """, [sym, start, end]).df()

        base = {"symbol": sym, "date": anchor.date()}
        if len(ours) < MIN_OVERLAP:
            rows.append({**base, "note": "too few local bars", "n_overlap": len(ours)})
            continue

        try:
            y = yf.Ticker(f"{sym}.NS").history(
                start=start.isoformat(), end=end.isoformat(), auto_adjust=True)
        except Exception as e:  # noqa: BLE001 — network issues degrade gracefully
            rows.append({**base, "note": f"err:{str(e)[:30]}"})
            continue
        if y is None or y.empty:
            rows.append({**base, "note": "no yahoo data"})
            continue

        rows.append(_compare(base, ours, y))

    out = pd.DataFrame(rows)
    for c in ("max_ret_diff", "level_ratio", "pct_diff", "our_close",
              "yahoo_close", "n_overlap", "ratio_drift"):
        if c not in out.columns:
            out[c] = np.nan
    return out


def _compare(base: dict, ours: pd.DataFrame, yahoo: pd.DataFrame) -> dict:
    o = ours.copy()
    o["date"] = pd.to_datetime(o["date"]).dt.normalize()
    y = yahoo.reset_index()
    dcol = "Date" if "Date" in y.columns else y.columns[0]
    ydates = pd.to_datetime(y[dcol])
    try:
        ydates = ydates.dt.tz_localize(None)
    except (TypeError, AttributeError):
        pass
    y = pd.DataFrame({"date": ydates.dt.normalize(),
                      "yahoo_close": pd.to_numeric(y["Close"], errors="coerce")})

    j = o.merge(y, on="date", how="inner").sort_values("date").dropna()
    if len(j) < MIN_OVERLAP:
        return {**base, "note": "too few overlapping bars", "n_overlap": int(len(j))}

    # --- the gate: returns, invariant to any adjustment convention ---
    j["our_ret"] = j["close"].pct_change()
    j["yahoo_ret"] = j["yahoo_close"].pct_change()
    d = (j["our_ret"] - j["yahoo_ret"]).abs().dropna()
    max_ret_diff = float(d.max()) if len(d) else np.nan

    # --- the diagnostic: what does the level ratio say about conventions? ---
    ratio = (j["close"] / j["yahoo_close"]).replace([np.inf, -np.inf], np.nan).dropna()
    level_ratio = float(ratio.median()) if len(ratio) else np.nan
    ratio_drift = (float(ratio.max() / ratio.min() - 1)
                   if len(ratio) and ratio.min() > 0 else np.nan)

    last = j.iloc[-1]
    level_pct = abs(float(last["close"]) / float(last["yahoo_close"]) - 1)

    if not np.isfinite(max_ret_diff):
        note = "no return overlap"
    elif max_ret_diff > RETURN_TOLERANCE:
        note = "MISMATCH"                       # genuine data disagreement
    elif np.isfinite(level_ratio) and abs(level_ratio - 1) > 0.25:
        # returns agree but levels differ by a clean factor -> split convention
        note = f"ok (scale {level_ratio:.2f}x CHECK SPLIT)"
    elif level_pct > LEVEL_TOLERANCE:
        note = "ok (dividend-adjust diff)"      # expected and documented
    else:
        note = "ok"

    return {**base, "our_close": round(float(last["close"]), 2),
            "yahoo_close": round(float(last["yahoo_close"]), 2),
            "pct_diff": round(level_pct, 4),
            "max_ret_diff": round(max_ret_diff, 5) if np.isfinite(max_ret_diff) else None,
            "level_ratio": round(level_ratio, 4) if np.isfinite(level_ratio) else None,
            "ratio_drift": round(ratio_drift, 4) if np.isfinite(ratio_drift) else None,
            "n_overlap": int(len(j)), "note": note}
