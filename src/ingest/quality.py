"""Phase 1 — data-quality suite.

Per-symbol checks over the adjusted OHLCV panel: coverage vs the trading
calendar, zero-volume days, stale prints, >6σ price spikes, and internal OHLC
consistency. Runs off the DuckDB store so nothing large is held in pandas.

Trading-calendar note: without an exact NSE holiday list, "expected" days are
counted as weekday (business) days in each symbol's window. NSE closes ~12–15
days/year for holidays, so a few % of "missing" days are holidays, not gaps —
the report states this so the number is not over-read.
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

SPIKE_SIGMA = 6.0
SPIKE_WINDOW = 63


def per_symbol_quality(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    base = con.execute("""
        SELECT symbol,
               count(*)                       AS n_bars,
               min(date)                      AS first_date,
               max(date)                      AS last_date,
               sum(CASE WHEN volume = 0 OR volume IS NULL THEN 1 ELSE 0 END) AS zero_vol_days,
               sum(CASE WHEN high < low OR close > high OR close < low
                        OR open > high OR open < low THEN 1 ELSE 0 END)      AS ohlc_violations
        FROM ohlcv GROUP BY symbol
    """).df()

    # Coverage vs an approximate NSE trading calendar. NSE trades ~250 days/yr
    # against ~261 weekday business days, i.e. ~12–15 holidays/yr, so expected
    # trading days ≈ business_days × NSE_TRADING_FACTOR. Without an exact holiday
    # list this keeps a fully-covered symbol near 0% missing instead of ~5%.
    NSE_TRADING_FACTOR = 0.955
    exp = []
    for _, r in base.iterrows():
        bdays = len(pd.bdate_range(r["first_date"], r["last_date"]))
        exp.append(bdays)
    base["business_days"] = exp
    base["expected_trading_days"] = (base["business_days"] * NSE_TRADING_FACTOR).round().astype(int)
    base["missing_pct"] = (1 - base["n_bars"] / base["expected_trading_days"].clip(lower=1)).clip(lower=0)

    # per-symbol spikes + stale prints need the series; do it in one pass
    spikes, stale = _spikes_and_stale(con)
    base = base.merge(spikes, on="symbol", how="left").merge(stale, on="symbol", how="left")
    base["spikes_6sigma"] = base["spikes_6sigma"].fillna(0).astype(int)
    base["stale_days"] = base["stale_days"].fillna(0).astype(int)
    return base.sort_values("symbol").reset_index(drop=True)


def _spikes_and_stale(con: duckdb.DuckDBPyConnection):
    df = con.execute("SELECT symbol, date, close FROM ohlcv ORDER BY symbol, date").df()
    df["logret"] = df.groupby("symbol")["close"].transform(lambda s: np.log(s / s.shift(1)))
    roll = df.groupby("symbol")["logret"].transform(
        lambda s: s.rolling(SPIKE_WINDOW, min_periods=20).std())
    df["is_spike"] = df["logret"].abs() > SPIKE_SIGMA * roll
    df["is_stale"] = df.groupby("symbol")["close"].transform(lambda s: s.diff() == 0)
    spikes = df.groupby("symbol")["is_spike"].sum().rename("spikes_6sigma").reset_index()
    stale = df.groupby("symbol")["is_stale"].sum().rename("stale_days").reset_index()
    return spikes, stale


def summarise(q: pd.DataFrame) -> dict:
    return {
        "symbols": int(len(q)),
        "median_bars": int(q["n_bars"].median()),
        "min_bars": int(q["n_bars"].min()),
        "max_bars": int(q["n_bars"].max()),
        "earliest": str(q["first_date"].min()),
        "latest": str(q["last_date"].max()),
        "median_missing_pct": float(q["missing_pct"].median()),
        "symbols_missing_gt_5pct": int((q["missing_pct"] > 0.05).sum()),
        "total_zero_vol_days": int(q["zero_vol_days"].sum()),
        "total_stale_days": int(q["stale_days"].sum()),
        "total_spikes_6sigma": int(q["spikes_6sigma"].sum()),
        "total_ohlc_violations": int(q["ohlc_violations"].sum()),
    }
