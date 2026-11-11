#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
swing_signals.py — Regime/bias/trend-aware swing-trade signal generator.

Reads the screened universe (data/universe/S*_screener_*.csv) and daily OHLCV
for each stock, computes trend / bias / volatility features and a market-wide
regime from cross-sectional breadth, then emits long-only swing-trade
candidates (~1-month horizon) with entry / stop / target levels.

This is a SIGNAL GENERATOR, not the final system. It deliberately stops short
of two later, gated stages in QUANT_SWING_SYSTEM_SPEC.md:
  * position sizing / convex portfolio optimisation  -> Phase 5
  * event-driven, cost-netted walk-forward backtest    -> Phase 6
Signals here are computed strictly as of the latest available daily close
(no lookahead): every indicator uses only rolling/expanding history.

OHLCV is loaded from the first location that exists, per symbol:
  data/raw/<SYMBOL>.csv   (bulk_fetch_ohlcv.py target)
  data/<SYMBOL>/1d.csv    (iifl_fetch_ohlcv.py multi-timeframe output)
  <SYMBOL>_2y_daily.csv   (root single-file export)
each with columns: datetime, open, high, low, close, volume.

Usage
-----
    python swing_signals.py                 # all symbols with local OHLCV
    python swing_signals.py --top 30        # print the 30 best candidates
    python swing_signals.py --symbols RELIANCE,INFY
"""

from __future__ import annotations

import argparse
import glob
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
UNIVERSE_GLOB = "data/universe/S*_screener_*.csv"
RAW_DIR = HERE / "data" / "raw"
REPORTS_DIR = HERE / "data" / "reports"

MIN_BARS = 60          # need at least this many daily bars to say anything
LONG_BARS = 252        # bars needed for 200DMA / 12m momentum


# --------------------------------------------------------------------------- #
#  Universe
# --------------------------------------------------------------------------- #

def load_universe() -> pd.DataFrame:
    """Union of the five screen CSVs, deduped to one row per NSE symbol, tagged
    with all sleeve memberships and n_screens_hit (a multi-sleeve hit is itself
    a signal, per the spec)."""
    frames = []
    for f in sorted(glob.glob(str(HERE / UNIVERSE_GLOB))):
        d = pd.read_csv(f)
        if "nse_symbol" in d.columns:
            frames.append(d[["nse_symbol", "company_name", "screen_id", "market_cap_cr"]])
    if not frames:
        return pd.DataFrame(columns=["nse_symbol", "company_name", "sleeves",
                                     "n_screens_hit", "market_cap_cr"])
    u = pd.concat(frames, ignore_index=True).dropna(subset=["nse_symbol"])
    u["nse_symbol"] = u["nse_symbol"].astype(str).str.strip().str.upper()

    grp = u.groupby("nse_symbol")
    out = pd.DataFrame({
        "company_name": grp["company_name"].first(),
        "sleeves": grp["screen_id"].apply(lambda s: ",".join(sorted(set(s.dropna())))),
        "n_screens_hit": grp["screen_id"].nunique(),
        "market_cap_cr": grp["market_cap_cr"].max(),
    }).reset_index()
    return out


# --------------------------------------------------------------------------- #
#  OHLCV loading
# --------------------------------------------------------------------------- #

def load_ohlcv(symbol: str) -> pd.DataFrame | None:
    candidates = [
        RAW_DIR / f"{symbol}.csv",
        HERE / "data" / symbol / "1d.csv",
        HERE / f"{symbol}_2y_daily.csv",
    ]
    for path in candidates:
        if path.is_file():
            try:
                df = pd.read_csv(path)
            except Exception:
                continue
            cols = {c.lower(): c for c in df.columns}
            need = ("datetime", "open", "high", "low", "close", "volume")
            if not all(c in cols for c in need):
                continue
            df = df.rename(columns={cols[c]: c for c in need})
            df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
            for c in ("open", "high", "low", "close", "volume"):
                df[c] = pd.to_numeric(df[c], errors="coerce")
            df = (df.dropna(subset=["datetime", "close"])
                    .drop_duplicates(subset="datetime", keep="last")
                    .sort_values("datetime")
                    .reset_index(drop=True))
            # collapse any intraday bars to a single daily bar (safety)
            if df["datetime"].dt.normalize().duplicated().any():
                df = _to_daily(df)
            return df if len(df) >= MIN_BARS else None
    return None


def _to_daily(df: pd.DataFrame) -> pd.DataFrame:
    g = df.set_index("datetime").groupby(pd.Grouper(freq="1D"))
    out = pd.DataFrame({
        "open": g["open"].first(), "high": g["high"].max(),
        "low": g["low"].min(), "close": g["close"].last(),
        "volume": g["volume"].sum(),
    }).dropna(subset=["close"]).reset_index()
    return out


# --------------------------------------------------------------------------- #
#  Indicators (vectorised, no TA-Lib dependency)
# --------------------------------------------------------------------------- #

def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0.0)
    down = -delta.clip(upper=0.0)
    roll_up = up.ewm(alpha=1 / n, min_periods=n, adjust=False).mean()
    roll_dn = down.ewm(alpha=1 / n, min_periods=n, adjust=False).mean()
    rs = roll_up / roll_dn.replace(0.0, np.nan)
    return 100 - 100 / (1 + rs)


def _atr(high, low, close, n: int = 14) -> pd.Series:
    prev = close.shift(1)
    tr = pd.concat([(high - low), (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, min_periods=n, adjust=False).mean()


def _adx(high, low, close, n: int = 14) -> pd.Series:
    up_move = high.diff()
    dn_move = -low.diff()
    plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)
    prev = close.shift(1)
    tr = pd.concat([(high - low), (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / n, min_periods=n, adjust=False).mean()
    plus_di = 100 * pd.Series(plus_dm, index=high.index).ewm(alpha=1 / n, min_periods=n, adjust=False).mean() / atr
    minus_di = 100 * pd.Series(minus_dm, index=high.index).ewm(alpha=1 / n, min_periods=n, adjust=False).mean() / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    return dx.ewm(alpha=1 / n, min_periods=n, adjust=False).mean()


def _hurst(close: pd.Series, max_lag: int = 40) -> float:
    """Rescaled-range Hurst exponent on log returns of the last window.
    >0.5 trending, <0.5 mean-reverting, ~0.5 random walk."""
    x = np.log(close.dropna().values[-120:])
    if len(x) < 60:
        return np.nan
    lags = range(2, min(max_lag, len(x) // 2))
    tau = [np.std(x[lag:] - x[:-lag]) for lag in lags]
    tau = np.array(tau)
    good = tau > 0
    if good.sum() < 4:
        return np.nan
    poly = np.polyfit(np.log(np.array(list(lags))[good]), np.log(tau[good]), 1)
    return float(poly[0])


def _ret(close: pd.Series, n: int) -> float:
    if len(close) <= n:
        return np.nan
    return float(close.iloc[-1] / close.iloc[-1 - n] - 1.0)


# --------------------------------------------------------------------------- #
#  Per-symbol feature snapshot (as of latest close)
# --------------------------------------------------------------------------- #

def compute_features(df: pd.DataFrame) -> dict:
    close, high, low = df["close"], df["high"], df["low"]
    n = len(df)
    sma = {p: float(close.rolling(p).mean().iloc[-1]) if n >= p else np.nan
           for p in (20, 50, 100, 200)}
    rsi = _rsi(close).iloc[-1]
    adx = _adx(high, low, close).iloc[-1]
    atr = _atr(high, low, close).iloc[-1]
    px = float(close.iloc[-1])
    logret = np.log(close / close.shift(1))
    vol_annual = float(logret.tail(21).std() * np.sqrt(252)) if n >= 22 else np.nan
    ret_21, ret_63 = _ret(close, 21), _ret(close, 63)
    ret_126, ret_252 = _ret(close, 126), _ret(close, 252)
    mom_12_1 = (ret_252 - ret_21) if (not np.isnan(ret_252) and not np.isnan(ret_21)) else np.nan
    hi_252 = float(close.tail(min(n, 252)).max())
    return {
        "asof": df["datetime"].iloc[-1].date().isoformat(),
        "bars": n,
        "close": px,
        "sma20": sma[20], "sma50": sma[50], "sma100": sma[100], "sma200": sma[200],
        "rsi": float(rsi) if pd.notna(rsi) else np.nan,
        "adx": float(adx) if pd.notna(adx) else np.nan,
        "atr": float(atr) if pd.notna(atr) else np.nan,
        "atr_pct": float(atr / px) if pd.notna(atr) else np.nan,
        "vol_annual": vol_annual,
        "ret_21": ret_21, "ret_63": ret_63, "ret_126": ret_126, "ret_252": ret_252,
        "mom_12_1": mom_12_1,
        "dist_200dma_atr": float((px - sma[200]) / atr) if (pd.notna(sma[200]) and pd.notna(atr)) else np.nan,
        "pct_from_52w_high": float(px / hi_252 - 1.0),
        "hurst": _hurst(close),
    }


# --------------------------------------------------------------------------- #
#  Market regime (cross-sectional breadth)
# --------------------------------------------------------------------------- #

@dataclass
class MarketRegime:
    regime: str            # RISK_ON / NEUTRAL / RISK_OFF
    vol_state: str         # NORMAL_VOL / HIGH_VOL
    breadth_above_200: float
    breadth_above_50: float
    median_ret_63: float
    median_vol_annual: float
    n: int

    def summary(self) -> str:
        return (f"MARKET REGIME: {self.regime} / {self.vol_state}  "
                f"(breadth>200DMA={self.breadth_above_200:.0%}, "
                f">50DMA={self.breadth_above_50:.0%}, "
                f"median 3M ret={self.median_ret_63:+.1%}, "
                f"median vol={self.median_vol_annual:.0%}, n={self.n})")


def compute_regime(panel: pd.DataFrame) -> MarketRegime:
    ok = panel.dropna(subset=["sma200", "close"])
    n = len(ok)
    b200 = float((ok["close"] > ok["sma200"]).mean()) if n else np.nan
    b50 = float((panel["close"] > panel["sma50"]).mean())
    med_ret = float(panel["ret_63"].median(skipna=True))
    med_vol = float(panel["vol_annual"].median(skipna=True))

    if not np.isnan(b200) and b200 >= 0.60 and med_ret > 0:
        regime = "RISK_ON"
    elif (not np.isnan(b200) and b200 < 0.40) or med_ret < -0.05:
        regime = "RISK_OFF"
    else:
        regime = "NEUTRAL"
    vol_state = "HIGH_VOL" if (not np.isnan(med_vol) and med_vol > 0.35) else "NORMAL_VOL"
    return MarketRegime(regime, vol_state, b200, b50, med_ret, med_vol, n)


# --------------------------------------------------------------------------- #
#  Signals + scoring
# --------------------------------------------------------------------------- #

def _zscore(s: pd.Series) -> pd.Series:
    m, sd = s.mean(skipna=True), s.std(skipna=True)
    if not sd or np.isnan(sd):
        return pd.Series(0.0, index=s.index)
    return (s - m) / sd


def classify_signal(r: pd.Series, regime: MarketRegime) -> tuple[str, str]:
    """Return (signal, note). Long-only, bias = must be above 200DMA."""
    bull = pd.notna(r["sma200"]) and r["close"] > r["sma200"]
    up = pd.notna(r["sma50"]) and pd.notna(r["sma200"]) and r["sma50"] > r["sma200"]
    adx = r["adx"] if pd.notna(r["adx"]) else 0.0
    rsi = r["rsi"] if pd.notna(r["rsi"]) else 50.0
    mom = r["mom_12_1"] if pd.notna(r["mom_12_1"]) else 0.0
    ret_21 = r["ret_21"] if pd.notna(r["ret_21"]) else 0.0

    if not bull:
        return "NONE", "below 200DMA (bias filter: no falling knives)"

    # ADX floor scales with volatility regime — demand stronger trends in HIGH_VOL.
    adx_floor = 25.0 if regime.vol_state == "HIGH_VOL" else 20.0

    # TREND (momentum continuation) — S1/S3/S4-flavoured.
    if up and adx >= adx_floor and 50 <= rsi <= 78 and mom > 0 and -0.05 <= ret_21 <= 0.25:
        if regime.regime == "RISK_OFF":
            return "NONE", "trend setup vetoed in RISK_OFF regime"
        return "TREND", "uptrend continuation"

    # PULLBACK (mean-reversion inside an uptrend) — S2/S5-flavoured.
    if 28 <= rsi <= 50 and ret_21 <= 0:
        return "PULLBACK", "pullback in uptrend"

    return "NONE", "no setup"


def score_and_signal(panel: pd.DataFrame, regime: MarketRegime) -> pd.DataFrame:
    panel = panel.copy()
    panel["mom_z"] = _zscore(panel["mom_12_1"])
    panel["trend_z"] = _zscore(panel["adx"])
    panel["vol_z"] = _zscore(panel["vol_annual"])
    panel["quality_bonus"] = (panel["n_screens_hit"].fillna(1) - 1) * 0.25

    sig, note = [], []
    for _, r in panel.iterrows():
        s, nt = classify_signal(r, regime)
        sig.append(s); note.append(nt)
    panel["signal"] = sig
    panel["note"] = note

    # Composite score: momentum + trend strength + multi-sleeve, minus vol.
    # In RISK_OFF / HIGH_VOL, tilt toward low-vol (defensive ballast, sleeve S4).
    defensive = regime.regime == "RISK_OFF" or regime.vol_state == "HIGH_VOL"
    vol_weight = 0.8 if defensive else 0.35
    panel["score"] = (panel["mom_z"].fillna(0) * (0.6 if defensive else 1.0)
                      + panel["trend_z"].fillna(0) * 0.7
                      + panel["quality_bonus"]
                      - panel["vol_z"].fillna(0) * vol_weight)
    # PULLBACK entries get a small RSI-oversold kicker; NONE are pushed down.
    panel.loc[panel["signal"] == "PULLBACK", "score"] += (45 - panel["rsi"]).clip(lower=0) / 30
    panel.loc[panel["signal"] == "NONE", "score"] -= 5.0

    # Trade levels: stop = tighter of 2*ATR or -12%; target ~ 3*ATR (≈1.5R).
    atr = panel["atr"]
    stop_atr = panel["close"] - 2.0 * atr
    stop_pct = panel["close"] * 0.88
    panel["stop_price"] = np.maximum(stop_atr, stop_pct)
    panel["target_price"] = panel["close"] + 3.0 * atr
    rps = (panel["close"] - panel["stop_price"]).replace(0, np.nan)
    panel["reward_risk"] = (panel["target_price"] - panel["close"]) / rps
    return panel.sort_values("score", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
#  Driver
# --------------------------------------------------------------------------- #

def build(symbols: list[str] | None = None) -> tuple[pd.DataFrame, MarketRegime]:
    uni = load_universe()
    if symbols:
        wanted = [s.strip().upper() for s in symbols]
        uni = uni[uni["nse_symbol"].isin(wanted)] if not uni.empty else uni
        # include explicitly-requested symbols even if absent from the universe
        present = set(uni["nse_symbol"]) if not uni.empty else set()
        extra = [s for s in wanted if s not in present]
        if extra:
            add = pd.DataFrame({"nse_symbol": extra, "company_name": extra,
                                "sleeves": "", "n_screens_hit": 1, "market_cap_cr": np.nan})
            uni = pd.concat([uni, add], ignore_index=True) if not uni.empty else add
    elif uni.empty:
        raise SystemExit("No universe CSVs found in data/universe/. Run screener_scraper.py first.")

    rows, missing = [], 0
    for _, u in uni.iterrows():
        df = load_ohlcv(u["nse_symbol"])
        if df is None:
            missing += 1
            continue
        feat = compute_features(df)
        feat.update({"nse_symbol": u["nse_symbol"], "company_name": u["company_name"],
                     "sleeves": u["sleeves"], "n_screens_hit": u["n_screens_hit"],
                     "market_cap_cr": u["market_cap_cr"]})
        rows.append(feat)

    if not rows:
        raise SystemExit(
            f"No OHLCV found for any of {len(uni)} universe symbols.\n"
            "Fetch it first:  python bulk_fetch_ohlcv.py   (needs a fresh IIFL login).")

    panel = pd.DataFrame(rows)
    regime = compute_regime(panel)
    panel = score_and_signal(panel, regime)
    panel.attrs["missing"] = missing
    panel.attrs["universe_n"] = len(uni)
    return panel, regime


def main(argv=None):
    ap = argparse.ArgumentParser(description="Regime/trend-aware swing signal generator.")
    ap.add_argument("--symbols", default="", help="comma-separated subset (default: all with OHLCV)")
    ap.add_argument("--top", type=int, default=25, help="how many candidates to print")
    ap.add_argument("--out", default="", help="signals CSV path (default: data/reports/signals_<date>.csv)")
    args = ap.parse_args(argv)

    symbols = [s for s in args.symbols.split(",") if s.strip()] or None
    panel, regime = build(symbols)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = Path(args.out) if args.out else REPORTS_DIR / f"signals_{date.today().isoformat()}.csv"
    cols = ["nse_symbol", "company_name", "sleeves", "n_screens_hit", "signal", "note",
            "score", "reward_risk", "asof", "bars", "close", "sma50", "sma200",
            "rsi", "adx", "atr_pct", "vol_annual", "mom_12_1", "ret_63", "ret_252",
            "dist_200dma_atr", "hurst", "stop_price", "target_price", "market_cap_cr"]
    panel[cols].to_csv(out, index=False)

    n_have = len(panel)
    n_trend = int((panel["signal"] == "TREND").sum())
    n_pull = int((panel["signal"] == "PULLBACK").sum())
    print("=" * 78)
    print(regime.summary())
    print(f"Coverage: {n_have}/{panel.attrs['universe_n']} universe symbols had local OHLCV "
          f"({panel.attrs['missing']} missing).")
    print(f"Signals: {n_trend} TREND, {n_pull} PULLBACK, "
          f"{n_have - n_trend - n_pull} NONE.")
    print("=" * 78)

    show = panel[panel["signal"] != "NONE"].head(args.top)
    if show.empty:
        print("No actionable long setups in the current regime.")
    else:
        disp = show[["nse_symbol", "signal", "sleeves", "score", "close",
                     "rsi", "adx", "mom_12_1", "reward_risk", "stop_price", "target_price"]].copy()
        disp["mom_12_1"] = (disp["mom_12_1"] * 100).round(1)
        for c in ("score", "rsi", "adx", "reward_risk", "close", "stop_price", "target_price"):
            disp[c] = disp[c].round(2)
        print(disp.to_string(index=False))
    print(f"\n[+] Full ranked signals written to {out}")
    print("[i] Sizing/optimisation = Phase 5; cost-netted walk-forward backtest = Phase 6.")


if __name__ == "__main__":
    main()
