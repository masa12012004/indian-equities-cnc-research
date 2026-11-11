"""Phase 2 — per-symbol feature computation (point-in-time).

Every feature for a symbol is computed from rolling/expanding windows over that
symbol's own history, so the value at date t uses only data with date <= t. The
feature store keys each row (symbol, date) and stamps available_at = date (EOD
close): features are known at the close of t, labels look strictly forward from
t, so there is no lookahead by construction (audited in ic.py).

Feature families (spec Phase 2): price/trend, volatility, stochastic-process,
microstructure. Cross-sectional z/rank, regime and labels are added downstream.
Deferred for a later pass (documented in the gate report): GARCH conditional
vol, fractional differentiation, Kalman-filtered beta, DFA Hurst, Lee-Mykland
jumps — the set below is already a strong, IC-testable core.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RET_HORIZONS = (1, 5, 10, 21, 63, 126, 252)
FEATURE_COLS: list[str] = []  # filled on first build via features_for_symbol


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, min_periods=n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, min_periods=n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def _adx(high, low, close, n: int = 14):
    up, dn = high.diff(), -low.diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=high.index)
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=high.index)
    prev = close.shift(1)
    tr = pd.concat([(high - low), (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / n, min_periods=n, adjust=False).mean()
    pdi = 100 * plus.ewm(alpha=1 / n, min_periods=n, adjust=False).mean() / atr
    mdi = 100 * minus.ewm(alpha=1 / n, min_periods=n, adjust=False).mean() / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    adx = dx.ewm(alpha=1 / n, min_periods=n, adjust=False).mean()
    return adx, (pdi - mdi)


def _hurst_rolling(logclose: pd.Series, window: int = 120, step: int = 10) -> pd.Series:
    """Rolling R/S Hurst exponent (>0.5 trending, <0.5 mean-reverting).

    Hurst drifts slowly, so it is computed every `step` days and forward-filled
    — an ~step× speed-up over a per-day rolling.apply with no material loss.
    """
    vals = logclose.to_numpy()
    lags = np.arange(2, 20)
    out = np.full(len(vals), np.nan)
    for t in range(window - 1, len(vals), step):
        x = vals[t - window + 1:t + 1]
        if np.isnan(x).any():
            continue
        tau = np.array([np.std(x[l:] - x[:-l]) for l in lags])
        good = tau > 0
        if good.sum() < 4:
            continue
        out[t] = np.polyfit(np.log(lags[good]), np.log(tau[good]), 1)[0]
    return pd.Series(out, index=logclose.index).ffill(limit=step)


def _ou_halflife_rolling(logclose: pd.Series, window: int = 120) -> pd.Series:
    """Ornstein-Uhlenbeck mean-reversion half-life from a rolling AR(1) fit:
    Δp_t = a + b·p_{t-1}; half-life = -ln2 / ln(1+b) when b<0 (mean-reverting)."""
    p_lag = logclose.shift(1)
    dp = logclose.diff()
    cov = dp.rolling(window).cov(p_lag)
    var = p_lag.rolling(window).var()
    b = cov / var.replace(0, np.nan)
    hl = -np.log(2) / np.log1p(b)
    hl = hl.where((b < 0) & (b > -1))          # finite, mean-reverting only
    return hl.clip(upper=252)


def features_for_symbol(df: pd.DataFrame) -> pd.DataFrame:
    """df: one symbol's daily OHLCV sorted by date. Returns a feature frame."""
    df = df.reset_index(drop=True)  # align RHS series with `out`'s RangeIndex
    o, h, l, c, v = df["open"], df["high"], df["low"], df["close"], df["volume"]
    logc = np.log(c)
    logret = logc.diff()
    out = pd.DataFrame({"symbol": df["symbol"].values, "date": df["date"].values})

    # --- returns & momentum ---
    for n in RET_HORIZONS:
        out[f"ret_{n}"] = c / c.shift(n) - 1.0
    out["mom_12_1"] = out["ret_252"] - out["ret_21"]

    # --- trend: distance from DMA in sigma units, MA slope & curvature ---
    for n in (20, 50, 100, 200):
        ma = c.rolling(n).mean()
        sd = c.rolling(n).std()
        out[f"dist_sma{n}_sig"] = (c - ma) / sd.replace(0, np.nan)
    logma = np.log(c.rolling(20).mean())
    slope = (logma - logma.shift(5)) / 5.0
    out["ma20_slope"] = slope
    out["ma20_curv"] = slope - slope.shift(5)
    adx, di = _adx(h, l, c)
    out["adx14"] = adx
    out["di_spread"] = di
    out["rsi14"] = _rsi(c)
    out["gap"] = (o - c.shift(1)) / c.shift(1)
    out["dist_52w_high"] = c / c.rolling(252, min_periods=60).max() - 1.0

    # --- volatility ---
    out["vol_21"] = logret.rolling(21).std() * np.sqrt(252)
    out["vol_63"] = logret.rolling(63).std() * np.sqrt(252)
    park = (np.log(h / l) ** 2)
    out["parkinson_21"] = np.sqrt(park.rolling(21).mean() / (4 * np.log(2))) * np.sqrt(252)
    gk = 0.5 * np.log(h / l) ** 2 - (2 * np.log(2) - 1) * np.log(c / o) ** 2
    out["garmanklass_21"] = np.sqrt(gk.rolling(21).mean().clip(lower=0)) * np.sqrt(252)
    out["skew_63"] = logret.rolling(63).skew()
    out["kurt_63"] = logret.rolling(63).kurt()

    # --- stochastic process ---
    out["hurst_120"] = _hurst_rolling(logc, 120)
    out["ou_halflife"] = _ou_halflife_rolling(logc, 120)

    # --- microstructure / liquidity ---
    tv = (v * c).replace(0, np.nan)
    out["amihud_21"] = (logret.abs() / tv).rolling(21).mean() * 1e9
    out["turnover_21"] = (v * c).rolling(21).mean()
    out["volume_z_63"] = (v - v.rolling(63).mean()) / v.rolling(63).std().replace(0, np.nan)

    out["available_at"] = out["date"]
    return out


def compute_all(price: pd.DataFrame) -> pd.DataFrame:
    """price: full panel (symbol, date, o,h,l,c,v) from the store."""
    frames = []
    for _, g in price.groupby("symbol", sort=False):
        g = g.sort_values("date")
        if len(g) < 260:            # need ~1y before most features are valid
            continue
        frames.append(features_for_symbol(g))
    feats = pd.concat(frames, ignore_index=True)
    global FEATURE_COLS
    FEATURE_COLS = [c for c in feats.columns
                    if c not in ("symbol", "date", "available_at")]
    return feats
