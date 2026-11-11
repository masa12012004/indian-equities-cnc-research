"""Phase 2 — labels (triple-barrier + forward returns + sample uniqueness).

For each (symbol, date) the triple-barrier method sets a volatility-scaled
profit-take and stop and a 21-trading-day vertical barrier, then records which
barrier is hit first. Overlapping labels (each spans up to 21 days) inflate CV
scores, so an average-uniqueness weight (López de Prado) is computed per label.

All labels look strictly FORWARD from t (data with date > t), while features use
data <= t — the split that makes the lookahead audit meaningful.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON = 21          # vertical barrier (trading days) ~ 1 month
PT_SL = (1.0, 1.0)    # profit-take / stop multiples of the horizon vol target


def _triple_barrier_symbol(close: np.ndarray, sigma_h: np.ndarray) -> np.ndarray:
    """Return label in {-1,0,1}: which barrier is hit first within HORIZON."""
    n = len(close)
    out = np.full(n, np.nan)
    for t in range(n):
        if t + 1 >= n or np.isnan(sigma_h[t]) or sigma_h[t] <= 0:
            continue
        up = close[t] * (1 + PT_SL[0] * sigma_h[t])
        dn = close[t] * (1 - PT_SL[1] * sigma_h[t])
        end = min(t + HORIZON, n - 1)
        path = close[t + 1:end + 1]
        hit_up = np.where(path >= up)[0]
        hit_dn = np.where(path <= dn)[0]
        fu = hit_up[0] if hit_up.size else np.inf
        fd = hit_dn[0] if hit_dn.size else np.inf
        out[t] = 1 if fu < fd else (-1 if fd < fu else 0)
    return out


def _uniqueness_symbol(n: int, valid: np.ndarray) -> np.ndarray:
    """Average uniqueness of each label given HORIZON-day overlap."""
    conc = np.zeros(n + HORIZON + 1)
    for t in range(n):
        if valid[t]:
            conc[t:t + HORIZON + 1] += 1
    w = np.full(n, np.nan)
    for t in range(n):
        if valid[t]:
            span = conc[t:t + HORIZON + 1]
            span = span[span > 0]
            w[t] = np.mean(1.0 / span) if span.size else np.nan
    return w


def build_labels(price: pd.DataFrame, market: pd.DataFrame) -> pd.DataFrame:
    """Triple-barrier label + forward 21d return + forward 21d residual return
    vs the market proxy + sample uniqueness weight, per (symbol, date)."""
    mkt = market.set_index("date")["mkt_ret"].sort_index()
    mkt_fwd = mkt.shift(-1).rolling(HORIZON).sum().shift(-(HORIZON - 1))  # fwd HORIZON sum

    rows = []
    for sym, g in price.groupby("symbol", sort=False):
        g = g.sort_values("date")
        if len(g) < 260:
            continue
        c = g["close"].to_numpy(dtype=float)
        logret = np.diff(np.log(c), prepend=np.nan)
        daily_vol = pd.Series(logret).rolling(21).std().to_numpy()
        sigma_h = daily_vol * np.sqrt(HORIZON)           # horizon-scaled target
        lab = _triple_barrier_symbol(c, sigma_h)
        fwd = np.concatenate([c[HORIZON:] / c[:-HORIZON] - 1.0, np.full(HORIZON, np.nan)])
        uniq = _uniqueness_symbol(len(g), ~np.isnan(lab))

        d = pd.DataFrame({"symbol": sym, "date": g["date"].values,
                          "tb_label": lab, "fwd_ret_21": fwd, "uniqueness": uniq})
        # residual vs market: fwd stock return minus fwd market return (beta=1 proxy)
        d = d.merge(mkt_fwd.rename("mkt_fwd_21"), left_on="date", right_index=True, how="left")
        d["fwd_resid_21"] = d["fwd_ret_21"] - d["mkt_fwd_21"]
        rows.append(d.drop(columns=["mkt_fwd_21"]))
    return pd.concat(rows, ignore_index=True)


def label_summary(lab: pd.DataFrame) -> dict:
    v = lab["tb_label"].dropna()
    return {
        "n_labels": int(v.notna().sum()),
        "pct_up": float((v == 1).mean()),
        "pct_down": float((v == -1).mean()),
        "pct_vertical": float((v == 0).mean()),
        "avg_uniqueness": float(lab["uniqueness"].mean(skipna=True)),
    }
