"""Phase 5 — position sizing, integer-lot rounding and hard risk controls.

Chain: optimiser weights -> fractional-Kelly / conviction / inverse-vol scaling
-> rupee amounts -> integer share counts -> residual-cash minimisation, with a
hard floor (reject sub-Rs.4,000 positions: cost drag makes them pointless).

Risk controls implemented here (the drawdown-reduction machinery):
  * fractional Kelly capped at 0.25x — never full Kelly
  * per-position stop at the TIGHTER of 2xATR(14) or -12%
  * regime de-risking: cash floor rises in risk-off / high-vol states
  * correlation cap: drop the weaker of any pair with 60d correlation > 0.85
"""

from __future__ import annotations

import numpy as np
import pandas as pd

KELLY_CAP = 0.25
MIN_POSITION_INR = 4000.0
STOP_ATR_MULT = 2.0
STOP_PCT_MAX = 0.12
CORR_CAP = 0.85


def kelly_scale(prob_up: np.ndarray, payoff: float = 1.0,
                cap: float = KELLY_CAP) -> np.ndarray:
    """Fractional Kelly from a calibrated win probability, hard-capped.
    f* = p - (1-p)/b  for payoff b; clipped to [0, cap]."""
    p = np.clip(np.asarray(prob_up, dtype=float), 0.0, 1.0)
    f = p - (1.0 - p) / max(payoff, 1e-6)
    return np.clip(f, 0.0, cap)


def apply_correlation_cap(weights: np.ndarray, corr: np.ndarray,
                          scores: np.ndarray, cap: float = CORR_CAP) -> np.ndarray:
    """Zero out the weaker name of any pair correlated above `cap`."""
    w = weights.copy()
    n = len(w)
    for i in range(n):
        if w[i] <= 0:
            continue
        for j in range(i + 1, n):
            if w[j] <= 0 or not np.isfinite(corr[i, j]):
                continue
            if corr[i, j] > cap:
                drop = j if scores[i] >= scores[j] else i
                w[drop] = 0.0
    return w / w.sum() if w.sum() > 0 else weights


def regime_cash_floor(regime_state: float | None, mkt_vol: float | None,
                      high_vol_threshold: float = 0.30) -> float:
    """Fraction of capital held in cash. Rises when the regime turns hostile —
    this is the single most effective drawdown reducer available to a long-only
    book (spec: cash up to 30% in risk-off)."""
    floor = 0.0
    if regime_state is not None and not np.isnan(regime_state):
        if regime_state <= 0:          # worst-return HMM state
            floor = max(floor, 0.30)
        elif regime_state <= 1:
            floor = max(floor, 0.10)
    if mkt_vol is not None and not np.isnan(mkt_vol) and mkt_vol > high_vol_threshold:
        floor = max(floor, 0.20)
    return min(floor, 0.30)


def size_positions(weights: np.ndarray, prices: np.ndarray, capital: float,
                   cash_floor: float = 0.0,
                   min_position_inr: float = MIN_POSITION_INR) -> pd.DataFrame:
    """Weights -> integer share counts with residual-cash minimisation."""
    investable = capital * (1.0 - cash_floor)
    w = weights.copy()
    active = w > 1e-6

    # A high regime cash floor shrinks `investable`, which can push a legitimate
    # 5% weight below the rupee floor. Dropping those names would silently
    # concentrate the book, so instead LIFT them to the floor and take the
    # difference pro-rata from the larger positions. Only if a name still cannot
    # clear the floor (not enough capital for this many names) is it dropped.
    if active.any() and investable > 0:
        floor_w = min_position_inr / investable
        if floor_w * active.sum() <= 1.0:
            for _ in range(10):
                small = active & (w < floor_w)
                if not small.any():
                    break
                deficit = float((floor_w - w[small]).sum())
                w[small] = floor_w
                donors = active & (w > floor_w)
                if not donors.any():
                    break
                w[donors] -= deficit * (w[donors] / w[donors].sum())
            w = np.clip(w, 0, None)
            w = w / w.sum() if w.sum() > 0 else weights

    target_value = w * investable
    shares = np.floor(np.divide(target_value, prices,
                                out=np.zeros_like(target_value),
                                where=prices > 0)).astype(int)
    value = shares * prices

    # Rounding DOWN to whole shares can drop a position under the rupee floor
    # even when its weight was fine (e.g. 1 share of a Rs.3,940 stock). Try one
    # extra share first — dropping the name instead would concentrate the book.
    for i in np.flatnonzero(active):
        if prices[i] <= 0 or value[i] >= min_position_inr:
            continue
        bumped = (shares[i] + 1) * prices[i]
        if bumped >= min_position_inr and bumped <= investable * 0.15:
            shares[i] += 1
            value[i] = bumped

    # anything still under the floor genuinely cannot be afforded — drop it
    keep = value >= min_position_inr
    shares = np.where(keep, shares, 0)
    value = shares * prices
    weights = w

    residual = investable - value.sum()
    order = np.argsort(-weights)
    for i in order:                       # greedy top-up while cash remains
        if not keep[i] or prices[i] <= 0:
            continue
        while residual >= prices[i] and (value[i] + prices[i]) <= investable * 0.15:
            shares[i] += 1
            value[i] += prices[i]
            residual -= prices[i]

    return pd.DataFrame({
        "weight_target": weights,
        "shares": shares,
        "price": prices,
        "value_inr": shares * prices,
        "weight_actual": (shares * prices) / capital,
    })


def stop_levels(price: np.ndarray, atr: np.ndarray) -> np.ndarray:
    """Per-position stop: the TIGHTER of 2xATR(14) and -12%."""
    atr_stop = price - STOP_ATR_MULT * np.asarray(atr, dtype=float)
    pct_stop = price * (1.0 - STOP_PCT_MAX)
    return np.maximum(atr_stop, pct_stop)          # tighter = higher stop
