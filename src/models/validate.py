"""Phase 4 — purged/embargoed cross-validation and metrics.

Combinatorial Purged Cross-Validation (CPCV, López de Prado): split the timeline
into N contiguous date blocks, hold out every combination of k blocks as test,
and PURGE training rows whose label window (21 trading days ≈ 35 calendar days)
overlaps a test block, plus an embargo. This yields a *distribution* of backtest
paths, not one fragile number — the whole point of the phase.

Never plain K-fold: with overlapping 21d labels it leaks the answer across the
fold boundary and every score is a lie.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd


class PurgedBlockCV:
    def __init__(self, n_blocks: int = 6, k_test: int = 2,
                 purge_days: int = 35, embargo_days: int = 5):
        self.n_blocks = n_blocks
        self.k_test = k_test
        self.purge = np.timedelta64(purge_days, "D")
        self.embargo = np.timedelta64(embargo_days, "D")

    def split(self, dates: np.ndarray):
        uniq = np.sort(np.unique(dates))
        blocks = np.array_split(uniq, self.n_blocks)
        ranges = [(b.min(), b.max()) for b in blocks]
        block_of = np.searchsorted([b.max() for b in blocks], dates, side="left")
        for combo in itertools.combinations(range(self.n_blocks), self.k_test):
            test = np.isin(block_of, combo)
            train = ~test
            for bi in combo:
                lo, hi = ranges[bi]
                overlap = (dates >= lo - self.purge) & (dates <= hi + self.purge + self.embargo)
                train &= ~overlap
            if train.sum() and test.sum():
                yield np.where(train)[0], np.where(test)[0], combo


# ------------------------------- metrics ---------------------------------

def rank_ic(pred: np.ndarray, target: np.ndarray, dates: np.ndarray) -> pd.Series:
    """Per-date Spearman IC of prediction vs target (target should be the
    forward residual return — the economic goal — not the training label)."""
    df = pd.DataFrame({"d": dates, "p": pred, "t": target}).dropna()
    return df.groupby("d")[["p", "t"]].apply(
        lambda g: g["p"].corr(g["t"], method="spearman") if len(g) >= 20 else np.nan
    ).dropna()


def precision_at_decile(pred: np.ndarray, fwd: np.ndarray, dates: np.ndarray,
                        q: float = 0.9) -> float:
    df = pd.DataFrame({"d": dates, "p": pred, "f": fwd}).dropna()
    hits = []
    for _, g in df.groupby("d"):
        if len(g) < 20:
            continue
        top = g[g["p"] >= g["p"].quantile(q)]
        if len(top):
            hits.append((top["f"] > 0).mean())
    return float(np.mean(hits)) if hits else np.nan


def path_sharpe(pred: np.ndarray, fwd21: np.ndarray, dates: np.ndarray,
                q: float = 0.9, step: int = 21) -> float:
    """Approximate annualised Sharpe of a long-top-decile book, sampled on
    non-overlapping ~monthly dates (fwd21 is the ~1-month holding return).
    Gross of costs — Phase 6 does the cost-netted event-driven backtest."""
    df = pd.DataFrame({"d": dates, "p": pred, "f": fwd21}).dropna()
    udates = np.sort(df["d"].unique())[::step]
    rets = []
    for d in udates:
        g = df[df["d"] == d]
        if len(g) < 20:
            continue
        top = g[g["p"] >= g["p"].quantile(q)]
        if len(top):
            rets.append(top["f"].mean())
    rets = np.array(rets)
    if len(rets) < 6 or rets.std() == 0:
        return np.nan
    return float(rets.mean() / rets.std() * np.sqrt(12))
