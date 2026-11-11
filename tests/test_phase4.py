"""Phase 4 validation-machinery unit tests (offline, no training)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models import train, validate


def test_purged_cv_disjoint_and_purges():
    dates = np.array(pd.date_range("2016-01-01", periods=1200, freq="D")
                     ).repeat(5).astype("datetime64[ns]")
    cv = validate.PurgedBlockCV(n_blocks=6, k_test=2, purge_days=35)
    paths = list(cv.split(dates))
    assert len(paths) == 15                       # C(6,2)
    for tr, te, combo in paths:
        assert len(tr) and len(te)
        assert set(tr.tolist()).isdisjoint(te.tolist())   # never train on test rows
    # purging must actually drop rows for adjacent-block combos (a real gap)
    assert any(len(tr) + len(te) < len(dates) for tr, te, _ in paths)


def test_purged_cv_gap_around_test_block():
    dates = np.array(pd.date_range("2016-01-01", periods=1200, freq="D")
                     ).repeat(5).astype("datetime64[ns]")
    cv = validate.PurgedBlockCV(n_blocks=6, k_test=1, purge_days=35)
    for tr, te, combo in cv.split(dates):
        td = dates[te]
        gap = np.timedelta64(35, "D")
        # no train row falls inside the purge window of this single test block
        inside = (dates[tr] >= td.min() - gap) & (dates[tr] <= td.max() + gap)
        assert not inside.any()
        break


def test_rank_ic_zero_on_random():
    rng = np.random.default_rng(0)
    dates = np.repeat(np.arange(300).astype("datetime64[D]"), 50)
    p = rng.normal(size=len(dates))
    t = rng.normal(size=len(dates))
    assert abs(validate.rank_ic(p, t, dates).mean()) < 0.02


def test_rank_ic_positive_on_correlated():
    rng = np.random.default_rng(1)
    dates = np.repeat(np.arange(300).astype("datetime64[D]"), 50)
    p = rng.normal(size=len(dates))
    t = p + rng.normal(scale=0.5, size=len(dates))
    assert validate.rank_ic(p, t, dates).mean() > 0.5


def test_subsample_respects_cap_and_returns_subset():
    idx = np.arange(500_000)
    w = np.ones(500_000)
    s = train.subsample(idx, w, cap=100_000)
    assert len(s) == 100_000 and set(s).issubset(set(idx)) and len(set(s)) == 100_000


def test_path_sharpe_finite_on_signal():
    rng = np.random.default_rng(2)
    dates = np.repeat(np.arange(400).astype("datetime64[D]"), 40)
    pred = rng.normal(size=len(dates))
    fwd = 0.02 * pred + rng.normal(scale=0.05, size=len(dates))  # pred predicts fwd
    s = validate.path_sharpe(pred, fwd, dates)
    assert np.isfinite(s) and s > 0
