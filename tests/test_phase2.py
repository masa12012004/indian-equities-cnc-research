"""Phase 2 feature-store invariants + a lookahead guard. Skips if not built."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import compute, ic
from src.ingest import store


@pytest.fixture(scope="module")
def con():
    if not store.DB_PATH.is_file():
        pytest.skip("store not built")
    c = store.connect(read_only=True)
    if "features" not in {r[0] for r in c.execute("SHOW TABLES").fetchall()}:
        c.close()
        pytest.skip("features table not built — run `... features`")
    yield c
    c.close()


def test_feature_table_has_rows_and_labels(con):
    n, lab = con.execute(
        "SELECT count(*), count(tb_label) FROM features").fetchone()
    assert n > 500_000
    assert lab > 0


def test_available_at_not_after_date(con):
    """Point-in-time guard: available_at must never be in the future of date."""
    bad = con.execute(
        "SELECT count(*) FROM features WHERE available_at > date").fetchone()[0]
    assert bad == 0


def test_labels_in_valid_set(con):
    vals = {r[0] for r in con.execute(
        "SELECT DISTINCT tb_label FROM features WHERE tb_label IS NOT NULL").fetchall()}
    assert vals <= {-1.0, 0.0, 1.0}


def test_no_lookahead_on_synthetic_random_data():
    """IC of a random feature vs a random target must be ~0 (audit sanity)."""
    rng = np.random.default_rng(0)
    dates = np.repeat(np.arange(300), 50)
    df = pd.DataFrame({"date": dates,
                       "f": rng.normal(size=len(dates)),
                       "t": rng.normal(size=len(dates))})
    assert abs(ic.daily_ic(df, "f", "t").mean()) < 0.02


def test_momentum_feature_computes():
    """features_for_symbol produces a valid 12-1 momentum column."""
    rng = np.random.default_rng(1)
    n = 400
    px = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    df = pd.DataFrame({"symbol": "TEST", "date": pd.date_range("2020-01-01", periods=n),
                       "open": px, "high": px * 1.01, "low": px * 0.99,
                       "close": px, "volume": 1e5})
    feats = compute.features_for_symbol(df)
    assert feats["mom_12_1"].notna().sum() > 100
