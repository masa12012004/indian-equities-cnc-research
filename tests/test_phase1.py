"""Phase 1 store invariants. Skips if the store hasn't been built yet
(run `python -m src.orchestration.cli ingest` first)."""

from __future__ import annotations

import pytest

from src.ingest import store


@pytest.fixture(scope="module")
def con():
    if not store.DB_PATH.is_file():
        pytest.skip("store not built — run `python -m src.orchestration.cli ingest`")
    c = store.connect(read_only=True)
    yield c
    c.close()


def _tables(con):
    return {r[0] for r in con.execute("SHOW TABLES").fetchall()}


def test_core_tables_exist(con):
    assert {"ohlcv", "universe", "symbol_master"} <= _tables(con)


def test_ohlcv_nonempty_and_unique(con):
    n, dupes = con.execute(
        "SELECT count(*), count(*) - count(DISTINCT (symbol, date)) FROM ohlcv").fetchone()
    assert n > 100_000
    assert dupes == 0, "duplicate (symbol, date) rows in ohlcv"


def test_no_ohlc_violations(con):
    bad = con.execute("""
        SELECT count(*) FROM ohlcv
        WHERE high < low OR close > high OR close < low OR open > high OR open < low
    """).fetchone()[0]
    assert bad == 0


def test_prices_positive(con):
    bad = con.execute("SELECT count(*) FROM ohlcv WHERE close <= 0 OR open <= 0").fetchone()[0]
    assert bad == 0


def test_universe_symbols_have_prices(con):
    """Most of the universe must have prices.

    A screener refresh legitimately adds names before the next bulk fetch, so a
    small gap is expected and is reported by `cli audit`. A large gap means the
    price panel is stale enough to distort the book.
    """
    missing, total = con.execute("""
        SELECT (SELECT count(*) FROM universe u
                WHERE NOT EXISTS (SELECT 1 FROM ohlcv o WHERE o.symbol = u.nse_symbol)),
               (SELECT count(*) FROM universe)
    """).fetchone()
    assert missing / max(total, 1) < 0.10, (
        f"{missing}/{total} universe symbols lack OHLCV - run bulk_fetch_ohlcv.py")
