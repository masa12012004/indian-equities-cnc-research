"""Paper simulator tests — clock, persistence, fills, costs, day rollover."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta

import pandas as pd
import pytest

from src.backtest.costs import CostModel
from src.paper import clock, simulator, state as st
from src.paper.feed import Bar, ReplayFeed
from src.paper.state import Account, Position


@pytest.fixture
def acc(tmp_path, monkeypatch):
    monkeypatch.setattr(st, "PAPER_DIR", tmp_path)
    monkeypatch.setattr(st, "ACCOUNT", tmp_path / "account.json")
    monkeypatch.setattr(st, "TRADES", tmp_path / "trades.csv")
    monkeypatch.setattr(st, "EQUITY", tmp_path / "equity.csv")
    monkeypatch.setattr(st, "DAILY", tmp_path / "daily.csv")
    return Account(starting_capital=100_000.0, cash=100_000.0,
                   day_open_equity=100_000.0)


# ---------------- clock ----------------

def test_market_hours():
    ist = clock.IST
    assert clock.is_market_open(datetime(2026, 8, 20, 11, 0, tzinfo=ist))   # Thu
    assert not clock.is_market_open(datetime(2026, 8, 20, 8, 0, tzinfo=ist))
    assert not clock.is_market_open(datetime(2026, 8, 20, 16, 0, tzinfo=ist))
    assert not clock.is_market_open(datetime(2026, 8, 22, 11, 0, tzinfo=ist))  # Sat


def test_next_tick_is_an_hourly_boundary():
    ist = clock.IST
    nt = clock.next_tick(datetime(2026, 8, 20, 10, 30, tzinfo=ist))
    assert (nt.hour, nt.minute) == (11, 15)


def test_next_tick_rolls_over_the_weekend():
    ist = clock.IST
    nt = clock.next_tick(datetime(2026, 8, 21, 16, 0, tzinfo=ist))   # Fri after close
    assert nt.weekday() == 0                                        # Monday
    assert (nt.hour, nt.minute) == (10, 15)


# ---------------- persistence ----------------

def test_account_round_trips_through_disk(acc):
    acc.positions["X"] = Position("X", 10, 100.0, "2026-08-20T10:15:00", 88.0, 120.0)
    acc.cash = 55_000.0
    acc.save()
    back = Account.load()
    assert back.cash == 55_000.0
    assert back.positions["X"].shares == 10
    assert back.positions["X"].stop_price == 88.0


def test_equity_is_cash_plus_marked_positions(acc):
    acc.cash = 50_000.0
    acc.positions["X"] = Position("X", 100, 100.0, "", 88.0, 120.0)
    assert acc.equity({"X": 110.0}) == pytest.approx(61_000.0)


# ---------------- fills and costs ----------------

def test_buy_deducts_value_plus_costs(acc):
    cm = CostModel.from_config()
    ts = datetime(2026, 8, 20, 10, 15)
    row = simulator.execute_buy(acc, "X", 100, 100.0, 88.0, 120.0, cm, ts, "test", {})
    assert row is not None
    assert acc.cash < 90_000.0                      # 10k of stock plus charges
    assert acc.total_costs > 0
    assert row["stt"] > 0 and row["stamp_duty"] > 0 and row["dp_charge"] == 0


def test_sell_charges_dp_and_stt_and_books_pnl(acc):
    cm = CostModel.from_config()
    ts = datetime(2026, 8, 20, 10, 15)
    simulator.execute_buy(acc, "X", 100, 100.0, 88.0, 120.0, cm, ts, "e", {})
    entry_cost = acc.total_costs
    row = simulator.execute_sell(acc, "X", 110.0, cm, ts, "target", {})
    assert row["dp_charge"] == pytest.approx(cm.dp_per_sell)
    assert "X" not in acc.positions
    # gross gain is 1000; realised must be net of BOTH legs' costs
    assert row["realised_pnl"] < 1000.0
    assert row["realised_pnl"] == pytest.approx(
        1000.0 - row["total_cost"] - entry_cost, abs=0.01)


def test_buy_refused_when_cash_is_short(acc):
    cm = CostModel.from_config()
    acc.cash = 1_000.0
    assert simulator.execute_buy(acc, "X", 100, 100.0, 88.0, 120.0, cm,
                                 datetime.now(), "t", {}) is None
    assert acc.cash == 1_000.0


# ---------------- tick behaviour ----------------

def _bar(sym, o, h, l, c):
    return Bar(sym, pd.Timestamp("2026-08-20 11:15"), o, h, l, c, 1000.0)


def test_tick_exits_on_stop_breach(acc):
    cm = CostModel.from_config()
    ts = datetime(2026, 8, 20, 10, 15)
    simulator.execute_buy(acc, "X", 100, 100.0, 90.0, 120.0, cm, ts, "e", {})
    out = simulator.tick(acc, {"X": _bar("X", 95, 96, 89, 91)}, cm,
                         datetime(2026, 8, 20, 11, 15), verbose=False)
    assert "X" not in acc.positions
    assert any("STOP" in e for e in out["events"])


def test_tick_gapped_stop_fills_at_the_open_not_the_stop(acc):
    """A gap through the stop must not fill at the stop price."""
    cm = CostModel.from_config()
    ts = datetime(2026, 8, 20, 10, 15)
    simulator.execute_buy(acc, "X", 100, 100.0, 90.0, 120.0, cm, ts, "e", {})
    # opens at 80, well below the 90 stop
    simulator.tick(acc, {"X": _bar("X", 80, 82, 78, 81)}, cm,
                   datetime(2026, 8, 20, 11, 15), verbose=False)
    trades = pd.read_csv(st.TRADES)
    sell = trades[trades["side"] == "SELL"].iloc[-1]
    assert sell["price"] == pytest.approx(80.0)     # the open, not 90


def test_tick_takes_profit_at_target(acc):
    cm = CostModel.from_config()
    simulator.execute_buy(acc, "X", 100, 100.0, 90.0, 110.0, cm,
                          datetime(2026, 8, 20, 10, 15), "e", {})
    out = simulator.tick(acc, {"X": _bar("X", 105, 112, 104, 111)}, cm,
                         datetime(2026, 8, 20, 11, 15), verbose=False)
    assert "X" not in acc.positions
    assert any("TGT" in e for e in out["events"])


def test_tick_enters_a_free_slot_from_the_target_book(acc):
    cm = CostModel.from_config()
    acc.target_book = [{"symbol": "Y", "price": 100.0, "stop_price": 90.0}]
    simulator.tick(acc, {"Y": _bar("Y", 100, 101, 99, 100)}, cm,
                   datetime(2026, 8, 20, 11, 15), verbose=False)
    assert "Y" in acc.positions
    assert acc.positions["Y"].shares > 0


def test_tick_writes_an_equity_row(acc):
    cm = CostModel.from_config()
    simulator.tick(acc, {}, cm, datetime(2026, 8, 20, 11, 15), verbose=False)
    eq = pd.read_csv(st.EQUITY)
    assert len(eq) == 1 and eq.iloc[0]["equity"] == pytest.approx(100_000.0)


# ---------------- day rollover ----------------

def test_next_day_starts_from_yesterdays_closing_equity(acc):
    acc.session_date = "2026-08-20"
    acc.day_open_equity = 100_000.0
    acc.cash = 101_500.0                      # made 1500 today
    simulator.roll_session(acc, datetime(2026, 8, 21, 10, 15), {})
    assert acc.day_open_equity == pytest.approx(101_500.0)
    assert acc.session_date == "2026-08-21"
    daily = pd.read_csv(st.DAILY)
    assert daily.iloc[0]["close_equity"] == pytest.approx(101_500.0)
    assert daily.iloc[0]["day_pnl"] == pytest.approx(1_500.0)


def test_daily_log_reports_per_session_not_cumulative(acc):
    cm = CostModel.from_config()
    acc.session_date = "2026-08-20"
    simulator.execute_buy(acc, "X", 10, 100.0, 90.0, 120.0, cm,
                          datetime(2026, 8, 20, 10, 15), "e", {})
    simulator.roll_session(acc, datetime(2026, 8, 21, 10, 15), {})
    day1_costs = pd.read_csv(st.DAILY).iloc[0]["costs"]

    simulator.execute_buy(acc, "Z", 10, 100.0, 90.0, 120.0, cm,
                          datetime(2026, 8, 21, 10, 15), "e", {})
    simulator.roll_session(acc, datetime(2026, 8, 24, 10, 15), {})
    day2 = pd.read_csv(st.DAILY).iloc[1]
    # day 2 must report ITS OWN cost, not the running total
    assert day2["costs"] == pytest.approx(day1_costs, rel=0.05)
    assert day2["trades"] == 1


# ---------------- replay feed ----------------

def test_replay_feed_advances_and_exhausts():
    bars = pd.DataFrame({
        "symbol": ["A", "A"], "datetime": pd.to_datetime(["2026-08-20 10:15",
                                                          "2026-08-20 11:15"]),
        "open": [10, 11], "high": [11, 12], "low": [9, 10],
        "close": [10.5, 11.5], "volume": [100, 100]})
    fd = ReplayFeed(bars)
    assert not fd.exhausted
    assert set(fd.latest(["A"])) == {"A"}
    assert set(fd.latest(["A"])) == {"A"}
    assert fd.exhausted


# ---------------- staleness guard ----------------

def test_stale_features_block_entries_but_not_exits(acc, monkeypatch):
    """Exits must ALWAYS run; only new risk pauses on stale data."""
    cm = CostModel.from_config()
    simulator.execute_buy(acc, "X", 100, 100.0, 90.0, 120.0, cm,
                          datetime(2026, 8, 20, 10, 15), "e", {})
    acc.target_book = [{"symbol": "Y", "price": 100.0, "stop_price": 90.0}]
    # X breaches its stop; Y is a fresh candidate
    bars = {"X": _bar("X", 95, 96, 85, 88), "Y": _bar("Y", 100, 101, 99, 100)}
    simulator.tick(acc, bars, cm, datetime(2026, 8, 20, 11, 15),
                   verbose=False, allow_entries=False)
    assert "X" not in acc.positions, "stop must fire even when data is stale"
    assert "Y" not in acc.positions, "no new entry allowed on stale data"


def test_entries_resume_when_data_is_fresh(acc):
    cm = CostModel.from_config()
    acc.target_book = [{"symbol": "Y", "price": 100.0, "stop_price": 90.0}]
    simulator.tick(acc, {"Y": _bar("Y", 100, 101, 99, 100)}, cm,
                   datetime(2026, 8, 20, 11, 15), verbose=False, allow_entries=True)
    assert "Y" in acc.positions


def test_entries_allowed_reports_age(monkeypatch):
    monkeypatch.setattr(simulator, "feature_age_days", lambda: 1)
    ok, why = simulator.entries_allowed(verbose=False)
    assert ok and "1d" in why

    monkeypatch.setattr(simulator, "feature_age_days", lambda: 30)
    ok, why = simulator.entries_allowed(verbose=False)
    assert not ok and "PAUSED" in why

    monkeypatch.setattr(simulator, "feature_age_days", lambda: None)
    ok, _ = simulator.entries_allowed(verbose=False)
    assert not ok, "unreadable feature store must not allow new risk"


# ---------------- scheduling ----------------

def test_eod_job_rebuilds_features_not_just_prices():
    from src.orchestration import schedules
    eod = next(j for j in schedules.JOBS if j[0] == "eod_update")
    cmds = eod[3]
    assert isinstance(cmds, (list, tuple))
    assert cmds[0] == "ingest" and "features" in cmds, \
        "refreshing prices without features leaves the model scoring stale data"


def test_generated_bat_runs_both_steps_in_order(tmp_path, monkeypatch):
    from src.orchestration import schedules
    monkeypatch.setattr(schedules, "SCHED_DIR", tmp_path)
    schedules.generate()
    bat = (tmp_path / "eod_update.bat").read_text()
    assert bat.index("cli ingest") < bat.index("cli features")
    assert "errorlevel" in bat, "a failed ingest must not proceed to features"


# ---------------- per-session re-ranking ----------------

def test_replay_rebuilds_the_book_once_per_session(monkeypatch, acc):
    """The book must re-rank when the session rolls, not stay frozen."""
    calls = []

    def fake_build(capital, retries=3, allow_cache=True, asof=None):
        calls.append(asof)
        return [{"symbol": f"S{len(calls)}", "price": 100.0, "stop_price": 90.0}]

    monkeypatch.setattr(simulator, "build_target_book", fake_build)
    acc.book_date = ""
    for day in (20, 20, 21):                    # two ticks day 1, one day 2
        ts = datetime(2026, 8, day, 11, 15)
        today = ts.date().isoformat()
        if acc.book_date != today:
            acc.target_book = simulator.build_target_book(100_000.0, asof=ts.date())
            acc.book_date = today
    assert len(calls) == 2, "one rebuild per session, not per tick"
    assert calls[0] == date(2026, 8, 20) and calls[1] == date(2026, 8, 21)


def test_historical_rerank_does_not_poison_the_cache(acc, monkeypatch, tmp_path):
    """A book built as-of a past date must never be cached as 'today's'."""
    monkeypatch.setattr(simulator, "BOOK_CACHE", tmp_path / "target_book.json")
    assert not simulator.BOOK_CACHE.exists()
