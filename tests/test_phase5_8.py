"""Phases 5-8 tests. The execution-safety tests are the most important in the
repo: they assert that no scheduled path can ever transmit an order."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest import stats
from src.backtest.costs import CostModel
from src.execution import approval, killswitch, order_builder
from src.orchestration import monitor
from src.portfolio import expected_returns as er
from src.portfolio import optimizer, risk, sizing


# ---------------- Phase 5: portfolio ----------------

def test_rmt_denoise_returns_psd_cov():
    rng = np.random.default_rng(0)
    r = pd.DataFrame(rng.normal(0, 0.02, (250, 30)))
    cov, info = risk.rmt_denoise_cov(r)
    assert cov.shape == (30, 30)
    assert np.all(np.linalg.eigvalsh(cov) > -1e-8)      # PSD
    assert info["n_obs"] == 250


def test_expected_returns_are_shrunk():
    mu = er.expected_returns(np.array([0.9, 0.5, 0.1]), np.array([0.3, 0.3, 0.3]))
    # 25% shrink of a ~0.09 horizon vol edge -> small magnitudes
    assert np.all(np.abs(mu) < 0.05)
    assert mu[0] > mu[2]                                 # ordering preserved


def test_kelly_is_capped():
    f = sizing.kelly_scale(np.array([0.99, 0.5, 0.2]))
    assert f.max() <= sizing.KELLY_CAP + 1e-9
    assert f.min() >= 0.0


def test_regime_cash_floor_rises_in_bad_regime():
    assert sizing.regime_cash_floor(0.0, 0.20) >= 0.30   # worst HMM state
    assert sizing.regime_cash_floor(2.0, 0.20) == 0.0    # best state, calm
    assert sizing.regime_cash_floor(2.0, 0.45) >= 0.20   # high vol


def test_sizing_rejects_tiny_positions_and_uses_integer_lots():
    w = np.array([0.5, 0.5])
    out = sizing.size_positions(w, np.array([1000.0, 100.0]), capital=10_000.0)
    assert (out["shares"] == out["shares"].astype(int)).all()
    assert (out.loc[out["shares"] > 0, "value_inr"] >= 4000).all()


def test_stop_is_the_tighter_of_atr_and_pct():
    price = np.array([100.0])
    tight_atr = sizing.stop_levels(price, np.array([2.0]))   # 2xATR = 96 -> tighter
    wide_atr = sizing.stop_levels(price, np.array([20.0]))   # 2xATR = 60; -12% = 88 wins
    assert tight_atr[0] == pytest.approx(96.0)
    assert wide_atr[0] == pytest.approx(88.0)


def test_hrp_weights_sum_to_one():
    rng = np.random.default_rng(1)
    r = pd.DataFrame(rng.normal(0, 0.02, (250, 8)))
    cov, _ = risk.rmt_denoise_cov(r)
    w = optimizer.hrp(cov)
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert (w >= 0).all()


def test_correlation_cap_drops_weaker_of_correlated_pair():
    w = np.array([0.5, 0.5])
    corr = np.array([[1.0, 0.95], [0.95, 1.0]])
    out = sizing.apply_correlation_cap(w, corr, scores=np.array([0.9, 0.1]))
    assert out[0] > 0 and out[1] == 0.0                  # keeps the higher-scored name


# ---------------- Phase 6: costs & stats ----------------

def test_cost_model_is_not_zero_despite_zero_brokerage():
    cm = CostModel.from_config()
    rt = cm.round_trip_cost(10_000.0)
    assert cm.brokerage_pct == 0.0
    assert 15 < rt < 60          # ~0.25-0.35% + DP charge on a Rs.10k position


def test_sell_cost_includes_dp_charge():
    cm = CostModel.from_config()
    assert cm.sell_cost(10_000.0, n_scrips=1) - cm.sell_cost(10_000.0, n_scrips=0) \
        == pytest.approx(cm.dp_per_sell)


def test_perf_stats_and_drawdown():
    r = pd.Series([0.02, -0.03, 0.01, 0.04, -0.05, 0.03],
                  index=pd.date_range("2025-01-31", periods=6, freq="ME"))
    s = stats.perf_stats(r)
    assert s["months"] == 6 and s["max_dd"] < 0 and "sharpe" in s


def test_deflated_sharpe_penalises_more_trials():
    d_few, _ = stats.deflated_sharpe(1.0, n_trials=2, n_obs=60)
    d_many, _ = stats.deflated_sharpe(1.0, n_trials=500, n_obs=60)
    assert d_few > d_many        # more trials -> harder to be significant


# ---------------- Phase 7: execution safety (CRITICAL) ----------------

def test_token_changes_when_order_file_edited(tmp_path):
    f = tmp_path / "orders.csv"
    f.write_text("symbol,side,qty\nRELIANCE,BUY,10\n")
    t1 = approval.order_token(f)
    assert approval.verify_token(f, t1)
    f.write_text("symbol,side,qty\nRELIANCE,BUY,999\n")
    assert not approval.verify_token(f, t1), "edited file must invalidate the token"


def test_execute_is_unreachable_without_a_tty():
    """THE safety test: pytest has no TTY, so this must raise."""
    with pytest.raises(RuntimeError, match="interactive"):
        approval.require_interactive()


def test_approve_refuses_bad_token(tmp_path):
    f = tmp_path / "orders.csv"
    f.write_text("symbol,side,qty\nX,BUY,1\n")
    with pytest.raises(RuntimeError):
        approval.approve(f, "deadbeef")


def test_kill_switch_blocks_and_releases():
    was = killswitch.is_active()
    killswitch.engage("unit test")
    assert killswitch.is_active()
    with pytest.raises(RuntimeError, match="KILL SWITCH"):
        killswitch.assert_clear()
    killswitch.release()
    assert not killswitch.is_active()
    if was:
        killswitch.engage("restore")


def test_live_broker_refuses_when_live_trading_disabled():
    from src.orchestration.config import get_config
    if get_config().secrets.live_trading_enabled:
        pytest.skip("live trading enabled in .env — skipping negative test")
    from src.execution.kite_client import KiteBroker
    with pytest.raises(RuntimeError, match="LIVE_TRADING_ENABLED"):
        KiteBroker()


def test_order_builder_emits_exits_for_dropped_names():
    target = pd.DataFrame({"symbol": ["A"], "shares": [10], "price": [100.0],
                           "sleeves": ["S1"], "proba": [0.6], "stop_price": [90.0]})
    current = pd.DataFrame({"symbol": ["B"], "shares": [5]})
    orders = order_builder.build_orders(target, current)
    assert set(orders["symbol"]) == {"A", "B"}
    assert orders.loc[orders["symbol"] == "B", "side"].iloc[0] == "SELL"


def test_scheduler_never_registers_execute():
    from src.orchestration import schedules
    cmds = " ".join(
        " ".join(j[3]) if isinstance(j[3], (list, tuple)) else j[3]
        for j in schedules.JOBS)
    assert "execute" not in cmds, "no scheduled job may call execute"


# ---------------- Phase 8: monitoring ----------------

def test_psi_detects_a_shifted_distribution():
    rng = np.random.default_rng(3)
    base = rng.normal(0, 1, 5000)
    same = rng.normal(0, 1, 5000)
    shifted = rng.normal(2, 1, 5000)
    assert monitor.psi(base, same) < 0.1
    assert monitor.psi(base, shifted) > 0.25


def test_degradation_protocol_halves_size_on_trigger():
    d = monitor.degradation_check(live_ic_3m=-0.01, live_dd=None,
                                  worst_backtest_dd=None, max_psi=None)
    assert d["triggered"] and d["size_multiplier"] == 0.5
    clean = monitor.degradation_check(0.02, -0.05, -0.20, 0.1)
    assert not clean["triggered"] and clean["size_multiplier"] == 1.0
