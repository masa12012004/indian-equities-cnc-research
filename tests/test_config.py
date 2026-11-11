"""Step 0 foundation tests: config integrity and the safety invariant."""

from __future__ import annotations

import pytest

from src.orchestration.config import Config, ConfigError, Secrets, get_config


def test_config_loads():
    cfg = get_config()
    assert cfg.settings and cfg.screens and cfg.costs is not None


def test_capital_budgets_sum_to_100():
    cfg = get_config()
    screens = cfg.screens["screens"]
    total = sum(s["capital_budget_pct"] for s in screens.values())
    assert total == 100, f"budgets sum to {total}, not 100"


def test_five_screens_present():
    cfg = get_config()
    ids = set(cfg.screens["screens"])
    assert ids == {"S1_momentum", "S2_quality_pullback", "S3_earnings_drift",
                   "S4_low_vol", "S5_value_turnaround"}


def test_validate_returns_no_problems():
    cfg = get_config()
    assert cfg.validate() == []


def test_safety_invariant_rejects_live_without_approval():
    unsafe = Secrets(raw={"LIVE_TRADING_ENABLED": "true", "REQUIRE_APPROVAL_TOKEN": "false"})
    with pytest.raises(ConfigError):
        unsafe.check_safety_invariant()


def test_safety_invariant_allows_live_with_approval():
    safe = Secrets(raw={"LIVE_TRADING_ENABLED": "true", "REQUIRE_APPROVAL_TOKEN": "true"})
    safe.check_safety_invariant()  # must not raise


def test_secrets_never_expose_values_in_repr():
    s = Secrets(raw={"IIFL_APP_SECRET": "supersecret"})
    assert "supersecret" not in repr(s)


def test_costs_have_dp_charge():
    cfg = get_config()
    assert cfg.costs["depository"]["dp_charge_per_scrip_per_sell_inr"] > 0
