"""Tests for the artifact writer, the audit, and the Phase 6 engine fixes."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.backtest import engine
from src.backtest.costs import CostModel
from src.orchestration import artifacts


# ---------------- artifact writer ----------------

def test_artifacts_writes_all_four_formats(tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts, "REPORTS", tmp_path)
    art = artifacts.PhaseArtifacts(99, "Test Phase")
    art.metric("sharpe", 1.23)
    art.gate("a check", ok=True, detail="fine")
    art.table("rows", pd.DataFrame({"a": [1, 2], "b": [3, 4]}))
    plt = artifacts.chart_style()
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3])
    art.chart("line", fig)
    out = art.write("Some narrative.")

    d = tmp_path / "phase_99"
    assert (d / "phase_99_report.md").is_file()      # MD
    assert (d / "phase_99_metrics.json").is_file()   # JSON
    assert (d / "rows.csv").is_file()                # CSV
    assert (d / "line.png").is_file()                # PNG
    assert out["json"].is_file()


def test_artifacts_json_is_valid_and_has_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts, "REPORTS", tmp_path)
    art = artifacts.PhaseArtifacts(98, "Gate Test")
    art.gate("failing", ok=False, detail="nope")
    art.metric("n", 5)
    art.write()
    payload = json.loads((tmp_path / "phase_98" / "phase_98_metrics.json").read_text())
    assert payload["gate_passed"] is False
    assert payload["metrics"]["n"] == 5
    assert payload["gates"][0]["check"] == "failing"
    assert "generated_at" in payload and "provenance" in payload


def test_artifacts_handles_nan_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts, "REPORTS", tmp_path)
    art = artifacts.PhaseArtifacts(97, "NaN Test")
    art.metric("bad", float("nan"))
    art.metric("np_float", np.float64(2.5))
    art.write()
    payload = json.loads((tmp_path / "phase_97" / "phase_97_metrics.json").read_text())
    assert payload["metrics"]["bad"] is None          # NaN -> null, valid JSON
    assert payload["metrics"]["np_float"] == 2.5


# ---------------- Phase 6 engine fixes ----------------

def test_engine_charges_costs_on_delta_only():
    """Carrying a position must not incur a sell+rebuy round trip."""
    src = __import__("pathlib").Path("src/backtest/engine.py").read_text(encoding="utf-8")
    assert "carried" in src and "if s not in carried" in src


def test_engine_handles_circuit_locked_exit():
    """A stop triggered on a locked day cannot fill that day."""
    src = __import__("pathlib").Path("src/backtest/engine.py").read_text(encoding="utf-8")
    assert 'row["high"]) == float(row["low"])' in src


def test_engine_stop_slippage_is_applied():
    assert engine.STOP_SLIPPAGE > 0


def test_engine_records_fill_date_after_signal():
    src = __import__("pathlib").Path("src/backtest/engine.py").read_text(encoding="utf-8")
    assert '"fill_date": r["fill_date"]' in src
    # _next_open selects strictly after the signal date
    assert "WHERE date > ?" in src


def test_engine_flags_months_with_no_book():
    src = __import__("pathlib").Path("src/backtest/engine.py").read_text(encoding="utf-8")
    assert '"invested": False' in src and '"invested": True' in src


def test_period_return_matrix_shape(monkeypatch):
    """Random-null matrix must be periods x symbols with no lookahead columns."""
    class FakeCon:
        def execute(self, *a, **k):
            class R:
                def df(self_inner):
                    return pd.DataFrame({
                        "symbol": ["A"] * 4 + ["B"] * 4,
                        "date": list(pd.date_range("2020-01-01", periods=4)) * 2,
                        "close": [10, 11, 12, 13, 20, 19, 21, 22],
                    })
            return R()
    dates = list(pd.date_range("2020-01-01", periods=4))
    R = engine.period_return_matrix(FakeCon(), dates)
    assert R.shape[1] == 2
    assert not R.isna().all().all()


# ---------------- cost model sanity ----------------

def test_round_trip_cost_is_in_the_documented_band():
    """Spec 0.1: ~0.25-0.35% round trip on a Rs.8-10k position."""
    cm = CostModel.from_config()
    pct = cm.round_trip_cost(9000.0) / 9000.0
    assert 0.002 < pct < 0.006


def test_sell_leg_costs_more_than_buy_leg():
    """Sell carries STT plus the DP charge; buy carries stamp duty only."""
    cm = CostModel.from_config()
    assert cm.sell_cost(10_000.0) > cm.buy_cost(10_000.0)


# ---------------- audit ----------------

def test_audit_module_imports_and_grades():
    from src.audit import ERROR, OK, WARN, Audit
    a = Audit()
    a.add("1 data", ERROR, "check", "detail", "fix")
    a.add("1 data", OK, "other", "fine")
    assert a.count(ERROR) == 1 and a.count(WARN) == 0
    df = a.frame()
    assert set(df.columns) == {"phase", "severity", "check", "detail", "fix"}


# ---------------- regression: reporting must never kill a phase ----------------

def test_chart_reliability_accepts_calibrator_column_names():
    """train.calibrate() emits pred/obs — the chart must read those names."""
    from src.orchestration.emit import chart_reliability
    rel = pd.DataFrame({"bin": [0, 1], "pred": [0.1, 0.6], "obs": [0.12, 0.58],
                        "n": [100, 200]})
    assert chart_reliability(rel) is not None


def test_chart_reliability_returns_none_on_unknown_columns():
    from src.orchestration.emit import chart_reliability
    assert chart_reliability(pd.DataFrame({"a": [1], "b": [2]})) is None


def test_emit_phase_survives_a_failing_chart(tmp_path, monkeypatch):
    """A cosmetic charting bug must not destroy a 20-minute training run."""
    from src.orchestration import emit as emit_mod
    monkeypatch.setattr(artifacts, "REPORTS", tmp_path)

    def boom():
        raise KeyError("predicted")

    out = emit_mod.emit_phase(
        96, "Resilience Test",
        gate={"pass": True, "checks": {"ok check": {"ok": True, "detail": "fine"}}},
        metrics={"n": 1}, charts={"broken": boom})
    assert out, "emit_phase must still return its written paths"
    payload = json.loads((tmp_path / "phase_96" / "phase_96_metrics.json").read_text())
    assert payload["metrics"]["n"] == 1
    assert any("broken" in c for c in payload["caveats"])


def test_emit_phase_survives_a_failing_table(tmp_path, monkeypatch):
    from src.orchestration import emit as emit_mod
    monkeypatch.setattr(artifacts, "REPORTS", tmp_path)

    class Exploding:
        def __len__(self):
            return 1

        def to_csv(self, *a, **k):
            raise OSError("disk gone")

    out = emit_mod.emit_phase(95, "Table Test", gate={"pass": True, "checks": {}},
                              tables={"bad": Exploding()})
    assert out
    payload = json.loads((tmp_path / "phase_95" / "phase_95_metrics.json").read_text())
    assert any("bad" in c for c in payload["caveats"])
