"""Step 0: doctor runs and returns a clean exit on a valid foundation."""

from __future__ import annotations

from src.orchestration.doctor import run_doctor


def test_doctor_runs_and_passes(capsys):
    code = run_doctor()
    out = capsys.readouterr().out
    assert "doctor" in out
    assert "Verdict:" in out
    assert code == 0, "doctor should pass (warnings allowed) on a valid config"
