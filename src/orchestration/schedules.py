"""Phase 8 — Windows Task Scheduler registration (cron is not available).

Generates a .bat launcher per job plus a register_tasks.ps1 that creates the
scheduled tasks. `execute` is deliberately ABSENT from every schedule: it
requires an interactive TTY and no scheduled job may transmit an order.
"""

from __future__ import annotations

from pathlib import Path
import sys

from src.orchestration.config import PROJECT_ROOT

SCHED_DIR = PROJECT_ROOT / "scheduled"
PY = sys.executable

JOBS = [
    ("news_wave1",   "07:30", "DAILY",  "news --sample 200",
     "News pull wave 1 (overnight + filings)"),
    ("daily_brief",  "08:45", "DAILY",  "report --brief",
     "Daily brief: news veto, stop-loss check, positions"),
    # `ingest` refreshes PRICES; `features` is what the model actually scores.
    # Running only the first leaves the brain reading a frozen feature store
    # while the price panel moves on — so both run, in order.
    ("eod_update",   "18:30", "DAILY",  ["ingest", "features"],
     "EOD OHLCV update THEN feature rebuild + data-quality check"),
    ("news_wave2",   "20:00", "DAILY",  "news --full",
     "News pull wave 2 (full universe)"),
    ("weekly_retrain", "22:00", "WEEKLY", "train",
     "Weekly retrain (<=12h budget), Saturday"),
    ("walkforward",  "12:00", "WEEKLY", "backtest",
     "Walk-forward refresh + model-health report, Sunday"),
    ("monthly_rebalance", "08:30", "MONTHLY", "rebalance",
     "Generate rebalance orders — DRY RUN ONLY, never executes"),
]


def generate() -> Path:
    SCHED_DIR.mkdir(parents=True, exist_ok=True)
    ps = ["# Register scheduled tasks for the swing system.",
          "# Run this ONCE from an elevated PowerShell.",
          "# NOTE: `execute` is intentionally absent — orders require an interactive",
          "#       terminal and a typed confirmation, so no task can ever place one.", ""]
    for name, at, freq, cmd, desc in JOBS:
        bat = SCHED_DIR / f"{name}.bat"
        # a job may be one command or several run in sequence; `||` short-circuits
        # so a failed ingest does not go on to rebuild features from stale data
        steps = cmd if isinstance(cmd, (list, tuple)) else [cmd]
        lines = [f'@echo off', f'REM {desc}', f'cd /d "{PROJECT_ROOT}"']
        for i, step in enumerate(steps):
            lines.append(
                f'"{PY}" -m src.orchestration.cli {step} '
                f'>> "data\\reports\\logs\\{name}.log" 2>&1')
            if i < len(steps) - 1:
                lines.append("if errorlevel 1 exit /b 1")
        bat.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
        sched = {"DAILY": "-Daily", "WEEKLY": "-Weekly -DaysOfWeek Saturday",
                 "MONTHLY": "-Weekly -DaysOfWeek Monday"}[freq]
        if name == "walkforward":
            sched = "-Weekly -DaysOfWeek Sunday"
        ps += [
            f'# {desc}',
            f'$A = New-ScheduledTaskAction -Execute "{bat}"',
            f'$T = New-ScheduledTaskTrigger {sched} -At {at}',
            f'Register-ScheduledTask -TaskName "swing_{name}" -Action $A -Trigger $T '
            f'-Description "{desc}" -Force', ""]
    p = SCHED_DIR / "register_tasks.ps1"
    p.write_text("\n".join(ps), encoding="utf-8")
    return p
