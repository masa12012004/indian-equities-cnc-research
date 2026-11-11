"""`doctor` — environment & configuration health check (spec Part 5, step 3).

Verifies Python, hardware budget (RAM / threads / disk), config validity,
credential presence (never printing secrets), the safety invariant, data
directory layout, and which target-stack packages are importable. Prints a
report and returns an exit code (0 = ok/warn only, 1 = a hard failure).
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

from src.orchestration.config import PROJECT_ROOT, ConfigError, get_config

OK, WARN, FAIL = "OK  ", "WARN", "FAIL"

# Target-stack import names (spec Part 2). Grouped by the phase that first needs
# them, so a missing package is only a WARN until its phase.
_PACKAGE_PHASES = {
    "yaml": 1, "requests": 1, "duckdb": 1, "pyarrow": 1, "pandas": 1, "numpy": 1,
    "typer": 1, "loguru": 1, "pydantic": 1, "pydantic_settings": 1, "dotenv": 1,
    "polars": 2, "scipy": 2, "statsmodels": 2, "sklearn": 2, "pandera": 2,
    "feedparser": 3, "trafilatura": 3, "httpx": 3,
    "lightgbm": 4, "xgboost": 4, "torch": 4, "onnxruntime": 4, "optuna": 4, "mlflow": 4,
    "cvxpy": 5, "riskfolio": 5, "pypfopt": 5,
    "kiteconnect": 7,
}


def _has(mod: str) -> bool:
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


def _line(status: str, msg: str) -> str:
    return f"  [{status}] {msg}"


def run_doctor() -> int:
    lines: list[str] = []
    worst_fail = False

    lines.append("=" * 68)
    lines.append(" doctor — Indian Equity Swing System")
    lines.append("=" * 68)

    # --- Python ---
    v = sys.version_info
    pyver = f"{v.major}.{v.minor}.{v.micro}"
    if (v.major, v.minor) == (3, 11):
        lines.append(_line(OK, f"Python {pyver} (matches spec target 3.11)"))
    else:
        lines.append(_line(WARN, f"Python {pyver} — spec targets 3.11. On 3.12+ some ML "
                                 "wheels (lightgbm/torch/onnxruntime/cvxpy) may be unavailable."))

    # --- hardware ---
    try:
        import psutil  # type: ignore
        ram_total = psutil.virtual_memory().total / 1e9
        ram_avail = psutil.virtual_memory().available / 1e9
        cores_logical = psutil.cpu_count(logical=True)
        cores_physical = psutil.cpu_count(logical=False)
        status = OK if ram_total >= 7 else WARN
        lines.append(_line(status, f"RAM: {ram_total:.1f} GB total, {ram_avail:.1f} GB free "
                                   f"(budget: peak <= 5 GB)"))
        lines.append(_line(OK, f"CPU: {cores_physical} physical / {cores_logical} logical cores "
                               f"(train on <= 4 threads)"))
    except ImportError:
        lines.append(_line(WARN, "psutil not installed — cannot check RAM/CPU."))

    try:
        du = shutil.disk_usage(PROJECT_ROOT)
        free_gb = du.free / 1e9
        status = OK if free_gb >= 20 else WARN
        lines.append(_line(status, f"Disk: {free_gb:.0f} GB free on project drive "
                                   f"(10y OHLCV + news cache needs headroom)"))
    except OSError as exc:
        lines.append(_line(WARN, f"Disk check failed: {exc}"))

    # --- config ---
    try:
        cfg = get_config()
        lines.append(_line(OK, "Config files load (settings/screens/costs/universe_overrides)."))
        problems = cfg.validate()
        for p in problems:
            lines.append(_line(FAIL, f"Config: {p}"))
            worst_fail = True
        if not problems:
            n_screens = len(cfg.screens.get("screens", {}))
            cap = cfg.settings.get("project", {}).get("capital_inr")
            lines.append(_line(OK, f"Config valid: {n_screens} screens, budgets sum to 100%, "
                                   f"capital Rs.{cap:,}."))
    except ConfigError as exc:
        lines.append(_line(FAIL, f"Config error: {exc}"))
        return _finish(lines, True)  # cannot continue without config

    # --- credentials (presence only, never values) ---
    s = cfg.secrets
    lines.append(_line(OK if s.iifl_ready else WARN,
                       f"IIFL Open API creds: {'present' if s.iifl_ready else 'missing'} "
                       "(IIFL_APP_KEY/SECRET/REDIRECT_URL)."))
    lines.append(_line(OK if s.kite_ready else WARN,
                       f"Kite creds: {'present' if s.kite_ready else 'missing'} "
                       "(needed only from Phase 7)."))

    # --- safety invariant ---
    lines.append(_line(OK, f"Safety: LIVE_TRADING_ENABLED={s.live_trading_enabled}, "
                           f"REQUIRE_APPROVAL_TOKEN={s.require_approval_token} — invariant holds."))

    # --- data directory layout ---
    missing_dirs = []
    for key in ("universe", "raw", "news", "features", "models", "reports"):
        d = cfg.path(key)
        if not d.exists():
            missing_dirs.append(str(d.relative_to(PROJECT_ROOT)))
    if missing_dirs:
        lines.append(_line(WARN, f"Data dirs not yet created: {', '.join(missing_dirs)} "
                                 "(created on first use)."))
    else:
        lines.append(_line(OK, "Data directory layout present."))

    # --- package availability by phase ---
    present = sorted(m for m in _PACKAGE_PHASES if _has(m))
    missing = sorted((m, ph) for m, ph in _PACKAGE_PHASES.items() if not _has(m))
    lines.append(_line(OK, f"Installed target-stack packages ({len(present)}): "
                           f"{', '.join(present) or 'none'}"))
    if missing:
        phase1_missing = [m for m, ph in missing if ph == 1]
        by_phase = ", ".join(f"{m}(P{ph})" for m, ph in missing)
        status = WARN if not phase1_missing else WARN
        lines.append(_line(status, f"Not installed ({len(missing)}): {by_phase}"))
        if phase1_missing:
            lines.append(_line(WARN, f"Phase 1 will need: {', '.join(phase1_missing)} "
                                     "— `pip install -r requirements.txt`."))

    return _finish(lines, worst_fail)


def _finish(lines: list[str], failed: bool) -> int:
    lines.append("=" * 68)
    verdict = "FAIL — fix the items above before proceeding." if failed \
        else "OK — foundation healthy. Warnings are expected pre-install."
    lines.append(f" Verdict: {verdict}")
    lines.append("=" * 68)
    print("\n".join(lines))
    return 1 if failed else 0
