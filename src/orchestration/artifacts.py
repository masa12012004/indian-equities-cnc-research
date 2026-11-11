"""Standard artifact writer — every phase emits the same four formats.

    data/reports/phase_N/
        phase_N_report.md     human-readable narrative + gate verdict
        phase_N_metrics.json  machine-readable metrics, gate, provenance
        *.csv                 every table the phase produced
        *.png                 every chart the phase produced

Usage:

    art = PhaseArtifacts(6, "Backtesting & Validation")
    art.metric("sharpe", 2.31)
    art.table("trades", trades_df)
    art.chart("equity", fig)
    art.gate("Sharpe <= 2.0", ok=False, detail="2.31")
    art.write(narrative_markdown)

The JSON is the contract other phases and the dashboard read; the MD is what a
human reads. Both are always written, so nothing is only available by scraping
prose.
"""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.orchestration.config import PROJECT_ROOT

REPORTS = PROJECT_ROOT / "data" / "reports"


def _git_rev() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001 — provenance is best-effort
        return None


class PhaseArtifacts:
    """Collects metrics/tables/charts/gates for one phase, then writes them all."""

    def __init__(self, phase: int, title: str, subdir: bool = True):
        self.phase = phase
        self.title = title
        self.dir = (REPORTS / f"phase_{phase}") if subdir else REPORTS
        self.dir.mkdir(parents=True, exist_ok=True)
        self._metrics: dict[str, Any] = {}
        self._gates: list[dict] = []
        self._tables: dict[str, str] = {}
        self._charts: dict[str, str] = {}
        self._caveats: list[str] = []
        self._started = datetime.now(timezone.utc)

    # ---------------- collection ----------------

    def metric(self, key: str, value: Any) -> None:
        self._metrics[key] = _jsonable(value)

    def metrics(self, d: dict) -> None:
        for k, v in d.items():
            self.metric(k, v)

    def gate(self, name: str, ok: bool, detail: str = "") -> None:
        self._gates.append({"check": name, "pass": bool(ok), "detail": str(detail)})

    def caveat(self, text: str) -> None:
        self._caveats.append(text)

    def table(self, name: str, df: pd.DataFrame, index: bool = False) -> Path:
        p = self.dir / f"{name}.csv"
        df.to_csv(p, index=index)
        self._tables[name] = p.name
        return p

    def chart(self, name: str, fig) -> Path:
        p = self.dir / f"{name}.png"
        fig.savefig(p, bbox_inches="tight", dpi=130)
        try:
            import matplotlib.pyplot as plt
            plt.close(fig)
        except Exception:  # noqa: BLE001
            pass
        self._charts[name] = p.name
        return p

    # ---------------- verdict ----------------

    @property
    def passed(self) -> bool:
        return all(g["pass"] for g in self._gates) if self._gates else True

    # ---------------- writing ----------------

    def write(self, narrative: str = "") -> dict[str, Path]:
        """Write report.md + metrics.json. Returns the paths written."""
        elapsed = (datetime.now(timezone.utc) - self._started).total_seconds()
        payload = {
            "phase": self.phase,
            "title": self.title,
            "gate_passed": self.passed,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "elapsed_seconds": round(elapsed, 1),
            "provenance": {
                "git_rev": _git_rev(),
                "python": platform.python_version(),
                "platform": platform.system(),
            },
            "gates": self._gates,
            "metrics": self._metrics,
            "tables": self._tables,
            "charts": self._charts,
            "caveats": self._caveats,
        }
        jp = self.dir / f"phase_{self.phase}_metrics.json"
        jp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

        mp = self.dir / f"phase_{self.phase}_report.md"
        mp.write_text(self._markdown(narrative, payload), encoding="utf-8")

        # legacy flat copy so older paths keep resolving
        legacy = REPORTS / f"phase_{self.phase}_report.md"
        if legacy.resolve() != mp.resolve():
            legacy.write_text(mp.read_text(encoding="utf-8"), encoding="utf-8")
        return {"markdown": mp, "json": jp}

    def _markdown(self, narrative: str, payload: dict) -> str:
        L = [f"# Phase {self.phase} — {self.title}\n",
             f"_Generated {payload['generated_at']} · {payload['elapsed_seconds']:.0f}s_\n",
             f"**GATE: {'PASS' if self.passed else 'FAIL'}**\n"]

        if self._gates:
            L += ["## Gate checklist\n", "| Check | Result | Detail |", "|---|---|---|"]
            for g in self._gates:
                L.append(f"| {g['check']} | {'PASS' if g['pass'] else 'FAIL'} | {g['detail']} |")
            L.append("")

        if narrative:
            L += [narrative.strip(), ""]

        if self._metrics:
            L += ["## Metrics\n", "| Metric | Value |", "|---|---|"]
            for k, v in self._metrics.items():
                L.append(f"| {k} | {_fmt(v)} |")
            L.append("")

        if self._charts:
            L += ["## Charts\n"]
            for name, fn in self._charts.items():
                L.append(f"![{name}]({fn})")
            L.append("")

        if self._tables:
            L += ["## Data files\n", "| Table | File |", "|---|---|"]
            for name, fn in self._tables.items():
                L.append(f"| {name} | `{fn}` |")
            L.append("")

        if self._caveats:
            L += ["## Caveats\n"] + [f"- {c}" for c in self._caveats] + [""]

        L += ["---", f"_Machine-readable metrics: `phase_{self.phase}_metrics.json`_"]
        return "\n".join(L)


def _jsonable(v):
    import numpy as np
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if pd.isna(v) else float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, float) and pd.isna(v):
        return None
    return v


def _fmt(v) -> str:
    if isinstance(v, float):
        if v != v:
            return "n/a"
        if abs(v) < 1 and v != 0:
            return f"{v:.4f}"
        return f"{v:,.2f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def chart_style():
    """Shared matplotlib style so every phase's PNGs look like one system."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#C8D0D6", "axes.labelcolor": "#141B21",
        "text.color": "#141B21", "xtick.color": "#4A5761", "ytick.color": "#4A5761",
        "axes.grid": True, "grid.color": "#E7ECEF", "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "legend.frameon": False, "figure.dpi": 130,
    })
    return plt


PALETTE = {"primary": "#1F5F5B", "warn": "#96682A", "bad": "#B4443B",
           "good": "#2E7D52", "muted": "#6B7A84"}
