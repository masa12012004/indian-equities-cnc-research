"""Phase 8 orchestrator — orchestration, monitoring, dashboard, schedules.

Run: python -m src.orchestration.cli monitor
"""

from __future__ import annotations

import time
from datetime import date
from pathlib import Path

import pandas as pd

from src.orchestration import monitor, report, schedules
from src.orchestration.config import PROJECT_ROOT
from src.orchestration.emit import chart_drift, emit_phase

REPORT = PROJECT_ROOT / "data" / "reports" / "phase_8_report.md"


def _gate_status() -> dict:
    """Read each phase report's GATE line."""
    out = {}
    for n in range(1, 8):
        p = PROJECT_ROOT / "data" / "reports" / f"phase_{n}_report.md"
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")[:2000]
        out[f"Phase {n}"] = "GATE: PASS" in txt or "GO/NO-GO): PASS" in txt
    return out


def _backtest_perf() -> dict:
    p = PROJECT_ROOT / "data" / "reports" / "phase_6_monthly_returns.csv"
    if not p.is_file():
        return {}
    from src.backtest import stats
    s = pd.read_csv(p, index_col=0).iloc[:, 0]
    return stats.perf_stats(s)


def run() -> bool:
    t0 = time.time()
    print("[1/5] Gate status across phases ...")
    gates = _gate_status()

    print("[2/5] Monitoring: data freshness + feature drift ...")
    health = monitor.health_report()

    print("[3/5] Current target book ...")
    book = None
    try:
        from src.ingest import store
        from src.portfolio.construct import build_portfolio
        con = store.connect(read_only=True)
        latest = con.execute("SELECT max(date) FROM features").fetchone()[0]
        book = build_portfolio(latest, con=con)
        con.close()
    except Exception as e:  # noqa: BLE001
        print(f"    (book unavailable: {str(e)[:60]})")

    print("[4/5] Dashboard + daily brief + schedules ...")
    perf = _backtest_perf()
    dash = report.build_dashboard(gates, health, book, perf)
    brief = report.daily_brief()
    ps1 = schedules.generate()

    print("[5/5] Report ...")
    checks = {
        "dashboard generated": {"ok": dash.is_file(), "detail": dash.name},
        "daily brief generated": {"ok": brief.is_file(), "detail": brief.name},
        "schedules generated": {"ok": ps1.is_file(),
                                "detail": f"{len(schedules.JOBS)} jobs (execute excluded)"},
        "data fresh": {"ok": not health["freshness"].get("stale", True),
                       "detail": f"prices {health['freshness'].get('price_age_days')}d old"},
        "drift within limits": {"ok": (health["max_psi"] is None or health["max_psi"] <= 0.25),
                                "detail": f"max PSI {health['max_psi']:.3f}"
                                          if health["max_psi"] is not None else "n/a"},
    }
    gate = {"pass": all(c["ok"] for c in checks.values()), "checks": checks}
    emit_phase(8, "Orchestration, Monitoring & Live Operation", gate,
               metrics={"max_psi": health["max_psi"],
                        "degradation_triggered": health["degradation"]["triggered"],
                        "size_multiplier": health["degradation"]["size_multiplier"],
                        **{f"freshness_{k}": v for k, v in health["freshness"].items()}},
               tables={"feature_drift": health["drift"],
                       "phase_gates": pd.DataFrame(
                           [{"phase": k, "passed": v} for k, v in gates.items()])},
               charts={"drift": (lambda: chart_drift(health["drift"])) if len(health["drift"]) else None},
               caveats=["Degradation protocol halves sizing when triggered."])
    _write_report(gates, health, dash, brief, ps1, perf, gate, time.time() - t0)

    print("\n" + "=" * 72)
    print(f"PHASE 8 GATE: {'PASS' if gate['pass'] else 'FAIL'}")
    for k, v in gate["checks"].items():
        print(f"  [{'OK' if v['ok'] else 'XX'}] {k}: {v['detail']}")
    print(f"\nReport: {REPORT}")
    print("=" * 72)
    return gate["pass"]


def _write_report(gates, health, dash, brief, ps1, perf, gate, build_s):
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    L = [f"# Phase 8 — Orchestration, Monitoring & Live Operation — Report\n",
         f"_Generated {date.today().isoformat()} · build {build_s:.0f}s_\n",
         f"**GATE: {'PASS' if gate['pass'] else 'FAIL'}**\n",
         "## Gate checklist\n", "| Check | Result | Detail |", "|---|---|---|"]
    for k, v in gate["checks"].items():
        L.append(f"| {k} | {'✅' if v['ok'] else '❌'} | {v['detail']} |")

    L += ["", "## Phase gate summary\n", "| phase | gate |", "|---|---|"]
    for p, ok in gates.items():
        L.append(f"| {p} | {'✅ PASS' if ok else '❌ FAIL'} |")

    L += ["", "## Artifacts\n",
          f"- Dashboard: `{dash.relative_to(PROJECT_ROOT)}` (static HTML, no server)",
          f"- Daily brief: `{brief.relative_to(PROJECT_ROOT)}`",
          f"- Scheduler: `{ps1.relative_to(PROJECT_ROOT)}` — run once from elevated PowerShell\n"]

    L += ["## Scheduled jobs\n", "| job | when | command |", "|---|---|---|"]
    for name, at, freq, cmd, _ in schedules.JOBS:
        shown = " then ".join(cmd) if isinstance(cmd, (list, tuple)) else cmd
        L.append(f"| {name} | {freq} {at} | `{shown}` |")
    L += ["", "- **`execute` is deliberately absent from every schedule.** It requires an "
          "interactive TTY, so a scheduled task physically cannot transmit an order.\n"]

    f = health["freshness"]
    L += ["## Monitoring\n",
          f"- Prices: {f.get('last_price')} ({f.get('price_age_days')}d old) · "
          f"features: {f.get('last_feature')} · news: {f.get('last_news')}",
          f"- Max feature PSI: {health['max_psi']:.3f}" if health["max_psi"] is not None
          else "- Max feature PSI: n/a"]
    if len(health["drift"]):
        L += ["", "| feature | PSI |", "|---|---|"]
        for _, r in health["drift"].head(8).iterrows():
            L.append(f"| {r['feature']} | {r['psi']:.3f} |")

    deg = health["degradation"]
    L += ["", "## Degradation protocol (decided in advance, in writing)\n",
          "Triggers — ANY of:",
          "1. rolling 3-month live IC < 0",
          "2. live drawdown > 1.3× the worst backtest drawdown",
          "3. PSI > 0.25 on top features\n",
          "**Action: halve position sizing automatically and require manual re-validation "
          "before re-scaling.**\n",
          f"- Current status: {'TRIGGERED — ' + '; '.join(deg['triggers']) if deg['triggered'] else 'not triggered'}",
          f"- Size multiplier: {deg['size_multiplier']}\n"]

    if perf:
        L += ["## Live-vs-backtest reference\n",
              f"- Backtest (net): CAGR {perf.get('cagr', 0):.2%}, Sharpe {perf.get('sharpe', 0):.2f}, "
              f"max DD {perf.get('max_dd', 0):.1%}",
              f"- Degradation DD threshold (1.3×): {abs(perf.get('max_dd', 0)) * 1.3:.1%}\n"]

    L += ["## Operating cadence\n",
          "- **Daily ~08:45** — read the brief. Act only on a news-veto hit or a stop breach.",
          "- **Monthly, 1st trading day** — refresh screens, `rebalance` (dry run), read the "
          "brief properly, delete anything you dislike, then `execute` by hand.",
          "- **Weekly Sat night** — retrain; Sunday, read the model-health report.",
          "- **Go-live discipline**: 3 months paper minimum, then Rs.25k, then scale.\n"]

    REPORT.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(0 if run() else 1)
