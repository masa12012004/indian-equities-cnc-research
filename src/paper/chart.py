"""Equity-curve PNG for a paper run — live or replay, on demand.

    python -m src.orchestration.cli paper --chart                # live account
    python -m src.orchestration.cli paper --chart --of replay    # last replay
    python -m src.orchestration.cli paper --chart-run replay_20260904-153012_596d
    python -m src.orchestration.cli paper --replay 250           # auto-charts at the end

Reads the ledgers, never the account state, so a chart can be drawn long after
the run finished — and an ARCHIVED replay can be charted months later from the
CSVs in data/paper/replay/runs/.

Three stacked panels sharing one x-axis:
    1. equity, marked with entries and exits (stop / target / rank-exit)
    2. drawdown from the running peak
    3. cumulative costs paid

Panel 3 exists because it is the number that kills a high-turnover retail
strategy, and it is invisible on an equity curve: costs are already netted out
of equity, so a curve that looks fine can still be handing over its entire
gross edge in STT, DP charges and slippage. Plotting the cumulative rupee cost
against the cumulative P&L is what makes the ratio impossible to miss.
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from src.paper import state as st

# Matplotlib must pick a non-interactive backend BEFORE pyplot is imported —
# a headless or scheduled run has no display and would otherwise fail here,
# after the replay has already done all of its work.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt              # noqa: E402
import matplotlib.dates as mdates            # noqa: E402

EXIT_COLOURS = {"stop-loss": "#c0392b", "target": "#27ae60", "rank-exit": "#e67e22"}


def _read(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    try:
        with path.open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except OSError:
        return []


def _ts(row: dict, key: str = "timestamp"):
    try:
        return datetime.fromisoformat(row[key])
    except (KeyError, TypeError, ValueError):
        return None


def _f(row: dict, key: str, default: float = 0.0) -> float:
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return default


def _stats(times, eq, costs, trades) -> dict:
    """Session-level statistics. Deliberately computed off SESSION closes, not
    hourly marks: annualising the standard deviation of intraday ticks as if
    they were daily observations inflates the sample count ~7x and produces a
    Sharpe that means nothing."""
    import numpy as np

    by_day: dict = {}
    for t, e in zip(times, eq):
        by_day[t.date()] = e                  # last mark of each session wins
    days = sorted(by_day)
    closes = np.array([by_day[d] for d in days], dtype=float)
    out = {"sessions": len(days), "start": closes[0] if len(closes) else 0.0,
           "end": closes[-1] if len(closes) else 0.0, "costs": costs[-1] if costs else 0.0}
    if len(closes) < 3:
        return out
    r = np.diff(closes) / closes[:-1]
    sd = r.std(ddof=1)
    out["ret"] = closes[-1] / closes[0] - 1.0
    out["sharpe"] = float(r.mean() / sd * np.sqrt(252)) if sd > 0 else float("nan")
    # The standard error of an annualised Sharpe is ~sqrt(252/n). Printing the
    # point estimate alone from a short run invites reading noise as edge, so
    # the band travels with the number, always.
    out["sharpe_se"] = float(np.sqrt(252 / len(r)))
    peak = np.maximum.accumulate(closes)
    out["max_dd"] = float(((closes - peak) / peak).min())
    out["win_days"] = int((r > 0).sum())
    out["n_days"] = len(r)
    sells = [t for t in trades if t.get("side") == "SELL"]
    pnl = [_f(t, "realised_pnl") for t in sells]
    out["round_trips"] = len(pnl)
    if pnl:
        out["hit_rate"] = sum(1 for p in pnl if p > 0) / len(pnl)
        wins = [p for p in pnl if p > 0]
        losses = [-p for p in pnl if p < 0]
        out["profit_factor"] = (sum(wins) / sum(losses)) if losses else float("inf")
    return out


def plot_equity(ns: str | None = None, out: Path | None = None,
                title: str | None = None, run_tag: str | None = None,
                verbose: bool = True) -> Path | None:
    """Render the equity curve for one namespace (or one archived run)."""
    ns = ns or st.namespace()
    base = st.paper_dir(ns)
    if run_tag:
        runs = base / "runs"
        eq_rows = _read(runs / f"{run_tag}_equity.csv")
        tr_rows = _read(runs / f"{run_tag}_trades.csv")
        out = out or runs / f"{run_tag}_equity.png"
        label = run_tag
    else:
        eq_rows = _read(st.equity_path(ns))
        tr_rows = _read(st.trades_path(ns))
        out = out or base / "equity_curve.png"
        label = ns

    if len(eq_rows) < 2:
        if verbose:
            print(f"[chart] not enough rows in {label} equity ledger — nothing to plot")
        return None

    pts = [(_ts(r), _f(r, "equity"), _f(r, "total_costs")) for r in eq_rows]
    pts = [p for p in pts if p[0] is not None and p[1] > 0]
    if len(pts) < 2:
        if verbose:
            print(f"[chart] {label}: no usable timestamps in the equity ledger")
        return None
    times = [p[0] for p in pts]
    eq = [p[1] for p in pts]
    costs = [p[2] for p in pts]

    s = _stats(times, eq, costs, tr_rows)
    start = s["start"]

    fig, (ax, axd, axc) = plt.subplots(
        3, 1, figsize=(13, 9), sharex=True,
        gridspec_kw={"height_ratios": [3, 1, 1], "hspace": 0.08})

    # ---- 1. equity ----
    ax.plot(times, eq, lw=1.6, color="#1f4e79", zorder=3)
    ax.axhline(start, color="#888", ls="--", lw=1, zorder=1)
    ax.fill_between(times, start, eq, where=[e >= start for e in eq],
                    color="#1f4e79", alpha=0.10, zorder=2)
    ax.fill_between(times, start, eq, where=[e < start for e in eq],
                    color="#c0392b", alpha=0.10, zorder=2)

    lo, hi = min(eq), max(eq)
    pad = (hi - lo) * 0.08 or start * 0.01
    seen = set()
    for t in tr_rows:
        when = _ts(t)
        if when is None or when < times[0] or when > times[-1]:
            continue
        side = t.get("side")
        reason = (t.get("reason") or "").strip()
        if side == "BUY":
            colour, marker, y = "#2c7fb8", "^", lo - pad * 0.5
            key = "entry"
        else:
            colour = EXIT_COLOURS.get(reason, "#7f8c8d")
            marker, y = "v", hi + pad * 0.5
            key = reason or "exit"
        ax.plot([when], [y], marker=marker, ms=5, color=colour, alpha=0.75,
                label=key if key not in seen else None, zorder=4)
        seen.add(key)
    ax.set_ylim(lo - pad, hi + pad)

    ax.set_ylabel("equity (Rs.)")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.grid(alpha=0.25)
    if seen:
        ax.legend(loc="upper left", fontsize=8, ncol=len(seen), framealpha=0.9)

    # ---- stats box ----
    lines = [f"sessions       {s['sessions']}",
             f"equity         Rs.{s['end']:,.0f}"]
    if "ret" in s:
        lines += [f"return         {s['ret']:+.2%}",
                  f"max drawdown   {s['max_dd']:.2%}",
                  f"Sharpe (ann.)  {s['sharpe']:.2f} +/- {s['sharpe_se']:.2f}",
                  f"win days       {s['win_days']}/{s['n_days']}"]
    if s.get("round_trips"):
        lines += [f"round trips    {s['round_trips']}",
                  f"hit rate       {s.get('hit_rate', 0):.0%}",
                  f"profit factor  {s.get('profit_factor', 0):.2f}"]
    lines.append(f"costs paid     Rs.{s['costs']:,.0f}")
    gross = (s["end"] - s["start"]) + s["costs"]
    if gross > 0:
        # what fraction of the GROSS edge the broker and the market took
        lines.append(f"costs / gross  {s['costs'] / gross:.0%}")
    ax.text(0.995, 0.03, "\n".join(lines), transform=ax.transAxes,
            ha="right", va="bottom", family="monospace", fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.6", "fc": "#fbfbfb", "ec": "#bbb"})

    head = title or f"Paper account [{label}]"
    if "sharpe" in s:
        head += (f"   {s['ret']:+.2%} over {s['sessions']} sessions   "
                 f"Sharpe {s['sharpe']:.2f}+/-{s['sharpe_se']:.2f}")
    ax.set_title(head, fontsize=12, loc="left")

    # ---- 2. drawdown ----
    peak, dd = eq[0], []
    for e in eq:
        peak = max(peak, e)
        dd.append((e - peak) / peak * 100)
    axd.fill_between(times, dd, 0, color="#c0392b", alpha=0.35)
    axd.plot(times, dd, lw=0.9, color="#c0392b")
    axd.set_ylabel("drawdown %")
    axd.grid(alpha=0.25)

    # ---- 3. cumulative costs, against cumulative gross P&L ----
    axc.plot(times, costs, lw=1.3, color="#8e44ad", label="cumulative costs")
    axc.plot(times, [e - start + c for e, c in zip(eq, costs)], lw=1.0,
             color="#2e8b57", ls="--", label="gross P&L (pre-cost)")
    axc.axhline(0, color="#888", lw=0.8)
    axc.set_ylabel("Rs.")
    axc.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    axc.grid(alpha=0.25)
    axc.legend(loc="upper left", fontsize=8, framealpha=0.9)

    span_days = (times[-1] - times[0]).days or 1
    fmt = "%Y-%m-%d" if span_days > 5 else "%m-%d %H:%M"
    axc.xaxis.set_major_formatter(mdates.DateFormatter(fmt))
    fig.autofmt_xdate()

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    if verbose:
        print(f"[chart] {out}")
    return out


def list_runs(ns: str = st.REPLAY) -> list[str]:
    """Archived replay tags, newest first — the names --chart-run accepts."""
    runs = st.paper_dir(ns) / "runs"
    if not runs.is_dir():
        return []
    tags = {p.name.rsplit("_", 1)[0] for p in runs.glob("*_equity.csv")}
    return sorted(tags, reverse=True)
