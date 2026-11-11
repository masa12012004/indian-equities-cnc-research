"""Per-phase artifact emission — one call each phase makes at the end of run().

Every phase already computes a gate dict shaped {"pass": bool, "checks": {name:
{"ok": bool, "detail": str}}} plus some tables. `emit_phase` turns that into the
four standard formats (MD + JSON + CSV + PNG) so no result is ever available
only as prose.

Chart builders live here rather than in the phases so all PNGs share one visual
system and a phase orchestrator stays about its own logic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.orchestration.artifacts import PALETTE, PhaseArtifacts, chart_style


def emit_phase(phase: int, title: str, gate: dict, metrics: dict | None = None,
               tables: dict[str, pd.DataFrame] | None = None,
               charts: dict | None = None, narrative: str = "",
               caveats: list[str] | None = None) -> dict:
    """Write a phase's artifacts. Reporting NEVER raises.

    A phase can take twenty minutes of CPU to produce its result; losing that to
    a cosmetic charting bug is unacceptable. Every table and chart is written
    defensively — a failure is recorded as a caveat in the report and the run
    completes with the rest of its output intact.
    """
    art = PhaseArtifacts(phase, title)
    for name, c in (gate or {}).get("checks", {}).items():
        art.gate(name, c["ok"], c.get("detail", ""))
    art.metrics(metrics or {})

    for name, df in (tables or {}).items():
        try:
            if df is not None and len(df):
                art.table(name, df)
        except Exception as e:  # noqa: BLE001
            art.caveat(f"table `{name}` could not be written: {type(e).__name__}: {e}")

    for name, fig in (charts or {}).items():
        try:
            # A chart may be passed as a figure OR as a zero-arg callable that
            # builds one. Prefer the callable form: it defers construction into
            # this try block, so a bug in a chart builder cannot escape and kill
            # the phase before its artifacts are written.
            if callable(fig):
                fig = fig()
            if fig is not None:
                art.chart(name, fig)
        except Exception as e:  # noqa: BLE001
            art.caveat(f"chart `{name}` could not be written: {type(e).__name__}: {e}")

    for c in (caveats or []):
        art.caveat(c)
    try:
        return art.write(narrative)
    except Exception as e:  # noqa: BLE001
        print(f"[emit] WARNING: phase {phase} artifacts failed to write: {e}")
        return {}


# --------------------------------------------------------------------------- #
#  Chart builders
# --------------------------------------------------------------------------- #

def chart_coverage(quality: pd.DataFrame):
    """Phase 1 — history depth and missing-day distribution."""
    plt = chart_style()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    ax.hist(quality["n_bars"], bins=50, color=PALETTE["primary"], alpha=0.85)
    ax.set_xlabel("daily bars per symbol")
    ax.set_ylabel("symbols")
    ax.set_title("History depth", loc="left")
    pct = quality["missing_pct"] * 100
    ax2.hist(pct.clip(upper=20), bins=40, color=PALETTE["warn"], alpha=0.85)
    ax2.axvline(float(pct.median()), color=PALETTE["bad"], lw=2,
                label=f"median {pct.median():.1f}%")
    ax2.set_xlabel("missing days vs NSE calendar (%)")
    ax2.set_ylabel("symbols")
    ax2.set_title("Coverage gaps", loc="left")
    ax2.legend()
    fig.tight_layout()
    return fig


def chart_ic(ic_tab: pd.DataFrame, top: int = 15):
    """Phase 2 — information coefficient by feature, with the leak line."""
    plt = chart_style()
    t = ic_tab.dropna(subset=["ic"]).head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, max(4, 0.32 * len(t))))
    colors = [PALETTE["good"] if v > 0 else PALETTE["bad"] for v in t["ic"]]
    ax.barh(t["feature"], t["ic"], color=colors, alpha=0.88)
    ax.axvline(0, color="#8B97A0", lw=1)
    ax.axvline(0.15, color=PALETTE["bad"], ls="--", lw=1.2, label="leak threshold 0.15")
    ax.axvline(-0.15, color=PALETTE["bad"], ls="--", lw=1.2)
    ax.set_xlabel("IC vs forward 21d residual return")
    ax.set_title("Feature information coefficient", loc="left")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def chart_event_study(study: pd.DataFrame, min_n: int = 15):
    """Phase 3 — abnormal return by event type."""
    plt = chart_style()
    s = study[study["n"] >= min_n].copy()
    if not len(s):
        return None
    s["label"] = s["event"] + " (" + s["sentiment"] + ")"
    s = s.sort_values("abn_21d")
    fig, ax = plt.subplots(figsize=(9, max(4, 0.34 * len(s))))
    colors = [PALETTE["good"] if v > 0 else PALETTE["bad"] for v in s["abn_21d"]]
    ax.barh(s["label"], s["abn_21d"] * 100, color=colors, alpha=0.88)
    ax.axvline(0, color="#8B97A0", lw=1)
    ax.set_xlabel("21-day abnormal return (%)")
    ax.set_title("Event study — forward abnormal return", loc="left")
    ax.grid(axis="y", visible=False)
    for i, (_, r) in enumerate(s.iterrows()):
        ax.text(r["abn_21d"] * 100, i, f"  n={int(r['n'])}", va="center", fontsize=8)
    fig.tight_layout()
    return fig


def chart_cpcv(paths: pd.DataFrame):
    """Phase 4 — the CPCV distribution, not a single number."""
    plt = chart_style()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    ax.hist(paths["ic"], bins=12, color=PALETTE["primary"], alpha=0.85)
    ax.axvline(paths["ic"].median(), color=PALETTE["bad"], lw=2,
               label=f"median {paths['ic'].median():.4f}")
    ax.set_xlabel("out-of-sample rank-IC")
    ax.set_ylabel("CPCV paths")
    ax.set_title("Rank-IC across paths", loc="left")
    ax.legend()
    ax2.hist(paths["sharpe"], bins=12, color=PALETTE["warn"], alpha=0.85)
    ax2.axvline(paths["sharpe"].quantile(0.05), color=PALETTE["bad"], lw=2,
                label=f"5th pct {paths['sharpe'].quantile(0.05):.2f}")
    ax2.set_xlabel("gross Sharpe (approx)")
    ax2.set_title("Sharpe across paths", loc="left")
    ax2.legend()
    fig.tight_layout()
    return fig


def chart_reliability(rel: pd.DataFrame):
    """Phase 4 — calibration reliability diagram.

    The calibrator emits `pred`/`obs`; accept the longer spellings too so a
    rename upstream degrades into a missing chart, not a failed phase.
    """
    px = _col(rel, "pred", "predicted", "p")
    py = _col(rel, "obs", "observed", "y")
    if px is None or py is None:
        return None
    plt = chart_style()
    fig, ax = plt.subplots(figsize=(5.6, 5))
    ax.plot([0, 1], [0, 1], ls="--", color="#8B97A0", lw=1, label="perfect")
    ax.plot(rel[px], rel[py], "o-", color=PALETTE["primary"], lw=2, ms=6, label="model")
    ax.set_xlabel("predicted probability")
    ax.set_ylabel("observed frequency")
    ax.set_title("Probability calibration", loc="left")
    ax.legend()
    fig.tight_layout()
    return fig


def _col(df: pd.DataFrame, *names: str) -> str | None:
    """First column present under any of the given names."""
    for n in names:
        if n in df.columns:
            return n
    return None


def chart_portfolio(holdings: pd.DataFrame, sleeve_budget: dict):
    """Phase 5 — position weights and sleeve exposure vs budget."""
    plt = chart_style()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6))
    h = holdings.sort_values("weight_actual")
    ax.barh(h["symbol"], h["weight_actual"] * 100, color=PALETTE["primary"], alpha=0.88)
    ax.axvline(15, color=PALETTE["bad"], ls="--", lw=1.2, label="15% cap")
    ax.set_xlabel("weight (%)")
    ax.set_title("Target book", loc="left")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)

    agg = {}
    for _, r in holdings.iterrows():
        for tag in str(r["sleeves"]).split(","):
            if tag:
                agg[tag] = agg.get(tag, 0.0) + r["weight_actual"]
    sl = sorted(sleeve_budget)
    x = np.arange(len(sl))
    ax2.bar(x - 0.2, [agg.get(s, 0) * 100 for s in sl], 0.4,
            label="actual", color=PALETTE["primary"], alpha=0.9)
    ax2.bar(x + 0.2, [sleeve_budget[s] * 100 for s in sl], 0.4,
            label="budget", color=PALETTE["muted"], alpha=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(sl)
    ax2.set_ylabel("% of capital")
    ax2.set_title("Sleeve exposure vs budget", loc="left")
    ax2.legend()
    fig.tight_layout()
    return fig


def chart_equity(monthly: pd.Series, capital: float = 100_000.0):
    """Phase 6 — equity curve and drawdown, net of costs."""
    plt = chart_style()
    eq = capital * (1 + monthly).cumprod()
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10.5, 7), height_ratios=[2.2, 1],
                                  sharex=True)
    ax.plot(eq.index, eq.values, color=PALETTE["primary"], lw=2)
    ax.set_yscale("log")
    ax.set_ylabel("equity (Rs., log)")
    ax.set_title(f"Rs.{capital:,.0f} invested — net of modelled costs", loc="left")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    dd = eq / eq.cummax() - 1
    ax2.fill_between(dd.index, dd * 100, 0, color=PALETTE["bad"], alpha=0.25)
    ax2.plot(dd.index, dd * 100, color=PALETTE["bad"], lw=1.2)
    ax2.set_ylabel("drawdown (%)")
    ax2.set_title(f"worst {dd.min():.1%}", loc="left", fontsize=10)
    fig.tight_layout()
    return fig


def chart_regimes(regimes: pd.DataFrame):
    """Phase 6 — per-regime CAGR and Sharpe."""
    plt = chart_style()
    fig, ax = plt.subplots(figsize=(10, 4.4))
    x = np.arange(len(regimes))
    colors = [PALETTE["good"] if v > 0 else PALETTE["bad"] for v in regimes["cagr"]]
    ax.bar(x, regimes["cagr"] * 100, color=colors, alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(regimes["regime"], rotation=20, ha="right", fontsize=8.5)
    ax.set_ylabel("CAGR (%)")
    ax.axhline(0, color="#8B97A0", lw=1)
    ax.set_title("Performance by regime — one good regime is not a strategy", loc="left")
    for i, r in enumerate(regimes.itertuples()):
        ax.text(i, r.cagr * 100, f"S={r.sharpe:.1f}", ha="center",
                va="bottom" if r.cagr > 0 else "top", fontsize=8)
    fig.tight_layout()
    return fig


def chart_drift(drift: pd.DataFrame, alert: float = 0.25):
    """Phase 8 — feature drift PSI."""
    plt = chart_style()
    d = drift.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, max(3.6, 0.34 * len(d))))
    colors = [PALETTE["bad"] if v > alert else PALETTE["good"] for v in d["psi"]]
    ax.barh(d["feature"], d["psi"], color=colors, alpha=0.88)
    ax.axvline(alert, color=PALETTE["bad"], ls="--", lw=1.2, label=f"alert {alert}")
    ax.set_xlabel("population stability index")
    ax.set_title("Feature drift vs training distribution", loc="left")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig
