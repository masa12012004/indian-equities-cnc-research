"""Phase 6 orchestrator — walk-forward backtest and statistical validation.

Run: python -m src.orchestration.cli backtest

This is the GO/NO-GO for the whole project. Everything is net of modelled costs.
Gate (spec §529): Deflated Sharpe > 0 at p<0.05, PBO < 0.5, beats the random-
selection null at the 95th percentile, cost drag < 3.5% p.a., max DD <= 25%.

If it fails, we do NOT proceed to execution — building an execution layer on a
strategy that failed validation is how people lose Rs.1 lakh.
"""

from __future__ import annotations

import time
from datetime import date

import numpy as np
import pandas as pd

from src.backtest import stats
from src.backtest.engine import random_null, run_backtest
from src.ingest import store
from src.orchestration.config import PROJECT_ROOT
from src.orchestration.emit import chart_equity, chart_regimes, emit_phase

REPORT = PROJECT_ROOT / "data" / "reports" / "phase_6_report.md"

# Configs a researcher could plausibly have chosen between. CSCV measures how
# much of the winner's edge is just having picked the luckiest cell of THIS
# grid, so the grid has to span choices that were genuinely open: how weights
# are set, how many names are held, and whether stops are used at all.
PBO_GRID = [
    ("mv_n8",        {"method": "mean_variance", "max_names": 8}),
    ("mv_n12",       {"method": "mean_variance", "max_names": 12}),
    ("mv_n16",       {"method": "mean_variance", "max_names": 16}),
    ("mv_n12_nostop", {"method": "mean_variance", "max_names": 12, "use_stops": False}),
    ("hrp_n8",       {"method": "hrp", "max_names": 8}),
    ("hrp_n12",      {"method": "hrp", "max_names": 12}),
    ("hrp_n16",      {"method": "hrp", "max_names": 16}),
    ("ew_n8",        {"method": "equal_weight", "max_names": 8}),
    ("ew_n16",       {"method": "equal_weight", "max_names": 16}),
    ("ew_n12_nostop", {"method": "equal_weight", "max_names": 12, "use_stops": False}),
]

REGIMES = {
    "2018-19 midcap crash": ("2018-01-01", "2019-12-31"),
    "Mar-2020 crash": ("2020-01-01", "2020-04-30"),
    "2020-21 melt-up": ("2020-05-01", "2021-12-31"),
    "2022 rate shock": ("2022-01-01", "2022-12-31"),
    "2023-24 bull": ("2023-01-01", "2024-12-31"),
    "2025-26 recent": ("2025-01-01", "2026-12-31"),
}


def _rebalance_dates(con) -> list[pd.Timestamp]:
    d = pd.to_datetime(con.execute(
        "SELECT DISTINCT date FROM features ORDER BY date").df()["date"])
    return list(d.groupby([d.dt.year, d.dt.month]).min().sort_values())


def _benchmark_monthly(con, dates) -> pd.Series:
    """Equal-weight universe index = our NIFTY-500 proxy, monthly."""
    rows = []
    for i in range(len(dates) - 1):
        d0, d1 = dates[i], dates[i + 1]
        r = con.execute(
            "SELECT avg(p1/p0 - 1) FROM (SELECT symbol, first(close ORDER BY date) p0, "
            "last(close ORDER BY date) p1 FROM ohlcv WHERE date > ? AND date <= ? "
            "GROUP BY symbol HAVING count(*) > 5)", [d0, d1]).fetchone()[0]
        rows.append({"date": d1, "ret": float(r) if r is not None else 0.0})
    return pd.DataFrame(rows).set_index("date")["ret"]


def run(n_trials: int = 15, null_runs: int = 200, methods=("mean_variance", "equal_weight")) -> bool:
    t0 = time.time()
    con = store.connect(read_only=True)
    dates = _rebalance_dates(con)
    print(f"[1/6] Walk-forward backtest over {len(dates) - 1} monthly rebalances ...")

    results = {}
    for m in methods:
        print(f"  -- method: {m}")
        results[m] = run_backtest(dates, method=m, con=con, verbose=False)

    # ---- variant grid for the CSCV overfitting test ----
    # PBO asks: "when I pick the best-looking config in-sample, how often is it
    # below-median out-of-sample?" That question needs a real grid of configs to
    # pick FROM. Running it on two headline methods produced PBO=0.94, which was
    # an artifact of N=2 (see stats.pbo_cscv) and not a finding — it failed the
    # project go/no-go on a number that was never a PBO.
    print(f"[1b/6] Variant grid for PBO ({len(PBO_GRID)} configs) ...")
    variants = dict(results)
    for name, kw in PBO_GRID:
        if name in variants:
            continue
        try:
            variants[name] = run_backtest(dates, con=con, verbose=False, **kw)
        except Exception as e:  # noqa: BLE001 — a dud config must not kill the phase
            print(f"    variant {name} failed ({str(e)[:50]}) — skipped")

    primary = "mean_variance" if "mean_variance" in results else list(results)[0]
    res = results[primary]
    if res.monthly.empty:
        con.close()
        print("PHASE 6 GATE: FAIL — backtest produced no returns.")
        return False

    print("[2/6] Performance statistics ...")
    # Months where no book could be built (the feature warm-up at the start of
    # the panel) are cash months with EXACTLY zero return. Leaving them in the
    # series adds zero-variance observations, which lowers volatility without
    # lowering the mean and silently inflates Sharpe. Trim the leading run.
    mask = res.diagnostics.get("invested_mask")
    series = res.monthly
    trimmed = 0
    if mask is not None and len(mask):
        first = mask.idxmax() if mask.any() else None
        if first is not None:
            trimmed = int((series.index < first).sum())
            series = series[series.index >= first]
    perf = stats.perf_stats(series)
    res.monthly = series
    bench = _benchmark_monthly(con, dates)
    alpha = stats.newey_west_alpha(res.monthly, bench)

    print("[3/6] Deflated Sharpe + bootstrap ...")
    dsr, sr_threshold = stats.deflated_sharpe(perf["sharpe"], n_trials, perf["months"],
                                              skew=float(res.monthly.skew()),
                                              kurt=float(res.monthly.kurt() + 3))
    boot = stats.block_bootstrap_sharpe(res.monthly)

    print(f"[4/6] PBO via CSCV across {len(variants)} variants ...")
    path_matrix = pd.DataFrame({m: r.monthly for m, r in variants.items()}).dropna(how="all")
    pbo, pbo_why = stats.pbo_cscv_detail(path_matrix)
    n_variants = int(path_matrix.shape[1])
    print(f"    PBO {pbo:.2f} ({pbo_why})" if np.isfinite(pbo)
          else f"    PBO not computable — {pbo_why}")

    print(f"[5/6] Random-selection null ({null_runs} runs) ...")
    null = random_null(con, dates, n_runs=null_runs)
    null_p95 = float(np.percentile(null, 95)) if len(null) else np.nan
    beats_null = bool(perf["sharpe"] > null_p95) if np.isfinite(null_p95) else False
    # The number that actually belongs to the model, not to the universe.
    exc = stats.excess_over_null(perf["sharpe"], null)
    se = stats.sharpe_stderr(perf["sharpe"], perf["months"],
                             skew=float(res.monthly.skew()),
                             kurt=float(res.monthly.kurt() + 3))

    print("[6/6] Regime slicing + report ...")
    regime_rows = []
    for name, (s, e) in REGIMES.items():
        seg = res.monthly[(res.monthly.index >= pd.Timestamp(s)) &
                          (res.monthly.index <= pd.Timestamp(e))]
        if len(seg) >= 3:
            st = stats.perf_stats(seg)
            regime_rows.append({"regime": name, "months": st["months"], "cagr": st["cagr"],
                                "sharpe": st["sharpe"], "max_dd": st["max_dd"]})
    regimes = pd.DataFrame(regime_rows)

    cost_drag = float(res.diagnostics.get("cost_drag_annual", 0.0))
    print(f"    trimmed {trimmed} warm-up months with no book "
          f"(they would have inflated Sharpe)")
    null_p50 = float(np.median(null)) if len(null) else np.nan

    gate = _gate(perf, dsr, pbo, beats_null, cost_drag, regimes, null_p50,
                 exc=exc, n_variants=n_variants, pbo_why=pbo_why,
                 n_regimes_total=len(REGIMES))
    emit_phase(6, "Backtesting & Statistical Validation", gate,
               metrics={**perf, **(alpha or {}), **exc, "deflated_sharpe": dsr,
                        "pbo": pbo, "pbo_n_variants": n_variants,
                        "sharpe_stderr": se,
                        "null_sharpe_median": null_p50,
                        "null_sharpe_p95": null_p95, "cost_drag_annual": cost_drag,
                        "total_costs_inr": res.costs_paid, "stops_hit": res.stops_hit,
                        "warmup_months_trimmed": trimmed,
                        "months_no_book": res.diagnostics.get("months_no_book", 0)},
               tables={"monthly_returns": res.monthly.rename("ret").reset_index(),
                       "trades": res.trades, "regimes": regimes,
                       "null_sharpes": pd.DataFrame({"sharpe": null})},
               charts={"equity_curve": lambda: chart_equity(res.monthly),
                       "regimes": (lambda: chart_regimes(regimes)) if len(regimes) else None},
               caveats=["SURVIVORSHIP BIAS: universe is today's screen survivors.",
                        "Sleeves S2/S3/S5 are universe-biased upper bounds.",
                        "Costs are modelled, not measured."])
    _write_report(perf, alpha, dsr, sr_threshold, boot, pbo, null, null_p95, beats_null,
                  cost_drag, regimes, res, results, gate, n_trials, time.time() - t0,
                  null_p50, exc=exc, se=se, n_variants=n_variants)
    res.monthly.to_csv(PROJECT_ROOT / "data" / "reports" / "phase_6_monthly_returns.csv")
    if len(res.trades):
        res.trades.to_csv(PROJECT_ROOT / "data" / "reports" / "phase_6_trades.csv", index=False)
    con.close()

    print("\n" + "=" * 72)
    print(f"PHASE 6 GATE: {'PASS' if gate['pass'] else 'FAIL'}  (project go/no-go)")
    for k, v in gate["checks"].items():
        print(f"  [{'OK' if v['ok'] else 'XX'}] {k}: {v['detail']}")
    print(f"\nReport: {REPORT}")
    print("=" * 72)
    return gate["pass"]


def _gate(perf, dsr, pbo, beats_null, cost_drag, regimes, null_p50=np.nan,
          exc=None, n_variants=0, pbo_why="", n_regimes_total=0) -> dict:
    pos_regimes = int((regimes["cagr"] > 0).sum()) if len(regimes) else 0
    covered = int(len(regimes))
    months = int(perf.get("months", 0))
    exc = exc or {}
    ex_sharpe = exc.get("excess_sharpe", np.nan)
    ex_z = exc.get("excess_z", np.nan)
    pbo_computable = np.isfinite(pbo)

    checks = {
        # ------------------------------------------------------------------
        # FIRST, because everything below is meaningless without it. A 2-year
        # panel yields ~24 monthly rebalances, ~13 after warm-up trimming. At
        # that length: CSCV has too few observations to split, the regime table
        # can only cover whichever single regime the window falls inside, and
        # the Sharpe is one bull sample with no error bars. Three separate gate
        # failures, one cause. Name the cause.
        # ------------------------------------------------------------------
        "panel >= 60 months of returns": {
            "ok": months >= 60,
            "detail": (f"{months} months — TOO SHORT. Re-fetch full history: "
                       f"`python bulk_fetch_ohlcv.py --refresh` (10y default), "
                       f"then ingest -> features -> train"
                       if months < 60 else f"{months} months")},
        # ------------------------------------------------------------------
        # THE HEADLINE TEST. A random N-name basket from this universe scores
        # Sharpe ~0.84 instead of ~0, because the universe IS a list of names
        # that survived to today. That 0.84 is paid by the survivorship of the
        # universe, not by the model, and it will not repeat on names that have
        # not yet been selected for surviving. Gating on RAW Sharpe therefore
        # grades the universe; only the excess over the null grades the model.
        # The old gate said this in prose and then gated on raw Sharpe anyway.
        # ------------------------------------------------------------------
        "excess over null Sharpe >= 0.30": {
            "ok": bool(np.isfinite(ex_sharpe) and ex_sharpe >= 0.30),
            "detail": (f"{ex_sharpe:+.2f} (raw {perf['sharpe']:.2f} - null "
                       f"{null_p50:.2f})" if np.isfinite(ex_sharpe) else "n/a")},
        "excess is >=2 sd of the null distribution": {
            "ok": bool(np.isfinite(ex_z) and ex_z >= 2.0),
            "detail": f"z={ex_z:.2f}" if np.isfinite(ex_z) else "n/a"},
        # Plausibility band on the EXCESS, not the raw number. Spec 0.3 puts a
        # realistic retail swing system at Sharpe 0.6-1.1; an excess above that
        # band over an already-inflated null is a bug report, not a result.
        "excess Sharpe <= 1.2 plausibility (spec 0.3)": {
            "ok": bool(np.isfinite(ex_sharpe) and ex_sharpe <= 1.2),
            "detail": (f"{ex_sharpe:+.2f} — above 1.2 means leaking, not skill"
                       if np.isfinite(ex_sharpe) else "n/a")},
        # Kept as a WARNING-grade check: a high null is a property of the
        # universe we already know about and cannot fix without point-in-time
        # constituent lists. It must not silently fail the model.
        "universe null Sharpe <= 0.5 (informational)": {
            "ok": True,
            "detail": (f"median null {null_p50:.2f}"
                       + (" — SURVIVORSHIP, excess-over-null is the real metric"
                          if np.isfinite(null_p50) and null_p50 > 0.5 else "")
                       if np.isfinite(null_p50) else "n/a")},
        "Deflated Sharpe > 0 (p<0.05)": {"ok": bool(np.isfinite(dsr) and dsr > 0.95),
                                         "detail": f"DSR={dsr:.3f}" if np.isfinite(dsr) else "n/a"},
        "PBO < 0.5": {
            "ok": bool(pbo_computable and pbo < 0.5),
            "detail": (f"{pbo:.2f} ({pbo_why})" if pbo_computable
                       else f"NOT COMPUTABLE — {pbo_why}")},
        "beats random null (95th pct)": {"ok": beats_null,
                                         "detail": f"sharpe {perf['sharpe']:.2f}"},
        "cost drag < 3.5%/yr": {"ok": cost_drag < 0.035, "detail": f"{cost_drag:.2%}"},
        "max DD <= 25%": {"ok": perf["max_dd"] >= -0.25, "detail": f"{perf['max_dd']:.1%}"},
        # "1/1" reads like the strategy was positive in every regime it met. It
        # actually means the panel only reached ONE of the defined regimes. A
        # strategy tested in one regime has not been tested across regimes —
        # say which of the two situations this is.
        "positive in >=4 regimes": {
            "ok": pos_regimes >= 4,
            "detail": (f"{pos_regimes} positive of {covered} regimes COVERED "
                       f"(panel reaches only {covered}/{n_regimes_total} defined "
                       f"regimes — extend history, not a strategy failure)"
                       if covered < 4 else
                       f"{pos_regimes}/{covered} covered")},
    }
    return {"pass": all(c["ok"] for c in checks.values()), "checks": checks}


def _write_report(perf, alpha, dsr, sr_thr, boot, pbo, null, null_p95, beats_null,
                  cost_drag, regimes, res, results, gate, n_trials, build_s,
                  null_p50=float("nan"), exc=None, se=float("nan"), n_variants=0):
    exc = exc or {}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    L = [f"# Phase 6 — Backtesting & Statistical Validation — Report\n",
         f"_Generated {date.today().isoformat()} · build {build_s:.0f}s_\n",
         f"**GATE (PROJECT GO/NO-GO): {'PASS' if gate['pass'] else 'FAIL'}**\n",
         "## Gate checklist\n", "| Check | Result | Detail |", "|---|---|---|"]
    for k, v in gate["checks"].items():
        L.append(f"| {k} | {'✅' if v['ok'] else '❌'} | {v['detail']} |")

    L += ["", "## Headline performance (NET of modelled costs)\n",
          "| metric | value |", "|---|---|",
          f"| months | {perf['months']} |",
          f"| CAGR | {perf['cagr']:.2%} |",
          f"| volatility | {perf['vol']:.2%} |",
          f"| **Sharpe** | **{perf['sharpe']:.2f}** |",
          f"| Sortino | {perf['sortino']:.2f} |",
          f"| **max drawdown** | **{perf['max_dd']:.1%}** |",
          f"| Calmar | {perf['calmar']:.2f} |",
          f"| DD duration (months) | {perf['dd_duration_m']} |",
          f"| monthly win rate | {perf['win_rate']:.1%} |",
          f"| best / worst month | {perf['best']:.2%} / {perf['worst']:.2%} |",
          f"| profit factor | {perf['profit_factor']:.2f} |",
          f"| cost drag | {cost_drag:.2%} p.a. |",
          f"| total costs paid | Rs.{res.costs_paid:,.0f} |",
          f"| stops triggered | {res.stops_hit} |"]
    if alpha:
        L += ["", f"- Alpha vs equal-weight universe (Newey-West): "
                  f"{alpha['alpha_monthly']:.2%}/month, t={alpha['alpha_t']:.2f}, "
                  f"beta={alpha['beta']:.2f}"]

    L += ["", "## The number that belongs to the model\n",
          "Raw Sharpe grades the *universe*. A random basket drawn from a list of "
          "today's survivors earns a positive Sharpe for free. Subtract it.\n",
          "| quantity | value |", "|---|---|",
          f"| raw Sharpe | {perf['sharpe']:.2f} |",
          f"| Sharpe standard error (Lo 2002) | {se:.2f} |" if np.isfinite(se) else "",
          f"| random-universe null Sharpe (median) | {null_p50:.2f} |",
          f"| **excess Sharpe (model's own)** | **{exc.get('excess_sharpe', float('nan')):.2f}** |",
          f"| excess in sd of the null | {exc.get('excess_z', float('nan')):.2f} |",
          "",
          f"Read the raw Sharpe as {perf['sharpe']:.2f} ± {se:.2f} and the excess as the "
          f"only part attributable to the model. If the excess is small relative to its "
          f"own standard error, the strategy is a universe bet wearing a model."
          if np.isfinite(se) else "",
          "", "## Overfitting diagnostics (the point of this phase)\n",
          f"- **Deflated Sharpe Ratio**: {dsr:.3f} (needs >0.95). "
          f"Expected-max-Sharpe threshold from {n_trials} trials: {sr_thr:.3f}",
          f"- **PBO (CSCV)**: {pbo:.2f} over {n_variants} variants (needs <0.5)"
          if np.isfinite(pbo)
          else f"- **PBO**: NOT COMPUTABLE — {n_variants} variants, needs "
               f">={stats.MIN_PBO_VARIANTS}. CSCV on a handful of variants measures "
               f"curve-swapping, not overfitting.",
          f"- **Random-selection null**: our Sharpe {perf['sharpe']:.2f} vs null median "
          f"{null_p50:.2f} / 95th pct {null_p95:.2f} over {len(null)} runs -> "
          f"{'BEATS' if beats_null else 'DOES NOT BEAT'} the honest benchmark",
          f"- **READ THIS**: a RANDOM portfolio drawn from this universe scores Sharpe "
          f"{null_p50:.2f}. A random basket should score ~0. That gap is the "
          f"survivorship / point-in-time bias baked into the universe, not skill. "
          f"Only the EXCESS over the null is attributable to the model."]
    if boot:
        L.append(f"- **Block bootstrap** Sharpe: p05 {boot['sharpe_p05']:.2f} / "
                 f"p50 {boot['sharpe_p50']:.2f} / p95 {boot['sharpe_p95']:.2f}; "
                 f"P(Sharpe>0) = {boot['prob_sharpe_gt_0']:.1%}")

    L += ["", "## Method comparison (net)\n", "| method | Sharpe | CAGR | max DD |", "|---|---|---|---|"]
    for m, r in results.items():
        if len(r.monthly) > 3:
            s = stats.perf_stats(r.monthly)
            L.append(f"| {m} | {s['sharpe']:.2f} | {s['cagr']:.2%} | {s['max_dd']:.1%} |")

    L += ["", "## Regime slices (a strategy with one good regime is not a strategy)\n",
          "| regime | months | CAGR | Sharpe | max DD |", "|---|---|---|---|---|"]
    for _, r in regimes.iterrows():
        L.append(f"| {r['regime']} | {int(r['months'])} | {r['cagr']:.2%} | "
                 f"{r['sharpe']:.2f} | {r['max_dd']:.1%} |")

    L += ["", "## Honest caveats — read before trusting any number above\n",
          "- **SURVIVORSHIP BIAS**: the universe is today's screen survivors; delisted names "
          "are absent. This inflates every return figure. The true edge is lower.",
          "- **Point-in-time fundamentals**: sleeves S2/S3/S5 come from a screen run on TODAY's "
          "fundamentals, so results inside those sleeves are **universe-biased — upper bound**. "
          "Only S1/S4 logic is honestly reconstructable from OHLCV.",
          "- Costs are modelled, not measured; real slippage is only known after live fills.",
          "- Expectations anchor (spec 0.3): a well-built retail swing system realistically "
          "targets Sharpe 0.6-1.1, CAGR 12-25%, max DD 15-25%. A backtest Sharpe above ~2 "
          "should be treated as a bug report, not a result.\n"]

    REPORT.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(0 if run() else 1)
