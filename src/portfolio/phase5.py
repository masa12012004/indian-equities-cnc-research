"""Phase 5 orchestrator — build a sample book and compare against benchmarks.

Run: python -m src.orchestration.cli rebalance

Produces a month-1 style portfolio (8-12 names, weights, rupee amounts, share
counts, residual cash, sleeve exposures, ex-ante vol, expected round-trip cost)
and compares mean-variance vs HRP vs equal-weight out of sample on a set of
historical rebalance dates. Per the spec: if the optimiser cannot beat
equal-weight-of-top-N, say so and use equal-weight.
"""

from __future__ import annotations

import time
from datetime import date

import numpy as np
import pandas as pd

from src.backtest import costs as costmod
from src.ingest import store
from src.orchestration.config import PROJECT_ROOT
from src.portfolio.construct import SLEEVE_BUDGETS, build_portfolio
from src.orchestration.emit import chart_portfolio, emit_phase

REPORT = PROJECT_ROOT / "data" / "reports" / "phase_5_report.md"


def _rebalance_dates(con, n: int = 24) -> list[pd.Timestamp]:
    d = con.execute("SELECT DISTINCT date FROM features ORDER BY date").df()["date"]
    d = pd.to_datetime(d)
    firsts = d.groupby([d.dt.year, d.dt.month]).min().sort_values()
    return list(firsts.tail(n + 1))


def _forward_return(con, holdings: pd.DataFrame, start, end) -> float:
    if not len(holdings):
        return 0.0
    syms = holdings["symbol"].tolist()
    q = ("SELECT symbol, first(close ORDER BY date) AS p0, last(close ORDER BY date) AS p1 "
         "FROM ohlcv WHERE date >= ? AND date <= ? AND symbol IN ({}) GROUP BY symbol"
         ).format(",".join("?" * len(syms)))
    px = con.execute(q, [start, end] + syms).df()
    if px.empty:
        return 0.0
    m = holdings.merge(px, on="symbol", how="inner")
    if m.empty:
        return 0.0
    r = (m["p1"] / m["p0"] - 1.0).to_numpy()
    w = m["weight_actual"].to_numpy()
    return float(np.nansum(r * w))          # cash earns 0


def compare_methods(con, dates, capital) -> pd.DataFrame:
    rows = []
    for i in range(len(dates) - 1):
        d0, d1 = dates[i], dates[i + 1]
        for method in ("mean_variance", "hrp", "equal_weight"):
            try:
                p = build_portfolio(d0, capital=capital, method=method, con=con)
            except Exception:  # noqa: BLE001 — a failed month should not kill the sweep
                continue
            if not p.n_positions:
                continue
            rows.append({"date": d0, "method": method,
                         "n": p.n_positions, "ret": _forward_return(con, p.holdings, d0, d1),
                         "cash_floor": p.cash_floor, "ex_ante_vol": p.ex_ante_vol})
    return pd.DataFrame(rows)


def run(n_months: int = 24) -> bool:
    t0 = time.time()
    con = store.connect(read_only=True)
    capital = 100_000.0

    print("[1/3] Building the latest target portfolio ...")
    dates = _rebalance_dates(con, n_months)
    latest = con.execute("SELECT max(date) FROM features").fetchone()[0]
    book = build_portfolio(latest, capital=capital, con=con)

    print(f"[2/3] Out-of-sample method comparison over {n_months} rebalances ...")
    cmp = compare_methods(con, dates, capital)

    print("[3/3] Costs + report ...")
    cm = costmod.CostModel.from_config()
    rt_cost = sum(cm.round_trip_cost(v) for v in book.holdings["value_inr"]) if book.n_positions else 0.0

    gate = _gate(book, cmp)
    emit_phase(5, "Portfolio Construction & Risk", gate,
               metrics={"positions": book.n_positions, "cash_floor": book.cash_floor,
                        "ex_ante_vol": book.ex_ante_vol,
                        "round_trip_cost_inr": rt_cost, "regime_state": book.regime_state},
               tables={"target_book": book.holdings, "method_comparison": cmp},
               charts={"portfolio": (lambda: chart_portfolio(book.holdings, SLEEVE_BUDGETS))
                       if book.n_positions else None},
               caveats=["Gross, in-universe comparison; Phase 6 is the cost-netted test."])
    _write_report(book, cmp, rt_cost, gate, time.time() - t0)
    con.close()

    print("\n" + "=" * 72)
    print(f"PHASE 5 GATE: {'PASS' if gate['pass'] else 'FAIL'}")
    for k, v in gate["checks"].items():
        print(f"  [{'OK' if v['ok'] else 'XX'}] {k}: {v['detail']}")
    print(f"\nReport: {REPORT}")
    print("=" * 72)
    return gate["pass"]


def _gate(book, cmp) -> dict:
    checks = {}
    checks["book size 8-12"] = {"ok": 8 <= book.n_positions <= 12,
                                "detail": f"{book.n_positions} positions"}
    if book.n_positions:
        w = book.holdings["weight_actual"]
        checks["position bounds"] = {"ok": bool((w <= 0.1501).all()),
                                     "detail": f"max weight {w.max():.1%}"}
        checks["min position size"] = {"ok": bool((book.holdings["value_inr"] >= 4000).all()),
                                       "detail": f"min Rs.{book.holdings['value_inr'].min():,.0f}"}
    else:
        checks["position bounds"] = {"ok": False, "detail": "no positions"}
        checks["min position size"] = {"ok": False, "detail": "no positions"}
    checks["method comparison ran"] = {"ok": len(cmp) > 0,
                                       "detail": f"{cmp['date'].nunique() if len(cmp) else 0} rebalances"}
    return {"pass": all(c["ok"] for c in checks.values()), "checks": checks}


def _write_report(book, cmp, rt_cost, gate, build_s):
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    L = [f"# Phase 5 — Portfolio Construction & Risk — Report\n",
         f"_Generated {date.today().isoformat()} · build {build_s:.0f}s_\n",
         f"**GATE: {'PASS' if gate['pass'] else 'FAIL'}**\n",
         "## Gate checklist\n", "| Check | Result | Detail |", "|---|---|---|"]
    for k, v in gate["checks"].items():
        L.append(f"| {k} | {'✅' if v['ok'] else '❌'} | {v['detail']} |")

    L += ["", f"## Sample portfolio — as of {book.asof.date()}\n",
          f"- Capital Rs.{book.capital_inr:,.0f} · invested Rs.{book.capital_inr - book.cash_inr:,.0f} "
          f"· residual cash Rs.{book.cash_inr:,.0f} ({book.cash_inr / book.capital_inr:.1%})",
          f"- Method: **{book.method}** · positions: **{book.n_positions}** "
          f"· ex-ante vol: {book.ex_ante_vol:.1%} (target 14%)",
          f"- Regime state: {book.regime_state} · regime cash floor: {book.cash_floor:.0%}",
          f"- Expected round-trip cost: **Rs.{rt_cost:,.0f}** "
          f"({rt_cost / max(book.capital_inr - book.cash_inr, 1):.2%} of invested)\n"]

    if book.n_positions:
        L += ["| symbol | sleeves | shares | price | value Rs. | weight | P(up) | stop |",
              "|---|---|---|---|---|---|---|---|"]
        for _, r in book.holdings.iterrows():
            L.append(f"| {r['symbol']} | {r['sleeves']} | {int(r['shares'])} | "
                     f"{r['price']:.2f} | {r['value_inr']:,.0f} | {r['weight_actual']:.1%} | "
                     f"{r['proba']:.2f} | {r['stop_price']:.2f} |")
        L += ["", "### Sleeve exposure vs budget\n", "| sleeve | actual | budget |", "|---|---|---|"]
        exp = book.weights_by("sleeves")
        agg = {}
        for sl, w in exp.items():
            for tag in str(sl).split(","):
                if tag:
                    agg[tag] = agg.get(tag, 0.0) + w
        for sl, budget in SLEEVE_BUDGETS.items():
            L.append(f"| {sl} | {agg.get(sl, 0.0):.0%} | {budget:.0%} |")

    L += ["", "## Optimiser vs HRP vs equal-weight (out of sample)\n"]
    if len(cmp):
        agg = cmp.groupby("method")["ret"].agg(["mean", "std", "count"])
        agg["sharpe_ann"] = agg["mean"] / agg["std"].replace(0, np.nan) * np.sqrt(12)
        L += ["| method | mean monthly | vol | ann. Sharpe (gross) | n |", "|---|---|---|---|---|"]
        for m, r in agg.iterrows():
            L.append(f"| {m} | {r['mean']:.2%} | {r['std']:.2%} | "
                     f"{r['sharpe_ann']:.2f} | {int(r['count'])} |")
        best = agg["sharpe_ann"].idxmax()
        L += ["", f"- Best gross Sharpe: **{best}**.",
              "- These are GROSS and in-universe (survivorship-biased); the cost-netted, "
              "statistically-validated comparison is Phase 6. If mean-variance does not beat "
              "equal-weight there, use equal-weight — that is a real finding, not a failure.\n"]
    else:
        L.append("- Comparison produced no rows.\n")

    L += ["## Risk controls active\n",
          "- Long-only, above-200DMA bias filter (no falling knives).",
          "- Per-position 5–15% bounds; 8–12 names; sleeve budgets 30/25/20/15/10 (±10%).",
          "- Fractional Kelly capped at 0.25×; sub-Rs.4,000 positions rejected.",
          "- Correlation cap: drops the weaker of any pair with >0.85 correlation.",
          "- **Regime de-risking**: HMM worst state → 30% cash, mid state → 10%; "
          "high market vol → ≥20% cash. Vol-targeting scales exposure to a 14% ex-ante target.",
          "- Per-position stop = tighter of 2×ATR(14) or −12% (carried into Phase 7 as GTTs).\n",
          "## Honest caveats\n",
          "- Survivorship bias flows through from Phase 1 — all figures are upper bounds.",
          "- Covariance uses RMT-denoised daily returns over 252d; regime/vol inputs are "
          "point-in-time but the universe mask is not.",
          "- Nothing here is validated net of costs yet — that is Phase 6, the go/no-go.\n"]

    REPORT.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(0 if run() else 1)
