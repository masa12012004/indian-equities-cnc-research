"""Phase 6 diagnostics - decompose the backtest and export trades, costs, curves.

Answers one question with numbers rather than adjectives: how much of the
backtest return is the STRATEGY, and how much is the UNIVERSE it was allowed to
pick from?

Method - three equity curves built on identical capital, costs and calendar:

  1. STRATEGY   the model's 8-12 name book, rebalanced monthly
  2. RANDOM     N names drawn at random from the same universe each month
  3. BENCHMARK  equal-weight ALL symbols in the universe (buy and hold-ish)

Curve 2 is the honest yardstick. A random basket from an unbiased universe
should compound at roughly the market rate with no skill premium. Whatever
curve 2 earns ABOVE a fair market return is survivorship / point-in-time bias
baked into the universe, and the strategy inherits all of it for free. Only
(1 - 2) is attributable to the model.

Exports (data/reports/exports/):
  trades_ledger.csv    per-trade entry/exit, gross P&L, itemised costs, net P&L
  cost_breakdown.csv   Zerodha CNC costs itemised per component, per rebalance
  equity_curve.csv     monthly equity for all three curves, net of costs
  equity_curve.png     the three curves + drawdown
  cost_analysis.png    where the money goes
  diagnosis.png        the survivorship decomposition
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.costs import CostModel
from src.backtest.engine import period_return_matrix
from src.ingest import store
from src.orchestration.config import PROJECT_ROOT

EXPORTS = PROJECT_ROOT / "data" / "reports" / "exports"
CAPITAL = 100_000.0
# Phase 4 measured out-of-sample rank-IC, the ceiling on honest alpha.
IC_OOS = 0.0555


# --------------------------------------------------------------------------- #
#  1. Trade ledger with fully itemised Zerodha CNC costs
# --------------------------------------------------------------------------- #

def build_trade_ledger(trades: pd.DataFrame, cm: CostModel) -> pd.DataFrame:
    """Per-trade P&L with every Zerodha CNC charge broken out."""
    t = trades.copy()
    t["buy_value"] = t["shares"] * t["entry"]
    t["sell_value"] = t["shares"] * t["exit"]
    t["gross_pnl"] = t["sell_value"] - t["buy_value"]

    # --- buy leg ---
    t["buy_brokerage"] = t["buy_value"] * cm.brokerage_pct
    t["buy_stt"] = t["buy_value"] * cm.stt_buy
    t["buy_exch_txn"] = t["buy_value"] * cm.exchange_txn
    t["buy_sebi"] = t["buy_value"] * cm.sebi_fee
    t["buy_stamp"] = t["buy_value"] * cm.stamp_duty_buy
    t["buy_gst"] = (t["buy_brokerage"] + t["buy_exch_txn"] + t["buy_sebi"]) * cm.gst

    # --- sell leg ---
    t["sell_brokerage"] = t["sell_value"] * cm.brokerage_pct
    t["sell_stt"] = t["sell_value"] * cm.stt_sell
    t["sell_exch_txn"] = t["sell_value"] * cm.exchange_txn
    t["sell_sebi"] = t["sell_value"] * cm.sebi_fee
    t["sell_gst"] = (t["sell_brokerage"] + t["sell_exch_txn"] + t["sell_sebi"]) * cm.gst
    t["dp_charge"] = cm.dp_per_sell                      # per scrip per sell day

    # --- slippage (both legs) ---
    t["slippage"] = t["buy_value"].apply(cm.slippage) + t["sell_value"].apply(cm.slippage)

    cost_cols = ["buy_brokerage", "buy_stt", "buy_exch_txn", "buy_sebi", "buy_stamp",
                 "buy_gst", "sell_brokerage", "sell_stt", "sell_exch_txn", "sell_sebi",
                 "sell_gst", "dp_charge", "slippage"]
    t["total_cost"] = t[cost_cols].sum(axis=1)
    t["net_pnl"] = t["gross_pnl"] - t["total_cost"]
    t["cost_pct_of_value"] = t["total_cost"] / t["buy_value"].replace(0, np.nan)
    t["gross_ret"] = t["gross_pnl"] / t["buy_value"].replace(0, np.nan)
    t["net_ret"] = t["net_pnl"] / t["buy_value"].replace(0, np.nan)

    ordered = ["date", "symbol", "shares", "entry", "exit", "stopped",
               "buy_value", "sell_value", "gross_pnl", *cost_cols,
               "total_cost", "net_pnl", "cost_pct_of_value", "gross_ret", "net_ret"]
    return t[[c for c in ordered if c in t.columns]]


def cost_summary(ledger: pd.DataFrame, cm: CostModel) -> pd.DataFrame:
    """Total rupees by charge type, with what each is."""
    labels = {
        "buy_stt": "STT - buy (0.1% delivery)",
        "sell_stt": "STT - sell (0.1% delivery)",
        "buy_stamp": "Stamp duty - buy (0.015%)",
        "buy_exch_txn": "Exchange txn charge - buy",
        "sell_exch_txn": "Exchange txn charge - sell",
        "buy_sebi": "SEBI turnover fee - buy",
        "sell_sebi": "SEBI turnover fee - sell",
        "buy_gst": "GST 18% - buy",
        "sell_gst": "GST 18% - sell",
        "dp_charge": "DP charge (Rs.15.34/scrip/sell day)",
        "slippage": "Slippage (modelled, >=10 bps)",
        "buy_brokerage": "Brokerage - buy (Rs.0 delivery)",
        "sell_brokerage": "Brokerage - sell (Rs.0 delivery)",
    }
    rows = []
    total = ledger["total_cost"].sum()
    for col, label in labels.items():
        if col not in ledger:
            continue
        amt = float(ledger[col].sum())
        rows.append({"charge": label, "total_inr": round(amt, 2),
                     "pct_of_costs": amt / total if total else 0.0,
                     "per_trade_inr": round(amt / max(len(ledger), 1), 2)})
    df = pd.DataFrame(rows).sort_values("total_inr", ascending=False)
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- #
#  2. Comparison curves - the actual diagnosis
# --------------------------------------------------------------------------- #

def random_equity_curves(con, dates, n_runs: int = 200, n_names: int = 10,
                         seed: int = 11) -> tuple[pd.DataFrame, pd.Series]:
    """Equity curves for `n_runs` random N-name portfolios, cost-netted.
    Returns (all curves, median curve)."""
    cm = CostModel.from_config()
    R = period_return_matrix(con, dates)
    if R.empty:
        return pd.DataFrame(), pd.Series(dtype=float)
    vals = R.to_numpy()
    n_per = vals.shape[0]
    per_period_cost = cm.round_trip_cost(CAPITAL / n_names) * n_names / CAPITAL

    rng = np.random.default_rng(seed)
    curves = np.empty((n_runs, n_per + 1))
    curves[:, 0] = CAPITAL
    for r in range(n_runs):
        eq = CAPITAL
        for t in range(n_per):
            row = vals[t]
            ok = np.flatnonzero(np.isfinite(row))
            if len(ok) >= n_names:
                pick = rng.choice(ok, size=n_names, replace=False)
                eq *= (1 + row[pick].mean() - per_period_cost)
            curves[r, t + 1] = eq
    idx = [dates[0]] + list(R.index)
    df = pd.DataFrame(curves.T, index=pd.to_datetime(idx))
    return df, df.median(axis=1)


def benchmark_curve(con, dates) -> pd.Series:
    """Equal-weight ALL universe symbols, monthly rebalanced, no costs
    (a generous market proxy)."""
    R = period_return_matrix(con, dates)
    if R.empty:
        return pd.Series(dtype=float)
    eq = [CAPITAL]
    for t in range(R.shape[0]):
        row = R.iloc[t].dropna()
        eq.append(eq[-1] * (1 + (row.mean() if len(row) else 0.0)))
    return pd.Series(eq, index=pd.to_datetime([dates[0]] + list(R.index)))


def cagr(curve: pd.Series) -> float:
    if len(curve) < 2:
        return 0.0
    years = (curve.index[-1] - curve.index[0]).days / 365.25
    return float((curve.iloc[-1] / curve.iloc[0]) ** (1 / max(years, 1e-9)) - 1)


def max_dd(curve: pd.Series) -> float:
    return float((curve / curve.cummax() - 1).min())


# --------------------------------------------------------------------------- #
#  3. Charts
# --------------------------------------------------------------------------- #

def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#C8D0D6", "axes.labelcolor": "#141B21",
        "text.color": "#141B21", "xtick.color": "#4A5761", "ytick.color": "#4A5761",
        "axes.grid": True, "grid.color": "#E7ECEF", "grid.linewidth": 0.8,
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "legend.frameon": False, "figure.dpi": 130,
    })
    return plt


C_STRAT, C_RAND, C_BENCH, C_FAIL = "#1F5F5B", "#B4443B", "#96682A", "#B4443B"


def chart_equity(strategy: pd.Series, rand_med: pd.Series, rand_all: pd.DataFrame,
                 bench: pd.Series, out: Path):
    plt = _style()
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(11, 8.2), height_ratios=[2.4, 1],
                                  sharex=True)
    if len(rand_all):
        lo = rand_all.quantile(0.05, axis=1)
        hi = rand_all.quantile(0.95, axis=1)
        ax.fill_between(rand_all.index, lo, hi, color=C_RAND, alpha=0.13,
                        label="Random portfolios (5-95th pct)")
    ax.plot(strategy.index, strategy.values, color=C_STRAT, lw=2.2, label="Strategy (net of costs)")
    if len(rand_med):
        ax.plot(rand_med.index, rand_med.values, color=C_RAND, lw=1.8, ls="--",
                label="Random 10 from same universe (net)")
    if len(bench):
        ax.plot(bench.index, bench.values, color=C_BENCH, lw=1.6, ls=":",
                label="Equal-weight whole universe (gross)")
    ax.set_yscale("log")
    ax.set_ylabel("Equity (Rs., log scale)")
    ax.set_title("Rs.1,00,000 invested - strategy vs the honest benchmarks", loc="left")
    ax.legend(loc="upper left")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"Rs.{v:,.0f}"))

    dd = strategy / strategy.cummax() - 1
    ax2.fill_between(dd.index, dd.values * 100, 0, color=C_STRAT, alpha=0.25)
    ax2.plot(dd.index, dd.values * 100, color=C_STRAT, lw=1.2)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("")
    ax2.set_title(f"Strategy drawdown - worst {dd.min():.1%}", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def chart_costs(summary: pd.DataFrame, ledger: pd.DataFrame, out: Path):
    plt = _style()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2))

    s = summary[summary["total_inr"] > 0].sort_values("total_inr")
    ax.barh(s["charge"], s["total_inr"], color=C_STRAT, alpha=0.85)
    ax.set_xlabel("Total paid over 10 years (Rs.)")
    ax.set_title("Where the money goes - Zerodha CNC costs", loc="left")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"Rs.{v:,.0f}"))
    ax.grid(axis="y", visible=False)
    for i, (_, r) in enumerate(s.iterrows()):
        ax.text(r["total_inr"], i, f"  Rs.{r['total_inr']:,.0f}", va="center", fontsize=8.5)

    pct = ledger["cost_pct_of_value"].dropna() * 100
    ax2.hist(pct, bins=40, color=C_BENCH, alpha=0.8)
    ax2.axvline(pct.mean(), color=C_FAIL, lw=2,
                label=f"mean {pct.mean():.2f}% per round trip")
    ax2.set_xlabel("Round-trip cost as % of position value")
    ax2.set_ylabel("Trades")
    ax2.set_title("Cost per trade", loc="left")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def implied_alpha(ic: float, names: int = 10, rebal: int = 12,
                  tracking_error: float = 0.20) -> dict:
    """Grinold's fundamental law: IR = IC x sqrt(breadth).

    This is the reality check on any backtest. Skill measured out of sample (the
    information coefficient) puts a CEILING on how much alpha a strategy can
    honestly produce. If the backtest beats that ceiling, the excess is coming
    from somewhere other than the model.
    """
    breadth = names * rebal
    ir = ic * np.sqrt(breadth)
    return {"ic": ic, "breadth": breadth, "ir": ir,
            "alpha": ir * tracking_error, "tracking_error": tracking_error}


def chart_diagnosis(strat_cagr, rand_cagr, bench_cagr, justified_alpha, out: Path):
    plt = _style()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.2))

    names = ["Equal-weight\nwhole universe", "Random 10\nfrom universe", "Strategy\n(model picks)"]
    vals = [bench_cagr * 100, rand_cagr * 100, strat_cagr * 100]
    bars = ax.bar(names, vals, color=[C_BENCH, C_RAND, C_STRAT], alpha=0.88, width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}%", ha="center",
                va="bottom", fontweight="bold")
    ax.set_ylabel("CAGR (%)")
    ax.set_title("A random basket should not compound at 21.6%", loc="left")
    ax.axhline(0, color="#8B97A0", lw=1)

    # three-way decomposition of the headline CAGR
    bias = rand_cagr * 100
    justified = min(justified_alpha, max(strat_cagr - rand_cagr, 0)) * 100
    unexplained = max(strat_cagr * 100 - bias - justified, 0)
    left = 0.0
    for val, colr, lab in [
        (bias, C_RAND, f"Survivorship bias in the universe   {bias:.1f}%"),
        (justified, C_STRAT, f"Alpha the measured IC supports   {justified:.1f}%"),
        (unexplained, "#6B7A84", f"Unexplained — the real problem   {unexplained:.1f}%"),
    ]:
        ax2.barh(["Strategy CAGR"], [val], left=[left], color=colr, alpha=0.9, label=lab)
        left += val
    ax2.set_xlabel("CAGR (%)")
    ax2.set_title("Where the 57% actually comes from", loc="left")
    ax2.legend(loc="lower right", fontsize=9)
    ax2.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
#  4. Driver
# --------------------------------------------------------------------------- #

def run(n_runs: int = 200) -> dict:
    EXPORTS.mkdir(parents=True, exist_ok=True)
    cm = CostModel.from_config()
    con = store.connect(read_only=True)

    trades_p = PROJECT_ROOT / "data" / "reports" / "phase_6_trades.csv"
    monthly_p = PROJECT_ROOT / "data" / "reports" / "phase_6_monthly_returns.csv"
    if not trades_p.is_file():
        raise FileNotFoundError("Run `... backtest` first - no trade file found.")

    print("[1/5] Building trade ledger with itemised CNC costs ...")
    trades = pd.read_csv(trades_p, parse_dates=["date"])
    ledger = build_trade_ledger(trades, cm)
    ledger.to_csv(EXPORTS / "trades_ledger.csv", index=False)

    summary = cost_summary(ledger, cm)
    per_reb = (ledger.groupby("date")
               .agg(trades=("symbol", "count"),
                    invested_inr=("buy_value", "sum"),
                    gross_pnl=("gross_pnl", "sum"),
                    total_cost=("total_cost", "sum"),
                    net_pnl=("net_pnl", "sum"))
               .reset_index())
    per_reb["cost_pct"] = per_reb["total_cost"] / per_reb["invested_inr"]
    with (EXPORTS / "cost_breakdown.csv").open("w", encoding="utf-8", newline="") as f:
        f.write("# Zerodha CNC (equity delivery) cost breakdown - total over the backtest\n")
        summary.to_csv(f, index=False)
        f.write("\n# Per rebalance\n")
        per_reb.to_csv(f, index=False)

    print("[2/5] Rebuilding the strategy equity curve on Rs.1,00,000 ...")
    monthly = pd.read_csv(monthly_p, index_col=0).iloc[:, 0]
    monthly.index = pd.to_datetime(monthly.index)
    strat = pd.concat([pd.Series([CAPITAL], index=[monthly.index[0] - pd.offsets.MonthBegin(1)]),
                       CAPITAL * (1 + monthly).cumprod()])

    print(f"[3/5] Simulating {n_runs} random portfolios from the same universe ...")
    dates = [d for d in monthly.index]
    dates = [strat.index[0]] + dates
    rand_all, rand_med = random_equity_curves(con, dates, n_runs=n_runs)

    print("[4/5] Equal-weight universe benchmark ...")
    bench = benchmark_curve(con, dates)
    con.close()

    curves = pd.DataFrame({"strategy_net": strat})
    if len(rand_med):
        curves["random10_net_median"] = rand_med
    if len(bench):
        curves["universe_equalweight_gross"] = bench
    curves.index.name = "date"
    curves.to_csv(EXPORTS / "equity_curve.csv")

    print("[5/5] Charts ...")
    chart_equity(strat, rand_med, rand_all, bench, EXPORTS / "equity_curve.png")
    chart_costs(summary, ledger, EXPORTS / "cost_analysis.png")

    m = monthly.dropna()
    strat_sharpe = float(m.mean() / m.std() * np.sqrt(12)) if m.std() > 0 else 0.0
    rand_ret = rand_med.pct_change().dropna() if len(rand_med) else pd.Series(dtype=float)
    rand_sharpe = (float(rand_ret.mean() / rand_ret.std() * np.sqrt(12))
                   if len(rand_ret) and rand_ret.std() > 0 else 0.0)
    law = implied_alpha(IC_OOS)
    chart_diagnosis(cagr(strat), cagr(rand_med) if len(rand_med) else 0.0,
                    cagr(bench) if len(bench) else 0.0,
                    law["alpha"], EXPORTS / "diagnosis.png")

    total_costs = float(ledger["total_cost"].sum())
    years = (strat.index[-1] - strat.index[0]).days / 365.25
    res = {
        "capital": CAPITAL,
        "final_equity": float(strat.iloc[-1]),
        "strategy_cagr": cagr(strat),
        "random_cagr": cagr(rand_med) if len(rand_med) else 0.0,
        "benchmark_cagr": cagr(bench) if len(bench) else 0.0,
        "strategy_sharpe": strat_sharpe,
        "random_sharpe": rand_sharpe,
        "strategy_maxdd": max_dd(strat),
        "random_maxdd": max_dd(rand_med) if len(rand_med) else 0.0,
        "trades": int(len(ledger)),
        "total_costs_inr": total_costs,
        "avg_cost_per_trade": total_costs / max(len(ledger), 1),
        "avg_cost_pct": float(ledger["cost_pct_of_value"].mean()),
        "gross_pnl": float(ledger["gross_pnl"].sum()),
        "net_pnl": float(ledger["net_pnl"].sum()),
        "years": years,
        "exports": str(EXPORTS),
        "law": law,
    }
    _print_summary(res, summary)
    return res


def _print_summary(r: dict, summary: pd.DataFrame):
    W = 74
    print("\n" + "=" * W)
    print(" BACKTEST DIAGNOSIS - Rs.1,00,000 invested")
    print("=" * W)
    print(f" Period                    {r['years']:.1f} years, {r['trades']} trades")
    print(f" Final equity              Rs.{r['final_equity']:,.0f}")
    print("-" * W)
    print(f" {'':26s}{'CAGR':>10s}{'Sharpe':>10s}{'Max DD':>10s}")
    print(f" {'Strategy (model picks)':26s}{r['strategy_cagr']:>9.1%}{r['strategy_sharpe']:>10.2f}"
          f"{r['strategy_maxdd']:>10.1%}")
    print(f" {'Random 10 from universe':26s}{r['random_cagr']:>9.1%}{r['random_sharpe']:>10.2f}"
          f"{r['random_maxdd']:>10.1%}")
    print(f" {'Equal-wt whole universe':26s}{r['benchmark_cagr']:>9.1%}{'-':>10s}{'-':>10s}")
    print("-" * W)
    contribution = r["strategy_cagr"] - r["random_cagr"]
    law = r["law"]
    print(f" A RANDOM basket from this universe compounds at {r['random_cagr']:.1%}/yr.")
    print(f" That is survivorship bias. The model appears to add {contribution:+.1%}/yr.")
    print("-" * W)
    print(" REALITY CHECK (Grinold's fundamental law: IR = IC x sqrt(breadth))")
    print(f"   measured OOS rank-IC       {law['ic']:.4f}")
    print(f"   breadth (10 names x 12/yr) {law['breadth']}")
    print(f"   implied information ratio  {law['ir']:.2f}")
    print(f"   alpha this justifies       {law['alpha']:.1%}/yr at {law['tracking_error']:.0%} TE")
    print(f"   backtest claims            {contribution:+.1%}/yr")
    print(f"   OVERSTATEMENT              {contribution / max(law['alpha'], 1e-9):.1f}x")
    print("-" * W)
    print(f" Gross P&L (all trades)    Rs.{r['gross_pnl']:,.0f}")
    print(f" Total costs paid          Rs.{r['total_costs_inr']:,.0f}")
    print(f" Net P&L                   Rs.{r['net_pnl']:,.0f}")
    print(f" Cost per trade            Rs.{r['avg_cost_per_trade']:,.0f} "
          f"({r['avg_cost_pct']:.2%} of position)")
    print("-" * W)
    print(" Largest cost components:")
    for _, s in summary.head(5).iterrows():
        print(f"   {s['charge']:38s} Rs.{s['total_inr']:>10,.0f}  {s['pct_of_costs']:>5.0%}")
    print("=" * W)
    print(f" Exports -> {r['exports']}")
    print("=" * W)


if __name__ == "__main__":
    run()
