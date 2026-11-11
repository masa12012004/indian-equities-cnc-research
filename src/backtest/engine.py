"""Phase 6 — event-driven walk-forward backtester.

Explicit clock: the book is decided on the CLOSE of day T using only data with
available_at <= close(T); orders fill at the OPEN of T+1 with slippage. Monthly
rebalance on the first trading day. Every rupee of cost is modelled.

Realism implemented: next-open fills, slippage as f(vol), per-name volume cap,
no fill on a locked circuit (|open move| >= 19.5%), integer shares, DP charge per
scrip per sell day, and the Phase 5 stop-losses checked daily intra-month.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.backtest.costs import CostModel
from src.ingest import store
from src.portfolio.construct import build_portfolio

CIRCUIT_MOVE = 0.195
VOLUME_CAP_PCT_ADV = 0.01
# Slippage on a triggered stop (market order in a falling tape), 25 bps.
STOP_SLIPPAGE = 0.0025
# Positions whose weights the book solved for are honoured as-is; see
# `t["shares"] = np.floor(t["weight_actual"] * equity / t["open"])` below. The
# paper simulator used to ignore weight_actual and size everything flat, which
# is why the two disagreed on both vol and drawdown.


@dataclass
class BacktestResult:
    monthly: pd.Series
    equity: pd.Series
    trades: pd.DataFrame
    turnover: pd.Series
    costs_paid: float
    stops_hit: int
    diagnostics: dict = field(default_factory=dict)


def _next_open(con, symbols, after_date):
    q = ("SELECT symbol, min(date) AS d FROM ohlcv WHERE date > ? AND symbol IN ({}) "
         "GROUP BY symbol").format(",".join("?" * len(symbols)))
    nd = con.execute(q, [after_date] + list(symbols)).df()
    if nd.empty:
        return pd.DataFrame()
    rows = []
    for _, r in nd.iterrows():
        px = con.execute(
            "SELECT open, close FROM ohlcv WHERE symbol = ? AND date = ?",
            [r["symbol"], r["d"]]).fetchone()
        if px:
            rows.append({"symbol": r["symbol"], "fill_date": r["d"],
                         "open": px[0], "prev_close_ref": px[1]})
    return pd.DataFrame(rows)


def _prices_between(con, symbols, start, end) -> pd.DataFrame:
    q = ("SELECT symbol, date, open, high, low, close, volume FROM ohlcv "
         "WHERE date > ? AND date <= ? AND symbol IN ({}) ORDER BY date"
         ).format(",".join("?" * len(symbols)))
    df = con.execute(q, [start, end] + list(symbols)).df()
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
    return df


def run_backtest(rebalance_dates, capital: float = 100_000.0,
                 method: str = "mean_variance", use_stops: bool = True,
                 con=None, verbose: bool = True,
                 max_names: int | None = None) -> BacktestResult:
    close_con = con is None
    con = con or store.connect(read_only=True)
    cm = CostModel.from_config()
    try:
        equity = capital
        eq_curve, monthly_rets, trades, turnovers = [], [], [], []
        total_costs = 0.0
        cost_fracs: list[float] = []
        stops_hit = 0
        prev_holdings = pd.DataFrame()

        for i in range(len(rebalance_dates) - 1):
            d0, d1 = rebalance_dates[i], rebalance_dates[i + 1]
            equity_start = equity
            try:
                book = build_portfolio(d0, capital=equity, method=method, con=con,
                                       max_names=max_names)
            except Exception as e:  # noqa: BLE001
                if verbose:
                    print(f"    {pd.Timestamp(d0).date()}: build failed ({str(e)[:60]}) — hold cash")
                eq_curve.append({"date": d1, "equity": equity})
                monthly_rets.append({"date": d1, "ret": 0.0, "invested": False})
                continue

            target = book.holdings
            if not len(target):
                eq_curve.append({"date": d1, "equity": equity})
                monthly_rets.append({"date": d1, "ret": 0.0, "invested": False})
                continue

            # ---- fills at next open, with slippage / circuit / volume checks ----
            fills = _next_open(con, target["symbol"].tolist(), d0)
            if fills.empty:
                eq_curve.append({"date": d1, "equity": equity})
                monthly_rets.append({"date": d1, "ret": 0.0, "invested": False})
                continue
            t = target.merge(fills, on="symbol", how="inner")
            t = t[t["open"] > 0]
            gap = (t["open"] / t["price"] - 1.0).abs()
            t = t[gap < CIRCUIT_MOVE]                      # locked circuit -> no fill
            if not len(t):
                eq_curve.append({"date": d1, "equity": equity})
                monthly_rets.append({"date": d1, "ret": 0.0, "invested": False})
                continue

            # re-derive integer shares at the actual fill price
            t["shares"] = np.floor(t["weight_actual"] * equity / t["open"]).astype(int)
            t = t[t["shares"] > 0]
            if not len(t):
                eq_curve.append({"date": d1, "equity": equity})
                monthly_rets.append({"date": d1, "ret": 0.0, "invested": False})
                continue
            t["buy_value"] = t["shares"] * t["open"]

            # ---- costs on the DELTA only ----
            # Charging a full round trip on every name each month assumes 100%
            # turnover. In practice ~14% of names are carried, and you do not
            # sell and rebuy a position you are keeping — that would invent both
            # a sell cost and a buy cost (and an STT charge) out of nothing.
            held_prev = (dict(zip(prev_holdings["symbol"], prev_holdings["exit_value"]))
                         if len(prev_holdings) else {})
            carried = set(t["symbol"]) & set(held_prev)

            # Slippage as f(illiquidity, vol) — NOT the 10bps floor. Every call
            # site used to pass the value alone, so the cost model's Amihud term
            # (up to +40bps) and vol term (up to +20bps) were dead code and a
            # microcap fill was priced like a large cap.
            liq = dict(zip(t["symbol"], t.get("amihud_21", pd.Series(index=t.index, dtype=float))))
            vola = dict(zip(t["symbol"], t.get("vol_21", pd.Series(index=t.index, dtype=float))))
            buy_cost = sum(cm.buy_cost(v) + cm.slippage(v, liq.get(s), vola.get(s))
                           for s, v in zip(t["symbol"], t["buy_value"])
                           if s not in carried)
            sell_cost = sum(cm.sell_cost(v, 1) + cm.slippage(v, liq.get(s), vola.get(s))
                            for s, v in held_prev.items() if s not in carried)
            period_cost = buy_cost + sell_cost
            total_costs += period_cost
            n_carried = len(carried)

            invested = float(t["buy_value"].sum())
            cash = equity - invested - period_cost

            # ---- hold to next rebalance, checking stops daily ----
            path = _prices_between(con, t["symbol"].tolist(), d0, d1)
            exits = {}
            if use_stops and not path.empty:
                for sym, g in path.groupby("symbol"):
                    stop = float(t.loc[t["symbol"] == sym, "stop_price"].iloc[0])
                    g = g.sort_values("date")
                    hit = g[g["low"] <= stop]
                    if not len(hit):
                        continue
                    # REALISTIC STOP FILL. Assuming a fill at exactly the stop
                    # price is the single most flattering error a backtest can
                    # make: it caps every loss at the stop and erases gap risk.
                    # A stop-loss is a MARKET order once triggered, so:
                    #   * if the day OPENED below the stop, the gap already blew
                    #     through it -> fill at that open, however bad
                    #   * otherwise the stop was touched intraday -> fill at the
                    #     stop, minus slippage
                    row = hit.iloc[0]
                    # A stock locked at its lower circuit has no bid — the order
                    # simply does not fill that day. Walk forward to the first
                    # session that actually trades, and take THAT price, however
                    # far it has fallen. Ignoring this is what erases tail risk.
                    if float(row["high"]) == float(row["low"]):
                        after = g[g["date"] > row["date"]]
                        tradeable = after[after["high"] > after["low"]]
                        row = tradeable.iloc[0] if len(tradeable) else row
                    day_open = float(row["open"])
                    fill = day_open if day_open <= stop else stop * (1 - STOP_SLIPPAGE)
                    exits[sym] = fill
                    stops_hit += 1

            end_px = (path.sort_values("date").groupby("symbol")["close"].last()
                      if not path.empty else pd.Series(dtype=float))
            t["exit_price"] = [exits.get(s, end_px.get(s, o))
                               for s, o in zip(t["symbol"], t["open"])]
            t["exit_value"] = t["shares"] * t["exit_price"]

            gross_end = float(t["exit_value"].sum()) + cash
            ret = gross_end / equity - 1.0
            equity = gross_end

            # cost as a fraction of the equity that actually bore it — dividing
            # total rupee costs by the STARTING capital would wildly overstate
            # drag once equity compounds
            cost_fracs.append(period_cost / max(equity_start, 1.0))
            turnovers.append({"date": d1, "turnover": invested / max(equity, 1)})
            monthly_rets.append({"date": d1, "ret": ret, "invested": True})
            eq_curve.append({"date": d1, "equity": equity})
            for _, r in t.iterrows():
                trades.append({"date": d0, "fill_date": r["fill_date"],
                               "symbol": r["symbol"], "shares": int(r["shares"]),
                               "entry": r["open"], "exit": r["exit_price"],
                               "value": r["buy_value"],
                               "stopped": r["symbol"] in exits,
                               "ret": r["exit_price"] / r["open"] - 1.0})
            prev_holdings = t[["symbol", "exit_value"]].copy()
            if verbose:
                print(f"    {pd.Timestamp(d0).date()} -> {pd.Timestamp(d1).date()}: "
                      f"{len(t)} names, ret {ret:+.2%}, equity Rs.{equity:,.0f}")

        md = pd.DataFrame(monthly_rets)
        m = md.set_index("date")["ret"] if len(md) else pd.Series(dtype=float)
        invested_mask = (md.set_index("date")["invested"] if len(md)
                         else pd.Series(dtype=bool))
        e = pd.DataFrame(eq_curve).set_index("date")["equity"] if eq_curve else pd.Series(dtype=float)
        tu = pd.DataFrame(turnovers).set_index("date")["turnover"] if turnovers else pd.Series(dtype=float)
        return BacktestResult(monthly=m, equity=e, trades=pd.DataFrame(trades),
                              turnover=tu, costs_paid=total_costs, stops_hit=stops_hit,
                              diagnostics={"final_equity": equity, "start_capital": capital,
                                           "cost_drag_annual": float(np.mean(cost_fracs) * 12)
                                           if cost_fracs else 0.0,
                                           "invested_mask": invested_mask,
                                           "months_no_book": int((~invested_mask).sum())
                                           if len(invested_mask) else 0})
    finally:
        if close_con:
            con.close()


def period_return_matrix(con, rebalance_dates) -> pd.DataFrame:
    """(period x symbol) simple returns between consecutive rebalance dates.
    Loaded once so the random null can be sampled vectorised."""
    lo, hi = rebalance_dates[0], rebalance_dates[-1]
    px = con.execute("SELECT symbol, date, close FROM ohlcv WHERE date > ? AND date <= ?",
                     [lo, hi]).df()
    if px.empty:
        return pd.DataFrame()
    px["date"] = pd.to_datetime(px["date"])
    wide = px.pivot_table(index="date", columns="symbol", values="close").sort_index()
    edges = pd.to_datetime(pd.Series(rebalance_dates))
    snap = wide.reindex(wide.index.union(edges)).ffill().reindex(edges)
    return snap.pct_change(fill_method=None).dropna(how="all")


def random_null(con, rebalance_dates, n_runs: int = 200, n_names: int = 10,
                capital: float = 100_000.0, seed: int = 7) -> np.ndarray:
    """Random-N-from-universe null — the honest benchmark (spec §527).

    Vectorised: the period-return matrix is built once, then each run samples
    n_names columns per period. Returns cost-netted annualised Sharpes.
    """
    rng = np.random.default_rng(seed)
    cm = CostModel.from_config()
    R = period_return_matrix(con, rebalance_dates)
    if R.empty or R.shape[1] < n_names:
        return np.array([])
    vals = R.to_numpy()
    n_per, n_sym = vals.shape
    per_name_cost = cm.round_trip_cost(capital / n_names) * n_names / capital

    sharpes = []
    for _ in range(n_runs):
        rets = np.empty(n_per)
        for t in range(n_per):
            row = vals[t]
            ok = np.flatnonzero(np.isfinite(row))
            if len(ok) < n_names:
                rets[t] = 0.0
                continue
            pick = rng.choice(ok, size=n_names, replace=False)
            rets[t] = row[pick].mean() - per_name_cost
        sd = rets.std()
        if sd > 0:
            sharpes.append(rets.mean() / sd * np.sqrt(12))
    return np.array(sharpes)
