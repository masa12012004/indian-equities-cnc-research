"""Live paper-trading simulator — Rs.1,00,000 of fake money, real prices, real costs.

    python -m src.orchestration.cli paper                 # live, market hours
    python -m src.orchestration.cli paper --replay 10     # replay last 10 days now
    python -m src.orchestration.cli paper --status        # read the account
    python -m src.orchestration.cli paper --reset         # start over at 1 lakh

WHAT HAPPENS EACH HOUR
----------------------
At every hourly candle close (10:15, 11:15, ... 15:15, 15:30 IST):

  1. pull the latest 1h bar for every held and candidate symbol
  2. mark the book to market and record equity
  3. check STOPS on open positions — exit any that breached, paying real costs
  4. on the session's first tick, ROTATE: sell holdings the freshly re-ranked
     book no longer wants, freeing the slot for a better-ranked name
  5. if a slot is free and cash allows, ENTER the best candidate not yet held
  6. persist the account and append to the ledgers

The target book is rebuilt once per session from the trained model, and the
portfolio is rotated onto it once per session (REBALANCE_SESSIONS), which is
what the backtest does at each rebalance date. The hourly ticks act on it — filling free slots and honouring stops. That matches what the
strategy actually is: a ~1-month swing system, not an intraday one. Polling
hourly does not turn it into a day-trading strategy, and pretending otherwise
would be dishonest about where the edge comes from.

Every rupee of Zerodha CNC cost is charged: STT, stamp duty, exchange txn, SEBI
fee, GST, the Rs.15.34 DP charge on each sell, and modelled slippage.

Nothing here touches a broker. It is fake money end to end.
"""

from __future__ import annotations

import shutil
import time as _time
from datetime import datetime

import pandas as pd

from src.backtest.costs import CostModel
from src.paper import clock, feed as feedmod, state as st
from src.paper.state import Account, Position

MAX_POSITIONS = 12         # matches construct.MAX_NAMES; 10 slots at 15% was
MIN_POSITION_INR = 4000.0  # arithmetically impossible and silently capped at 7
MAX_WEIGHT = 0.15          # ceiling only — the book's own weight_actual governs
STOP_ATR_MULT = 2.0
STOP_PCT = 0.12            # floor under the ATR stop, not a replacement for it
TARGET_PCT = 0.0           # 0 disables the take-profit; see USE_TARGET below

# The take-profit is off by default. Measured over 659 honest round trips it was
# net negative: 10 exits at +20% against 33 stops at -11.75%. A fixed +20% target
# on a momentum book truncates precisely the right tail the strategy exists to
# capture, while the stop keeps paying out. Rank-exits averaged +0.45% net and
# are the exit that actually works. Set USE_TARGET = True to restore it.
USE_TARGET = False

# --------------------------------------------------------------------------- #
#  Re-ranking / rotation
# --------------------------------------------------------------------------- #
# Re-ranking the book is only half of a rebalance. The backtest REPLACES the
# book at each rebalance date: a name that has fallen out of the target is sold
# and the capital is redeployed into the names that replaced it. Live was only
# ever using the fresh ranking to fill EMPTY slots, so once ten slots were full
# the account froze into day-one's book and the daily re-rank had no effect on
# the portfolio at all. That is a different strategy from the one that was
# tested, and it is systematically worse: it keeps the decayed names and never
# takes the new ones.
#
# Rotation is deliberately damped, because turnover is not free (STT, DP charge,
# slippage — see CostModel). Two brakes:
#   * hysteresis — a held name is only sold once it falls out of the top
#     KEEP_RANK, not the moment it slips out of the top MAX_POSITIONS, so a
#     one-place wobble at the boundary does not trigger a round trip;
#   * a minimum holding period, so nothing is bought and sold inside a session.
# Cadence. Measured on the honest replay: 494 of 659 round trips were held 2-3
# sessions, where the gross move (+0.51%) is SMALLER than the round-trip cost
# (0.54%). Break-even hold at the observed drift is 3.3 sessions. Gross return
# per session held does not decay out to three weeks, so the fix is to hold long
# enough to amortise a fixed toll, not to trade more.
REBALANCE_SESSIONS = 21    # ~monthly, the cadence phase 6 and phase 9 validated
KEEP_RANK = 12             # hold while still ranked inside the top 12
# Rotation now fires only on rebalance dates, so this no longer guards against
# churn — the cadence does. It guards a name bought MID-cycle (after a stop
# freed a slot): at 10 it would miss the next rebalance and be locked in for a
# further month. 5 lets a mid-cycle entry join the next rebalance normally.
MIN_HOLD_SESSIONS = 5      # sessions a position must live before it can rotate

# A rank improvement is not an edge. Swapping rank 13 for rank 12 costs a real
# 0.54% round trip to buy a difference in model score that is inside its own
# noise. Require the replacement to score materially better before paying.
MIN_SCORE_EDGE = 0.15      # replacement percentile must beat the held name by this


# --------------------------------------------------------------------------- #
#  Signals
# --------------------------------------------------------------------------- #

def book_cache():
    """Cache path, resolved at call time so it follows the active namespace."""
    return st.paper_dir() / "target_book.json"


MAX_FEATURE_STALENESS_DAYS = 4     # ~2 trading days plus a weekend


def feature_age_days() -> int | None:
    """Calendar days between the newest row in the feature store and today.

    This is what the model actually scores. If `features` has not been rebuilt,
    the price panel moves on while the brain keeps reading a frozen snapshot —
    and it would happily keep opening positions on a stale view.
    """
    from src.ingest import store
    try:
        con = store.connect(read_only=True)
        try:
            latest = con.execute("SELECT max(date) FROM features").fetchone()[0]
        finally:
            con.close()
        return (datetime.now().date() - pd.Timestamp(latest).date()).days
    except Exception:  # noqa: BLE001
        return None


def entries_allowed(verbose: bool = True) -> tuple[bool, str]:
    """New positions are blocked when the brain's inputs are stale.

    Deliberately asymmetric: EXITS (stops and targets) always run, because
    refusing to close a losing position because the data is old would be
    exactly backwards. Only new risk is paused.
    """
    age = feature_age_days()
    if age is None:
        return False, "feature store unreadable"
    if age > MAX_FEATURE_STALENESS_DAYS:
        msg = (f"features are {age}d old (limit {MAX_FEATURE_STALENESS_DAYS}d) — "
               f"new entries PAUSED; run `ingest` then `features`")
        if verbose:
            print(f"[stale] {msg}")
        return False, msg
    return True, f"features {age}d old"


def build_target_book(capital: float, retries: int = 3,
                      allow_cache: bool = True,
                      asof=None) -> list[dict]:
    """Today's ranked candidates from the trained model (once per session).

    The store is a single-writer DuckDB file, so a concurrent `features` or
    `train` run holds an exclusive lock. A live simulator must not die because
    of that: retry, then fall back to the last book cached on disk. Trading
    yesterday's candidate list for one session is far better than crashing.
    """
    import json

    from src.ingest import store
    from src.portfolio.construct import build_portfolio

    last_err = None
    for attempt in range(retries):
        try:
            con = store.connect(read_only=True)
            try:
                # asof lets the replay re-rank AS OF each historical session,
                # which is what makes per-session re-ranking point-in-time
                # correct rather than just recomputing the same answer.
                when = asof or con.execute(
                    "SELECT max(date) FROM features").fetchone()[0]
                book = build_portfolio(when, capital=capital, con=con)
            finally:
                con.close()
            if not book.n_positions:
                return []
            # This whitelist is what actually reaches the execution layer. Any
            # column missing here is silently dropped, however carefully
            # build_portfolio computed it — which is how the liquidity-aware
            # slippage fix ended up inert on its first live session: the cost
            # model asked for amihud_21 and got None, so every fill was charged
            # the 10bps floor again.
            cols = ["symbol", "weight_actual", "price", "stop_price",
                    "score_raw", "proba", "amihud_21", "vol_21", "turnover_21"]
            have = [c for c in cols if c in book.holdings.columns]
            rows = book.holdings[have].to_dict("records")
            if asof is not None:
                return rows          # historical re-rank: never poison the cache
            st.paper_dir().mkdir(parents=True, exist_ok=True)
            book_cache().write_text(json.dumps(
                {"built_at": datetime.now().isoformat(timespec="seconds"),
                 "book": rows}, indent=2), encoding="utf-8")
            return rows
        except Exception as e:  # noqa: BLE001
            last_err = e
            if attempt < retries - 1:
                print(f"[book] store busy ({str(e)[:60]}); retrying ...")
                _time.sleep(5)

    if allow_cache and book_cache().is_file():
        cached = json.loads(book_cache().read_text(encoding="utf-8"))
        print(f"[book] store unavailable — using cached book from "
              f"{cached.get('built_at')}")
        return cached.get("book", [])
    raise RuntimeError(f"could not build the target book: {last_err}")


# --------------------------------------------------------------------------- #
#  Fills — every cost itemised
# --------------------------------------------------------------------------- #

def _cost_breakdown(cm: CostModel, value: float, side: str,
                    amihud: float | None = None, vol: float | None = None) -> dict:
    """Itemised Zerodha CNC cost for one leg.

    `amihud` and `vol` are what make the slippage number mean anything. The cost
    model has always supported an illiquidity term (up to +40bps) and a vol term
    (up to +20bps), but every call site passed the value alone, so every fill in
    every backtest was charged the 10bps FLOOR. On a book that holds microcaps
    that understates execution cost by a factor of several.
    """
    brokerage = value * cm.brokerage_pct
    txn = value * cm.exchange_txn
    sebi = value * cm.sebi_fee
    gst = (brokerage + txn + sebi) * cm.gst
    slip = cm.slippage(value, amihud=amihud, vol=vol)
    if side == "BUY":
        stt, stamp, dp = value * cm.stt_buy, value * cm.stamp_duty_buy, 0.0
    else:
        stt, stamp, dp = value * cm.stt_sell, 0.0, cm.dp_per_sell
    total = brokerage + txn + sebi + gst + stt + stamp + dp + slip
    return {"brokerage": brokerage, "stt": stt, "exchange_txn": txn,
            "sebi_fee": sebi, "stamp_duty": stamp, "gst": gst, "dp_charge": dp,
            "slippage": slip, "total_cost": total}


def execute_buy(acc: Account, symbol: str, shares: int, price: float,
                stop: float, target: float, cm: CostModel, ts: datetime,
                reason: str, prices: dict,
                amihud: float | None = None, vol: float | None = None) -> dict | None:
    value = shares * price
    c = _cost_breakdown(cm, value, "BUY", amihud, vol)
    outflow = value + c["total_cost"]
    if shares <= 0 or outflow > acc.cash:
        return None

    acc.cash -= outflow
    acc.total_costs += c["total_cost"]
    acc.n_trades += 1
    acc.positions[symbol] = Position(
        symbol=symbol, shares=shares, entry_price=price,
        entry_time=ts.isoformat(timespec="seconds"),
        stop_price=stop, target_price=target, cost_paid=c["total_cost"],
        last_price=price, last_price_time=ts.isoformat(timespec="seconds"),
        amihud=amihud, vol=vol)

    eq = acc.equity(prices)
    row = {"timestamp": ts.isoformat(timespec="seconds"),
           "session_date": ts.date().isoformat(), "symbol": symbol, "side": "BUY",
           "shares": shares, "price": round(price, 2), "gross_value": round(value, 2),
           **{k: round(v, 2) for k, v in c.items()},
           "net_cash_flow": round(-outflow, 2), "realised_pnl": 0.0,
           "reason": reason, "cash_after": round(acc.cash, 2),
           "equity_after": round(eq, 2)}
    st.log_trade(row)
    return row


def execute_sell(acc: Account, symbol: str, price: float, cm: CostModel,
                 ts: datetime, reason: str, prices: dict) -> dict | None:
    pos = acc.positions.get(symbol)
    if not pos:
        return None
    value = pos.shares * price
    # The exit is charged with the SAME liquidity profile the entry was, stored
    # on the position. Looking it up again would silently fall back to the floor.
    c = _cost_breakdown(cm, value, "SELL", pos.amihud, pos.vol)
    inflow = value - c["total_cost"]
    # true P&L nets BOTH legs' costs, not just this one
    realised = (price - pos.entry_price) * pos.shares - c["total_cost"] - pos.cost_paid

    acc.cash += inflow
    acc.total_costs += c["total_cost"]
    acc.realised_pnl += realised
    acc.n_trades += 1
    del acc.positions[symbol]

    eq = acc.equity(prices)
    row = {"timestamp": ts.isoformat(timespec="seconds"),
           "session_date": ts.date().isoformat(), "symbol": symbol, "side": "SELL",
           "shares": pos.shares, "price": round(price, 2), "gross_value": round(value, 2),
           **{k: round(v, 2) for k, v in c.items()},
           "net_cash_flow": round(inflow, 2), "realised_pnl": round(realised, 2),
           "reason": reason, "cash_after": round(acc.cash, 2),
           "equity_after": round(eq, 2)}
    st.log_trade(row)
    return row


# --------------------------------------------------------------------------- #
#  One tick
# --------------------------------------------------------------------------- #

def _marks(acc: Account, bars: dict[str, feedmod.Bar] | None = None) -> dict:
    """Best available price per symbol: this tick's bar, else the last mark."""
    prices = acc.price_map()
    for s, b in (bars or {}).items():
        if b.close and b.close > 0:
            prices[s] = b.close
    return prices


def _sessions_held(pos: Position, ts: datetime) -> int:
    """Trading sessions between the entry and now (weekends excluded).

    Calendar days would let a Friday entry rotate out on Monday as if it had
    been held for three sessions.
    """
    try:
        entered = datetime.fromisoformat(pos.entry_time).date()
    except (TypeError, ValueError):
        return MIN_HOLD_SESSIONS          # unknown vintage: do not block a rotate
    import numpy as np
    return int(np.busday_count(entered, ts.date()))


def rotate_to_book(acc: Account, bars: dict[str, feedmod.Bar], cm: CostModel,
                   ts: datetime, prices: dict) -> list[str]:
    """Sell what the fresh ranking no longer wants, so the slot can be refilled.

    Only exits are done here; the entry pass that follows in `tick` refills the
    freed slots from the top of the same book, in rank order. A name is sold
    only when a genuinely better-ranked candidate is available AND priceable
    this tick — selling into an empty replacement list would just move the
    account into cash on a technicality.
    """
    book = acc.target_book
    if not book:
        return []
    rank = {c["symbol"]: i for i, c in enumerate(book)}
    events: list[str] = []

    for symbol in list(acc.positions):
        r = rank.get(symbol)
        if r is not None and r < KEEP_RANK:
            continue                                  # still wanted (hysteresis)
        pos = acc.positions[symbol]
        if _sessions_held(pos, ts) < MIN_HOLD_SESSIONS:
            continue                                  # too fresh to churn
        bar = bars.get(symbol)
        if bar is None or bar.close <= 0:
            continue                                  # cannot price the exit
        # a replacement must exist, be better ranked, and be tradable NOW
        held = set(acc.positions)
        # The replacement must be better by a MARGIN, not merely by one rank.
        # Ranks are a monotone transform of a noisy score; adjacent ranks are
        # inside the model's own error, and paying 0.54% to swap them is a pure
        # cost transfer. Compare on score percentile within the book instead.
        n = max(len(book) - 1, 1)
        pct = {c["symbol"]: 1.0 - i / n for i, c in enumerate(book)}
        held_pct = pct.get(symbol, 0.0)
        better = [c for i, c in enumerate(book[:MAX_POSITIONS])
                  if c["symbol"] not in held
                  and pct[c["symbol"]] - held_pct >= MIN_SCORE_EDGE
                  and (bars.get(c["symbol"]) is not None
                       and bars[c["symbol"]].close > 0)]
        if not better:
            continue
        row = execute_sell(acc, symbol, bar.close, cm, ts, "rank-exit", prices)
        if row:
            where = "out of book" if r is None else f"rank {r + 1}"
            events.append(f"ROT   {symbol} @ {bar.close:.2f} ({where}) "
                          f"-> {better[0]['symbol']} ({row['realised_pnl']:+,.0f})")
    return events


def tick(acc: Account, bars: dict[str, feedmod.Bar], cm: CostModel,
         ts: datetime, verbose: bool = True, allow_entries: bool = True,
         rebalance: bool = False) -> dict:
    stamp = ts.isoformat(timespec="seconds")
    # Mark first, so every downstream valuation this tick uses today's price and
    # a symbol with no bar falls back to its LAST KNOWN mark, not its entry.
    acc.mark_all({s: b.close for s, b in bars.items()}, stamp)
    prices = _marks(acc, bars)
    events = []

    # ---- 1. stops and targets on open positions ----
    for symbol in list(acc.positions):
        pos = acc.positions[symbol]
        bar = bars.get(symbol)
        if bar is None:
            continue
        if bar.low <= pos.stop_price:
            # a gap through the stop fills at the open, not at the stop
            fill = bar.open if bar.open <= pos.stop_price else pos.stop_price
            r = execute_sell(acc, symbol, fill, cm, ts, "stop-loss", prices)
            if r:
                events.append(f"STOP  {symbol} @ {fill:.2f} ({r['realised_pnl']:+,.0f})")
        elif USE_TARGET and bar.high >= pos.target_price:
            r = execute_sell(acc, symbol, pos.target_price, cm, ts, "target", prices)
            if r:
                events.append(f"TGT   {symbol} @ {pos.target_price:.2f} "
                              f"({r['realised_pnl']:+,.0f})")

    # ---- 1b. rotate out of names the fresh ranking has dropped ----
    # Gated on `allow_entries` too: rotating is a round trip, and its whole
    # purpose is to open a slot for a NEW position. With entries paused on stale
    # features, selling here would only raise cash that cannot be redeployed.
    if rebalance and allow_entries:
        prices = _marks(acc, bars)
        events += rotate_to_book(acc, bars, cm, ts, prices)

    # ---- 2. fresh entries into free slots ----
    prices = _marks(acc, bars)
    equity = acc.equity(prices)
    free = MAX_POSITIONS - len(acc.positions)
    if free > 0 and not allow_entries:
        free = 0                      # exits already ran above; only new risk pauses
    if free > 0:
        for cand in acc.target_book:
            if free <= 0:
                break
            sym = cand["symbol"]
            if sym in acc.positions:
                continue
            bar = bars.get(sym)
            if bar is None or bar.close <= 0:
                continue
            px = bar.close

            # SIZE FROM THE BOOK, NOT FROM A FLAT CAP.
            # build_portfolio already solved for these weights: mean-variance
            # over an RMT-denoised covariance, sleeve budgets, a correlation cap,
            # a regime cash floor and an ex-ante vol target. Overriding all of it
            # with `equity * 0.15` threw away every one of those risk controls
            # and left an equal-weight book with no vol targeting — which is why
            # the honest replay ran at 21% vol and a 30% drawdown while the
            # engine.py backtest, which DOES honour weight_actual, did not.
            # Weights that sum to less than 1 are the cash floor; respect it.
            w = float(cand.get("weight_actual") or 0.0)
            if w <= 0:
                continue
            budget = min(equity * min(w, MAX_WEIGHT), acc.cash * 0.98)
            shares = int(budget // px)
            if shares <= 0 or shares * px < MIN_POSITION_INR:
                continue

            # ATR stop from the book, with the flat percentage only as a FLOOR.
            # `max()` of the two took whichever was tighter, which on a volatile
            # name is the flat 12% — discarding the volatility scaling entirely.
            book_stop = float(cand.get("stop_price") or 0.0)
            stop = book_stop if 0 < book_stop < px else px * (1 - STOP_PCT)
            target = px * (1 + TARGET_PCT) if USE_TARGET and TARGET_PCT > 0 else float("inf")
            r = execute_buy(acc, sym, shares, px, stop, target,
                            cm, ts, "model signal", prices,
                            amihud=cand.get("amihud_21"), vol=cand.get("vol_21"))
            if r:
                events.append(f"BUY   {sym} {shares}sh @ {px:.2f} "
                              f"(stop {stop:.2f})")
                free -= 1

    # ---- 3. mark to market and record ----
    acc.mark_all({s: b.close for s, b in bars.items()}, stamp)
    prices = _marks(acc, bars)
    equity = acc.equity(prices)
    day_pnl = equity - acc.day_open_equity
    acc.last_tick = stamp

    st.log_equity({"timestamp": stamp,
                   "session_date": ts.date().isoformat(),
                   "cash": round(acc.cash, 2),
                   "positions_value": round(acc.positions_value(prices), 2),
                   "equity": round(equity, 2),
                   "open_positions": len(acc.positions),
                   "day_pnl": round(day_pnl, 2),
                   "total_costs": round(acc.total_costs, 2)})
    acc.save()

    if verbose:
        total_pnl = equity - acc.starting_capital
        head = (f"{ts:%Y-%m-%d %H:%M}  equity Rs.{equity:,.0f}  "
                f"cash Rs.{acc.cash:,.0f}  pos {len(acc.positions)}  "
                f"day {day_pnl:+,.0f}  total {total_pnl:+,.0f} "
                f"(real {acc.realised_pnl:+,.0f} / unreal "
                f"{acc.unrealised_pnl(prices):+,.0f})")
        print(head)
        for e in events:
            print(f"    {e}")
    return {"equity": equity, "events": events, "day_pnl": day_pnl}


def roll_session(acc: Account, ts: datetime, prices: dict) -> None:
    """Close out the previous session's books and carry capital forward.

    Tomorrow's starting capital is simply whatever today ended with — nothing
    is reset, which is what makes this a continuing simulation rather than a
    series of independent days."""
    today = ts.date().isoformat()
    if acc.session_date and acc.session_date != today:
        close_eq = acc.equity(prices)
        day_pnl = close_eq - acc.day_open_equity
        st.log_daily({"session_date": acc.session_date,
                      "open_equity": round(acc.day_open_equity, 2),
                      "close_equity": round(close_eq, 2),
                      "day_pnl": round(day_pnl, 2),
                      "day_pnl_pct": round(day_pnl / max(acc.day_open_equity, 1) * 100, 3),
                      "trades": acc.n_trades - acc.day_open_trades,
                      "costs": round(acc.total_costs - acc.day_open_costs, 2),
                      "open_positions": len(acc.positions)})
        print(f"--- session {acc.session_date} closed: Rs.{acc.day_open_equity:,.0f} "
              f"-> Rs.{close_eq:,.0f} ({day_pnl:+,.0f}) ---")
        acc.day_open_equity = close_eq
        acc.day_open_trades = acc.n_trades
        acc.day_open_costs = acc.total_costs
    acc.session_date = today


def due_for_rebalance(acc: Account, ts: datetime) -> bool:
    """Has REBALANCE_SESSIONS passed since the book was last acted on?

    Separate from `refresh_book`: the book is re-ranked every session, but the
    portfolio is only rotated on the cadence the backtest used, and only once
    per session (on the first tick that carries a fresh book), never at every
    hourly tick.
    """
    import numpy as np
    today = ts.date().isoformat()
    if not acc.rotate_date:
        return True
    if acc.rotate_date == today:
        return False
    try:
        gap = int(np.busday_count(
            datetime.fromisoformat(acc.rotate_date).date(), ts.date()))
    except (TypeError, ValueError):
        return True
    return gap >= REBALANCE_SESSIONS


def refresh_book(acc: Account, ts: datetime, prices: dict) -> None:
    """Rebuild the ranked candidate list once per session."""
    today = ts.date().isoformat()
    if acc.book_date == today and acc.target_book:
        return
    try:
        prev = [c["symbol"] for c in acc.target_book]
        acc.target_book = build_target_book(acc.equity(prices))
        acc.book_date = today
        fresh = [c["symbol"] for c in acc.target_book]
        age = feature_age_days()
        churn = "" if not prev else f", {len(set(fresh) - set(prev))} new vs yesterday"
        print(f"[book] {len(fresh)} candidates for {today} "
              f"(features {age}d old{churn}): " + ", ".join(fresh[:8]))
        if prev and fresh == prev and (age or 0) > 1:
            # An identical book day after day is nearly always a frozen feature
            # store, not a stable ranking: build_target_book scores as of
            # max(date) in `features`, so if `features` is not rebuilt the model
            # re-reads the same snapshot and "re-ranking" is a no-op.
            print("[book] WARNING: identical to the previous book and the "
                  "feature store is stale — run `ingest` then `features`")
    except Exception as e:  # noqa: BLE001 — a failed rebuild must not stop trading
        print(f"[book] rebuild failed ({str(e)[:70]}); keeping previous book")


# --------------------------------------------------------------------------- #
#  Runners
# --------------------------------------------------------------------------- #

def _honest_model(train_end: str):
    """Refit the model on data up to `train_end` and make build_portfolio use it.

    WHY THIS EXISTS. `build_portfolio` normally loads data/models/phase4_model
    .joblib, and phase4.py fits that artifact on the ENTIRE panel:

        full = train.train_gbdt(X, y, w, best)      # every row, every date
        joblib.dump({"model": full, ...}, MODEL_PATH)

    Replaying 2025 with that model is therefore in-sample: the trees were grown
    on the same 2025 rows they are being asked to rank, plus everything that
    happened afterwards. The replay looks like a walk-forward test and is not
    one — it cannot be, because the model already knows the answer.

    A replay is only evidence about the future if the model has never seen the
    window it trades. That is what this does, reusing the same refit that the
    phase 9 split backtest uses so the two are directly comparable.
    """
    import pandas as pd

    from src.backtest.splits import train_on_window
    from src.portfolio import construct

    end = pd.Timestamp(train_end)
    print(f"[honest] refitting the model on rows <= {end.date()} "
          f"(the production model has seen the whole panel) ...")
    art = train_on_window(end)
    construct.set_model(art)
    print(f"[honest] fitted on {art['n_train_rows']:,} rows; the replay window "
          f"is now genuinely out of sample")
    return end


def run_replay(days: int = 10, capital: float = 100_000.0, reset: bool = True,
               honest_from: str | None = None) -> Account:
    """Replay recent hourly candles as if live — testable at any hour.

    Runs entirely inside the REPLAY namespace (data/paper/replay/). A replay
    stamps its fills with each bar's own timestamp, so its trades are dated in
    the past; writing those into the live ledger would hand the live account
    positions it never opened. The two never share a file.
    """
    started = datetime.now()
    st.set_namespace(st.REPLAY)
    train_end = _honest_model(honest_from) if honest_from else None
    print(f"[replay] sandbox: {st.paper_dir()}  (the live account is untouched)")
    acc = st.reset(capital) if reset else Account.load(capital)
    acc.mode = st.REPLAY
    cm = CostModel.from_config()

    # ---- resolve the books the replay will actually trade ----
    # Only REBALANCE dates get a book. Resolving all 500 sessions when the
    # cadence acts on one in 21 was not merely wasteful (500 build_portfolio
    # calls instead of 24): it inflated the symbol union to every name the
    # model ever liked on any day, so the IIFL download took far longer and
    # returned "no candles" for a long tail of names that were never going to
    # be traded anyway. The plan now IS the rebalance schedule.
    plan = _replay_books(days, capital, train_end=train_end,
                         every=REBALANCE_SESSIONS)
    if not plan:
        print("No candidates from the model — nothing to replay.")
        return acc
    symbols = sorted({c["symbol"] for b in plan.values() for c in b})
    print(f"[replay] {len(plan)} rebalances (every {REBALANCE_SESSIONS} sessions) "
          f"-> {len(symbols)} distinct symbols")
    print(f"[replay] downloading {days}d of hourly candles for {len(symbols)} symbols ...")
    fd = feedmod.ReplayFeed.from_iifl(symbols, days=days)
    have = set(fd.all_symbols())
    missing = [s for s in symbols if s not in have]
    if missing:
        print(f"[replay] WARNING: no candles for {len(missing)}/{len(symbols)} "
              f"symbols — these can never be bought: {missing[:10]}"
              + (" ..." if len(missing) > 10 else ""))
    # No seed book. It used to be built by build_target_book(acc.cash) with no
    # `asof`, which resolves to max(date) in the feature store — TODAY. A replay
    # of April 2025 was therefore seeded with the ranking as of September 2026
    # and bought those names on day one. That is lookahead, inside the very run
    # built to prove there was none. The first rebalance date supplies the first
    # book, scored as of itself.
    acc.target_book = []
    print(f"[replay] {len(fd.stamps)} hourly bars to step through\n")

    while not fd.exhausted:
        ts = fd.current_time()
        bars = fd.latest(symbols)
        if not bars:
            continue
        ts = ts.to_pydatetime()

        # Close the PREVIOUS session on the PREVIOUS session's own marks.
        # Passing this tick's bars values yesterday's book at today's opening
        # price, so daily.csv silently carries the following session's
        # overnight gap. Measured on a 165-session replay: 90% of reported
        # session closes were exactly the next day's first-tick equity, off by
        # as much as Rs.411 a day.
        roll_session(acc, ts, acc.price_map())

        # A rebalance date is one the plan resolved a book for, and adopting the
        # book and acting on it are the SAME event. Previously the book was
        # swapped every session while rotation fired monthly, so entries chased
        # a book refreshed daily while exits ran on a monthly clock — two
        # different strategies interleaved in one account.
        today = ts.date().isoformat()
        fresh = plan.get(today)
        rebalance = fresh is not None and acc.book_date != today
        if rebalance:
            acc.target_book = fresh
            acc.book_date = today
            acc.rotate_date = today
            tradable = sum(1 for c in fresh if c["symbol"] in have)
            print(f"[book] {today}: rebalance -> "
                  + ", ".join(c["symbol"] for c in fresh[:6])
                  + f"  ({tradable}/{len(fresh)} tradable)")
        tick(acc, bars, cm, ts, rebalance=rebalance)

    _summary(acc)
    _archive_replay(days, started, honest=bool(honest_from))
    if honest_from:
        from src.portfolio import construct
        construct.set_model(None)      # never leave the override in place
        print("[honest] production model restored")
    return acc


def _archive_replay(days: int, started: datetime, honest: bool = False) -> None:
    """Copy this run's ledgers into data/paper/replay/runs/ under a unique name.

    The working ledgers in data/paper/replay/ are wiped by the next `--replay`
    (it resets the sandbox), so without this every run destroys the previous
    one's trade log. The archived copies are stamped with the run's wall-clock
    start and the replay length, which is what makes two runs comparable:
    `replay_20260904-153012_596d_trades.csv` says exactly what produced it.
    """
    # "honest" in the name is load-bearing: an out-of-sample run and an
    # in-sample one are not comparable, and a folder of undated tags gives
    # no way to tell them apart six months later.
    tag = f"replay_{started:%Y%m%d-%H%M%S}_{days}d" + ("_honest" if honest else "")
    out = st.paper_dir(st.REPLAY) / "runs"
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, src in (("trades", st.trades_path(st.REPLAY)),
                      ("equity", st.equity_path(st.REPLAY)),
                      ("daily", st.daily_path(st.REPLAY)),
                      ("account", st.account_path(st.REPLAY))):
        if not src.is_file():
            continue
        dst = out / f"{tag}_{name}{src.suffix}"
        try:
            shutil.copyfile(src, dst)
            written.append(dst)
        except OSError as e:  # noqa: PERF203 — archiving must not fail the run
            print(f"[replay] could not archive {src.name}: {e}")
    if written:
        print(f"\n[replay] run archived to {out}")
        for p in written:
            print(f"    {p.name}")

    # Chart the archived copies, not the working ledgers: the next --replay
    # wipes those, and a PNG that cannot be regenerated from the CSVs beside it
    # is worthless for comparing two runs.
    try:
        from src.paper.chart import plot_equity
        plot_equity(st.REPLAY, run_tag=tag,
                    title=f"Replay {days}d  [{started:%Y-%m-%d %H:%M}]")
    except Exception as e:  # noqa: BLE001 — a chart must never fail a run
        print(f"[replay] could not draw the equity curve: {str(e)[:80]}")


def _replay_books(days: int, capital: float, train_end=None,
                  every: int = 1) -> dict[str, list[dict]]:
    """Re-rank the book as of every session in the replay window, up front.

    Done before any download so the feed can be built from the union of every
    name the strategy would actually want, rather than from day one's book.
    """
    from src.ingest import store

    try:
        con = store.connect(read_only=True)
        try:
            d = pd.to_datetime(con.execute(
                "SELECT DISTINCT date FROM features ORDER BY date").df()["date"])
        finally:
            con.close()
    except Exception as e:  # noqa: BLE001
        print(f"[replay] could not list feature dates ({str(e)[:60]}) — "
              f"falling back to the seed book only")
        return {}

    cutoff = pd.Timestamp.today().normalize() - pd.Timedelta(days=days)
    if train_end is not None:
        # Never trade a session the model was fitted on. Without this a
        # --replay window wider than the holdout would quietly begin inside the
        # training data and report the in-sample stretch as part of the result.
        if cutoff <= train_end:
            print(f"[honest] replay window starts {cutoff.date()}, inside the "
                  f"training data — trimming to sessions after {train_end.date()}")
        cutoff = max(cutoff, train_end + pd.Timedelta(days=1))
    sessions = [x for x in d if x >= cutoff]
    # Take every Nth session as a rebalance date. The first session in the
    # window is always one, so the book is live from the opening bar.
    if every > 1:
        sessions = sessions[::every]
    print(f"[replay] resolving books for {len(sessions)} rebalance dates ...")
    plan: dict[str, list[dict]] = {}
    for i, day in enumerate(sessions, 1):
        try:
            book = build_target_book(capital, asof=day.date(), allow_cache=False)
            if book:
                plan[day.date().isoformat()] = book
        except Exception:  # noqa: BLE001 — one bad date must not stop the plan
            continue
        if i % 25 == 0 or i == len(sessions):
            print(f"    [{i}/{len(sessions)}] books resolved")
    return plan


def run_live(capital: float = 100_000.0, poll_seconds: int = 30) -> None:
    """The real loop: wake at each hourly candle close during market hours."""
    st.set_namespace(st.LIVE)
    acc = Account.load(capital)

    # A replay account must never become the live account. Before namespacing
    # existed a `--replay` run overwrote data/paper/ outright, which is how a
    # first live session could open holding positions dated days earlier.
    if acc.mode and acc.mode != st.LIVE:
        raise SystemExit(
            f"data/paper/account.json was produced by a '{acc.mode}' run — refusing "
            f"to trade it live.\n"
            f"  Replays now live in {st.paper_dir(st.REPLAY)}.\n"
            f"  Start the live account clean:\n"
            f"    python -m src.orchestration.cli paper --reset")

    stale = _pre_dated_positions(acc)
    if stale:
        raise SystemExit(
            "Refusing to start: the live account holds positions entered before "
            "it ever ran a live tick — almost certainly replay residue.\n  "
            + "\n  ".join(f"{s}: entered {t}" for s, t in stale)
            + "\n  Fix with:  python -m src.orchestration.cli paper --reset")

    cm = CostModel.from_config()
    print(f"[paper] {clock.describe()}")
    print(f"[paper] account: equity Rs.{acc.equity():,.0f} "
          f"({len(acc.positions)} positions, Rs.{acc.cash:,.0f} cash) | "
          f"started from Rs.{acc.starting_capital:,.0f}")
    _print_pnl_line(acc)

    while True:
        nxt = clock.next_tick()
        wait = clock.seconds_until(nxt)
        print(f"[paper] next tick {nxt:%Y-%m-%d %H:%M} IST "
              f"(in {wait/60:.0f} min) — {clock.describe()}")
        while clock.seconds_until(nxt) > 0:
            _time.sleep(min(poll_seconds, max(clock.seconds_until(nxt), 1)))

        ts = clock.now_ist()
        if not clock.is_market_open(ts):
            continue

        symbols = sorted({*acc.positions, *[c["symbol"] for c in acc.target_book]})
        try:
            fd = feedmod.LiveFeed()
            prices_pre = acc.price_map()      # last known marks, not entry prices
            roll_session(acc, ts, prices_pre)
            refresh_book(acc, ts, prices_pre)
            symbols = sorted({*acc.positions, *[c["symbol"] for c in acc.target_book]})
            bars = fd.latest(symbols) if symbols else {}
        except feedmod.FeedError as e:
            print(f"[paper] FEED UNAVAILABLE — {e}")
            print("[paper] holding position, will retry at the next tick.")
            continue

        if bars:
            ok, why = entries_allowed()
            rebalance = due_for_rebalance(acc, ts)
            tick(acc, bars, cm, ts, allow_entries=ok, rebalance=rebalance)
            if rebalance and ok:
                # Stamped only once the rotation actually ran, so a session that
                # was paused for stale features rebalances at the next tick
                # instead of silently skipping its turn.
                acc.rotate_date = ts.date().isoformat()
                acc.save()


def _pre_dated_positions(acc: Account) -> list[tuple[str, str]]:
    """Positions that cannot have been opened by a live tick.

    Live fills are stamped with the wall clock at a candle boundary — one of
    clock.TICKS (10:15, 11:15 ... 15:30). A replay stamps fills with the BAR's
    own timestamp, and IIFL labels an hourly candle by its start, so replayed
    entries land on 09:15 and other non-boundary times. Any open position whose
    entry time is not a live boundary therefore came from a replay, and trading
    on top of it would report invented history as live results.
    """
    if not acc.positions:
        return []
    boundaries = {t.strftime("%H:%M") for t in clock.TICKS}
    out = []
    for s, p in sorted(acc.positions.items()):
        t = (p.entry_time or "")
        hhmm = t[11:16]
        if hhmm and hhmm not in boundaries:
            out.append((s, t))
    return out


def _print_pnl_line(acc: Account) -> None:
    """One-line last-known P&L, printed wherever the account is opened."""
    eq = acc.equity()
    unreal = acc.unrealised_pnl()
    total = eq - acc.starting_capital
    when = acc.last_tick or "never"
    print(f"[paper] last known P&L @ {when}: total {total:+,.0f} "
          f"(realised {acc.realised_pnl:+,.0f}, unrealised {unreal:+,.0f}) | "
          f"equity Rs.{eq:,.0f}")


def _summary(acc: Account, prices: dict | None = None) -> None:
    prices = prices or acc.price_map()
    eq = acc.equity(prices)
    ret = eq / acc.starting_capital - 1 if acc.starting_capital else 0.0
    unreal = acc.unrealised_pnl(prices)
    total_pnl = eq - acc.starting_capital
    W = 78
    print("\n" + "=" * W)
    print(f" PAPER ACCOUNT  [{acc.mode}]")
    print("=" * W)
    print(f" Started            Rs.{acc.starting_capital:,.0f}")
    print(f" Equity now         Rs.{eq:,.0f}   ({ret:+.2%})")
    print(f" Cash               Rs.{acc.cash:,.0f}")
    print(f" Open positions     {len(acc.positions)}")
    print("-" * W)
    print(f" TOTAL P&L          Rs.{total_pnl:+,.0f}   (net of all costs)")
    print(f"   realised         Rs.{acc.realised_pnl:+,.0f}")
    print(f"   unrealised       Rs.{unreal:+,.0f}   (marked at last known price)")
    print(f" Costs paid         Rs.{acc.total_costs:,.0f}")
    print(f" Fills              {acc.n_trades}")

    last = st.last_daily_row()
    if last:
        try:
            print(f" Last session       {last['session_date']}: "
                  f"Rs.{float(last['open_equity']):,.0f} -> "
                  f"Rs.{float(last['close_equity']):,.0f} "
                  f"({float(last['day_pnl']):+,.0f}, "
                  f"{float(last['day_pnl_pct']):+.2f}%)")
        except (KeyError, TypeError, ValueError):
            pass
    print(f" Last tick          {acc.last_tick or 'never'}")

    if acc.positions:
        print("-" * W)
        print(f"   {'SYMBOL':12s} {'SH':>5s} {'ENTRY':>9s} {'NOW':>9s} "
              f"{'P&L':>10s} {'%':>7s}  {'STOP':>8s}  MARKED")
        for s, p in sorted(acc.positions.items()):
            px = prices.get(s) or p.price_now
            pnl = p.unrealised(px)
            pct = (px / p.entry_price - 1) * 100 if p.entry_price else 0.0
            marked = (p.last_price_time or "—")[:16]
            print(f"   {s:12s} {p.shares:5d} {p.entry_price:9.2f} {px:9.2f} "
                  f"{pnl:+10,.0f} {pct:+6.2f}%  {p.stop_price:8.2f}  {marked}")
    print("=" * W)
    print(f" Ledgers: {st.paper_dir()}")
    print("=" * W)


def status(capital: float = 100_000.0, mode: str = st.LIVE) -> None:
    st.set_namespace(mode)
    acc = Account.load(capital)
    _summary(acc)
