# GO-LIVE CHECKLIST

Everything that must be true before real money. Grouped by what happens if you
skip it.

**A** = it will break or bleed on day one. **B** = you cannot know whether an
edge exists. **C** = it survives normal days but not bad ones.

---

## A — BLOCKERS. These break with real money.

### A1. `execute` crashes *after* sending orders to the market

`src/execution/phase7.py:106` appends `broker.place_order(...)`'s return value
into `fills`. That dict is `{order_id, symbol, status}`. Line 111 then calls
`reconcile.reconcile(orders, fills, ...)`, which merges on `["symbol", "side"]`.

`fills` has no `side` column. Verified:

```
KeyError: 'side'
```

Your orders are live in the market and the script has died. No reconciliation
report, no slippage record, no idea what filled.

**Fix**: have `place_order` return `side`, `qty`, `fill_price`, `status`, and
poll `kite.order_history(order_id)` until terminal (COMPLETE / REJECTED /
CANCELLED) before returning. Then reconcile against actual fills.

### A2. Slippage is never measured — the one thing live trading is for

`reconcile.slippage_summary` reads `slippage_bps`, computed from `fill_price`.
Nothing ever populates `fill_price`, so it is always NaN and the summary returns
`{}`. Even if A1 is fixed, the measurement silently produces nothing.

This matters more than it looks: your cost model's `slippage_min_bps = 10.0` is
a **guess**, cost drag already fails its gate at 3.65% vs 3.5%, and the order
builder deliberately concedes `LIMIT_THROUGH_PCT = 0.002` (20 bps) — twice the
modelled floor. On smallcaps at Rs.13k clips, real slippage of 30-50 bps is
ordinary. That difference alone can erase the strategy.

**Fix**: record `fill_price` per fill, write `reconciliation_<date>.csv` every
session, and feed the measured distribution back into `config/costs.yaml`.

### A3. There is no stop-loss in the market

This is the most dangerous item on the list.

`kite_client.place_gtt_stop()` exists. **`execute()` never calls it.** Grep
`phase7.py` for `gtt` — no hits.

So every stop price in `account.json` is a number the Python process checks at
hourly ticks. If the process is not running, there is **no stop at all**:

- overnight and weekends (all gap risk lives here)
- laptop closed, sleeping, rebooted
- IIFL token expired → `FeedError` → the loop holds and waits
- any unhandled exception

Your whole risk framework assumes stops exist. They do not exist where it counts.

**Fix**: place a GTT sell-stop with Zerodha immediately after every entry fill,
and cancel it on exit. A stop must live at the broker, not in your process.

### A4. Model is being served features it was never trained on

Artifact trained **2026-08-20** on **1,297,869 rows** (10-year panel). Feature
store today holds **343,868 rows** (2-year panel) where `ret_252` and
`mom_12_1` are **51.7% NaN** and `hmm_state` is 54% NaN — and those are among
the model's top gain drivers.

Every book it has produced since the truncation is ranking on inputs whose
distribution it has never seen.

**Fix**: `bulk_fetch_ohlcv.py --refresh` (10y default) → `ingest` → `features`
→ **`train`**. The retrain is not optional.

### A5. CNC cannot sell what has not settled

Indian equity delivery settles T+1. If an entry fills today and the stop
triggers today, a CNC sell of unsettled shares is not a delivery sell. The paper
simulator happily does this — it has no settlement concept.

**Fix**: block same-day exits, or model the position as unsettled for one
session. At minimum, know that intraday stop hits on day 0 are not executable
as modelled.

---

## B — VALIDATION. Without these you are guessing.

### B1. Phase 6 has never passed, and has not been re-run since the fixes

Project go/no-go is still **FAIL**. The PBO it failed on (0.94) was computed on
2 variants and was never a valid PBO. The grid fix is in, but unrun.

**Bar**: `backtest` passing on **excess-over-null**, with a real PBO < 0.5 over
>= 8 variants, on the full 10-year panel.

### B2. The universe is survivorship-biased — the null is 0.84

A **random** basket from this universe scores Sharpe 0.84. It should score ~0.
Everything above that is what the universe pays you for being a list of names
that survived to today. It will not repeat on names not yet selected for
surviving.

This is the single highest-value remaining work and it is not a code fix — it
needs historical constituent lists to rebuild the universe point-in-time. Until
then every backtest figure is an upper bound.

### B3. Results still land in the implausible band

Latest replay: 84 sessions, mean +0.628%/day, 70% winning days, naive
annualised Sharpe **6.87**. Spec 0.3 says treat anything above Sharpe 2 as a bug
report. 56 of 84 sessions had zero trades and the book still climbed — that is
the shape of a rising sample, not ranking skill.

**Bar**: net excess Sharpe in the **0.6-1.1** band. Anything higher means keep
looking for the bug.

### B4. The bug discovery rate has not flattened

Found in this layer alone, recently: replay contaminating the live ledger;
positions marked at entry price; replay tradable universe limited to 8 seed
names; session closes marked at the next day's open; a pre-open 08:15 bar being
traded; and A1-A3 above. Every one made results look *better and calmer*.

**Bar**: two consecutive weeks of use without finding a new correctness bug.

---

## C — OPERATIONAL SAFETY

### C1. `place_order` logs "placed" before the API call

`kite_client.py` writes the `placed` log line, *then* calls
`self.kite.place_order(...)`. An API failure leaves a log saying an order was
placed when none was. Move the log after the ack, and log failures explicitly.

### C2. Daily order cap uses substring matching

`_orders_today()` counts lines where `today in line and '"placed"' in line` — a
raw substring scan of the whole JSON line. Any field containing today's date
inflates the count. Parse the JSON and compare fields.

### C3. No funds check before placing

`broker.funds()` exists and is never called in the order path. A rejected order
for insufficient margin is discovered only after sending.

### C4. Kite access token is manual and expires daily

`KITE_ACCESS_TOKEN` needs a browser login every day. If it expires mid-session
you cannot place **exits**. Automate the TOTP login flow, or verify the token is
valid before the session and refuse to run without it.

### C5. No market-hours guard on `execute`

Nothing checks `clock.is_market_open()` before sending. An order placed
post-close behaves differently (AMO) than intended.

### C6. Kill switch is not tested

`killswitch.engage()` writes a `KILL` file that `KiteBroker.__init__` and
`_preflight` check. The mechanism looks right, but you have never fired it in
anger. Test it before it matters.

### C7. `unrealised` is gross of entry costs

`Position.unrealised()` returns `shares * (price - entry_price)` and ignores
`cost_paid`, which already left cash. That is why `realised + unrealised`
disagrees with `TOTAL` by ~Rs.286 on a 10-name book. Cosmetic, but it makes
per-position P&L read optimistic.

---

## THE MINIMUM BAR

Do not send a rupee until **all** of these hold:

1. A1-A5 fixed, with A3 (broker-side GTT stops) verified by placing and
   cancelling a real GTT
2. Full 10-year panel, **retrained model**
3. Phase 6 passing on excess-over-null with a valid PBO
4. **Three months** of live paper where *measured* slippage sits inside the
   modelled assumption
5. Two weeks with no new correctness bug
6. Kill switch fired and verified once, deliberately

Then start at **Rs.10,000-15,000** — not Rs.1 lakh — with the most liquid names
only, `MAX_ORDER_VALUE_INR` low, and every fill reconciled by hand against the
model for the first month. Treat any profit in that window as noise; you are
buying a slippage measurement, not returns.

---

## ORDER OF WORK

```
1. bulk_fetch --refresh -> ingest -> features -> train      (A4)
2. backtest, read excess-over-null and PBO                  (B1)
3. fix place_order return + status polling                  (A1, A2)
4. wire GTT stops into execute                              (A3)
5. C1-C5 hardening
6. paper trade 3 months, measure slippage                   (B4)
7. re-read this file
```

Not investment advice. An engineering checklist.
