# NSE Equities CNC — A Production Trading System That Has Not Passed Its Own Gate

A full retail-equity trading stack for NSE delivery (CNC): DuckDB/Parquet feature
store, FinBERT news pipeline, LightGBM with Optuna and combinatorially-purged CV,
HRP/mean-variance optimiser, event-driven backtest with deflated Sharpe and PBO,
approval-gated execution, kill switch, paper broker and scheduled tasks.

**It is not deployable, and this repository says so in detail.** Project go/no-go
is still **FAIL**, and five A-grade blockers are open.

The engineering is the deliverable. The signal is not.

[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Status](https://img.shields.io/badge/go%2Fno--go-FAIL-critical.svg)](#the-go-live-checklist)
[![Blockers](https://img.shields.io/badge/A--grade%20blockers-5%20open-critical.svg)](#a--blockers-these-break-with-real-money)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## Why the result is not believable, by its own analysis

The backtest looks excellent. That is the problem.

> Latest replay: 84 sessions, mean **+0.628%/day**, 70% winning days, naive
> annualised Sharpe **6.87**. The project's own specification says treat anything
> above Sharpe 2 as a bug report.
>
> **56 of those 84 sessions placed zero trades and the book still climbed.** That
> is the shape of a rising sample, not ranking skill.

And the null is not zero:

> A **random** basket drawn from this universe scores **Sharpe 0.84**. It should
> score ≈0. Everything above that is what the universe pays you for being a list
> of names that survived to today.

Until the universe is rebuilt point-in-time from historical constituent lists,
**every backtest figure in this repository is an upper bound.** That is identified
as the single highest-value remaining work — and it is not a code fix.

### The bug-discovery rate has not flattened

Found recently, in the execution layer alone: replay contaminating the live ledger;
positions marked at entry price; the replay universe silently limited to 8 seed
names; session closes marked at the *next day's* open; a pre-open 08:15 bar being
traded.

> **Every one of them made the results look better and calmer.**

The stated bar for proceeding is two consecutive weeks of use without finding a new
correctness bug. That bar has not been met.

---

## The go-live checklist

[`docs/GO_LIVE_CHECKLIST.md`](docs/GO_LIVE_CHECKLIST.md) is the document to read
first. Items are graded by what happens if you skip them — **A**: breaks or bleeds
on day one. **B**: you cannot know whether an edge exists. **C**: survives normal
days but not bad ones.

### A — blockers. These break with real money.

| # | Blocker | Consequence |
|---|---|---|
| **A1** | `execute` crashes *after* sending orders | `KeyError: 'side'` — orders are live in the market and the script has died. No reconciliation, no slippage record, no idea what filled |
| **A2** | Slippage is never measured | `fill_price` is never populated, so the summary silently returns `{}` — and measuring slippage is the entire point of trading live |
| **A3** | **There is no stop-loss in the market** | `place_gtt_stop()` exists and `execute()` never calls it. Every stop is a number a Python process checks hourly — so there is no stop overnight, at weekends, on a closed laptop, or after any unhandled exception |
| **A4** | The model is served features it never saw | Trained on **1,297,869 rows**; the store now holds **343,868**, where `ret_252` and `mom_12_1` are **51.7% NaN** and `hmm_state` is 54% NaN — all top gain drivers |
| **A5** | CNC cannot sell unsettled shares | Indian delivery settles T+1. The paper simulator has no settlement concept and will happily sell same-day |

A3 is flagged by the project as the most dangerous item on the list, and the
reasoning generalises well beyond this repository:

> A stop must live at the broker, not in your process.

A2 compounds it. The cost model assumes a `slippage_min_bps` floor of **10 bps**,
cost drag already fails its gate at **3.65% against a 3.50% bar**, and the order
builder deliberately concedes **20 bps** of limit-through — twice the modelled
floor. On smallcaps at ₹13k clips, 30–50 bps is ordinary. That gap alone can erase
the strategy, and nothing currently measures it.

### B — validation

- **B1** — Phase 6 go/no-go has never passed. The PBO it failed on (0.94) was
  computed over **2 variants** and was therefore never a valid PBO. The grid fix is
  in and unrun.
- **B2** — the survivorship null of 0.84, above.
- **B3** — results land in the implausible band. **The stated target is a net
  excess Sharpe of 0.6–1.1**; anything higher means keep looking for the bug.
- **B4** — bug discovery rate, above.

### C — operational safety

Seven items, including: `place_order` writes its "placed" log line *before* the API
call, so a failure leaves a log claiming an order exists; the daily order cap
counts raw substring matches on a JSON line; `broker.funds()` exists and is never
called before placing; the Kite access token needs a manual browser login daily and
**if it expires mid-session you cannot place exits**; and the kill switch has never
been fired in anger.

### The minimum bar

> Start at **₹10,000–15,000** — not ₹1 lakh — with the most liquid names only, and
> every fill reconciled by hand against the model for the first month. **Treat any
> profit in that window as noise; you are buying a slippage measurement, not
> returns.**

---

## What is actually built

| Layer | Implementation |
|---|---|
| Ingestion | `bulk_fetch_ohlcv.py`, `iifl_fetch_ohlcv.py`, `screener_scraper.py`, DuckDB + Parquet store |
| News | FinBERT sentiment pipeline (`src/news/`) |
| Features | Point-in-time feature store, momentum/volatility/liquidity/HMM regime |
| Models | LightGBM + Optuna, **combinatorially purged cross-validation** |
| Portfolio | HRP and mean-variance optimisers (`src/portfolio/`) |
| Backtest | Event-driven, with **deflated Sharpe and PBO** (`src/backtest/`) |
| Execution | Approval gates, kill switch, GTT support, paper broker (`src/execution/`, `src/paper/`) |
| Orchestration | Phase runner, Windows scheduled tasks (`src/orchestration/`) |
| Tests | pytest suite |

The validation machinery — purged CV, deflated Sharpe, PBO, excess-over-null — is
genuinely production-grade. It is also what produced the FAIL verdict, which is
exactly what it is for.

---

## The experiments folder

[`experiments/`](experiments/) holds work that deliberately does **not** touch the
live strategy, and reaches a familiar conclusion.

**Momentum downside-risk forecasting** ([`MOMENTUM_RISK.md`](experiments/MOMENTUM_RISK.md)):
random forest, histogram gradient boosting and a 3-seed LSTM forecast the worst
future 21-session loss, and exposure is scaled by the forecast. Models train
through 2021 and stay frozen for 2023–2026.

> Both tree models reduce drawdowns but have **lower CAGR/drawdown ratios than
> plain momentum**. The LSTM **fails to reduce the maximum drawdown at all**. And
> the **fixed 50%-exposure control has a slightly higher ratio than every tested
> model.**

A constant that ignores the data beat three models that used it. The note also
states plainly that less exposure alone reduces losses and that this *does not
prove predictive skill* — the control exists precisely to separate those.

The reproduction discipline is worth noting: the prior momentum equity curve was
**reproduced to within one paisa**, all cash balances reconcile against saved fill
ledgers, and all training labels end before 2022.

---

## Run

```bash
git clone https://github.com/masa12012004/indian-equities-cnc-research.git
cd indian-equities-cnc-research
pip install -r requirements.txt
cp .env.example .env     # broker credentials — .env is gitignored, never commit it
```

The order of work from the checklist, which is also the order to run things in:

```
1. bulk_fetch --refresh -> ingest -> features -> train      fixes A4
2. backtest, read excess-over-null and PBO                  B1
3. fix place_order return + status polling                  A1, A2
4. wire GTT stops into execute                              A3
5. C1-C5 hardening
6. paper trade 3 months, measure slippage                   B4
7. re-read the checklist
```

[`docs/RUNBOOK.md`](docs/RUNBOOK.md) has the day-to-day commands.
[`docs/THE_STORY.md`](docs/THE_STORY.md) is the narrative account of how the system
was built and what went wrong along the way.

**Nothing in this repository should be pointed at a funded account.** Market data,
the DuckDB store, broker sessions and tokens are all gitignored and none are
published here.

---

## What this repository is for

Read as a trading strategy, this is a failure. Read as an engineering artefact, it
is the most complete thing in this author's portfolio — and the validation layer
that condemned it is directly reusable.

If another strategy in the portfolio ever needs production execution on Zerodha
with approval gates, a kill switch, a cost model and reconciliation, **that code is
already written and tested here.** The honest recommendation the project makes about
itself is to harvest the execution layer and not fund the signal.

### What I would check first, as a reviewer

**(a)** A3 — whether broker-side GTT stops have been wired in and verified by
placing and cancelling a real one, because everything else is secondary to a risk
framework whose stops do not exist where it counts. **(b)** Whether the Sharpe
falls into the 0.6–1.1 target band once the universe is rebuilt point-in-time; if
it does not, the remaining gap is still survivorship. **(c)** Whether B4's bug rate
has flattened — the list of recently-found bugs that all flattered the results is
the strongest available evidence that more remain.

---

## Repository layout

```
.
├── src/
│   ├── ingest/ features/ models/        data pipeline and LightGBM + Optuna
│   ├── news/                            FinBERT sentiment
│   ├── portfolio/                       HRP and mean-variance optimisers
│   ├── backtest/                        event-driven, deflated Sharpe, PBO
│   ├── execution/ paper/                approval gates, kill switch, paper broker
│   └── orchestration/                   phase runner
├── docs/
│   ├── GO_LIVE_CHECKLIST.md             ← read this first
│   ├── RUNBOOK.md                       day-to-day operation
│   └── THE_STORY.md                     how it was built, and what broke
├── experiments/                         downside-risk forecasting (control wins)
├── config/                              costs, universe, model parameters
└── tests/                               pytest suite
```

## License

MIT — see [LICENSE](LICENSE).

**Not investment advice, and explicitly not a deployable system.** The project's
own go/no-go verdict is FAIL with five open A-grade blockers, including the absence
of broker-side stop-losses.
