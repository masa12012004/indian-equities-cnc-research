# The Story of This Trading System
### How five screens, a model, and a disciplined portfolio try to beat the Indian equity market — explained from scratch

_Generated 2026-10-08 · Audience: a reader who has never traded and wants to understand what this project actually does_

---

## Part 1 — What problem are we solving?

Imagine you have ₹1,00,000 sitting in a Zerodha account and you want to grow it by holding Indian stocks for a few days to a few weeks at a time — not day-trading, not forever. The NSE lists roughly 2,000 stocks. On any given morning, which 8 to 12 should you own? And how much of each?

If you flip a coin, you lose. If you listen to TV, you lose slowly. If you buy whatever is trending on Twitter, you lose fast. The only honest way is to build a **repeatable rule** — one that was decided before the market opened, that doesn't change its mind when the screen turns red, and that you can measure years after the fact to see whether the rule actually worked or you just got lucky.

That is what this project is. It is a quantitative swing-trading system for Indian equities. It never trades on its own — every order is staged in a file, a human reads it, and a human types a confirmation phrase to send it. But the thinking — which stocks, how many shares, where the stop goes — is done by code.

---

## Part 2 — The five screens (where ideas come from)

A screen is a filter. You dump 2,000 stocks in the top, and a handful of names fall out the bottom that pass every rule. We don't use one screen; we use **five**, because no single idea works in every market. Each screen is a different *bet about why a stock might go up next*.

### S1 — Core Momentum (30% of capital)
> _"Stocks that have been going up for a year, and are not yet exhausted, tend to keep going up for a few more weeks."_

This is the oldest, most robust effect in finance — momentum. The screen asks: has the stock returned more than +25% over the last year? More than +15% over six months? Is price above the 200-day moving average? Is the 50-day MA above the 200-day MA? Is RSI(14) between 50 and 78 — strong, but not yet frothy? If all yes, keep the name.

This sleeve is **honestly backtestable from OHLCV alone** — meaning we can reconstruct exactly what the screen would have said on any date in history using only prices. That matters more than you'd think (see Part 7).

### S2 — Quality Pullback (25%)
> _"A good company having a bad week is a gift. Buy it while it's cheap, not after it bounces."_

The filter looks for ROCE ≥ 15%, ROE ≥ 15%, debt/equity ≤ 0.5, interest coverage ≥ 5× — these are the markers of a **genuinely good business**. Then it waits for that business to have a bad month: 1-month return ≤ 0, RSI between 28 and 50 (oversold, but not falling off a cliff). Price must still be above the 200-DMA — we buy quality on sale, not quality in free-fall.

### S3 — Earnings Momentum / PEAD (20%)
> _"After a company surprises on earnings, its stock keeps drifting up for weeks. The market is slow."_

Academics call this Post-Earnings Announcement Drift. We hunt for stocks where net income grew ≥20% YoY and ≥10% QoQ, revenue grew ≥12% YoY, operating margins expanded, and price has started to break out (above 50-DMA, 1-month return positive). The thesis: analysts and index trackers take weeks to re-rate a name after a good quarter, and that is the window we're trading in.

### S4 — Low-Volatility Defensive (15%)
> _"Boring, high-ROE businesses that pay dividends — the ballast of the portfolio."_

Market cap ≥ ₹10,000 Cr, beta ≤ 0.9, volatility in the bottom 30% of the universe, ROE ≥ 12%, debt/equity ≤ 0.3, dividend yield ≥ 1%, 5-year revenue CAGR ≥ 8%. This is Nestlé-and-HUL territory. It won't make you rich, but when the momentum sleeve catches fire in a correction, this one keeps bleeding slowly instead of catastrophically.

### S5 — Value / Turnaround (10%, hard cap of 2 names)
> _"A beaten-down company whose promoter is buying and whose numbers just inflected — the catalyst is already here."_

EV/EBITDA ≤ 12, P/B ≤ 2.5, P/E 0–22, earnings growth ≥ 40% YoY, D/E ≤ 1.0, promoter holding ≥ 45% (and not falling), promoter pledge ≤ 5%, 3-month return positive (someone else has noticed), price above 100-DMA. This is the smallest sleeve on purpose — turnarounds that fail, fail hard.

### How the screens are implemented
In production, the universe is scraped from **Tickertape** (see `tickertape.py`, `screener_scraper.py`) — Tickertape exposes exactly these filter fields, so each sleeve is one `screener_queries.yaml` block that becomes a URL that returns a CSV of names. For sleeves S1 and S4 we also recompute the filter conditions in-house from OHLCV so that history is honest. S2/S3/S5 depend on fundamentals we don't have point-in-time, so they're treated as a *universe mask* and every number from them carries the label **"universe-biased — upper bound"**. Honesty about this is the whole reason the backtest number later in the story means anything.

---

## Part 3 — Turning screens into features

A screen gives you a *list*. A model needs *numbers*. So Phase 2 of the pipeline takes every stock, every day, and computes **67 features** — things like:

- 12-1 month momentum (classical: last year's return excluding the last month)
- Distance from 52-week high
- Realised volatility over 21 / 63 days
- Amihud illiquidity (price impact per rupee traded)
- Market breadth: % of stocks above their 200-DMA
- Market trend over 63 days
- An HMM (Hidden Markov Model) regime probability — is the market in a calm state, a nervous state, or a crisis state?
- Dispersion, turnover z-scores, sector dummies, and so on

Each row is a `(symbol, date)` snapshot, carefully constructed so that **nothing from the future leaks in**. Then every row is labelled using the **triple-barrier method**: starting from today's close, if the stock hits a +X% barrier within N days, label = win; if it hits −Y%, label = loss; if time runs out, label = neutral.

That labelled table is now a supervised-learning dataset. 1.3 million rows. 67 columns of features. One target column.

---

## Part 4 — The model (Phase 4)

We feed the dataset into **LightGBM** — a gradient-boosted decision-tree model. Why trees? Because stock features interact non-linearly (momentum means something very different in a high-vol regime than a low-vol one), and trees handle that natively. Why gradient boosting? Because it's the single most reliable supervised method on tabular financial data in 2026, and it runs on a CPU.

The model is trained with:
- **CPCV** (Combinatorial Purged Cross-Validation) — the finance-industry answer to "k-fold cross-validation leaks future information when samples overlap". We purge and embargo around each test window.
- **Optuna** for hyperparameter search (15 trials).
- **Isotonic calibration** on the output probabilities, so when the model says "P(up) = 0.42", that bucket of predictions really did go up 42% of the time historically.

Out-of-sample results from Phase 4:

| metric | value |
|---|---|
| rank-IC | **0.0559** (t = 35.9 across 2,436 trading days) |
| Precision at top decile | 56.1% |
| Hit rate | 67.6% |
| Brier (calibrated) | 0.2106 |

Translation: the model's ranking of stocks is correlated with their actual next-period return at about rank-IC = 0.056. In equity-long-short land, anything above 0.015 is interesting; 0.05+ is strong (but, caveat, in-universe — see Part 7).

The features the model leans on most are *market-state* features: `breadth_above_200`, `mkt_vol_21`, `mkt_trend_63`, the HMM state probability. The model has learned that **when the market is unhealthy, don't trust any individual stock's signal.** That is economically sensible — a bull-market momentum model being skeptical in a crash is the behavior we want.

---

## Part 5 — Building the portfolio (Phase 5)

Now we have, for every stock in the five-screen universe on today's date, a calibrated P(up). We need to translate that into actual positions. This is the portfolio-construction phase, and it is where most retail "quant" projects quietly do the wrong thing. We do it like this:

1. **Rank** the universe by expected return (model-score + sleeve prior).
2. **Covariance** of returns over 252 days, denoised with Ledoit-Wolf shrinkage + Random Matrix Theory truncation. (Raw sample covariance on 500 stocks with 252 observations is garbage; you need shrinkage.)
3. **Mean-variance optimisation** under hard constraints:
   - 8 to 12 names total
   - Each position 5%–15% of capital
   - Sleeve budgets 30/25/20/15/10 (± 10%)
   - Correlation cap: drop the weaker of any pair > 0.85 correlated
   - **Regime-aware cash floor**: HMM worst state → 30% cash forced, mid state → 10%, high market vol → ≥20%
   - Vol-target to 14% ex-ante annualised
   - Fractional Kelly capped at 0.25× (we never bet the full Kelly fraction)
4. **Stop-losses**: for every chosen name, stop = tighter of (2 × ATR(14)) or (−12% from entry). These are converted to GTT orders when live.

A sample dry-run portfolio from 2026-08-27 (the actual output from `rebalance`):

| symbol | sleeves | shares | value ₹ | weight | P(up) | stop |
|---|---|---|---|---|---|---|
| PAISALO | S1 | 158 | 10,768 | 10.8% | 0.44 | 64.06 |
| HESTERBIO | S1 | 3 | 6,900 | 6.9% | 0.41 | 2162.00 |
| UJJIVANSFB | S1 | 158 | 10,820 | 10.8% | 0.41 | 64.37 |
| PETRONET | S2,S4,S5 | 24 | 6,983 | 7.0% | 0.42 | 273.49 |
| UTSSAV | S3 | 24 | 10,682 | 10.7% | 0.47 | 418.39 |
| ARIHANT | S3 | 11 | 10,725 | 10.7% | 0.42 | 916.50 |
| UNITDSPR | S4 | 7 | 10,654 | 10.7% | 0.42 | 1430.68 |
| MAHSEAMLES | S5 | 7 | 4,484 | 4.5% | 0.40 | 602.07 |

8 names, ₹72,015 invested, ₹27,985 kept in cash — the regime cash floor was active that day. Expected round-trip cost ₹283 (0.39% of invested).

PETRONET sitting in S2 ∩ S4 ∩ S5 is not a bug — it's a feature. A name that passes three independent screens is, in effect, three independent researchers agreeing. The construction keeps it once but tags all memberships.

---

## Part 6 — The gate: did any of this work? (Phase 6 backtest)

Every design choice above is a hypothesis. The only honest test is to **walk the clock forward**: starting in 2017, pretend we had no information past that date, run the full pipeline (screens, features, model trained only on data available at that moment, portfolio optimised with only that information, orders executed at the next day's open, costs charged for every trade), and record the equity curve month by month until the end of 2026.

That is Phase 6. It is the project's **go / no-go gate**. Here is what it printed:

### Headline (NET of modelled costs, 109 months)

| metric | value |
|---|---|
| CAGR | 51.01% |
| Volatility | 19.82% |
| **Sharpe** | **2.21** |
| Sortino | 5.25 |
| **Max drawdown** | **−18.6%** |
| Calmar | 2.74 |
| Monthly win rate | 70.6% |
| Profit factor | 5.91 |
| Cost drag | 3.70% p.a. |

Alpha versus an equal-weight universe benchmark (Newey-West corrected): **+2.77%/month, t = 6.06, beta = 0.43**.

### The gate verdict: **FAIL**

Yes — fail. And this is the most important part of the story, because it is where the project earns the right to be taken seriously.

The gate has 11 checks. Nine passed. Two failed:

| check | result | reason |
|---|---|---|
| Excess Sharpe ≤ 1.2 plausibility | ❌ | +1.40 — above 1.2 means data leakage, not skill |
| Cost drag < 3.5%/yr | ❌ | 3.70% — turnover too high |

Here is what the "excess Sharpe" number means. A random basket drawn from today's five-screen universe earns a Sharpe of **0.81** — just from survivorship. The stocks that survived to be in today's screens are the ones that didn't go bankrupt in 2018 or 2020; of course a random pick from them looks good. The *model's own* contribution is **Raw Sharpe (2.21) − Null Sharpe (0.81) = 1.40 excess**.

A realistic retail swing system targets Sharpe 0.6–1.1 and CAGR 12–25% (spec section 0.3). An excess Sharpe of 1.40 is **too good**. The system is telling itself: _"you have a leak somewhere you haven't found; a backtest Sharpe above ~2 should be treated as a bug report, not a result."_

The known leaks:
- **Survivorship bias** — the universe is today's survivors; delisted stocks aren't in the data.
- **Point-in-time fundamentals** — sleeves S2/S3/S5 use today's fundamentals to decide 2018's portfolio, which is cheating.
- **Modelled costs** — not measured. Real slippage will only be known after live fills.

Still: nine of eleven checks pass. The alpha-t-stat of 6.06 against an equal-weight universe is strong. The 2018–19 midcap crash was flat (-2.5% CAGR, drawdown -18.6%) rather than catastrophic — that is the Low-Vol sleeve and the HMM cash floor doing their jobs. The 2020 melt-up (+136% CAGR, Sharpe 4.20) is embarrassingly good but almost everything was. 2025–26 recent regime: 53% CAGR, Sharpe 2.80, max DD -2.5%.

### Regime slices

| regime | months | CAGR | Sharpe | max DD |
|---|---|---|---|---|
| 2018-19 midcap crash | 24 | -2.54% | -0.12 | -18.6% |
| Mar-2020 crash | 4 | 10.66% | 0.44 | -11.2% |
| 2020-21 melt-up | 20 | 136.48% | 4.20 | -5.4% |
| 2022 rate shock | 12 | 36.03% | 2.06 | -8.1% |
| 2023-24 bull | 24 | 69.43% | 2.89 | -4.1% |
| 2025-26 recent | 20 | 53.41% | 2.80 | -2.5% |

### Overfitting checks (the point of this phase)

- **Deflated Sharpe Ratio** (correcting for 15 Optuna trials): 1.000 vs 0.95 threshold ✅
- **PBO** (Probability of Backtest Overfitting, CSCV, 12 variants × 109 months): **0.37** vs 0.5 threshold ✅
- **Random-selection null** over 200 runs: our Sharpe 2.21 beats null 95th-pct of 1.06 ✅
- **Block bootstrap Sharpe**: p5 1.73 / p50 2.26 / p95 2.84; P(Sharpe > 0) = 100% ✅

So the model is not merely overfit — but the universe is too flattering. That is why the live-paper trading mode exists (`python -m src.orchestration.cli paper`): ₹1,00,000 of fake money, real prices, real costs, running through market hours and marking to market each hour. That is the number we're actually going to believe.

---

## Part 7 — The ideas, in one page

The whole system can be collapsed to five sentences:

1. **No single alpha works in every regime**, so run five that stress different ideas (momentum, mean-reversion, PEAD, low-vol, value) and let a budget decide how much capital each gets.
2. **The screens are the universe, not the signal**. A model ranks within the screens; the screens prevent us from betting on junk.
3. **The portfolio is a constrained optimisation, not a sum of signals** — correlation caps, sleeve budgets, vol targeting, regime-aware cash floors, and stops all exist because position sizing is where retail quants go to die.
4. **Every number is net of modelled costs and benchmarked against a random pick from the same universe.** If you can't beat a random basket of your own universe, you don't have a strategy; you have a universe bet wearing a model.
5. **No order is sent without a human typing a token.** The strategy is in code; the trigger is a person. Scheduled jobs can prepare orders, but only a terminal with a human in it can transmit them.

---

## Part 8 — The honest ending

The backtest Sharpe is 2.21. Nobody who has traded Indian equities for ten years believes a retail swing strategy actually earns Sharpe 2.21 — the system itself prints a FAIL on exactly that basis. The real deliverable of this project is not the Sharpe number. It is:

- a working data pipeline from IIFL → DuckDB → features → model → portfolio → order file, with a corp-actions quality check at every seam;
- five economically coherent screens, labelled by whether they're honestly backtestable or universe-biased;
- a calibrated model with cross-validated out-of-sample rank-IC of 0.056;
- a portfolio constructor that respects risk constraints and regime state;
- a backtest harness that reports the number *and the null* and refuses to pass itself when the result looks too good;
- an execution layer that cannot send an order without a human.

The point of the whole thing is to make the step from "I have an opinion" to "I bought these eight stocks at these sizes with these stops" **boring, repeatable, and auditable**. If the live paper account grows from ₹1,00,000 to ₹1,15,000 over six months with a max drawdown under 10%, that is a Sharpe closer to 1.0, which is the number the spec said to expect, and that is the quiet, honest version of success this project is actually aiming at.

The flashy number is 51% CAGR. The number that matters is: _we built the thing that will tell us the truth._

---

_This document was generated from the repository's own artifacts: [README.md](README.md), [config/screens.yaml](config/screens.yaml), [data/reports/phase_4_report.md](data/reports/phase_4_report.md), [data/reports/phase_5_report.md](data/reports/phase_5_report.md), [data/reports/phase_6_report.md](data/reports/phase_6_report.md). Not investment advice. This is an engineering artifact._
