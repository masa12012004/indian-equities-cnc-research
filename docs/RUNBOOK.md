# RUNBOOK — Indian Equity Swing System

Everything you need to type, in order, plus what each gate actually means.

---

## 0. One-time, after pulling these changes

```powershell
Set-Location indian-equities-cnc-research
.venv\Scripts\Activate.ps1
python -m src.orchestration.cli doctor
```

---

## 1. REBUILD FULL HISTORY — do this once, now

The panel is currently **2 years deep (497 bars/symbol)**. It used to be ~10.
A `bulk_fetch_ohlcv.py --years 2 --refresh` overwrote every CSV with a 2-year
window, which silently truncated the project:

| | before | after the 2-year refetch |
|---|---|---|
| feature rows | 1,297,869 | 343,868 |
| backtest months | 109 | ~24 |
| `ret_252` / `mom_12_1` NaN rate | small | **51.7%** |
| `hmm_state` NaN rate | small | **54.0%** |
| top-20 median \|IC\| | passed the gate | **0.0191 (FAIL)** |

`ret_252` needs 252 bars of warm-up. On a 497-bar panel it is undefined for
half the rows. The Phase 2 IC failure is mostly this, not a signal problem.
The fetcher's default is now `--years 10`.

```powershell
python iifl_fetch_ohlcv.py --symbol RELIANCE --login
python bulk_fetch_ohlcv.py --refresh            # 10y default, 30-45 min
```

Verify before moving on — you want ~2,400+ bars/symbol:

```powershell
python -m src.orchestration.cli ingest
Select-String -Path data\reports\phase_1_report.md -Pattern "History"
```

---

## 2. DAILY — fast incremental update

`--refresh` re-downloads everything. `--since-last` fetches only each symbol's
missing tail and appends it, de-duplicating on date (a revised current-session
bar overwrites the stale one).

```powershell
python iifl_fetch_ohlcv.py --symbol RELIANCE --login   # token expires daily
python bulk_fetch_ohlcv.py --since-last                # ~2-4 min, not 40
python -m src.orchestration.cli ingest
python -m src.orchestration.cli features
```

---

## 3. FULL PIPELINE — run one at a time (8 GB RAM)

```powershell
python -m src.orchestration.cli ingest       # Phase 1   ~1 min
python -m src.orchestration.cli features     # Phase 2   ~7 min
python -m src.orchestration.cli train        # Phase 4   ~18 min
python -m src.orchestration.cli backtest     # Phase 6   ~25 min  GO/NO-GO
python -m src.orchestration.cli splits       # Phase 9   ~2 min
python -m src.orchestration.cli rebalance    # Phase 5/7 ~1 min
python -m src.orchestration.cli monitor      # Phase 8   ~1 min
python -m src.orchestration.cli audit
```

`news` is independent of `features` — run it any time, but never alongside
another heavy phase (FinBERT holds 1-2 GB).

Chained, stopping on the first failure:

```powershell
foreach ($s in 'ingest','features','train','backtest','splits','rebalance','monitor') {
    Write-Host "`n=== $s ===" -ForegroundColor Cyan
    python -m src.orchestration.cli $s
    if ($LASTEXITCODE -ne 0) { Write-Error "Stage '$s' failed"; break }
}
```

---

## 4. PAPER TRADING

Live paper — real prices, real costs, fake money. Never touches a broker.

```powershell
python -m src.orchestration.cli paper                  # blocks all session
python -m src.orchestration.cli paper --status         # from another window
```

Sandbox replay, which now writes to `data\paper\replay\` and cannot touch the
live ledger:

```powershell
python -m src.orchestration.cli paper --replay 10
python -m src.orchestration.cli paper --status --of replay
python -m src.orchestration.cli paper --reset  --of replay
```

Start times: steps in §2 take ~10 min, so begin around **08:45 IST** to be
ticking by 09:15. Do not run `features` while `paper` is live — the store is
single-writer DuckDB.

Entries pause automatically when the feature store is more than 4 days stale.
Exits (stops and targets) always run. That asymmetry is deliberate.

---

## 5. HOW TO READ THE GATES

### Phase 1 — reconciliation is now a RETURN test

Our series is split-adjusted; Yahoo's `auto_adjust` close is split **and
dividend** adjusted. That difference is a constant multiplicative rescale, so it
moves price levels and leaves returns alone. The old gate compared levels and
failed the project for a documented modelling choice — GAIL 7.09%, GULFOILLUB
3.94%, UNIPARTS 2.46%, INGERRAND 2.45%, all dividend payers, all with ours >
Yahoo, which is exactly what dividend-unadjusted vs adjusted predicts.

The gate now compares **daily returns** (adjustment-invariant) and reports the
level ratio as a diagnostic:

| ratio behaviour | meaning |
|---|---|
| ~1.00 flat | same convention, all good |
| drifts slowly above 1 | dividend adjustment — expected |
| clean 2.00x or 0.50x | **split convention mismatch — investigate** |

IRISDOREME showed ours 24.42 vs Yahoo 48.83 — exactly 2.00x. That is a real
split-adjustment discrepancy and it was previously buried among the dividend
noise. Check it.

### Phase 6 — the gate now measures the model, not the universe

A **random** 10-name basket drawn from this universe scores Sharpe **0.84**.
A random basket should score ~0. That 0.84 is what the universe pays you for
being a list of names that survived to today; it will not repeat on names not
yet selected for surviving. So raw Sharpe 2.34 grades the universe.

The gate now measures **excess over the null** and its z-score against the
null's own spread. The old gate said this in prose and then gated on raw Sharpe.

**PBO was broken.** CSCV was run on 2 variants. With N variants the OOS
percentile rank takes only N values, and the test counts rank <= 0.5 as
overfit — at N=2 the ranks are exactly {0.5, 1.0}, so every split where the
in-sample winner is not also the out-of-sample winner scores as overfit. PBO
degenerated into "how often do these two curves swap order", which is near 1 for
any two correlated strategies. **PBO=0.94 was never a PBO**, and the project
failed its go/no-go on it.

Phase 6 now sweeps a 10-config grid (weighting method x book size x stops) and
`pbo_cscv` returns NaN below 8 variants rather than a confident wrong answer.
Verified on synthetic data: shared-real-edge grid -> 0.30, pure-noise grid ->
0.84.

### Phase 9 — the retention claim had no error bars

"Validation retains 103% of the training Sharpe (2.25 vs 2.18)" was computed
over **12 monthly observations**. Lo (2002) standard errors:

| segment | months | Sharpe |
|---|---|---|
| train | 49 | 2.18 ± 0.92 |
| test | 48 | 1.04 ± 0.63 |
| validation | 12 | 2.25 ± **1.96** |

The train-to-validation difference is **0.03 standard errors**. That is noise,
not evidence. **TEST (48 months, Sharpe 1.04) is the segment that carries
information** — and against a universe null of 0.84, the model's genuine excess
in the test era is roughly 0.2 Sharpe.

---

## 6. WHAT WOULD MAKE THIS DEPLOYABLE

Not deployable today, and none of the fixes above change that — they make the
measurement honest, which is the prerequisite for knowing whether it ever will
be. In priority order:

1. **Point-in-time universe.** This is the whole ballgame. Until the universe is
   reconstructed from historical constituent lists rather than today's screen
   survivors, the null stays near 0.84 and every backtest figure is an upper
   bound. Everything else is second order.
2. **Rerun on 10 years** and read the new excess-over-null and the real PBO.
3. **Prune features.** 67 features collapse to 25 correlation clusters. Keeping
   six momentum variants does not add breadth, it adds selection freedom — which
   is what PBO punishes. Keep one representative per cluster.
4. **Cut cost drag** below 3.5%/yr (currently 3.65%) by lengthening the holding
   period or trimming turnover.
5. **Expectation anchor.** Spec 0.3 puts a well-built retail swing system at
   Sharpe 0.6-1.1, CAGR 12-25%, max DD 15-25%. A net excess Sharpe in that band,
   with PBO < 0.5 on a real grid, is a pass. CAGR 59% is a bug report.

Go live only after **three months of paper trading** whose realised slippage is
within the modelled cost assumption — costs here are modelled, never measured.
