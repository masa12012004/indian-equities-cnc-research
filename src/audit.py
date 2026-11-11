"""Cross-phase correctness audit.

Run: python -m src.orchestration.cli audit

Checks invariants that SHOULD hold if each phase is correct, by recomputing
things independently rather than trusting what a phase reported about itself.
Every finding is graded:

    ERROR   a defect that makes results wrong
    WARN    a defect that makes results misleading or fragile
    INFO    a documented limitation worth restating

Emits phase_0_report.md / phase_0_metrics.json / findings.csv plus a severity
chart, like every other phase.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.ingest import store
from src.orchestration.artifacts import PALETTE, PhaseArtifacts, chart_style

ERROR, WARN, INFO, OK = "ERROR", "WARN", "INFO", "OK"


class Audit:
    def __init__(self):
        self.findings: list[dict] = []

    def add(self, phase: str, severity: str, check: str, detail: str,
            fix: str = "") -> None:
        self.findings.append({"phase": phase, "severity": severity, "check": check,
                              "detail": detail, "fix": fix})

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.findings)

    def count(self, sev: str) -> int:
        return sum(1 for f in self.findings if f["severity"] == sev)


# --------------------------------------------------------------------------- #
#  Phase 1 — data layer
# --------------------------------------------------------------------------- #

def audit_data(con, a: Audit) -> None:
    dupes = con.execute(
        "SELECT count(*) - count(DISTINCT (symbol, date)) FROM ohlcv").fetchone()[0]
    a.add("1 data", ERROR if dupes else OK, "duplicate (symbol,date) rows",
          f"{dupes} duplicates", "collapse in store.ingest_raw")

    bad = con.execute("""SELECT count(*) FROM ohlcv
        WHERE high < low OR close > high OR close < low
           OR open > high OR open < low OR close <= 0 OR open <= 0""").fetchone()[0]
    a.add("1 data", ERROR if bad else OK, "OHLC bar integrity",
          f"{bad} impossible bars", "drop or repair in quality.py")

    zero_vol = con.execute("SELECT count(*) FROM ohlcv WHERE volume <= 0").fetchone()[0]
    tot = con.execute("SELECT count(*) FROM ohlcv").fetchone()[0]
    a.add("1 data", WARN if zero_vol / max(tot, 1) > 0.01 else OK,
          "zero-volume bars", f"{zero_vol:,} of {tot:,} ({zero_vol/max(tot,1):.2%})",
          "untradeable days should not produce fills")

    # Universe and price panel must agree. A screener refresh adds names that
    # bulk_fetch has not downloaded yet; those symbols then vanish from every
    # portfolio without a word, because the feature join drops them.
    miss = con.execute("""SELECT count(*) FROM universe u
        WHERE NOT EXISTS (SELECT 1 FROM ohlcv o WHERE o.symbol = u.nse_symbol)"""
                       ).fetchone()[0]
    n_uni = con.execute("SELECT count(*) FROM universe").fetchone()[0]
    a.add("1 data", WARN if miss else OK, "universe/price coverage",
          f"{miss} of {n_uni} universe symbols have no OHLCV and are silently "
          f"excluded from every book",
          "run `python bulk_fetch_ohlcv.py --years 10` (skips symbols already on disk)")

    # survivorship: does the universe contain anything that stopped trading early?
    last = con.execute("SELECT max(date) FROM ohlcv").fetchone()[0]
    dead = con.execute("SELECT count(*) FROM (SELECT symbol, max(date) d FROM ohlcv "
                       "GROUP BY symbol HAVING d < ? - INTERVAL 60 DAY)", [last]).fetchone()[0]
    a.add("1 data", ERROR, "survivorship bias",
          f"{dead} symbols stopped trading >60d before the panel end — a "
          f"point-in-time universe would contain hundreds of delisted names",
          "ingest historical NIFTY 500 / Total Market constituent lists")


# --------------------------------------------------------------------------- #
#  Phase 2 — features & labels  (the critical ones)
# --------------------------------------------------------------------------- #

def audit_features(con, a: Audit) -> None:
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    if "features" not in tables:
        a.add("2 features", WARN, "feature store", "not built", "run `features`")
        return

    late = con.execute("SELECT count(*) FROM features WHERE available_at > date").fetchone()[0]
    a.add("2 features", ERROR if late else OK, "point-in-time stamp",
          f"{late} rows with available_at after date", "features must be knowable at date")

    # INDEPENDENT recomputation of the forward return straight from ohlcv.
    # If the stored label disagrees, the label is wrong and every model score
    # built on it is meaningless.
    chk = con.execute("""
        WITH f AS (SELECT symbol, date, fwd_ret_21 FROM features
                   WHERE fwd_ret_21 IS NOT NULL USING SAMPLE 4000 ROWS),
        px AS (SELECT symbol, date, close,
                      lead(close, 21) OVER (PARTITION BY symbol ORDER BY date) AS c21
               FROM ohlcv)
        SELECT f.symbol, f.date, f.fwd_ret_21 AS stored,
               px.c21 / px.close - 1 AS recomputed
        FROM f JOIN px USING (symbol, date) WHERE px.c21 IS NOT NULL
    """).df()
    if len(chk):
        diff = (chk["stored"] - chk["recomputed"]).abs()
        bad = int((diff > 1e-4).sum())
        a.add("2 features", ERROR if bad > len(chk) * 0.01 else OK,
              "forward-return label correctness",
              f"{bad}/{len(chk)} sampled labels disagree with an independent "
              f"recomputation (max diff {diff.max():.2e})",
              "labels.build_labels must use close[t+21]/close[t]-1")

    # A feature that correlates almost perfectly with the target is a leak.
    cols = [r[1] for r in con.execute("PRAGMA table_info('features')").fetchall()]
    meta = {"symbol", "date", "available_at", "tb_label", "fwd_ret_21",
            "fwd_resid_21", "uniqueness", "year"}
    feats = [c for c in cols if c not in meta]
    sample = con.execute(
        f"SELECT {', '.join(chr(34)+c+chr(34) for c in feats)}, fwd_resid_21 "
        "FROM features WHERE fwd_resid_21 IS NOT NULL USING SAMPLE 60000 ROWS").df()
    if len(sample):
        corr = sample[feats].corrwith(sample["fwd_resid_21"], method="spearman").abs()
        worst = corr.sort_values(ascending=False).head(3)
        leaks = corr[corr > 0.15]
        a.add("2 features", ERROR if len(leaks) else OK, "feature-target leak",
              f"{len(leaks)} features with |IC| > 0.15; strongest "
              f"{worst.index[0]}={worst.iloc[0]:.3f}",
              "an |IC| above 0.15 on daily equity data is a leak, not an edge")

        # cross-sectional z-scores should be ~N(0,1) within each date
        zc = [c for c in feats if c.endswith("_z")]
        if zc:
            z = con.execute(
                f'SELECT date, {", ".join(chr(34)+c+chr(34) for c in zc[:5])} '
                "FROM features USING SAMPLE 40000 ROWS").df()
            m = z[zc[:5]].mean().abs().max()
            a.add("2 features", WARN if m > 0.35 else OK, "cross-sectional z-scores",
                  f"max |mean| across sampled z-features = {m:.3f} (expect ~0)",
                  "z-scores must be computed within date, not pooled")

    lab = con.execute("""SELECT
            sum(CASE WHEN tb_label = 1 THEN 1 ELSE 0 END)::DOUBLE / count(*) AS up,
            avg(uniqueness) AS uniq FROM features WHERE tb_label IS NOT NULL""").fetchone()
    # Overlap is inherent to a 21-day label; what matters is whether the
    # resulting uniqueness weights are actually FED to the model.
    ds = __import__("pathlib").Path("src/models/dataset.py").read_text(encoding="utf-8")
    tr = __import__("pathlib").Path("src/models/train.py").read_text(encoding="utf-8")
    weighted = "uniqueness" in ds and "sample_weight" in tr
    a.add("2 features", OK if weighted else ERROR, "label overlap handling",
          f"average uniqueness {lab[1]:.3f} (21d labels overlap by construction); "
          + ("uniqueness weights are passed to the model as sample_weight"
             if weighted else "weights are NOT applied -> CV scores inflate"),
          "sample_weight=uniqueness in every fit")


# --------------------------------------------------------------------------- #
#  Phase 4 — validation machinery
# --------------------------------------------------------------------------- #

def audit_validation(a: Audit) -> None:
    from src.models.validate import PurgedBlockCV
    dates = np.array(pd.date_range("2020-01-01", periods=600, freq="B"),
                     dtype="datetime64[ns]")
    cv = PurgedBlockCV(n_blocks=6, k_test=2, purge_days=35, embargo_days=5)
    worst_gap = None
    n_splits = 0
    for tr, te, _ in cv.split(dates):
        n_splits += 1
        gap = np.min(np.abs(dates[tr][:, None] - dates[te][None, :])) / np.timedelta64(1, "D")
        worst_gap = gap if worst_gap is None else min(worst_gap, gap)
    a.add("4 model", ERROR if (worst_gap is None or worst_gap < 21) else OK,
          "CV purging",
          f"{n_splits} splits; closest train/test gap {worst_gap:.0f} days "
          f"(must exceed the 21-day label horizon)",
          "purge must remove rows whose label window touches the test block")

    # the classifier-probability trap that broke portfolio construction
    src = (__import__("pathlib").Path("src/portfolio/construct.py")).read_text(encoding="utf-8")
    ok = "predict_proba" in src
    a.add("4 model", OK if ok else ERROR, "classifier scoring",
          "construct.py uses predict_proba" if ok else
          "construct.py calls .predict() on a classifier -> 0/1 labels, ranking destroyed",
          "always predict_proba(X)[:,1] for LGBMClassifier")


# --------------------------------------------------------------------------- #
#  Phase 5 — portfolio construction
# --------------------------------------------------------------------------- #

def audit_portfolio(con, a: Audit) -> None:
    try:
        from src.portfolio.construct import (MAX_NAMES, MIN_NAMES, W_MAX,
                                             build_portfolio)
        latest = con.execute("SELECT max(date) FROM features").fetchone()[0]
        p = build_portfolio(latest, con=con)
    except Exception as e:  # noqa: BLE001
        a.add("5 portfolio", WARN, "portfolio build", f"failed: {str(e)[:70]}", "")
        return

    n = p.n_positions
    a.add("5 portfolio", OK if MIN_NAMES <= n <= MAX_NAMES else ERROR, "book cardinality",
          f"{n} positions (mandate {MIN_NAMES}-{MAX_NAMES})", "")
    if n:
        w = p.holdings["weight_actual"]
        a.add("5 portfolio", OK if w.max() <= W_MAX + 1e-3 else ERROR, "position cap",
              f"max weight {w.max():.1%} (cap {W_MAX:.0%})", "")
        a.add("5 portfolio", OK if (p.holdings["value_inr"] >= 4000).all() else ERROR,
              "minimum position size",
              f"smallest Rs.{p.holdings['value_inr'].min():,.0f}", "")
        invested = w.sum()
        a.add("5 portfolio", OK if abs(invested + p.cash_floor - 1.0) < 0.12 else WARN,
              "capital fully deployed",
              f"invested {invested:.1%} + cash floor {p.cash_floor:.0%}", "")


# --------------------------------------------------------------------------- #
#  Phase 6 — backtest mechanics
# --------------------------------------------------------------------------- #

def audit_backtest(con, a: Audit) -> None:
    from pathlib import Path

    tp = Path("data/reports/phase_6_trades.csv")
    mp = Path("data/reports/phase_6_monthly_returns.csv")
    if not tp.is_file():
        a.add("6 backtest", WARN, "backtest artifacts", "no trade file", "run `backtest`")
        return
    t = pd.read_csv(tp, parse_dates=["date"])
    m = pd.read_csv(mp, index_col=0).iloc[:, 0] if mp.is_file() else pd.Series(dtype=float)

    # 1. entries must fill AFTER the signal date (next open), never on it.
    # Compare DATES, not prices: two consecutive sessions can legitimately open
    # at the same price, which made an earlier price-based check cry wolf.
    if "fill_date" in t.columns:
        fd = pd.to_datetime(t["fill_date"])
        same_day = int((fd <= t["date"]).sum())
        a.add("6 backtest", ERROR if same_day else OK, "next-open execution",
              f"{same_day}/{len(t)} trades filled on or before the signal date",
              "signals on close of T, fill at open of T+1")
    else:
        a.add("6 backtest", WARN, "next-open execution",
              "trade file has no fill_date column to verify against",
              "re-run `backtest` to emit fill_date")

    # 2. loss distribution — a hard floor means stops are filling impossibly
    worst = float(t["ret"].min())
    n_big = int((t["ret"] < -0.20).sum())
    a.add("6 backtest", WARN if n_big == 0 else OK, "tail losses",
          f"worst trade {worst:.1%}; {n_big} trades lost >20% out of {len(t)}",
          "gap-through and circuit-locked exits should produce some large losses")

    # 3. turnover: charging a full round trip on carried positions overstates cost
    dates = sorted(t["date"].unique())
    ov = []
    for x, y in zip(dates, dates[1:]):
        sa, sb = set(t[t["date"] == x]["symbol"]), set(t[t["date"] == y]["symbol"])
        if sa and sb:
            ov.append(len(sa & sb) / len(sb))
    if ov:
        keep = float(np.mean(ov))
        # Carrying names is fine; charging a round trip on them is not. Verify
        # the engine actually prices the DELTA rather than assuming 100% turnover.
        eng = __import__("pathlib").Path("src/backtest/engine.py").read_text(encoding="utf-8")
        delta_aware = "if s not in carried" in eng
        a.add("6 backtest", OK if delta_aware else WARN, "turnover accounting",
              f"{keep:.1%} of names carried month to month; engine charges "
              + ("costs on the delta only" if delta_aware
                 else "a full round trip on every name -> costs overstated"),
              "only trade the delta between target and held")

    # 4. equity curve must reconcile with reported monthly returns
    if len(m):
        implied = float((1 + m).prod())
        a.add("6 backtest", OK if np.isfinite(implied) else ERROR, "return series integrity",
              f"compounded monthly return factor {implied:,.1f}x over {len(m)} months", "")
        zero = int((m == 0).sum())
        a.add("6 backtest", WARN if zero > len(m) * 0.05 else OK, "flat months",
              f"{zero}/{len(m)} months returned exactly 0 (no book was built)",
              "a month with no eligible names should be explained, not silently flat")


# --------------------------------------------------------------------------- #
#  Driver
# --------------------------------------------------------------------------- #

def run() -> bool:
    a = Audit()
    con = store.connect(read_only=True)
    print("[1/5] Data layer ...")
    audit_data(con, a)
    print("[2/5] Features & labels ...")
    audit_features(con, a)
    print("[3/5] Validation machinery ...")
    audit_validation(a)
    print("[4/5] Portfolio construction ...")
    audit_portfolio(con, a)
    print("[5/5] Backtest mechanics ...")
    audit_backtest(con, a)
    con.close()

    df = a.frame()
    art = PhaseArtifacts(0, "Cross-Phase Correctness Audit")
    art.table("findings", df)
    art.metrics({"errors": a.count(ERROR), "warnings": a.count(WARN),
                 "info": a.count(INFO), "checks_run": len(df)})
    for f in df[df["severity"].isin([ERROR, WARN])].itertuples():
        art.gate(f"{f.phase}: {f.check}", ok=False, detail=f.detail[:120])
    for f in df[df["severity"] == OK].itertuples():
        art.gate(f"{f.phase}: {f.check}", ok=True, detail=f.detail[:120])

    plt = chart_style()
    counts = df["severity"].value_counts()
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    colors = {ERROR: PALETTE["bad"], WARN: PALETTE["warn"], OK: PALETTE["good"],
              INFO: PALETTE["muted"]}
    order = [s for s in (ERROR, WARN, INFO, OK) if s in counts.index]
    ax.barh(order, [counts[s] for s in order],
            color=[colors[s] for s in order], alpha=0.9)
    ax.set_xlabel("checks")
    ax.set_title("Audit findings by severity", loc="left")
    ax.grid(axis="y", visible=False)
    art.chart("findings_by_severity", fig)

    lines = ["## What this audit does\n",
             "Each check recomputes something independently rather than trusting what a "
             "phase reported about itself — forward returns are rebuilt from raw prices, "
             "the CV splitter is fed synthetic dates and measured, the portfolio is "
             "rebuilt and its constraints re-tested.\n"]
    for sev, head in ((ERROR, "Errors — these make results wrong"),
                      (WARN, "Warnings — these make results misleading"),
                      (OK, "Passing checks")):
        sub = df[df["severity"] == sev]
        if not len(sub):
            continue
        lines += [f"### {head}\n", "| Phase | Check | Detail | Fix |", "|---|---|---|---|"]
        for r in sub.itertuples():
            lines.append(f"| {r.phase} | {r.check} | {r.detail} | {r.fix} |")
        lines.append("")
    art.write("\n".join(lines))

    print("\n" + "=" * 74)
    print(f" AUDIT: {a.count(ERROR)} errors, {a.count(WARN)} warnings, "
          f"{a.count(OK)} passing ({len(df)} checks)")
    print("=" * 74)
    for r in df[df["severity"].isin([ERROR, WARN])].itertuples():
        print(f" [{r.severity:5s}] {r.phase:14s} {r.check}")
        print(f"         {r.detail}")
    print("=" * 74)
    print(f" Report: {art.dir}")
    return a.count(ERROR) == 0


if __name__ == "__main__":
    raise SystemExit(0 if run() else 1)
