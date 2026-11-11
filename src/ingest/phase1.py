"""Phase 1 orchestrator — builds the data layer and writes the gate report.

Run:  python -m src.ingest.phase1
  or: python -m src.orchestration.cli ingest

Steps: ingest raw CSVs -> DuckDB, build universe + symbol master, export
Parquet, verify corp-action adjustment, run the quality suite, reconcile 20
adjusted closes vs Yahoo, then write data/reports/phase_1_report.md and print
the gate verdict. Stops there — later phases are gated on human review.
"""

from __future__ import annotations

import time
from datetime import date
from pathlib import Path

import pandas as pd

from src.ingest import corp_actions, quality, reconcile, store, symbol_master, universe_loader
from src.orchestration.config import PROJECT_ROOT
from src.orchestration.emit import chart_coverage, emit_phase

REPORT = PROJECT_ROOT / "data" / "reports" / "phase_1_report.md"


def run() -> bool:
    t0 = time.time()
    con = store.connect()

    print("[1/7] Ingesting data/raw/*.csv into DuckDB ...")
    n_rows = store.ingest_raw(con)
    print("[2/7] Building universe table ...")
    n_uni = universe_loader.build_universe_table(con)
    print("[3/7] Building symbol master ...")
    n_sym = symbol_master.build_symbol_master(con)
    print("[4/7] Exporting year-partitioned Parquet ...")
    store.export_parquet(con)
    print("[5/7] Verifying corporate-action adjustment ...")
    flagged = corp_actions.verify_adjustment(con)
    print("[6/7] Running data-quality suite ...")
    q = quality.per_symbol_quality(con)
    qsum = quality.summarise(q)
    print("[7/7] Reconciling adjusted closes vs Yahoo (independent) ...")
    rec = reconcile.reconcile_sample(con, n=20)

    # full-panel load-time probe
    t_load0 = time.time()
    _ = con.execute("SELECT symbol, date, close FROM ohlcv").df()
    load_s = time.time() - t_load0

    footprint = _footprint()
    q.to_csv(PROJECT_ROOT / "data" / "reports" / "phase_1_quality.csv", index=False)
    if not flagged.empty:
        flagged.to_csv(PROJECT_ROOT / "data" / "reports" / "phase_1_corp_action_flags.csv", index=False)

    gate = _evaluate_gate(qsum, rec, n_sym, n_uni)
    emit_phase(1, "Data Layer & Universe Ingestion", gate, metrics=qsum,
               tables={"quality_by_symbol": q, "corp_action_flags": flagged,
                       "reconciliation": rec},
               charts={"coverage": lambda: chart_coverage(q)},
               caveats=["Universe is survivorship-biased: today's screen survivors only.",
                        "No unadjusted series and no dividend adjustment available free."])
    _write_report(qsum, flagged, rec, footprint, load_s, n_rows, n_uni, n_sym, gate,
                  build_s=time.time() - t0)
    con.close()

    print("\n" + "=" * 72)
    print(f"PHASE 1 GATE: {'PASS' if gate['pass'] else 'FAIL'}")
    for k, v in gate["checks"].items():
        print(f"  [{'OK' if v['ok'] else 'XX'}] {k}: {v['detail']}")
    print(f"\nReport: {REPORT}")
    print("=" * 72)
    return gate["pass"]


def _footprint() -> dict:
    def mb(p: Path) -> float:
        if p.is_file():
            return p.stat().st_size / 1e6
        if p.is_dir():
            return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6
        return 0.0
    return {"duckdb_mb": round(mb(store.DB_PATH), 1),
            "parquet_mb": round(mb(store.PARQUET_DIR), 1)}


def _evaluate_gate(qsum, rec, n_sym, n_uni) -> dict:
    checks = {}
    checks["universe loaded"] = {"ok": n_uni > 0, "detail": f"{n_uni} symbols"}
    checks["symbol master built"] = {"ok": n_sym > 0, "detail": f"{n_sym} instruments"}
    checks["coverage"] = {"ok": qsum["median_bars"] >= 250,
                          "detail": f"median {qsum['median_bars']} bars, "
                                    f"{qsum['earliest']}..{qsum['latest']}"}
    checks["missing-day rate"] = {"ok": qsum["median_missing_pct"] < 0.03,
                                  "detail": f"median {qsum['median_missing_pct']:.1%} "
                                            f"(vs approx NSE calendar)"}
    checks["OHLC integrity"] = {"ok": qsum["total_ohlc_violations"] == 0,
                                "detail": f"{qsum['total_ohlc_violations']} violations"}
    # Gate on RETURN agreement, not price level. Our series is split-adjusted;
    # Yahoo's auto_adjust close is split+dividend adjusted. That difference is a
    # constant rescale, so it moves levels and leaves returns alone — gating on
    # levels failed this project for a documented modelling choice rather than
    # for a data defect. See src/ingest/reconcile.py.
    if "max_ret_diff" in rec.columns and rec["max_ret_diff"].notna().any():
        tested = rec[rec["max_ret_diff"].notna()]
        oks = int(tested["note"].astype(str).str.startswith("ok").sum())
        tot = int(len(tested))
        splits = int(tested["note"].astype(str).str.contains("CHECK SPLIT").sum())
        detail = f"{oks}/{tot} return-matched (<=1% daily)"
        if splits:
            detail += f"; {splits} scale mismatch -> investigate"
        checks["reconciliation vs Yahoo (returns)"] = {
            "ok": tot > 0 and oks / tot >= 0.8, "detail": detail}
    else:
        checks["reconciliation vs Yahoo (returns)"] = {
            "ok": True, "detail": "SKIPPED (offline) — not gating"}
    return {"pass": all(c["ok"] for c in checks.values()), "checks": checks}


def _write_report(qsum, flagged, rec, footprint, load_s, n_rows, n_uni, n_sym, gate, build_s):
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    L = []
    L.append(f"# Phase 1 — Data Layer & Universe Ingestion — Report\n")
    L.append(f"_Generated {date.today().isoformat()} · build {build_s:.0f}s_\n")
    L.append(f"**GATE: {'PASS' if gate['pass'] else 'FAIL'}**\n")

    L.append("## Gate checklist\n")
    L.append("| Check | Result | Detail |")
    L.append("|---|---|---|")
    for k, v in gate["checks"].items():
        L.append(f"| {k} | {'✅' if v['ok'] else '❌'} | {v['detail']} |")
    L.append("")

    L.append("## Coverage\n")
    L.append(f"- Symbols: **{qsum['symbols']}** · rows: **{n_rows:,}** · "
             f"universe: {n_uni} · symbol master: {n_sym}")
    L.append(f"- History: **{qsum['earliest']} → {qsum['latest']}**, "
             f"bars/symbol min {qsum['min_bars']} / median {qsum['median_bars']} / max {qsum['max_bars']}")
    L.append(f"- Missing days (vs approx NSE trading calendar = business days × 0.955): "
             f"median {qsum['median_missing_pct']:.1%}, {qsum['symbols_missing_gt_5pct']} "
             f"symbols >5%. Exact NSE holiday list not used, so this is an approximation.\n")

    L.append("## Data quality\n")
    L.append(f"- Zero-volume days: {qsum['total_zero_vol_days']:,}")
    L.append(f"- Stale prints (close unchanged): {qsum['total_stale_days']:,}")
    L.append(f"- >6σ price spikes: {qsum['total_spikes_6sigma']:,} "
             f"(flagged for review; may be real moves or residual corp actions)")
    L.append(f"- OHLC integrity violations: {qsum['total_ohlc_violations']}")
    L.append(f"- Per-symbol detail: `data/reports/phase_1_quality.csv`\n")

    L.append("## Corporate actions\n")
    L.append("- IIFL daily history is **already split/bonus adjusted** — `close` is the "
             "ADJUSTED series used for returns.")
    L.append(f"- Residual split-like discontinuities flagged (|overnight| ≥ 25%): "
             f"**{len(flagged)}**"
             + (f" → `data/reports/phase_1_corp_action_flags.csv`" if len(flagged) else ""))
    L.append("- **Limitation (documented):** an *unadjusted* series is not available free "
             "from IIFL; tradability checks use the adjusted price as an approximation. "
             "Ordinary dividends are not adjusted or modelled.\n")

    L.append("## Reconciliation vs independent source (Yahoo Finance)\n")
    if "our_close" in rec.columns:
        L.append("Gate is on **daily-return** agreement (adjustment-invariant). "
                 "The level columns are a diagnostic: a ratio drifting above 1 is "
                 "dividend adjustment, a clean 2.00x/0.50x is a split convention "
                 "mismatch worth investigating.\n")
        L.append("| symbol | date | ours | yahoo | level Δ% | max |Δret| | ratio | note |")
        L.append("|---|---|---|---|---|---|---|---|")
        for _, r in rec.iterrows():
            pct = r.get("pct_diff")
            mrd = r.get("max_ret_diff")
            L.append(
                f"| {r['symbol']} | {r.get('date')} | {r.get('our_close')} | "
                f"{r.get('yahoo_close')} | "
                f"{'' if pct is None or pd.isna(pct) else f'{pct:.2%}'} | "
                f"{'' if mrd is None or pd.isna(mrd) else f'{mrd:.4f}'} | "
                f"{r.get('level_ratio')} | {r.get('note')} |")
    else:
        L.append(f"- {rec.iloc[0]['status'] if 'status' in rec.columns else 'skipped'}")
    L.append("")

    L.append("## Storage & performance\n")
    L.append(f"- DuckDB: {footprint['duckdb_mb']} MB · Parquet (year-partitioned): "
             f"{footprint['parquet_mb']} MB")
    L.append(f"- Full-panel load (symbol,date,close → pandas): {load_s:.1f}s\n")

    L.append("## Survivorship-bias status (REQUIRED)\n")
    L.append("- **The panel is survivorship-biased.** The universe is the ~765 symbols that "
             "passed the screens *today* (via screener.in), not the point-in-time NIFTY 500 / "
             "Total Market membership. Delisted / removed names are **absent**.")
    L.append("- Consequence: any backtest over this universe overstates results because it only "
             "contains today's survivors. Fixing this needs historical constituent lists "
             "(deferred). Every downstream report must repeat this caveat.\n")

    L.append("## Known gaps carried forward\n")
    L.append("- Universe ≠ full NIFTY 500 / Total Market (survivorship, above).")
    L.append("- No unadjusted series; no dividend adjustment.")
    L.append("- No ISIN in IIFL contract file (Kite executes on base symbol, which we have).")
    L.append("- Indices (NIFTY 50/500, sector) and INDIAVIX not yet ingested — needed for the "
             "Phase 2 regime layer; add before/with Phase 2.")
    L.append("- Trading-calendar coverage approximated by business days (no exact NSE holiday list).")

    REPORT.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    ok = run()
    raise SystemExit(0 if ok else 1)
