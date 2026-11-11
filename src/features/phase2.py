"""Phase 2 orchestrator — build the point-in-time feature store and gate report.

Run:  python -m src.orchestration.cli features
  or: python -m src.features.phase2

Loads the adjusted panel from the Phase 1 store, computes per-symbol features +
cross-sectional z/rank + regime + triple-barrier labels, writes a year-
partitioned Parquet feature store and a DuckDB table, then evaluates the gate:
top-20 median |IC| >= 0.02 and NO feature with |IC| > 0.15 (a leak), plus a
lookahead audit showing IC collapses under target shuffling.
"""

from __future__ import annotations

import time
from datetime import date

import numpy as np
import pandas as pd

from src.features import compute, ic, labels, regime
from src.ingest import store
from src.orchestration.config import PROJECT_ROOT
from src.orchestration.emit import chart_ic, emit_phase

FEATURE_DB = "features"
PARQUET_DIR = PROJECT_ROOT / "data" / "features" / "store"
REPORT = PROJECT_ROOT / "data" / "reports" / "phase_2_report.md"

# features that also get a cross-sectional z-score and percentile rank within date
CROSS_SECTIONAL = ["mom_12_1", "ret_21", "ret_63", "ret_126", "dist_sma200_sig",
                   "dist_sma50_sig", "adx14", "di_spread", "rsi14", "vol_21",
                   "amihud_21", "turnover_21", "hurst_120", "ou_halflife", "ma20_slope"]


def _downcast(df: pd.DataFrame) -> pd.DataFrame:
    """float64 -> float32 to roughly halve peak RAM (this laptop is 8 GB).

    Cast column by column instead of via ``select_dtypes``: the frame is
    fragmented (many columns added one at a time + several merges), and
    ``select_dtypes`` consolidates every float64 block into one contiguous
    array first, which can need hundreds of MiB in a single allocation and
    OOMs an 8 GB box. Per-column ``astype`` only ever allocates one column.
    """
    for col, dtype in df.dtypes.items():
        if dtype == "float64":
            df[col] = df[col].astype("float32")
    return df


def _add_cross_sectional(feats: pd.DataFrame) -> list[str]:
    added = []
    for f in CROSS_SECTIONAL:
        if f not in feats.columns:
            continue
        g = feats.groupby("date")[f]
        feats[f"{f}_z"] = (feats[f] - g.transform("mean")) / g.transform("std").replace(0, np.nan)
        feats[f"{f}_rank"] = g.rank(pct=True)
        added += [f"{f}_z", f"{f}_rank"]
    return added


def run() -> bool:
    t0 = time.time()
    con = store.connect()
    print("[1/7] Loading adjusted panel from store ...")
    price = con.execute("SELECT symbol, date, open, high, low, close, volume "
                        "FROM ohlcv ORDER BY symbol, date").df()
    price["date"] = pd.to_datetime(price["date"])

    print("[2/7] Computing per-symbol features ...")
    feats = _downcast(compute.compute_all(price))
    base_cols = list(compute.FEATURE_COLS)

    print("[3/7] Cross-sectional z-scores & ranks ...")
    cs_cols = _add_cross_sectional(feats)
    feats = _downcast(feats)

    print("[4/7] Regime features (market proxy + HMM) ...")
    mkt = regime.regime_features(price)
    reg_cols = ["mkt_ret", "mkt_vol_21", "mkt_trend_63", "breadth_above_200",
                "dispersion", "hmm_state", "hmm_state_prob"]

    print("[5/7] Triple-barrier labels + forward returns ...")
    lab = labels.build_labels(price, mkt)
    price_sorted = price.sort_values(["symbol", "date"])
    for hh in (1, 5, 63):
        price_sorted[f"_fwd_{hh}"] = price_sorted.groupby("symbol")["close"].transform(
            lambda s, h=hh: s.shift(-h) / s - 1.0)
    fwd_extra = price_sorted[["symbol", "date", "_fwd_1", "_fwd_5", "_fwd_63"]].copy()
    del price, price_sorted  # free the panel before the wide merges

    feats = feats.merge(mkt[["date"] + reg_cols], on="date", how="left")
    feats = feats.merge(lab, on=["symbol", "date"], how="left")
    feats = feats.merge(fwd_extra, on=["symbol", "date"], how="left")
    feats = _downcast(feats)
    del fwd_extra

    feature_cols = base_cols + cs_cols + reg_cols
    n_sym = int(feats["symbol"].nunique())
    n_rows = len(feats)
    print(f"[6/7] Writing feature store ({n_rows:,} rows × {len(feature_cols)} features) ...")
    _write_store(con, feats, feature_cols)

    print("[7/7] IC, decay, clustering, lookahead audit ...")
    nan_rates = feats[feature_cols].isna().mean().sort_values(ascending=False)
    scored = feats.dropna(subset=["fwd_resid_21"]).reset_index(drop=True)
    scored["_fwd_21"] = scored["fwd_ret_21"]   # so IC decay has the 21d horizon
    del feats
    ic_tab = ic.ic_table(scored, feature_cols)
    top = ic_tab.dropna(subset=["ic"]).head(20)
    shuffled = ic.lookahead_audit(scored, list(top["feature"]))
    clusters = ic.correlation_clusters(scored, [c for c in feature_cols if c in scored.columns])
    decay = ic.ic_decay(scored, top.iloc[0]["feature"]) if len(top) else {}

    lab_sum = labels.label_summary(lab)
    gate = _gate(ic_tab, shuffled)
    ic_tab.to_csv(PROJECT_ROOT / "data" / "reports" / "phase_2_ic.csv", index=False)

    emit_phase(2, "Feature Engineering & Labelling", gate,
               metrics={**lab_sum, "feature_rows": n_rows,
                        "n_features": len(feature_cols), "symbols": n_sym},
               tables={"ic_table": ic_tab, "correlation_clusters": clusters,
                       "nan_rates": nan_rates.rename("nan_rate").reset_index().rename(
                           columns={"index": "feature"})},
               charts={"information_coefficient": lambda: chart_ic(ic_tab)},
               caveats=["IC on a survivorship-biased universe is an upper bound.",
                        "Labels overlap 21d; uniqueness weights are mandatory in CV."])
    _write_report(ic_tab, top, shuffled, decay, clusters, lab_sum, nan_rates,
                  gate, n_rows, len(feature_cols), time.time() - t0, n_sym, mkt)
    con.close()

    print("\n" + "=" * 72)
    print(f"PHASE 2 GATE: {'PASS' if gate['pass'] else 'FAIL'}")
    for k, v in gate["checks"].items():
        print(f"  [{'OK' if v['ok'] else 'XX'}] {k}: {v['detail']}")
    print(f"\nReport: {REPORT}")
    print("=" * 72)
    return gate["pass"]


def _write_store(con, feats, feature_cols):
    """Write via DuckDB straight off the registered frame — no pandas copy."""
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    keep = ["symbol", "date", "available_at"] + feature_cols + \
           ["tb_label", "fwd_ret_21", "fwd_resid_21", "uniqueness"]
    keep = [c for c in keep if c in feats.columns]
    cols = ", ".join(f'"{c}"' for c in keep)
    con.register("feats_df", feats)
    con.execute(f"CREATE OR REPLACE TABLE {FEATURE_DB} AS SELECT {cols} FROM feats_df")
    con.execute(f"""COPY (SELECT {cols}, year(date) AS year FROM feats_df)
                    TO '{PARQUET_DIR.as_posix()}'
                    (FORMAT PARQUET, PARTITION_BY (year), OVERWRITE_OR_IGNORE 1)""")
    con.unregister("feats_df")


def _gate(ic_tab, shuffled) -> dict:
    valid = ic_tab.dropna(subset=["ic"])
    top20 = valid.head(20)
    med = float(top20["abs_ic"].median()) if len(top20) else 0.0
    max_ic = float(valid["abs_ic"].max()) if len(valid) else 0.0
    shuf_max = float(shuffled["abs_ic_shuffled"].max()) if len(shuffled) else 0.0
    checks = {
        "top-20 median |IC| >= 0.02": {"ok": med >= 0.02, "detail": f"{med:.4f}"},
        "no leak (max |IC| <= 0.15)": {"ok": max_ic <= 0.15, "detail": f"max {max_ic:.4f}"},
        "lookahead audit (shuffled |IC| ~ 0)": {"ok": shuf_max < 0.02,
                                                "detail": f"max shuffled {shuf_max:.4f}"},
    }
    return {"pass": all(c["ok"] for c in checks.values()), "checks": checks}


def _write_report(ic_tab, top, shuffled, decay, clusters, lab_sum, nan_rates,
                  gate, n_rows, n_feat, build_s, n_sym, mkt):
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    L = [f"# Phase 2 — Feature Engineering & Labelling — Report\n",
         f"_Generated {date.today().isoformat()} · build {build_s:.0f}s_\n",
         f"**GATE: {'PASS' if gate['pass'] else 'FAIL'}**\n",
         "## Gate checklist\n", "| Check | Result | Detail |", "|---|---|---|"]
    for k, v in gate["checks"].items():
        L.append(f"| {k} | {'✅' if v['ok'] else '❌'} | {v['detail']} |")

    L += ["", "## Scope\n",
          f"- Feature rows: **{n_rows:,}** · features: **{n_feat}** · symbols: {n_sym}",
          f"- Labels: {lab_sum['n_labels']:,} triple-barrier "
          f"(up {lab_sum['pct_up']:.0%} / down {lab_sum['pct_down']:.0%} / "
          f"vertical {lab_sum['pct_vertical']:.0%}), avg uniqueness "
          f"{lab_sum['avg_uniqueness']:.3f}",
          f"- HMM regime states fitted on the equal-weight market proxy "
          f"(NIFTY/INDIAVIX substitute — see Phase 1 gaps).\n"]

    L += ["## Top features by |IC| (vs forward 21d residual return)\n",
          "| feature | IC | t-stat | n_dates |", "|---|---|---|---|"]
    for _, r in top.iterrows():
        L.append(f"| {r['feature']} | {r['ic']:.4f} | {r['ic_t']:.1f} | {int(r['n_dates'])} |")

    L += ["", "## Lookahead audit (target shuffled within date → IC must collapse)\n",
          "| feature | real IC | shuffled IC |", "|---|---|---|"]
    m = top.merge(shuffled[["feature", "ic_shuffled"]], on="feature", how="left")
    for _, r in m.head(10).iterrows():
        L.append(f"| {r['feature']} | {r['ic']:.4f} | {r.get('ic_shuffled', float('nan')):.4f} |")

    if decay:
        L += ["", "## IC decay of the top feature (|IC| vs forward horizon)\n",
              "| horizon (d) | " + " | ".join(str(h) for h in decay) + " |",
              "|" + "---|" * (len(decay) + 1),
              "| \\|IC\\| | " + " | ".join(f"{decay[h]:.4f}" for h in decay) + " |"]

    n_clusters = int(clusters["cluster"].nunique())
    L += ["", "## Redundancy\n",
          f"- {n_feat} features collapse to **{n_clusters} correlation clusters** "
          f"(|Spearman| > 0.7 grouped). A pruned shortlist keeps the highest-|IC| "
          f"member per cluster; full IC table in `data/reports/phase_2_ic.csv`.\n"]

    L += ["## NaN rates (highest 8)\n", "| feature | NaN % |", "|---|---|"]
    for f, r in nan_rates.head(8).items():
        L.append(f"| {f} | {r:.1%} |")

    L += ["", "## Honest caveats\n",
          "- **Survivorship bias carries through from Phase 1** — IC is measured on today's "
          "screen survivors only, so it is an upper bound. Repeat on a point-in-time universe.",
          "- Market/beta/regime use an equal-weight universe proxy, not NIFTY/INDIAVIX (deferred).",
          "- Deferred estimators: GARCH, fractional differentiation, Kalman beta, DFA Hurst, "
          "Lee-Mykland jumps (documented; current core is IC-testable and leak-free).",
          "- Labels overlap (21d); use the uniqueness weights in CV (Phase 4) or IC/CV inflates.\n"]

    REPORT.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(0 if run() else 1)
