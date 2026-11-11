"""Phase 4 orchestrator — model layer + gate report.

Run:  python -m src.orchestration.cli train
  or: python -m src.models.phase4

Optuna-tunes a LightGBM primary model, runs Combinatorial Purged CV to produce a
DISTRIBUTION of out-of-sample rank-IC and Sharpe paths, meta-labels + isotonic-
calibrates the probabilities, checks feature importance for economic sanity, and
writes data/reports/phase_4_report.md.

Gate (spec): out-of-sample rank-IC >= 0.015 AND the CPCV 5th-percentile Sharpe
is not deeply negative. Sequence models (CNN/LSTM/PatchTST) are deferred with
documentation — the spec ranks validation methodology above model count, and
this is a CPU/8 GB machine.
"""

from __future__ import annotations

import time
from datetime import date

import numpy as np
import pandas as pd

from src.models import dataset, train, validate
from src.orchestration.config import PROJECT_ROOT
from src.orchestration.emit import chart_cpcv, chart_reliability, emit_phase

REPORT = PROJECT_ROOT / "data" / "reports" / "phase_4_report.md"
MODEL_DIR = PROJECT_ROOT / "data" / "models"


def run(n_blocks: int = 6, k_test: int = 2, n_trials: int = 15) -> bool:
    t0 = time.time()
    print("[1/6] Loading feature store ...")
    d = dataset.load()
    X, y, w = d["X"], d["y_bin"], d["w"]
    y_rank, dates, fwd = d["y_rank"], d["dates"], d["fwd"]
    print(f"    {d['n']:,} labelled rows × {len(d['feature_cols'])} features")

    cv = validate.PurgedBlockCV(n_blocks=n_blocks, k_test=k_test)

    print(f"[2/6] Optuna search ({n_trials} trials, purged) ...")
    best, n_tried = train.optuna_search(X, y, w, y_rank, dates, cv, n_trials=n_trials)
    print(f"    best params: {best}")

    print("[3/6] CPCV — distribution of OOS rank-IC & Sharpe paths ...")
    path_ics, path_sharpes, oos_pred = [], [], np.full(d["n"], np.nan)
    oos_cnt = np.zeros(d["n"])
    for i, (tr, te, combo) in enumerate(cv.split(dates), 1):
        trs = train.subsample(tr, w)
        m = train.train_gbdt(X.iloc[trs], y[trs], w[trs], best)
        pr = m.predict_proba(X.iloc[te])[:, 1]
        # rank-IC vs the ECONOMIC target (forward residual return), not the label
        ic = validate.rank_ic(pr, y_rank[te], dates[te])
        path_ics.append(ic.mean() if len(ic) else np.nan)
        path_sharpes.append(validate.path_sharpe(pr, fwd[te], dates[te]))
        # accumulate OOS predictions (CPCV: each row tested in several paths)
        prev = np.nan_to_num(oos_pred[te]) * oos_cnt[te]
        oos_cnt[te] += 1
        oos_pred[te] = (prev + pr) / oos_cnt[te]
        print(f"    path {i} blocks={combo}: IC={path_ics[-1]:.4f} Sharpe={path_sharpes[-1]:.2f}")

    mask = oos_cnt > 0
    oos_ic = validate.rank_ic(oos_pred[mask], y_rank[mask], dates[mask])
    prec = validate.precision_at_decile(oos_pred[mask], fwd[mask], dates[mask])
    hit = float((y[mask] == (oos_pred[mask] > 0.5)).mean())

    print("[4/6] Meta-labelling + isotonic calibration ...")
    sel = oos_pred >= pd.Series(oos_pred[mask]).quantile(0.9)
    sel &= mask
    meta = train.train_meta_label(oos_pred[sel], X[sel], fwd[sel], w[sel]) if sel.sum() > 500 else None
    cal = train.calibrate(oos_pred[mask], y[mask])

    print("[5/6] Feature importance + economic sanity ...")
    full = train.train_gbdt(X, y, w, best)
    imp = (pd.Series(full.feature_importances_, index=d["feature_cols"])
           .sort_values(ascending=False))
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    import joblib
    joblib.dump({"model": full, "meta": meta, "calibrator": cal["iso"],
                 "features": d["feature_cols"], "params": best}, MODEL_DIR / "phase4_model.joblib")

    print("[6/6] Gate + report ...")
    sharpes = np.array([s for s in path_sharpes if not np.isnan(s)])
    ics = np.array([s for s in path_ics if not np.isnan(s)])
    gate = _gate(oos_ic, sharpes)
    _paths = pd.DataFrame({"ic": ics, "sharpe": sharpes})
    emit_phase(4, "Model Layer", gate,
               metrics={"oos_rank_ic": oos_ic, "precision_at_decile": prec,
                        "hit_rate": hit, "brier_raw": cal["brier_raw"],
                        "brier_calibrated": cal["brier_cal"], "optuna_trials": n_tried,
                        "cpcv_paths": len(ics)},
               tables={"cpcv_paths": _paths,
                       "feature_importance": imp.rename("importance").reset_index().rename(
                           columns={"index": "feature"}),
                       "reliability": cal["reliability"]},
               charts={"cpcv_distribution": lambda: chart_cpcv(_paths),
                       "calibration": lambda: chart_reliability(cal["reliability"])},
               caveats=["Gross Sharpe here is approximate; Phase 6 nets costs.",
                        "Survivorship bias flows through from Phase 1."])
    _write_report(oos_ic, ics, sharpes, prec, hit, cal, imp, best, n_tried,
                  gate, d, time.time() - t0)

    print("\n" + "=" * 72)
    print(f"PHASE 4 GATE: {'PASS' if gate['pass'] else 'FAIL'}")
    for k, v in gate["checks"].items():
        print(f"  [{'OK' if v['ok'] else 'XX'}] {k}: {v['detail']}")
    print(f"\nReport: {REPORT}")
    print("=" * 72)
    return gate["pass"]


def _gate(oos_ic, sharpes) -> dict:
    mean_ic = float(oos_ic.mean()) if len(oos_ic) else 0.0
    p5 = float(np.percentile(sharpes, 5)) if len(sharpes) else float("nan")
    checks = {
        "OOS rank-IC >= 0.015": {"ok": mean_ic >= 0.015, "detail": f"{mean_ic:.4f}"},
        "CPCV 5th-pct Sharpe not deeply negative": {
            "ok": (not np.isnan(p5)) and p5 > -0.5, "detail": f"{p5:.2f}"},
    }
    return {"pass": all(c["ok"] for c in checks.values()), "checks": checks}


def _write_report(oos_ic, ics, sharpes, prec, hit, cal, imp, best, n_tried,
                  gate, d, build_s):
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    ic_t = oos_ic.mean() / (oos_ic.std() / np.sqrt(len(oos_ic))) if len(oos_ic) > 2 else float("nan")

    def pct(a, p):
        return float(np.percentile(a, p)) if len(a) else float("nan")

    L = [f"# Phase 4 — Model Layer — Report\n",
         f"_Generated {date.today().isoformat()} · build {build_s:.0f}s · "
         f"{d['n']:,} rows × {len(d['feature_cols'])} features_\n",
         f"**GATE: {'PASS' if gate['pass'] else 'FAIL'}**\n",
         "## Gate checklist\n", "| Check | Result | Detail |", "|---|---|---|"]
    for k, v in gate["checks"].items():
        L.append(f"| {k} | {'✅' if v['ok'] else '❌'} | {v['detail']} |")

    L += ["", "## Out-of-sample performance (CPCV, purged + embargoed)\n",
          f"- OOS rank-IC: **{oos_ic.mean():.4f}** (t={ic_t:.1f}, {len(oos_ic)} dates)",
          f"- Precision @ top decile: {prec:.1%} · hit-rate: {hit:.1%}",
          f"- Optuna trials: {n_tried} (feeds the Phase 6 deflated-Sharpe correction)\n"]

    L += ["## CPCV distribution (a distribution, not one number)\n",
          f"- rank-IC across paths: median {pct(ics,50):.4f} "
          f"(5th {pct(ics,5):.4f} / 95th {pct(ics,95):.4f}), n={len(ics)} paths",
          f"- Sharpe across paths (gross, ~monthly top-decile): median {pct(sharpes,50):.2f} "
          f"(5th {pct(sharpes,5):.2f} / 95th {pct(sharpes,95):.2f})",
          "- Sharpe here is gross and approximate; the cost-netted, event-driven Sharpe "
          "with deflated-Sharpe / PBO is Phase 6.\n"]

    L += ["## Probability calibration\n",
          f"- Brier: raw {cal['brier_raw']:.4f} → calibrated {cal['brier_cal']:.4f} (isotonic)",
          "", "| bin | predicted | observed | n |", "|---|---|---|---|"]
    for _, r in cal["reliability"].iterrows():
        L.append(f"| {int(r['bin'])} | {r['pred']:.2f} | {r['obs']:.2f} | {int(r['n'])} |")

    L += ["", "## Feature importance (LightGBM gain) — economic sanity\n",
          "| feature | importance |", "|---|---|"]
    for f, v in imp.head(15).items():
        L.append(f"| {f} | {int(v)} |")
    L += ["",
          "- Sanity: the top drivers should be the momentum / trend / low-vol / liquidity "
          "features that carried IC in Phase 2, not an artifact. SHAP deferred (not installed; "
          "slow on 1.3M rows) — gain importance used instead.\n"]

    L += ["## Honest caveats\n",
          "- **Survivorship bias flows through from Phase 1** — OOS metrics are an upper bound.",
          "- Sequence models (CNN/LSTM/PatchTST) and the pooled/per-sleeve split are deferred "
          "(CPU/RAM/time); a single well-validated GBDT is the spec-preferred core.",
          "- Meta-label sizing and regime gating are trained but their edge is only proven in "
          "the Phase 6 cost-netted backtest — do not read the gross Sharpe as tradable.",
          "- Labels overlap; uniqueness weights are applied, but residual leakage risk means "
          "the CPCV 5th-percentile is the number to trust, not the median.\n"]

    REPORT.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(0 if run() else 1)
