"""Train / test / validation split backtest — three eras, three equity curves.

    TRAIN       first 50% of the timeline   model IS fitted here  (in-sample)
    TEST        next  40%                   model has NOT seen it (out-of-sample)
    VALIDATION  last  10%                   model has NOT seen it (out-of-sample)

Each segment starts fresh at Rs.1,00,000 so the three curves are directly
comparable — the question is not "how much did it compound over ten years" but
"what did one lakh become in each era, and does the edge survive into the eras
the model never saw."

WHY THE MODEL IS RETRAINED HERE
-------------------------------
The production model (Phase 4) is fitted on the whole panel via CPCV. Slicing
its equity curve into three periods would NOT be an out-of-sample test — every
segment would be scored by a model that had already seen the future. So this
module refits the model on the training window alone, then evaluates all three
segments with it. TRAIN is therefore in-sample by construction and is expected
to look best; the honest numbers are TEST and especially VALIDATION.

If VALIDATION collapses relative to TRAIN, the edge was fitted, not found.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src.backtest import stats
from src.backtest.engine import run_backtest
from src.ingest import store
from src.models import dataset, train
from src.orchestration.artifacts import PALETTE, chart_style
from src.orchestration.config import PROJECT_ROOT
from src.orchestration.emit import emit_phase
from src.portfolio import construct

CAPITAL = 100_000.0
SPLITS = [("train", 0.00, 0.50), ("test", 0.50, 0.90), ("validation", 0.90, 1.00)]


def _rebalance_dates(con) -> list[pd.Timestamp]:
    d = pd.to_datetime(con.execute(
        "SELECT DISTINCT date FROM features ORDER BY date").df()["date"])
    return list(d.groupby([d.dt.year, d.dt.month]).min().sort_values())


def _segment_bounds(dates: list[pd.Timestamp]) -> dict[str, tuple]:
    n = len(dates)
    out = {}
    for name, lo, hi in SPLITS:
        i0, i1 = int(n * lo), int(n * hi)
        out[name] = (dates[i0], dates[min(i1, n - 1)], dates[i0:i1 + 1])
    return out


def train_on_window(end_date: pd.Timestamp) -> dict:
    """Fit the model using ONLY rows dated on or before `end_date`."""
    d = dataset.load()
    mask = d["dates"] <= np.datetime64(end_date)
    n_used = int(mask.sum())
    if n_used < 5000:
        raise RuntimeError(f"only {n_used} training rows before {end_date.date()}")

    X = d["X"].iloc[mask]
    y, w, fwd = d["y_bin"][mask], d["w"][mask], d["fwd"][mask]

    # Reuse the production hyperparameters rather than re-running Optuna on the
    # window. Documented caveat: those were tuned on the full panel, so a sliver
    # of optimism remains — but the model FIT, which dominates, is train-only.
    params = {}
    try:
        import joblib
        params = joblib.load(construct.MODEL_PATH).get("params", {})
    except Exception:  # noqa: BLE001
        pass

    idx = train.subsample(np.arange(n_used), w)
    model = train.train_gbdt(X.iloc[idx], y[idx], w[idx], params)

    proba = model.predict_proba(X)[:, 1]
    cal = train.calibrate(proba, y)
    sel = proba >= np.quantile(proba, 0.9)
    meta = (train.train_meta_label(proba[sel], X[sel], fwd[sel], w[sel])
            if sel.sum() > 500 else None)
    return {"model": model, "meta": meta, "calibrator": cal["iso"],
            "features": d["feature_cols"], "params": params,
            "n_train_rows": n_used, "train_end": str(end_date.date())}


def run(capital: float = CAPITAL) -> bool:
    t0 = time.time()
    con = store.connect(read_only=True)
    dates = _rebalance_dates(con)
    bounds = _segment_bounds(dates)
    train_end = bounds["train"][1]

    print(f"[1/4] Segments over {len(dates)} monthly rebalances:")
    for name, (lo, hi, seg) in bounds.items():
        print(f"    {name:11s} {pd.Timestamp(lo).date()} -> {pd.Timestamp(hi).date()} "
              f"({len(seg) - 1} rebalances)")

    print(f"[2/4] Refitting the model on TRAIN only (<= {train_end.date()}) ...")
    artifact = train_on_window(train_end)
    print(f"    fitted on {artifact['n_train_rows']:,} rows")
    construct.set_model(artifact)

    print(f"[3/4] Backtesting each segment from Rs.{capital:,.0f} ...")
    results, curves, rows = {}, {}, []
    for name, (lo, hi, seg) in bounds.items():
        if len(seg) < 4:
            print(f"    {name}: too few rebalances, skipped")
            continue
        res = run_backtest(seg, capital=capital, con=con, verbose=False)
        m = res.monthly
        mask = res.diagnostics.get("invested_mask")
        if mask is not None and len(mask) and mask.any():
            m = m[m.index >= mask.idxmax()]
        if m.empty:
            continue
        results[name] = res
        eq = capital * (1 + m).cumprod()
        eq = pd.concat([pd.Series([capital], index=[pd.Timestamp(lo)]), eq])
        curves[name] = eq
        s = stats.perf_stats(m)
        rows.append({
            "segment": name, "in_sample": name == "train",
            "start": pd.Timestamp(lo).date(), "end": pd.Timestamp(hi).date(),
            "months": s["months"], "start_capital": capital,
            "final_capital": float(eq.iloc[-1]),
            "total_return": float(eq.iloc[-1] / capital - 1),
            "cagr": s["cagr"], "sharpe": s["sharpe"], "max_dd": s["max_dd"],
            "win_rate": s["win_rate"], "worst_month": s["worst"],
            "costs_inr": res.costs_paid,
            "cost_drag": res.diagnostics.get("cost_drag_annual", 0.0),
        })
        print(f"    {name:11s} Rs.{capital:,.0f} -> Rs.{eq.iloc[-1]:,.0f}  "
              f"({s['cagr']:+.1%} CAGR, Sharpe {s['sharpe']:.2f}, DD {s['max_dd']:.1%})")

    construct.set_model(None)          # restore the production model
    con.close()
    summary = pd.DataFrame(rows)

    print("[4/4] Charts + artifacts ...")
    gate = _gate(summary)
    emit_phase(9, "Train / Test / Validation Split Backtest", gate,
               metrics=_metrics(summary, artifact),
               tables={"segment_summary": summary,
                       "equity_curves": _curves_table(curves),
                       **{f"trades_{k}": v.trades for k, v in results.items() if len(v.trades)}},
               charts={"equity_by_segment": lambda: chart_segments(curves, summary),
                       "segment_comparison": lambda: chart_comparison(summary)},
               narrative=_narrative(summary, artifact),
               caveats=[
                   "TRAIN is in-sample by construction — the model was fitted on it.",
                   "Hyperparameters come from the full-panel Optuna search, so a small "
                   "optimistic bias remains even in TEST/VALIDATION.",
                   "Survivorship bias affects all three segments equally.",
               ])

    _print(summary)
    print(f"\nReport: {PROJECT_ROOT / 'data' / 'reports' / 'phase_9'}")
    print(f"Elapsed {time.time() - t0:.0f}s")
    return gate["pass"]


def _curves_table(curves: dict[str, pd.Series]) -> pd.DataFrame:
    frames = []
    for name, eq in curves.items():
        frames.append(pd.DataFrame({"segment": name, "date": eq.index,
                                    "equity_inr": eq.values,
                                    "months_elapsed": range(len(eq))}))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _metrics(s: pd.DataFrame, artifact: dict) -> dict:
    out = {"train_rows": artifact["n_train_rows"], "train_end": artifact["train_end"]}
    for _, r in s.iterrows():
        p = r["segment"]
        out[f"{p}_final_capital"] = r["final_capital"]
        out[f"{p}_total_return"] = r["total_return"]
        out[f"{p}_cagr"] = r["cagr"]
        out[f"{p}_sharpe"] = r["sharpe"]
        out[f"{p}_max_dd"] = r["max_dd"]
    if {"train", "validation"} <= set(s["segment"]):
        tr = s.loc[s["segment"] == "train", "sharpe"].iloc[0]
        va = s.loc[s["segment"] == "validation", "sharpe"].iloc[0]
        out["sharpe_decay_train_to_validation"] = float(va - tr)
        out["sharpe_retention_pct"] = float(va / tr) if tr else np.nan
    return out


def _gate(s: pd.DataFrame) -> dict:
    checks = {}
    if not len(s):
        return {"pass": False, "checks": {"segments produced": {"ok": False, "detail": "none"}}}
    g = s.set_index("segment")
    for seg in ("test", "validation"):
        if seg in g.index:
            checks[f"{seg}: capital grows"] = {
                "ok": bool(g.loc[seg, "final_capital"] > CAPITAL),
                "detail": f"Rs.{g.loc[seg, 'final_capital']:,.0f} from Rs.{CAPITAL:,.0f}"}
            checks[f"{seg}: Sharpe > 0"] = {
                "ok": bool(g.loc[seg, "sharpe"] > 0),
                "detail": f"{g.loc[seg, 'sharpe']:.2f}"}
    if {"train", "validation"} <= set(g.index):
        keep = g.loc["validation", "sharpe"] / g.loc["train", "sharpe"] \
            if g.loc["train", "sharpe"] else 0.0
        # A Sharpe from 12 monthly observations carries a standard error near
        # 2.0. Comparing 2.25 to 2.18 across such windows and calling it "103%
        # retention" reads noise as evidence — the gap is ~0.03 of one standard
        # error. Say so in the gate rather than letting the ratio look decisive.
        n_va = int(g.loc["validation", "months"]) if "months" in g.columns else 0
        se_va = stats.sharpe_stderr(float(g.loc["validation", "sharpe"]), n_va)
        detail = (f"validation keeps {keep:.0%} of train Sharpe "
                  f"({g.loc['validation', 'sharpe']:.2f} vs "
                  f"{g.loc['train', 'sharpe']:.2f})")
        if np.isfinite(se_va):
            detail += f"; validation SE +/-{se_va:.2f} over {n_va}m"
        if n_va < 24:
            detail += " — TOO SHORT TO CLAIM RETENTION, read TEST instead"
        checks["edge survives out of sample"] = {"ok": bool(keep > 0.5),
                                                 "detail": detail}
        # The long out-of-sample window is the one that carries information.
        if "test" in g.index:
            n_te = int(g.loc["test", "months"]) if "months" in g.columns else 0
            s_te = float(g.loc["test", "sharpe"])
            se_te = stats.sharpe_stderr(s_te, n_te)
            checks["TEST Sharpe exceeds 1 standard error"] = {
                "ok": bool(np.isfinite(se_te) and s_te > se_te),
                "detail": (f"{s_te:.2f} +/- {se_te:.2f} over {n_te}m"
                           if np.isfinite(se_te) else "n/a")}
    return {"pass": all(c["ok"] for c in checks.values()), "checks": checks}


# --------------------------------------------------------------------------- #
#  Charts
# --------------------------------------------------------------------------- #

SEG_COLOR = {"train": PALETTE["muted"], "test": PALETTE["warn"],
             "validation": PALETTE["primary"]}


def chart_segments(curves: dict[str, pd.Series], summary: pd.DataFrame):
    """Three equity curves, each rebased to Rs.1,00,000 and aligned at month 0."""
    plt = chart_style()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))

    for name, eq in curves.items():
        months = np.arange(len(eq))
        ax.plot(months, eq.values, lw=2.2, color=SEG_COLOR.get(name, "#666"),
                label=f"{name} (Rs.{eq.iloc[-1]:,.0f})")
    ax.axhline(CAPITAL, color="#8B97A0", ls="--", lw=1)
    ax.set_xlabel("months into the segment")
    ax.set_ylabel("equity (Rs.)")
    ax.set_title(f"Rs.{CAPITAL:,.0f} invested in each era", loc="left")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.legend()

    for name, eq in curves.items():
        dd = (eq / eq.cummax() - 1) * 100
        ax2.plot(np.arange(len(eq)), dd.values, lw=1.8,
                 color=SEG_COLOR.get(name, "#666"), label=name)
    ax2.axhline(0, color="#8B97A0", lw=1)
    ax2.set_xlabel("months into the segment")
    ax2.set_ylabel("drawdown (%)")
    ax2.set_title("Drawdown by era", loc="left")
    ax2.legend()
    fig.tight_layout()
    return fig


def chart_comparison(summary: pd.DataFrame):
    """Side-by-side of the numbers that matter, in-sample flagged."""
    plt = chart_style()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    segs = summary["segment"].tolist()
    colors = [SEG_COLOR.get(s, "#666") for s in segs]
    hatch = ["//" if s == "train" else "" for s in segs]

    for ax, col, label, fmt in (
            (axes[0], "final_capital", f"Final capital from Rs.{CAPITAL:,.0f}", "{:,.0f}"),
            (axes[1], "cagr", "CAGR (%)", "{:.1%}"),
            (axes[2], "sharpe", "Sharpe", "{:.2f}")):
        vals = summary[col].values
        plot_vals = vals * 100 if col == "cagr" else vals
        bars = ax.bar(segs, plot_vals, color=colors, alpha=0.9)
        for b, h in zip(bars, hatch):
            b.set_hatch(h)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v),
                    ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_title(label, loc="left")
        ax.axhline(CAPITAL if col == "final_capital" else 0,
                   color="#8B97A0", ls="--" if col == "final_capital" else "-", lw=1)
        ax.grid(axis="x", visible=False)
    axes[0].text(0.02, 0.96, "hatched = in-sample", transform=axes[0].transAxes,
                 fontsize=8, va="top", color="#6B7A84")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #

def _narrative(s: pd.DataFrame, artifact: dict) -> str:
    if not len(s):
        return ""
    g = s.set_index("segment")
    L = ["## What each era did to one lakh\n",
         "| segment | window | months | Rs.1,00,000 becomes | total | CAGR | Sharpe | max DD |",
         "|---|---|---|---|---|---|---|---|"]
    for _, r in s.iterrows():
        tag = " *(in-sample)*" if r["in_sample"] else ""
        L.append(f"| **{r['segment']}**{tag} | {r['start']} → {r['end']} | {r['months']} | "
                 f"Rs.{r['final_capital']:,.0f} | {r['total_return']:+.1%} | {r['cagr']:+.1%} | "
                 f"{r['sharpe']:.2f} | {r['max_dd']:.1%} |")
    L.append("")
    if {"train", "validation"} <= set(g.index):
        tr, va = g.loc["train", "sharpe"], g.loc["validation", "sharpe"]
        keep = va / tr if tr else 0.0
        n_va = int(g.loc["validation", "months"]) if "months" in g.columns else 0
        se_va = stats.sharpe_stderr(float(va), n_va)
        se_tr = stats.sharpe_stderr(float(tr), int(g.loc["train", "months"])
                                    if "months" in g.columns else 0)
        L += [f"Validation retains **{keep:.0%}** of the training Sharpe "
              f"({va:.2f} vs {tr:.2f})."]
        if np.isfinite(se_va) and np.isfinite(se_tr):
            se_d = float(np.sqrt(se_va ** 2 + se_tr ** 2))
            sigma = abs(va - tr) / se_d if se_d > 0 else float("nan")
            L += [f"**Read that with its error bars**: validation Sharpe is "
                  f"{va:.2f} ± {se_va:.2f} over {n_va} months, train is "
                  f"{tr:.2f} ± {se_tr:.2f}. The difference is {sigma:.2f} standard "
                  f"errors — i.e. indistinguishable from zero. A retention ratio "
                  f"computed over a window this short is not evidence either way; "
                  f"the multi-year TEST segment is the segment that carries "
                  f"information.\n"]
        else:
            L += [""]
    L += [f"The model was refitted on {artifact['n_train_rows']:,} rows ending "
          f"{artifact['train_end']}, so TEST and VALIDATION are genuinely unseen.\n"]
    return "\n".join(L)


def _print(s: pd.DataFrame):
    W = 92
    print("\n" + "=" * W)
    print(" TRAIN / TEST / VALIDATION — each segment starts at Rs.1,00,000")
    print("=" * W)
    print(f" {'segment':12s}{'window':26s}{'final':>14s}{'total':>10s}"
          f"{'CAGR':>9s}{'Sharpe':>8s}{'maxDD':>9s}")
    print("-" * W)
    for _, r in s.iterrows():
        tag = "*" if r["in_sample"] else " "
        print(f" {r['segment']:11s}{tag}{str(r['start']) + ' -> ' + str(r['end']):26s}"
              f"{'Rs.' + format(r['final_capital'], ',.0f'):>14s}"
              f"{r['total_return']:>9.1%}{r['cagr']:>9.1%}"
              f"{r['sharpe']:>8.2f}{r['max_dd']:>9.1%}")
    print("-" * W)
    print(" * in-sample (model was fitted on this window)")
    print("=" * W)


if __name__ == "__main__":
    raise SystemExit(0 if run() else 1)
