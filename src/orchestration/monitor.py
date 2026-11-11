"""Phase 8 — monitoring: drift, data freshness, model health, degradation protocol.

The degradation protocol is decided NOW, in writing, while calm — not during the
drawdown (spec §591):
  * rolling 3-month live IC < 0, OR
  * live drawdown > 1.3x the worst backtest drawdown, OR
  * PSI > 0.25 on top features
  -> HALVE position sizing automatically and require manual re-validation.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from src.ingest import store

PSI_ALERT = 0.25
MAX_DATA_STALENESS_DAYS = 5


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index between a training and a live distribution."""
    e = pd.Series(expected).replace([np.inf, -np.inf], np.nan).dropna()
    a = pd.Series(actual).replace([np.inf, -np.inf], np.nan).dropna()
    if len(e) < 50 or len(a) < 50:
        return np.nan
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return np.nan
    e_pct = np.histogram(e, bins=edges)[0] / len(e)
    a_pct = np.histogram(a, bins=edges)[0] / len(a)
    e_pct = np.clip(e_pct, 1e-6, None)
    a_pct = np.clip(a_pct, 1e-6, None)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def feature_drift(top_n: int = 10, live_days: int = 63) -> pd.DataFrame:
    """PSI of the top features: training window vs the most recent `live_days`."""
    con = store.connect(read_only=True)
    try:
        cols = [r[1] for r in con.execute("PRAGMA table_info('features')").fetchall()]
        meta = {"symbol", "date", "available_at", "tb_label", "fwd_ret_21",
                "fwd_resid_21", "uniqueness", "year"}
        feats = [c for c in cols if c not in meta][:60]
        maxd = pd.Timestamp(con.execute("SELECT max(date) FROM features").fetchone()[0])
        cut = maxd - pd.Timedelta(days=live_days)
        sel = ", ".join(f'"{c}"' for c in feats)
        tr = con.execute(f"SELECT {sel} FROM features WHERE date < ? USING SAMPLE 50000 ROWS",
                         [cut]).df()
        lv = con.execute(f"SELECT {sel} FROM features WHERE date >= ?", [cut]).df()
    finally:
        con.close()
    rows = [{"feature": c, "psi": psi(tr[c].to_numpy(), lv[c].to_numpy())}
            for c in feats if c in tr and c in lv]
    out = pd.DataFrame(rows).dropna().sort_values("psi", ascending=False)
    return out.head(top_n).reset_index(drop=True)


def data_freshness() -> dict:
    con = store.connect(read_only=True)
    try:
        last_px = con.execute("SELECT max(date) FROM ohlcv").fetchone()[0]
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        last_feat = con.execute("SELECT max(date) FROM features").fetchone()[0] \
            if "features" in tables else None
        last_news = con.execute("SELECT max(date) FROM news").fetchone()[0] \
            if "news" in tables else None
    finally:
        con.close()
    today = pd.Timestamp(date.today())
    def age(d):
        return None if d is None else int((today - pd.Timestamp(d)).days)
    return {"last_price": str(last_px), "price_age_days": age(last_px),
            "last_feature": str(last_feat), "feature_age_days": age(last_feat),
            "last_news": str(last_news), "news_age_days": age(last_news),
            "stale": bool(age(last_px) is not None and age(last_px) > MAX_DATA_STALENESS_DAYS)}


def degradation_check(live_ic_3m: float | None, live_dd: float | None,
                      worst_backtest_dd: float | None, max_psi: float | None) -> dict:
    """Returns the mandated action. Decided in advance, applied mechanically."""
    triggers = []
    if live_ic_3m is not None and live_ic_3m < 0:
        triggers.append(f"rolling 3m live IC {live_ic_3m:.4f} < 0")
    if (live_dd is not None and worst_backtest_dd is not None
            and abs(live_dd) > 1.3 * abs(worst_backtest_dd)):
        triggers.append(f"live DD {live_dd:.1%} > 1.3x backtest worst {worst_backtest_dd:.1%}")
    if max_psi is not None and max_psi > PSI_ALERT:
        triggers.append(f"feature PSI {max_psi:.2f} > {PSI_ALERT}")
    return {"triggered": bool(triggers), "triggers": triggers,
            "action": ("HALVE position sizing and require manual re-validation "
                       "before re-scaling") if triggers else "none — continue as normal",
            "size_multiplier": 0.5 if triggers else 1.0}


def health_report() -> dict:
    fresh = data_freshness()
    drift = feature_drift()
    max_psi = float(drift["psi"].max()) if len(drift) else None
    deg = degradation_check(None, None, None, max_psi)
    return {"freshness": fresh, "drift": drift, "max_psi": max_psi, "degradation": deg}
