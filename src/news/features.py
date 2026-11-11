"""Phase 3 — news feature construction.

Turns linked, scored, tagged articles into (1) an article-level table and
(2) per-symbol decay-weighted features as of a decision date, over 1/3/7/21/63-
day windows. available_at for every news feature is the article's published_at,
usable only from the next decision point after it (no lookahead).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.news import nlp

WINDOWS = (1, 3, 7, 21, 63)


def article_table(articles, alias: nlp.AliasTable, sentiment_scores) -> pd.DataFrame:
    rows = []
    for a, s in zip(articles, sentiment_scores):
        sym, conf = alias.link(a)
        if sym is None:
            continue
        tags = nlp.tag_events(a.title, a.summary)
        rows.append({
            "symbol": sym, "published_at": a.published_at,
            "date": pd.Timestamp(a.published_at).tz_convert("Asia/Kolkata").normalize().tz_localize(None),
            "title": a.title, "source": a.source, "origin": a.origin,
            "sentiment": float(s), "events": ",".join(tags),
            "veto": nlp.is_veto(tags), "link_conf": conf,
        })
    df = pd.DataFrame(rows)
    return df.sort_values("published_at").reset_index(drop=True) if len(df) else df


def symbol_features(art: pd.DataFrame, asof: pd.Timestamp) -> pd.DataFrame:
    """Decay-weighted per-symbol news features as of `asof`."""
    if art.empty:
        return pd.DataFrame()
    out = []
    for sym, g in art[art["date"] <= asof].groupby("symbol"):
        age = (asof - g["date"]).dt.days.clip(lower=0)
        row = {"symbol": sym, "asof": asof}
        for w in WINDOWS:
            m = age <= w
            row[f"news_count_{w}d"] = int(m.sum())
            row[f"sentiment_mean_{w}d"] = float(g.loc[m, "sentiment"].mean()) if m.any() else 0.0
        # exponential decay-weighted sentiment (half-life 7d)
        wts = 0.5 ** (age / 7.0)
        row["sentiment_decay"] = float((g["sentiment"] * wts).sum() / wts.sum()) if wts.sum() else 0.0
        row["days_since_news"] = int(age.min()) if len(age) else np.nan
        row["veto_flag"] = bool(g.loc[age <= 90, "veto"].any())
        out.append(row)
    return pd.DataFrame(out)


def coverage_stats(art: pd.DataFrame, n_universe: int) -> dict:
    if art.empty:
        return {"symbols_with_news": 0, "coverage_pct": 0.0, "articles": 0}
    active_days = max(art["date"].nunique(), 1)   # articles per day that had news
    return {
        "symbols_with_news": int(art["symbol"].nunique()),
        "coverage_pct": art["symbol"].nunique() / max(n_universe, 1),
        "articles": int(len(art)),
        "articles_per_day": round(len(art) / active_days, 1),
        "veto_hits": int(art["veto"].sum()),
    }
