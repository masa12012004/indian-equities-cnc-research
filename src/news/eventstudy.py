"""Phase 3 gate — event study.

For each event type, average forward 1/5/21-day abnormal return (stock forward
return minus equal-weight market forward return) conditional on the event and
sentiment sign, with counts and a t-stat. Per the spec: if no event type
produces a statistically significant drift, the NLP layer is decoration — say so
and down-weight it rather than pretend.

Cold-start caveat: free Google News RSS is recent-only, so news dated within the
last ~21 trading days has no realised forward return yet and is dropped. Early
event studies are therefore underpowered; they strengthen as news accumulates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.ingest import store


def _forward_returns(symbols: list[str], horizons=(1, 5, 21)) -> pd.DataFrame:
    con = store.connect(read_only=True)
    q = "SELECT symbol, date, close FROM ohlcv WHERE symbol IN ({})".format(
        ",".join("?" * len(symbols)))
    px = con.execute(q, symbols).df()
    con.close()
    px["date"] = pd.to_datetime(px["date"])
    px = px.sort_values(["symbol", "date"])
    for h in horizons:
        px[f"fwd_{h}"] = px.groupby("symbol")["close"].transform(lambda s, h=h: s.shift(-h) / s - 1.0)
    # equal-weight market forward return per date
    mkt = px.groupby("date")[[f"fwd_{h}" for h in horizons]].mean().rename(
        columns={f"fwd_{h}": f"mkt_fwd_{h}" for h in horizons})
    return px.merge(mkt, on="date", how="left")


def event_study(art: pd.DataFrame, horizons=(1, 5, 21)) -> pd.DataFrame:
    if art.empty:
        return pd.DataFrame()
    fwd = _forward_returns(sorted(art["symbol"].unique()), horizons)
    # Collapse to ONE observation per (symbol, date): many articles share the
    # same forward return, so counting each article would pseudo-replicate and
    # inflate the t-stats. Mean sentiment, union of event tags.
    daily = art.groupby(["symbol", "date"]).agg(
        sentiment=("sentiment", "mean"),
        events=("events", lambda s: ",".join(sorted({e for x in s for e in x.split(",")}))),
    ).reset_index()
    ev = daily.assign(event=daily["events"].str.split(",")).explode("event")
    ev = ev.merge(fwd, on=["symbol", "date"], how="left")
    for h in horizons:
        ev[f"abn_{h}"] = ev[f"fwd_{h}"] - ev[f"mkt_fwd_{h}"]

    rows = []
    for (event, sign), g in ev.groupby(["event", np.sign(ev["sentiment"])]):
        rec = {"event": event, "sentiment": {1: "pos", 0: "neutral", -1: "neg"}[int(sign)]}
        usable = 0
        for h in horizons:
            a = g[f"abn_{h}"].dropna()
            usable = max(usable, len(a))
            rec[f"abn_{h}d"] = float(a.mean()) if len(a) else np.nan
            rec[f"t_{h}d"] = float(a.mean() / (a.std() / np.sqrt(len(a)))) \
                if len(a) > 2 and a.std() > 0 else np.nan
        rec["n"] = usable
        rows.append(rec)
    return pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)


def any_significant(study: pd.DataFrame, horizon: int = 21, t_min: float = 2.0,
                    n_min: int = 20) -> bool:
    if study.empty or f"t_{horizon}d" not in study:
        return False
    s = study[study["n"] >= n_min]
    return bool((s[f"t_{horizon}d"].abs() >= t_min).any())
