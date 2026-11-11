"""Phase 2 — information coefficient, decay, clustering and lookahead audit.

IC here is the cross-sectional Spearman correlation between a feature and the
forward 21-day residual return, computed per date and averaged (with a t-stat).
The lookahead audit permutes the target across symbols within each date: if a
feature's IC does not collapse to ~0 under that shuffle, the "signal" is a
computation artifact / leak, not an edge.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def daily_ic(df: pd.DataFrame, fcol: str, tcol: str, min_names: int = 20) -> pd.Series:
    """Per-date rank correlation (Spearman) of feature vs target."""
    sub = df[["date", fcol, tcol]].replace([np.inf, -np.inf], np.nan).dropna()
    if sub.empty:
        return pd.Series(dtype=float)
    fr = sub.groupby("date")[fcol].rank(pct=True)
    tr = sub.groupby("date")[tcol].rank(pct=True)
    sub = sub.assign(fr=fr, tr=tr)
    gm = sub.groupby("date")[["fr", "tr"]].transform("mean")
    fd, td = sub["fr"] - gm["fr"], sub["tr"] - gm["tr"]
    by = sub["date"]
    num = (fd * td).groupby(by).sum()
    den = np.sqrt((fd ** 2).groupby(by).sum() * (td ** 2).groupby(by).sum())
    cnt = sub.groupby("date").size()
    ic = (num / den.replace(0, np.nan))
    return ic[cnt >= min_names].dropna()


def ic_table(df: pd.DataFrame, feature_cols: list[str], tcol: str = "fwd_resid_21") -> pd.DataFrame:
    rows = []
    for f in feature_cols:
        ic = daily_ic(df, f, tcol)
        if len(ic) < 20:
            rows.append({"feature": f, "ic": np.nan, "ic_t": np.nan, "n_dates": len(ic)})
            continue
        mean, sd = ic.mean(), ic.std()
        rows.append({"feature": f, "ic": mean,
                     "ic_t": mean / (sd / np.sqrt(len(ic))) if sd > 0 else np.nan,
                     "n_dates": len(ic)})
    t = pd.DataFrame(rows)
    t["abs_ic"] = t["ic"].abs()
    return t.sort_values("abs_ic", ascending=False).reset_index(drop=True)


def ic_decay(df: pd.DataFrame, feature: str, horizons=(1, 5, 21, 63)) -> dict:
    """|IC| of one feature vs raw forward returns at several horizons."""
    out = {}
    for hh in horizons:
        col = f"_fwd_{hh}"
        out[hh] = float(abs(daily_ic(df.assign(**{col: df[col]}), feature, col).mean())) \
            if col in df.columns else np.nan
    return out


def lookahead_audit(df: pd.DataFrame, feature_cols: list[str],
                    tcol: str = "fwd_resid_21", seed: int = 7) -> pd.DataFrame:
    """Shuffle the target within each date and recompute IC — should collapse."""
    rng = np.random.default_rng(seed)
    sh = df[["date", tcol] + list(feature_cols)].copy()
    sh[tcol] = sh.groupby("date")[tcol].transform(lambda s: rng.permutation(s.values))
    return ic_table(sh, feature_cols, tcol).rename(columns={"ic": "ic_shuffled",
                                                            "abs_ic": "abs_ic_shuffled"})


def correlation_clusters(df: pd.DataFrame, feature_cols: list[str],
                         thresh: float = 0.7) -> pd.DataFrame:
    """Hierarchical clusters on |correlation|; one row per feature with cluster id."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    sample = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    sample = sample.sample(min(len(sample), 50_000), random_state=7).dropna(how="all")
    corr = sample.corr(method="spearman").fillna(0.0)
    dist = 1 - corr.abs()
    np.fill_diagonal(dist.values, 0.0)
    Z = linkage(squareform(dist.values, checks=False), method="average")
    clusters = fcluster(Z, t=1 - thresh, criterion="distance")
    return pd.DataFrame({"feature": corr.columns, "cluster": clusters})
