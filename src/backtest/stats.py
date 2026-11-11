"""Phase 6 — performance statistics and overfitting diagnostics.

The diagnostics are the point of the phase: a good-looking equity curve means
nothing until it survives the Deflated Sharpe Ratio (multiple-testing
correction), Probability of Backtest Overfitting, and a random-selection null.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

TRADING_MONTHS = 12


def perf_stats(monthly: pd.Series, rf: float = 0.0) -> dict:
    r = monthly.dropna()
    if len(r) < 3:
        return {}
    ann_ret = float((1 + r).prod() ** (TRADING_MONTHS / len(r)) - 1)
    vol = float(r.std() * np.sqrt(TRADING_MONTHS))
    sharpe = float((r.mean() - rf) / r.std() * np.sqrt(TRADING_MONTHS)) if r.std() > 0 else 0.0
    downside = r[r < 0].std()
    sortino = float(r.mean() / downside * np.sqrt(TRADING_MONTHS)) if downside and downside > 0 else np.nan
    curve = (1 + r).cumprod()
    dd = curve / curve.cummax() - 1
    max_dd = float(dd.min())
    return {
        "months": int(len(r)), "cagr": ann_ret, "vol": vol, "sharpe": sharpe,
        "sortino": sortino, "max_dd": max_dd,
        "calmar": float(ann_ret / abs(max_dd)) if max_dd < 0 else np.nan,
        "win_rate": float((r > 0).mean()), "best": float(r.max()), "worst": float(r.min()),
        "dd_duration_m": int(_max_dd_duration(dd)),
        "profit_factor": float(r[r > 0].sum() / abs(r[r < 0].sum())) if (r < 0).any() else np.nan,
    }


def _max_dd_duration(dd: pd.Series) -> int:
    longest = cur = 0
    for v in dd:
        cur = cur + 1 if v < 0 else 0
        longest = max(longest, cur)
    return longest


def deflated_sharpe(sharpe: float, n_trials: int, n_obs: int,
                    skew: float = 0.0, kurt: float = 3.0) -> tuple[float, float]:
    """Bailey & López de Prado DSR. Returns (dsr_probability, sharpe_threshold).
    dsr > 0.95 means the Sharpe survives the multiple-testing correction."""
    if n_obs < 4 or n_trials < 1:
        return np.nan, np.nan
    e = 0.5772156649
    z1 = sps.norm.ppf(1 - 1.0 / max(n_trials, 2))
    z2 = sps.norm.ppf(1 - 1.0 / (max(n_trials, 2) * np.e))
    sr0 = np.sqrt(1.0 / max(n_obs - 1, 1)) * ((1 - e) * z1 + e * z2)   # expected max SR
    denom = np.sqrt(max(1 - skew * sharpe + (kurt - 1) / 4 * sharpe ** 2, 1e-9))
    dsr = sps.norm.cdf((sharpe - sr0) * np.sqrt(max(n_obs - 1, 1)) / denom)
    return float(dsr), float(sr0)


MIN_PBO_VARIANTS = 8


def pbo_cscv(path_returns: pd.DataFrame, n_splits: int = 8,
             min_variants: int = MIN_PBO_VARIANTS) -> float:
    """Probability of Backtest Overfitting via CSCV: split the return matrix
    (rows=time, cols=strategy variants) into S blocks, take every half as IS,
    rest OOS, and measure how often the IS-best variant lands in the bottom half
    OOS. PBO < 0.5 is the gate.

    REQUIRES A REAL VARIANT GRID. With N variants the OOS percentile rank takes
    only N distinct values, and the test `logit(rank) <= 0` counts rank <= 0.5
    as overfit. At N=2 the ranks are exactly {0.5, 1.0}, so *every* split where
    the IS-winner is not also the OOS-winner scores as overfit: PBO degenerates
    into "how often do these two curves swap order", which is near 1 for any two
    correlated strategies and carries no information about overfitting. This
    project read PBO=0.94 off two variants (mean_variance vs equal_weight) and
    failed its project go/no-go on a number that was never a PBO.

    Below `min_variants` we return NaN rather than a confident wrong answer, and
    the caller must report it as not-computable instead of gating on it.
    """
    return pbo_cscv_detail(path_returns, n_splits, min_variants)[0]


def pbo_cscv_detail(path_returns: pd.DataFrame, n_splits: int = 8,
                    min_variants: int = MIN_PBO_VARIANTS) -> tuple[float, str]:
    """pbo_cscv, but it also reports WHY it could not compute.

    Saying "only 12 variants, need >=8" when there ARE 12 variants is worse
    than saying nothing — it points at the wrong problem. The two failure modes
    (too few variants, too few observations) need opposite fixes and must be
    named separately.
    """
    from itertools import combinations
    M = path_returns.dropna(how="any")
    n_obs, n_var = int(M.shape[0]), int(M.shape[1])

    if n_var < min_variants:
        return np.nan, (f"only {n_var} variants, needs >={min_variants} "
                        f"— widen PBO_GRID")

    # Each block needs >=2 observations to have a variance. Rather than refuse
    # outright on a short panel, shrink the split count to what the data
    # supports, down to a floor of 4 (C(4,2)=6 combinations, the fewest that
    # give a usable logit distribution).
    usable = min(n_splits, n_obs // 2)
    usable -= usable % 2                  # combinations(n, n//2) wants even n
    if usable < 4:
        return np.nan, (f"only {n_obs} usable months after dropping any month "
                        f"where a variant is missing — needs >=8. THE PANEL IS "
                        f"TOO SHORT; the grid is fine")
    n_splits = usable

    blocks = np.array_split(np.arange(n_obs), n_splits)
    logits = []
    for combo in combinations(range(n_splits), n_splits // 2):
        is_idx = np.concatenate([blocks[i] for i in combo])
        oos_idx = np.concatenate([blocks[i] for i in range(n_splits) if i not in combo])
        is_sr = M.iloc[is_idx].mean() / M.iloc[is_idx].std().replace(0, np.nan)
        oos_sr = M.iloc[oos_idx].mean() / M.iloc[oos_idx].std().replace(0, np.nan)
        if is_sr.isna().all() or oos_sr.isna().all():
            continue
        best = is_sr.idxmax()
        rank = oos_sr.rank(pct=True).get(best, np.nan)
        if np.isfinite(rank):
            rank = min(max(rank, 1e-6), 1 - 1e-6)
            logits.append(np.log(rank / (1 - rank)))
    if not logits:
        return np.nan, "no usable IS/OOS splits (variants are degenerate)"
    return (float(np.mean(np.array(logits) <= 0)),
            f"{n_var} variants x {n_obs} months, {n_splits} blocks")


def sharpe_stderr(sharpe: float, n_obs: int, skew: float = 0.0,
                  kurt: float = 3.0) -> float:
    """Lo (2002) standard error of an annualised Sharpe ratio.

    Exists because "validation retains 103% of the training Sharpe" is not a
    finding when validation is 12 monthly observations: SE is roughly 1/sqrt(12)
    ~ 0.3 before any fat-tail correction, so 2.25 vs 2.18 is indistinguishable
    from noise. Any retention claim must be read against this number.
    """
    if not np.isfinite(sharpe) or n_obs < 4:
        return np.nan
    var = (1 - skew * sharpe + (kurt - 1) / 4 * sharpe ** 2) / (n_obs - 1)
    return float(np.sqrt(max(var, 0.0)) * np.sqrt(TRADING_MONTHS))


def excess_over_null(sharpe: float, null_sharpes) -> dict:
    """The only performance number that survives a survivorship-biased universe.

    A random N-name basket drawn from this universe scores Sharpe ~0.84 rather
    than ~0. That 0.84 is what the universe construction pays you for being a
    list of today's survivors — it is not skill and it is not repeatable out of
    sample on names that have not yet been selected for surviving. What the
    model can claim is the EXCESS above that null, and the z-score of the excess
    against the spread of the null distribution.
    """
    a = np.asarray([s for s in np.asarray(null_sharpes, dtype=float)
                    if np.isfinite(s)])
    if not np.isfinite(sharpe) or a.size < 10:
        return {}
    med = float(np.median(a))
    sd = float(a.std(ddof=1))
    return {"null_sharpe_median": med,
            "null_sharpe_p95": float(np.percentile(a, 95)),
            "null_sharpe_sd": sd,
            "excess_sharpe": float(sharpe - med),
            "excess_z": float((sharpe - med) / sd) if sd > 0 else np.nan}


def newey_west_alpha(port: pd.Series, bench: pd.Series, lags: int = 3) -> dict:
    """Alpha/beta vs a benchmark with Newey-West standard errors."""
    df = pd.concat([port.rename("p"), bench.rename("b")], axis=1).dropna()
    if len(df) < 6:
        return {}
    import statsmodels.api as sm
    X = sm.add_constant(df["b"].to_numpy())
    m = sm.OLS(df["p"].to_numpy(), X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"alpha_monthly": float(m.params[0]), "alpha_t": float(m.tvalues[0]),
            "beta": float(m.params[1]), "alpha_p": float(m.pvalues[0])}


def block_bootstrap_sharpe(monthly: pd.Series, n: int = 1000, block: int = 3,
                           seed: int = 7) -> dict:
    r = monthly.dropna().to_numpy()
    if len(r) < block * 2:
        return {}
    rng = np.random.default_rng(seed)
    out = []
    n_blocks = int(np.ceil(len(r) / block))
    for _ in range(n):
        starts = rng.integers(0, len(r) - block, size=n_blocks)
        sample = np.concatenate([r[s:s + block] for s in starts])[:len(r)]
        if sample.std() > 0:
            out.append(sample.mean() / sample.std() * np.sqrt(TRADING_MONTHS))
    if not out:
        return {}
    return {"sharpe_p05": float(np.percentile(out, 5)),
            "sharpe_p50": float(np.percentile(out, 50)),
            "sharpe_p95": float(np.percentile(out, 95)),
            "prob_sharpe_gt_0": float(np.mean(np.array(out) > 0))}
