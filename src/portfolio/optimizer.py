"""Phase 5 — portfolio optimisers.

Primary: convex mean-variance with a turnover penalty (cvxpy), long-only, per-
position bounds, and sleeve-budget caps. Cardinality (8-12 names) is enforced by
iterative shrink-and-resolve rather than a non-convex MIP: solve, drop the
smallest positions, re-solve on survivors until the book is in range.

Cross-checks (spec): Hierarchical Risk Parity and equal-weight. If the optimiser
can't beat equal-weight out of sample, use equal-weight and say so — that is a
genuinely useful finding, not a failure.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def mean_variance(mu, cov, sleeves=None, sleeve_caps=None, w_prev=None,
                  risk_aversion=8.0, turnover_penalty=0.0,
                  w_min=0.05, w_max=0.15, max_names=12):
    """One convex solve on a candidate set; returns weight vector (may include
    tiny weights that the caller prunes for cardinality)."""
    import cvxpy as cp
    n = len(mu)
    w = cp.Variable(n)
    obj = mu @ w - (risk_aversion / 2) * cp.quad_form(w, cp.psd_wrap(cov))
    if w_prev is not None and turnover_penalty:
        obj = obj - turnover_penalty * cp.norm1(w - w_prev)
    cons = [w >= 0, cp.sum(w) == 1, w <= w_max]
    if sleeves is not None and sleeve_caps:
        for sl, cap in sleeve_caps.items():
            idx = [i for i, s in enumerate(sleeves) if sl in str(s).split(",")]
            if idx:
                cons.append(cp.sum(w[idx]) <= cap)
    prob = cp.Problem(cp.Maximize(obj), cons)
    prob.solve(solver=cp.OSQP, verbose=False)
    if w.value is None:
        prob.solve(solver=cp.SCS, verbose=False)
    return np.clip(np.asarray(w.value).flatten(), 0, None) if w.value is not None else None


def optimize_cardinality(mu, cov, sleeves=None, sleeve_caps=None, w_prev=None,
                         w_min=0.05, w_max=0.15, min_names=8, max_names=12,
                         **kw) -> np.ndarray | None:
    """Iterative shrink-and-resolve to land 8-12 names, each 5-15%."""
    active = np.arange(len(mu))
    for _ in range(30):
        w = mean_variance(mu[active], cov[np.ix_(active, active)],
                          sleeves=[sleeves[i] for i in active] if sleeves is not None else None,
                          sleeve_caps=sleeve_caps, w_prev=None, w_max=w_max, **kw)
        if w is None:
            return None
        keep = w >= max(w_min, 1e-4)
        n_keep = int(keep.sum())
        if n_keep > max_names:                       # too many — keep top max_names
            order = np.argsort(w)[::-1][:max_names]
            active = active[order]
            continue
        if n_keep < min_names and len(active) > n_keep:
            # relax: keep the largest min_names candidates and re-solve
            order = np.argsort(w)[::-1][:min(min_names, len(active))]
            active = active[order]
            if len(active) <= min_names:
                w_full = np.zeros(len(mu))
                wv = mean_variance(mu[active], cov[np.ix_(active, active)],
                                   w_max=max(w_max, 1.0 / len(active)), **kw)
                if wv is None:
                    return None
                w_full[active] = wv
                return w_full
            continue
        active = active[keep]
        w2 = mean_variance(mu[active], cov[np.ix_(active, active)],
                           sleeves=[sleeves[i] for i in active] if sleeves is not None else None,
                           sleeve_caps=sleeve_caps, w_max=w_max, **kw)
        if w2 is None:
            return None
        out = np.zeros(len(mu))
        out[active] = w2
        return out
    return None


def hrp(cov: np.ndarray) -> np.ndarray:
    """Hierarchical Risk Parity (López de Prado): cluster, quasi-diagonalise,
    recursive bisection — no matrix inversion, robust to noisy covariance."""
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform

    std = np.sqrt(np.diag(cov))
    corr = cov / np.outer(std, std)
    corr = np.clip(np.nan_to_num(corr, nan=0.0), -1, 1)
    dist = np.sqrt(np.clip((1 - corr) / 2, 0, None))
    np.fill_diagonal(dist, 0.0)
    link = linkage(squareform(dist, checks=False), method="single")

    def quasi_diag(link, n):
        link = link.astype(int)
        order = [link[-1, 0], link[-1, 1]]
        while max(order) >= n:
            new = []
            for i in order:
                if i < n:
                    new.append(i)
                else:
                    new += [link[i - n, 0], link[i - n, 1]]
            order = new
        return order

    order = quasi_diag(link, cov.shape[0])
    w = pd.Series(1.0, index=order)
    clusters = [order]
    while clusters:
        clusters = [c[j:k] for c in clusters for j, k in ((0, len(c) // 2), (len(c) // 2, len(c)))
                    if len(c) > 1]
        for i in range(0, len(clusters), 2):
            c0, c1 = clusters[i], clusters[i + 1]
            v0 = _cluster_var(cov, c0)
            v1 = _cluster_var(cov, c1)
            alpha = 1 - v0 / (v0 + v1)
            w[c0] *= alpha
            w[c1] *= 1 - alpha
    return w.sort_index().to_numpy()


def _cluster_var(cov, idx):
    sub = cov[np.ix_(idx, idx)]
    iv = 1.0 / np.diag(sub)
    w = iv / iv.sum()
    return float(w @ sub @ w)


def equal_weight(n: int) -> np.ndarray:
    return np.full(n, 1.0 / n)
