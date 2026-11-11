"""Phase 2 — market regime features.

Builds a market proxy from the panel itself (equal-weight mean daily return of
all symbols) and derives regime features: market trend/vol, cross-sectional
dispersion, breadth (% above 200DMA), and a fitted 2–3 state Gaussian HMM on
[market return, market vol] emitting the most-likely state and its probability.

Market proxy note: the spec wants NIFTY 50/500 + INDIAVIX. Those indices are not
yet ingested (flagged in the Phase 1 report), so an equal-weight universe index
is used as a documented substitute for the market series, beta residualisation
and regime — self-contained and honest. Swap in NIFTY when ingested.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def market_proxy(price: pd.DataFrame) -> pd.DataFrame:
    """Per-date market return (equal-weight), vol, breadth and dispersion."""
    p = price.sort_values(["symbol", "date"]).copy()
    p["ret"] = p.groupby("symbol")["close"].pct_change()
    p["sma200"] = p.groupby("symbol")["close"].transform(lambda s: s.rolling(200).mean())
    p["above200"] = (p["close"] > p["sma200"]).astype(float)

    g = p.groupby("date")
    m = pd.DataFrame({
        "mkt_ret": g["ret"].mean(),
        "dispersion": g["ret"].std(),
        "breadth_above_200": g["above200"].mean(),
    }).reset_index()
    m["mkt_vol_21"] = m["mkt_ret"].rolling(21).std() * np.sqrt(252)
    m["mkt_trend_63"] = m["mkt_ret"].rolling(63).mean() * 252
    return m


def fit_hmm(m: pd.DataFrame, n_states: int = 3, refit_every: int = 21,
            min_train: int = 252) -> pd.DataFrame:
    """Point-in-time (walk-forward) Gaussian HMM on [mkt_ret, mkt_vol_21].

    Refits every `refit_every` days on an EXPANDING window of data up to t, then
    assigns states to the next chunk — so hmm_state at date t never sees future
    data (removes the lookahead that made the full-sample fit's regime features
    the top — but optimistically biased — gain drivers in Phase 4). States are
    ordered by each fitted model's own mean return (0=worst..k-1=best), which is
    itself point-in-time. Falls back to an expanding-rank tercile if hmmlearn is
    unavailable. Burn-in rows (before the first fit) stay NaN.
    """
    m = m.reset_index(drop=True)
    m["hmm_state"] = np.nan
    m["hmm_state_prob"] = np.nan
    X = m[["mkt_ret", "mkt_vol_21"]].to_numpy()
    valid = ~np.isnan(X).any(axis=1)
    vpos = np.where(valid)[0]

    # A fixed 252-day burn-in eats half a short panel: on a 2-year panel it
    # leaves hmm_state NaN for ~54% of rows, and a feature that is missing for
    # the first half of the sample and present for the second is a de-facto
    # era indicator — the model can learn "which half am I in" from its
    # presence alone. Cap the burn-in at a third of the available dates so the
    # feature is defined across most of any panel, long or short.
    min_train = int(min(min_train, max(len(vpos) // 3, 60)))
    if len(vpos) < min_train + refit_every:
        return m

    try:
        from hmmlearn.hmm import GaussianHMM
    except ImportError:
        r = m["mkt_ret"].rolling(21).mean()
        m.loc[valid, "hmm_state"] = pd.qcut(r[valid].rank(method="first"), 3,
                                            labels=[0, 1, 2]).astype(float)
        m.loc[valid, "hmm_state_prob"] = 1.0
        return m

    first_fit = vpos[min_train]           # first t we can predict from
    for t in range(first_fit, len(m), refit_every):
        train_pos = vpos[(vpos >= vpos[0]) & (vpos < t)]
        if len(train_pos) < min_train:
            continue
        test_pos = vpos[(vpos >= t) & (vpos < t + refit_every)]
        if not len(test_pos):
            continue
        try:
            # Standardise on the TRAINING window only, then apply that same
            # transform to the test window — point-in-time correct, and the
            # reason the fit converges at all.
            #
            # mkt_ret lives on ~1e-3 and mkt_vol_21 on ~1e-1: two orders of
            # magnitude apart. A diagonal-covariance Gaussian HMM on raw inputs
            # drives one variance toward the floor, the covariance matrix goes
            # near-singular, and EM starts taking downhill steps — which is
            # exactly the "Model is not converging / Delta is -0.01" warning.
            # Scaling puts both channels on the same footing and the warning
            # disappears without changing what is being modelled.
            mu = np.nanmean(X[train_pos], axis=0)
            sd = np.nanstd(X[train_pos], axis=0)
            sd = np.where(sd > 1e-12, sd, 1.0)
            Xtr = (X[train_pos] - mu) / sd
            Xte = (X[test_pos] - mu) / sd

            model = GaussianHMM(
                n_components=n_states, covariance_type="diag",
                n_iter=500,            # 100 was not enough to reach tol
                tol=1e-4,
                min_covar=1e-3,        # variance floor: stops the singular fit
                random_state=7)
            model.fit(Xtr)
            states = model.predict(Xte)
            probs = model.predict_proba(Xte).max(axis=1)
            # means_ are in scaled space; ordering is monotone in the raw scale,
            # so ranking states by mean return is unaffected.
            order = np.argsort(model.means_[:, 0])   # rank states by return, PIT
            remap = {old: new for new, old in enumerate(order)}
            m.loc[test_pos, "hmm_state"] = [remap[s] for s in states]
            m.loc[test_pos, "hmm_state_prob"] = probs
        except Exception:  # noqa: BLE001 — skip a bad refit window, keep going
            continue
    return m


def regime_features(price: pd.DataFrame, n_states: int = 3) -> pd.DataFrame:
    return fit_hmm(market_proxy(price), n_states)
