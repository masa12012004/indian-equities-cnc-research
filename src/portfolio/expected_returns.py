"""Phase 5 — expected returns from model output, shrunk hard.

Raw model probabilities are wildly overconfident as return forecasts. The spec
mandates Bayesian shrinkage toward a zero-alpha prior; we implement a
Black-Litterman-flavoured blend:

    mu = shrink * (calibrated_edge x vol_scale) + (1 - shrink) * 0

i.e. the model's cross-sectional edge is scaled by each name's own volatility
(a high-vol name needs a bigger expected move to be worth the same risk) and
then shrunk toward zero. `shrink` defaults to 0.25 — deliberately aggressive.

The edge is built from the CALIBRATED probability of the upper barrier being hit
first, converted to a signed, cross-sectionally demeaned score so the optimiser
sees relative attractiveness rather than a level it will over-trust.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def edge_from_probability(prob_up: np.ndarray) -> np.ndarray:
    """Calibrated P(upper barrier first) -> signed edge in [-1, 1]."""
    return 2.0 * np.clip(prob_up, 0.0, 1.0) - 1.0


def expected_returns(prob_up, vol_annual, horizon_days: int = 21,
                     shrink: float = 0.25, demean: bool = True,
                     meta_conf: np.ndarray | None = None) -> np.ndarray:
    """Expected residual return over the holding horizon, heavily shrunk.

    prob_up    : calibrated probability the profit-take barrier is hit first
    vol_annual : annualised realised vol per name
    meta_conf  : optional meta-label confidence in [0,1] scaling conviction
    """
    edge = edge_from_probability(np.asarray(prob_up, dtype=float))
    if demean and len(edge) > 1:
        edge = edge - np.nanmean(edge)
    if meta_conf is not None:
        edge = edge * np.clip(np.asarray(meta_conf, dtype=float), 0.0, 1.0)

    horizon_vol = np.asarray(vol_annual, dtype=float) * np.sqrt(horizon_days / 252.0)
    mu = edge * horizon_vol                      # edge expressed in return units
    mu = shrink * mu                             # shrink toward the zero-alpha prior
    return np.nan_to_num(mu, nan=0.0)


def blend_with_prior(mu: np.ndarray, prior: np.ndarray | None = None,
                     tau: float = 0.5) -> np.ndarray:
    """Black-Litterman-style blend of model views with a prior (default zero)."""
    if prior is None:
        prior = np.zeros_like(mu)
    return tau * mu + (1 - tau) * prior


def summarise(mu: np.ndarray) -> dict:
    return {"mean": float(np.mean(mu)), "std": float(np.std(mu)),
            "min": float(np.min(mu)) if len(mu) else 0.0,
            "max": float(np.max(mu)) if len(mu) else 0.0}
