"""Phase 5 — covariance estimation.

With ~500 names and ~250 days the sample covariance is numerically garbage, so
we use both fixes the spec calls for:
  * Ledoit-Wolf shrinkage toward a structured target, and
  * Random-Matrix-Theory denoising — clip correlation eigenvalues below the
    Marchenko-Pastur upper edge (noise) to their average, keep the signal ones.
The RMT-denoised covariance is returned by default; PCA eigenvalues are exposed
for factor-exposure reporting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def ledoit_wolf_cov(returns: pd.DataFrame) -> np.ndarray:
    from sklearn.covariance import LedoitWolf
    r = returns.dropna(how="all").fillna(0.0).to_numpy()
    return LedoitWolf().fit(r).covariance_


def rmt_denoise_cov(returns: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """Marchenko-Pastur eigenvalue clipping on the correlation matrix, rescaled
    by sample vols → denoised covariance. Returns (cov, info)."""
    r = returns.dropna(how="all").fillna(0.0)
    X = r.to_numpy()
    T, N = X.shape
    std = X.std(axis=0, ddof=1)
    std[std == 0] = 1e-8
    corr = np.corrcoef(X, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)

    vals, vecs = np.linalg.eigh(corr)
    q = N / max(T, 1)
    lam_plus = (1 + np.sqrt(q)) ** 2                 # MP noise upper edge
    noise = vals < lam_plus
    if noise.any():                                   # flatten the noise bulk
        vals[noise] = vals[noise].mean()
    denoised = (vecs * vals) @ vecs.T
    d = np.sqrt(np.clip(np.diag(denoised), 1e-12, None))
    denoised = denoised / np.outer(d, d)             # renormalise to a correlation
    np.fill_diagonal(denoised, 1.0)
    cov = denoised * np.outer(std, std)
    info = {"n_assets": N, "n_obs": T, "lambda_plus": float(lam_plus),
            "n_signal_eigen": int((~noise).sum())}
    return cov, info


def portfolio_vol(weights: np.ndarray, cov: np.ndarray, ann: float = 252.0) -> float:
    """Ex-ante annualised volatility from a daily-returns covariance."""
    return float(np.sqrt(max(weights @ cov @ weights, 0.0)) * np.sqrt(ann))
