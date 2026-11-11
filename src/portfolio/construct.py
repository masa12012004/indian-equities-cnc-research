"""Phase 5 — portfolio construction pipeline (reused by Phases 6 and 7).

build_portfolio(asof) is the single entry point: score the model as of a date,
turn probabilities into shrunk expected returns, estimate a denoised covariance,
optimise to 8-12 names under sleeve/sector/position constraints, apply the risk
controls (correlation cap, regime cash floor, fractional Kelly), and round to
integer share counts.

Everything here uses only information available at `asof` — the feature store is
point-in-time and the model is loaded from disk, so the same function serves
both the backtest (Phase 6) and the live dry-run (Phase 7).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.ingest import store
from src.orchestration.config import PROJECT_ROOT, get_config
from src.portfolio import expected_returns as er
from src.portfolio import optimizer, risk, sizing

MODEL_PATH = PROJECT_ROOT / "data" / "models" / "phase4_model.joblib"

SLEEVE_BUDGETS = {"S1": 0.30, "S2": 0.25, "S3": 0.20, "S4": 0.15, "S5": 0.10}
SLEEVE_TOLERANCE = 0.10          # +/- band on each budget
SECTOR_CAP = 0.30
MIN_NAMES, MAX_NAMES = 8, 12
W_MIN, W_MAX = 0.05, 0.15
TARGET_VOL = 0.14                # ex-ante annualised

# Minimum 21-day average daily traded value, in rupees. At Rs.1cr/day a
# Rs.15,000 position is 0.15% of a day's volume — small enough that the
# slippage model is believable. Raise this as capital grows: the cap that
# matters is position size as a fraction of ADV, not an absolute floor.
MIN_TURNOVER_INR = 1e7


_MODEL_CACHE: dict = {}


def load_model() -> dict:
    if not _MODEL_CACHE:
        import joblib
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"{MODEL_PATH} missing — run `... train` (Phase 4) first.")
        _MODEL_CACHE.update(joblib.load(MODEL_PATH))
    return _MODEL_CACHE


def set_model(artifact: dict | None) -> None:
    """Override the model used by build_portfolio.

    Needed for honest train/test/validation splits: the segment backtests must
    score with a model fitted ONLY on the training window, not the production
    model that has seen the whole panel. Pass None to fall back to disk.
    """
    _MODEL_CACHE.clear()
    if artifact:
        _MODEL_CACHE.update(artifact)


@dataclass
class Portfolio:
    asof: pd.Timestamp
    holdings: pd.DataFrame                    # symbol, shares, price, value, weight, sleeve, stop
    cash_inr: float
    capital_inr: float
    regime_state: float | None
    cash_floor: float
    ex_ante_vol: float
    method: str = "mean_variance"
    diagnostics: dict = field(default_factory=dict)

    @property
    def n_positions(self) -> int:
        return int((self.holdings["shares"] > 0).sum()) if len(self.holdings) else 0

    def weights_by(self, col: str) -> dict:
        if not len(self.holdings):
            return {}
        h = self.holdings[self.holdings["shares"] > 0]
        return (h.groupby(col)["weight_actual"].sum() / max(h["weight_actual"].sum(), 1e-9)).to_dict()


def _feature_snapshot(con, asof: pd.Timestamp, lookback_days: int = 5) -> pd.DataFrame:
    """Latest feature row per symbol at or just before `asof`."""
    q = """
        SELECT * FROM features
        WHERE date <= ? AND date >= ? - INTERVAL 10 DAY
    """
    df = con.execute(q, [asof, asof]).df()
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").groupby("symbol", as_index=False).last()


def _returns_matrix(con, symbols: list[str], asof: pd.Timestamp,
                    window: int = 252) -> pd.DataFrame:
    q = ("SELECT symbol, date, close FROM ohlcv WHERE date <= ? AND symbol IN ({}) "
         "ORDER BY date").format(",".join("?" * len(symbols)))
    px = con.execute(q, [asof] + list(symbols)).df()
    if px.empty:
        return pd.DataFrame()
    px["date"] = pd.to_datetime(px["date"])
    wide = px.pivot_table(index="date", columns="symbol", values="close").tail(window + 1)
    return wide.pct_change(fill_method=None).dropna(how="all")


def build_portfolio(asof, capital: float | None = None, method: str = "mean_variance",
                    con=None, universe: pd.DataFrame | None = None,
                    news_veto: set[str] | None = None,
                    max_names: int | None = None) -> Portfolio:
    """Construct the target book as of `asof`.

    `max_names` overrides the module default for this call only. It exists so
    Phase 6 can sweep a genuine variant grid for the CSCV overfitting test —
    book size is a real design choice a researcher would tune, so it belongs in
    the grid whose selection PBO is meant to police.
    """
    close_con = con is None
    con = con or store.connect(read_only=True)
    try:
        asof = pd.Timestamp(asof)
        cfg = get_config()
        capital = capital or float(cfg.settings["project"]["capital_inr"])
        art = load_model()

        snap = _feature_snapshot(con, asof)
        if snap.empty:
            return Portfolio(asof, pd.DataFrame(), capital, capital, None, 1.0, 0.0, method,
                             {"reason": "no features at asof"})

        if universe is None:
            universe = con.execute("SELECT nse_symbol, sleeves, n_screens_hit FROM universe").df()
        snap = snap.merge(universe, left_on="symbol", right_on="nse_symbol", how="inner")
        if news_veto:
            snap = snap[~snap["symbol"].isin(news_veto)]
        if snap.empty:
            return Portfolio(asof, pd.DataFrame(), capital, capital, None, 1.0, 0.0, method,
                             {"reason": "universe empty after veto"})

        # ---- model scoring ----
        X = snap.reindex(columns=art["features"]).astype("float32")
        # MUST be predict_proba: the primary model is an LGBMClassifier, so
        # .predict() would return 0/1 class labels and the whole ranking would
        # collapse into alphabetical tie-breaking.
        raw = np.asarray(art["model"].predict_proba(X)[:, 1], dtype=float)
        # Isotonic calibration is monotone but saturates at the extremes, so we
        # RANK on the raw probability and use the calibrated one only for sizing.
        snap["score_raw"] = raw
        proba = np.clip(art["calibrator"].predict(raw), 0.0, 1.0)
        meta_conf = None
        if art.get("meta") is not None:
            try:
                meta_conf = np.clip(art["meta"].predict_proba(X)[:, 1], 0.0, 1.0)
            except Exception:  # noqa: BLE001 — meta is optional
                meta_conf = None
        snap["proba"] = proba
        snap["meta_conf"] = meta_conf if meta_conf is not None else 1.0

        # ---- hard eligibility screens (bias filters) ----
        elig = snap.copy()
        px_now = _latest_prices(con, elig["symbol"].tolist(), asof)
        elig = elig.merge(px_now, on="symbol", how="inner")
        elig = elig[(elig["price"] >= 50) & (elig["price"] <= 5000)]
        # LIQUIDITY FLOOR. Without this the book fills with SME/microcaps whose
        # modelled 10bps slippage is fiction — and the backtest is then most
        # optimistic exactly where execution is worst. turnover_21 is the 21-day
        # mean of close*volume, i.e. rupees traded per day.
        if "turnover_21" in elig:
            elig = elig[elig["turnover_21"].fillna(0.0) >= MIN_TURNOVER_INR]
        if "dist_sma200_sig" in elig:
            elig = elig[elig["dist_sma200_sig"].fillna(-9) > 0]      # long-only above 200DMA
        if elig.empty:
            return Portfolio(asof, pd.DataFrame(), capital, capital, None, 1.0, 0.0, method,
                             {"reason": "no eligible names above 200DMA"})

        # Candidate set: top by RAW score, but SLEEVE-AWARE. Taking a flat top-40
        # lets one sleeve (usually S3, the largest screen) swamp the pool, which
        # makes the sleeve-budget constraint infeasible and silently drops it.
        # Instead take each sleeve's share of the pool in proportion to its
        # capital budget, then backfill by score.
        cand = _sleeve_aware_candidates(elig, pool=40)

        rets = _returns_matrix(con, cand["symbol"].tolist(), asof)
        cols = [c for c in cand["symbol"] if c in rets.columns]
        cand = cand[cand["symbol"].isin(cols)].reset_index(drop=True)
        rets = rets[cand["symbol"].tolist()]

        # ---- expected returns & covariance ----
        # Edge from the raw score's cross-sectional percentile (monotone in the
        # model's own ranking, immune to calibration saturation), scaled by vol
        # and shrunk hard toward the zero-alpha prior.
        pct = cand["score_raw"].rank(pct=True).to_numpy()
        vol = cand.get("vol_21", pd.Series(0.30, index=cand.index)).fillna(0.30).to_numpy()
        mu = er.expected_returns(pct, vol, meta_conf=cand["meta_conf"].to_numpy())
        cov, cov_info = risk.rmt_denoise_cov(rets)

        # ---- optimise ----
        sleeves = cand["sleeves"].fillna("").tolist()
        caps = {k: min(v + SLEEVE_TOLERANCE, 1.0) for k, v in SLEEVE_BUDGETS.items()}
        n_max = int(max_names or MAX_NAMES)
        n_min = int(min(MIN_NAMES, n_max))
        if method == "equal_weight":
            top = np.argsort(-mu)[:n_max]
            w = np.zeros(len(mu)); w[top] = 1.0 / len(top)
        elif method == "hrp":
            top = np.argsort(-mu)[:n_max]
            sub = optimizer.hrp(cov[np.ix_(top, top)])
            w = np.zeros(len(mu)); w[top] = sub
        else:
            w = optimizer.optimize_cardinality(
                mu, cov, sleeves=sleeves, sleeve_caps=caps,
                w_min=W_MIN, w_max=W_MAX, min_names=n_min, max_names=n_max,
                risk_aversion=8.0)
            if w is None:                                   # infeasible -> fallback
                top = np.argsort(-mu)[:n_max]
                w = np.zeros(len(mu)); w[top] = 1.0 / len(top)
                method = "equal_weight_fallback"

        # ---- risk controls ----
        corr = np.corrcoef(rets.fillna(0.0).to_numpy(), rowvar=False)
        w = sizing.apply_correlation_cap(w, np.nan_to_num(corr), cand["score_raw"].to_numpy())
        w = _enforce_min_names(w, cand["score_raw"].to_numpy(), n_min, W_MAX)

        regime_state = float(cand["hmm_state"].iloc[0]) if "hmm_state" in cand and \
            pd.notna(cand["hmm_state"].iloc[0]) else None
        mkt_vol = float(cand["mkt_vol_21"].iloc[0]) if "mkt_vol_21" in cand and \
            pd.notna(cand["mkt_vol_21"].iloc[0]) else None
        cash_floor = sizing.regime_cash_floor(regime_state, mkt_vol)

        # volatility targeting: scale exposure down if ex-ante vol exceeds target
        ex_ante = risk.portfolio_vol(w, cov)
        if ex_ante > TARGET_VOL and ex_ante > 0:
            cash_floor = min(0.30, max(cash_floor, 1.0 - TARGET_VOL / ex_ante))

        # ---- size to integer lots ----
        sized = sizing.size_positions(w, cand["price"].to_numpy(), capital, cash_floor)
        # amihud_21 / vol_21 / turnover_21 travel WITH the book so the execution
        # layer can charge slippage as a function of illiquidity instead of the
        # 10bps floor. They were computed in Phase 2 and then never used.
        carry = ["symbol", "sleeves", "score_raw", "proba", "meta_conf"]
        carry += [c for c in ("amihud_21", "vol_21", "turnover_21") if c in cand]
        out = pd.concat([cand[carry], sized], axis=1)
        if "atr_pct" in cand:
            atr = (cand["atr_pct"].fillna(0.03) * cand["price"]).to_numpy()
        else:
            atr = cand["price"].to_numpy() * 0.03
        out["stop_price"] = sizing.stop_levels(cand["price"].to_numpy(), atr)
        out = out[out["shares"] > 0].reset_index(drop=True)

        invested = float(out["value_inr"].sum())
        return Portfolio(asof=asof, holdings=out, cash_inr=capital - invested,
                         capital_inr=capital, regime_state=regime_state,
                         cash_floor=cash_floor,
                         ex_ante_vol=risk.portfolio_vol(
                             out["weight_actual"].to_numpy(),
                             cov[np.ix_([cand.index[cand["symbol"] == s][0] for s in out["symbol"]],
                                        [cand.index[cand["symbol"] == s][0] for s in out["symbol"]])])
                         if len(out) else 0.0,
                         method=method,
                         diagnostics={**cov_info, "candidates": len(cand),
                                      "mkt_vol": mkt_vol, "raw_ex_ante_vol": ex_ante})
    finally:
        if close_con:
            con.close()


def _enforce_min_names(w: np.ndarray, scores: np.ndarray, min_names: int,
                       w_max: float) -> np.ndarray:
    """Guarantee the book carries at least `min_names` positions.

    The convex solve plus the correlation cap can leave fewer names than the
    mandate allows (concentration is a drawdown risk, not a feature), so top up
    with the best-scoring names not yet held and renormalise.
    """
    held = int((w > 1e-6).sum())
    if held >= min_names or held == 0:
        return w
    need = min_names - held
    order = np.argsort(-scores)
    add = [i for i in order if w[i] <= 1e-6][:need]
    if not add:
        return w
    w = w.copy()
    avg = max(w[w > 1e-6].mean(), 1e-6)
    for i in add:
        w[i] = min(avg, w_max)
    return w / w.sum()


def _sleeve_aware_candidates(elig: pd.DataFrame, pool: int = 40) -> pd.DataFrame:
    """Take each sleeve's slice of the candidate pool in proportion to its
    capital budget (a name in several sleeves counts for each), then backfill
    with the best remaining names by score."""
    picked: list[pd.DataFrame] = []
    taken: set[str] = set()
    for sleeve, budget in sorted(SLEEVE_BUDGETS.items(), key=lambda kv: -kv[1]):
        quota = max(int(round(pool * budget)), MIN_NAMES // 2)
        mask = elig["sleeves"].fillna("").apply(lambda s: sleeve in str(s).split(","))
        sub = elig[mask & ~elig["symbol"].isin(taken)].nlargest(quota, "score_raw")
        if len(sub):
            picked.append(sub)
            taken |= set(sub["symbol"])
    out = pd.concat(picked) if picked else elig.nlargest(pool, "score_raw")
    if len(out) < pool:                                   # backfill by pure score
        rest = elig[~elig["symbol"].isin(set(out["symbol"]))].nlargest(pool - len(out), "score_raw")
        out = pd.concat([out, rest])
    return out.drop_duplicates("symbol").reset_index(drop=True)


def _latest_prices(con, symbols: list[str], asof: pd.Timestamp) -> pd.DataFrame:
    q = ("SELECT symbol, last(close ORDER BY date) AS price FROM ohlcv "
         "WHERE date <= ? AND symbol IN ({}) GROUP BY symbol").format(",".join("?" * len(symbols)))
    return con.execute(q, [asof] + list(symbols)).df()
