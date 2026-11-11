"""Phase 4 — LightGBM training, Optuna search, meta-labelling, calibration.

Primary model: gradient-boosted trees predicting the triple-barrier
upper-barrier-first probability (CPU, small, uniqueness-weighted). Its
cross-sectional ranking selects candidates; a secondary meta-label model
predicts P(the primary pick is right) and drives position size (spec's
highest-value idea). Probabilities are isotonic-calibrated — uncalibrated
outputs destroy sizing.
"""

from __future__ import annotations

import numpy as np

BASE_PARAMS = dict(
    objective="binary", n_estimators=300, learning_rate=0.03, num_leaves=31,
    max_depth=6, min_child_samples=200, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.7, reg_lambda=5.0, n_jobs=4, verbosity=-1, force_row_wise=True,
)


def train_gbdt(X, y, w, params: dict | None = None):
    import lightgbm as lgb
    p = {**BASE_PARAMS, **(params or {})}
    model = lgb.LGBMClassifier(**p)
    model.fit(X, y, sample_weight=w)
    return model


def subsample(idx, w, cap=150_000, seed=0):
    """Uniqueness-weighted down-sample of training rows — caps CPU time and
    down-weights overlapping (redundant) labels at the same time."""
    if len(idx) <= cap:
        return idx
    rng = np.random.default_rng(seed)
    p = w[idx].astype(float)
    p = p / p.sum()
    return rng.choice(idx, size=cap, replace=False, p=p)


def optuna_search(X, y, w, y_eval, dates, cv, n_trials: int = 12, seed: int = 7):
    """Light TPE search scored by mean OOS rank-IC of prediction vs the forward
    residual return (y_eval), over a cheap subset of CPCV paths. Returns
    (best_params, n_trials_run)."""
    import optuna
    from src.models.validate import rank_ic

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    splits = list(cv.split(dates))[:3]

    def objective(trial):
        params = dict(
            num_leaves=trial.suggest_int("num_leaves", 15, 63),
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.08, log=True),
            min_child_samples=trial.suggest_int("min_child_samples", 100, 400),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 0.9),
            reg_lambda=trial.suggest_float("reg_lambda", 1.0, 20.0, log=True),
            n_estimators=200,
        )
        ics = []
        for tr, te, _ in splits:
            trs = subsample(tr, w, seed=seed)
            m = train_gbdt(X.iloc[trs], y[trs], w[trs], params)
            pr = m.predict_proba(X.iloc[te])[:, 1]
            ic = rank_ic(pr, y_eval[te], dates[te])
            if len(ic):
                ics.append(ic.mean())
        return float(np.mean(ics)) if ics else -1.0

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params, len(study.trials)


def train_meta_label(primary_proba, X_sel, fwd_sel, w_sel, params=None):
    """Secondary model: given the primary picked a name (top decile), predict
    P(forward residual > 0). Its probability scales position size later."""
    import lightgbm as lgb
    y_meta = (fwd_sel > 0).astype(int)
    p = {**BASE_PARAMS, **(params or {}), "n_estimators": 200}
    m = lgb.LGBMClassifier(**p)
    m.fit(X_sel, y_meta, sample_weight=w_sel)
    return m


def calibrate(proba_oos, y_oos):
    """Isotonic calibration + Brier score + a reliability table."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.metrics import brier_score_loss

    iso = IsotonicRegression(out_of_bounds="clip")
    cal = iso.fit_transform(proba_oos, y_oos)
    brier_raw = brier_score_loss(y_oos, proba_oos)
    brier_cal = brier_score_loss(y_oos, cal)
    # reliability: 10 bins
    import pandas as pd
    b = pd.DataFrame({"p": cal, "y": y_oos})
    b["bin"] = (b["p"] * 10).clip(0, 9).astype(int)
    rel = b.groupby("bin").agg(pred=("p", "mean"), obs=("y", "mean"),
                               n=("y", "size")).reset_index()
    return {"iso": iso, "brier_raw": brier_raw, "brier_cal": brier_cal, "reliability": rel}
