"""Evaluate a claims amount baseline on the most recent transaction months."""

import math

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .data_loader import VEHICLE_FEATURES

MAX_FIT_ROWS = 200_000
RANDOM_SEED = 42


def _score(actual, predicted):
    errors = predicted - actual
    positive = actual > 0
    return {
        "mae": float(np.abs(errors).mean()),
        "rmse": float(np.sqrt(np.square(errors).mean())),
        "mae_on_positive_claims": (
            float(np.abs(errors[positive]).mean()) if positive.any() else None
        ),
        "mean_predicted_claim": float(predicted.mean()),
    }


def evaluate_claims_model(frame):
    """Compare a training-mean baseline and a Poisson-loss regressor.

    The model predicts nonnegative claims per record. Negative adjustments are
    excluded from this evaluation only. The last 20% of observed transaction
    months are held out in full, with a minimum holdout of one month.
    """
    required = {"TransactionMonth", "TotalClaims"}
    if missing := required.difference(frame.columns):
        raise ValueError(f"Missing modeling columns: {', '.join(sorted(missing))}")

    months = (
        pd.to_datetime(frame["TransactionMonth"], format="mixed", errors="coerce", utc=True)
        .dt.tz_localize(None)
        .dt.to_period("M")
    )
    claims = pd.to_numeric(frame["TotalClaims"], errors="coerce").astype(float)
    valid_month = months.notna()
    valid_amount = np.isfinite(claims)
    nonnegative = claims >= 0
    eligible = valid_month & valid_amount & nonnegative
    report = {
        "input_rows": len(frame),
        "eligible_rows": int(eligible.sum()),
        "excluded_invalid_months": int((~valid_month).sum()),
        "excluded_invalid_claim_amounts": int((valid_month & ~valid_amount).sum()),
        "excluded_negative_claim_adjustments": int((valid_month & valid_amount & ~nonnegative).sum()),
    }

    months = months.loc[eligible]
    observed_months = pd.PeriodIndex(months.unique()).sort_values()
    if len(observed_months) < 2:
        return {
            **report,
            "status": "insufficient_data",
            "reason": "At least two valid transaction months are needed for a time holdout.",
        }

    holdout_months = max(1, math.ceil(len(observed_months) * 0.2))
    holdout_start = observed_months[-holdout_months]
    is_holdout = (months >= holdout_start).to_numpy()
    train_positions = np.flatnonzero(~is_holdout)
    amounts = claims.loc[eligible].to_numpy()
    train_claims = amounts[train_positions]
    actual = amounts[is_holdout]
    baseline = np.full(len(actual), train_claims.mean())
    report.update({
        "status": "baseline_only",
        "train_end_month": str(observed_months[-holdout_months - 1]),
        "holdout_start_month": str(holdout_start),
        "holdout_end_month": str(observed_months[-1]),
        "train_rows": len(train_positions),
        "holdout_rows": len(actual),
        "holdout_positive_claims": int((actual > 0).sum()),
        "holdout_mean_claim": float(actual.mean()),
        "training_mean_baseline": _score(actual, baseline),
    })

    fit_positions = train_positions
    if len(fit_positions) > MAX_FIT_ROWS:
        generator = np.random.default_rng(RANDOM_SEED)
        fit_positions = generator.choice(fit_positions, MAX_FIT_ROWS, replace=False)
    fit_claims = amounts[fit_positions]
    if not np.any(fit_claims > 0):
        return {**report, "reason": "The model fitting sample has no positive claims."}

    # These inputs are expected to be available before a claim. Identifiers,
    # realized premiums, and potentially post-claim flags are excluded.
    present = [column for column in VEHICLE_FEATURES if column in frame.columns]
    features = frame.loc[eligible, present].apply(pd.to_numeric, errors="coerce")
    features = features.replace([np.inf, -np.inf], np.nan)
    varying = features.iloc[fit_positions].nunique().gt(1)
    feature_names = varying[varying].index.to_list()
    if not feature_names:
        return {**report, "reason": "There are no supported numeric features that vary in the training sample."}

    features = features[feature_names]
    model = HistGradientBoostingRegressor(
        loss="poisson",
        max_iter=60,
        max_leaf_nodes=15,
        early_stopping=False,
        random_state=RANDOM_SEED,
    )
    model.fit(features.iloc[fit_positions], fit_claims)
    predicted = model.predict(features.loc[is_holdout])
    return {
        **report,
        "status": "ok",
        "model_fit_rows": len(fit_positions),
        "features": feature_names,
        "poisson_gradient_boosting": _score(actual, predicted),
    }
