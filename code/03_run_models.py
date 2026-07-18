#!/usr/bin/env python3
"""Run leakage-controlled rolling-origin forecasts for the public NHS panel.

The primary analysis forecasts the target month from the latest data month
three calendar months earlier, matching the documented two-month publication
delay. Model fitting for each forecast origin uses only rows whose outcomes
would already be observable by that origin.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SEED = 20260717
BOOTSTRAP_REPS = 2000
NUMERIC_FEATURES = [
    "aware_lag0",
    "aware_lag1",
    "aware_lag2",
    "aware_lag3",
    "aware_lag6",
    "aware_lag12",
    "aware_roll3_mean",
    "aware_roll6_mean",
    "aware_roll12_mean",
    "aware_roll3_std",
    "aware_roll6_std",
    "aware_delta1",
    "aware_delta3",
    "aware_slope3",
    "iv_lag0",
    "iv_lag1",
    "iv_lag2",
    "iv_lag3",
    "iv_roll3_mean",
    "log_aware_total_ddd",
    "log_aware_total_ddd_lag1",
    "log_aware_total_ddd_delta1",
    "target_month_sin",
    "target_month_cos",
    "target_time_index",
]
CATEGORICAL_FEATURES = ["trust_code"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@dataclass(frozen=True)
class ModelSpec:
    name: str
    factory: Callable[[], object]
    configuration: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--package-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument("--bootstrap-reps", type=int, default=BOOTSTRAP_REPS)
    return parser.parse_args()


def make_preprocessor(
    trust_categories: list[str] | None = None,
) -> ColumnTransformer:
    encoder_categories: str | list[list[str]] = (
        "auto" if trust_categories is None else [list(trust_categories)]
    )
    return ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(
                    categories=encoder_categories,
                    handle_unknown="error",
                    drop="first",
                    sparse_output=False,
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        sparse_threshold=0,
    )


def make_pipeline(
    estimator: object,
    trust_categories: list[str] | None = None,
) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", make_preprocessor(trust_categories)),
            ("model", estimator),
        ]
    )


def build_origin_frame(panel: pd.DataFrame, horizon: int) -> pd.DataFrame:
    frame = panel.sort_values(["trust_code", "month"]).copy()
    group = frame.groupby("trust_code", sort=False)

    for lag in [0, 1, 2, 3, 6, 12]:
        frame[f"aware_lag{lag}"] = (
            frame["aware_pct"] if lag == 0 else group["aware_pct"].shift(lag)
        )
    for lag in [0, 1, 2, 3]:
        frame[f"iv_lag{lag}"] = (
            frame["iv_pct"] if lag == 0 else group["iv_pct"].shift(lag)
        )

    for window in [3, 6, 12]:
        frame[f"aware_roll{window}_mean"] = group["aware_pct"].transform(
            lambda series: series.rolling(window, min_periods=window).mean()
        )
    for window in [3, 6]:
        frame[f"aware_roll{window}_std"] = group["aware_pct"].transform(
            lambda series: series.rolling(window, min_periods=window).std(ddof=0)
        )
    frame["iv_roll3_mean"] = group["iv_pct"].transform(
        lambda series: series.rolling(3, min_periods=3).mean()
    )
    frame["aware_delta1"] = frame["aware_lag0"] - frame["aware_lag1"]
    frame["aware_delta3"] = frame["aware_lag0"] - frame["aware_lag3"]
    frame["aware_slope3"] = (frame["aware_lag0"] - frame["aware_lag2"]) / 2

    log_volume = np.log1p(
        frame["aware_denominator_ddd"].where(frame["aware_denominator_ddd"] > 0)
    )
    frame["log_aware_total_ddd"] = log_volume
    frame["log_aware_total_ddd_lag1"] = log_volume.groupby(frame["trust_code"]).shift(1)
    frame["log_aware_total_ddd_delta1"] = (
        frame["log_aware_total_ddd"] - frame["log_aware_total_ddd_lag1"]
    )

    frame["origin_month"] = frame["month"]
    frame["target_month"] = frame["origin_month"] + pd.DateOffset(months=horizon)
    frame["aware_target"] = group["aware_pct"].shift(-horizon)
    frame["iv_target"] = group["iv_pct"].shift(-horizon)
    frame["aware_persistence"] = frame["aware_lag0"]
    frame["aware_rolling3"] = frame["aware_roll3_mean"]
    frame["iv_persistence"] = frame["iv_lag0"]
    frame["iv_rolling3"] = frame["iv_roll3_mean"]
    seasonal_lag = 12 - horizon
    frame["aware_seasonal"] = group["aware_pct"].shift(seasonal_lag)
    frame["iv_seasonal"] = group["iv_pct"].shift(seasonal_lag)

    target_month_number = frame["target_month"].dt.month
    frame["target_month_sin"] = np.sin(2 * np.pi * target_month_number / 12)
    frame["target_month_cos"] = np.cos(2 * np.pi * target_month_number / 12)
    frame["target_time_index"] = (
        (frame["target_month"].dt.year - 2019) * 12
        + frame["target_month"].dt.month
        - 1
    )
    return frame


def complete_feature_mask(frame: pd.DataFrame) -> pd.Series:
    numeric_complete = np.isfinite(frame[NUMERIC_FEATURES]).all(axis=1)
    categorical_complete = frame[CATEGORICAL_FEATURES].notna().all(axis=1)
    return numeric_complete & categorical_complete


def continuous_predictions(
    frame: pd.DataFrame,
    horizon: int,
    target_months: list[pd.Timestamp],
    outcome: str,
    learned_specs: list[ModelSpec],
) -> pd.DataFrame:
    target_col = f"{outcome}_target"
    baseline_cols = {
        "persistence": f"{outcome}_persistence",
        "rolling3": f"{outcome}_rolling3",
        "seasonal_naive": f"{outcome}_seasonal",
    }
    feature_complete = complete_feature_mask(frame)
    trust_categories = sorted(frame["trust_code"].dropna().astype(str).unique())
    outputs: list[pd.DataFrame] = []
    for target_month in target_months:
        origin_month = target_month - pd.DateOffset(months=horizon)
        test_mask = frame["target_month"].eq(target_month)
        common_mask = test_mask & feature_complete & frame[target_col].notna()
        for baseline_col in baseline_cols.values():
            common_mask &= frame[baseline_col].notna()
        test = frame.loc[common_mask].copy()
        if test.empty:
            continue

        id_cols = [
            "trust_code",
            "trust_name",
            "trust_type",
            "origin_month",
            "target_month",
        ]
        for model_name, column in baseline_cols.items():
            result = test[id_cols + [target_col]].copy()
            result = result.rename(columns={target_col: "y_true"})
            result["model"] = model_name
            result["y_pred"] = test[column].clip(0, 100).to_numpy()
            result["training_cutoff"] = origin_month
            result["model_configuration"] = "prespecified baseline"
            result["clipped_low"] = False
            result["clipped_high"] = False
            result["horizon"] = horizon
            result["outcome"] = outcome
            outputs.append(result)

        train_mask = (
            frame["target_month"].le(origin_month)
            & feature_complete
            & frame[target_col].notna()
        )
        train = frame.loc[train_mask]
        if train.empty or train["target_month"].max() > origin_month:
            raise AssertionError("Training outcomes cross the forecast origin")
        if train["target_month"].eq(target_month).any():
            raise AssertionError("Target month appears in both training and prediction")
        for spec in learned_specs:
            model = make_pipeline(spec.factory(), trust_categories=trust_categories)
            model.fit(train[FEATURES], train[target_col])
            raw_prediction = model.predict(test[FEATURES])
            prediction = np.clip(raw_prediction, 0, 100)
            result = test[id_cols + [target_col]].copy()
            result = result.rename(columns={target_col: "y_true"})
            result["model"] = spec.name
            result["y_pred"] = prediction
            result["training_cutoff"] = origin_month
            result["model_configuration"] = spec.configuration or spec.name
            result["clipped_low"] = raw_prediction < 0
            result["clipped_high"] = raw_prediction > 100
            result["horizon"] = horizon
            result["outcome"] = outcome
            outputs.append(result)
    if not outputs:
        return pd.DataFrame()
    return pd.concat(outputs, ignore_index=True)


def calibration_linear(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    if len(y_true) < 3 or np.nanstd(y_pred) == 0:
        return math.nan, math.nan
    design = np.column_stack([np.ones(len(y_pred)), y_pred])
    coefficients = np.linalg.lstsq(design, y_true, rcond=None)[0]
    return float(coefficients[0]), float(coefficients[1])


def moving_block_indices(
    count: int, block_length: int, rng: np.random.Generator
) -> np.ndarray:
    if count <= 0:
        raise ValueError("Cannot bootstrap an empty sequence")
    block_length = min(block_length, count)
    indices: list[int] = []
    while len(indices) < count:
        start = int(rng.integers(0, count))
        indices.extend((start + offset) % count for offset in range(block_length))
    return np.asarray(indices[:count], dtype=int)


def month_block_ci_continuous(
    frame: pd.DataFrame, reps: int, seed_offset: int, block_length: int = 3
) -> dict[str, tuple[float, float]]:
    work = frame.copy()
    work["error"] = work["y_pred"] - work["y_true"]
    work["abs_error"] = work["error"].abs()
    work["sq_error"] = work["error"] ** 2
    work["predicted_sq"] = work["y_pred"] ** 2
    work["predicted_observed"] = work["y_pred"] * work["y_true"]
    aggregates = (
        work.groupby("target_month", as_index=False)
        .agg(
            n=("error", "size"),
            abs_sum=("abs_error", "sum"),
            sq_sum=("sq_error", "sum"),
            error_sum=("error", "sum"),
            observed_sum=("y_true", "sum"),
            predicted_sum=("y_pred", "sum"),
            predicted_sq_sum=("predicted_sq", "sum"),
            predicted_observed_sum=("predicted_observed", "sum"),
        )
        .reset_index(drop=True)
    )
    rng = np.random.default_rng(SEED + seed_offset)
    samples = np.empty((reps, 5), dtype=float)
    count = len(aggregates)
    values = aggregates[
        [
            "n",
            "abs_sum",
            "sq_sum",
            "error_sum",
            "observed_sum",
            "predicted_sum",
            "predicted_sq_sum",
            "predicted_observed_sum",
        ]
    ].to_numpy()
    for index in range(reps):
        chosen = values[moving_block_indices(count, block_length, rng)]
        n = chosen[:, 0].sum()
        samples[index, 0] = chosen[:, 1].sum() / n
        samples[index, 1] = np.sqrt(chosen[:, 2].sum() / n)
        samples[index, 2] = chosen[:, 3].sum() / n
        observed_sum = chosen[:, 4].sum()
        predicted_sum = chosen[:, 5].sum()
        predicted_sq_sum = chosen[:, 6].sum()
        predicted_observed_sum = chosen[:, 7].sum()
        denominator = predicted_sq_sum - predicted_sum**2 / n
        if denominator > 0:
            slope = (
                predicted_observed_sum - predicted_sum * observed_sum / n
            ) / denominator
            samples[index, 3] = observed_sum / n - slope * predicted_sum / n
            samples[index, 4] = slope
        else:
            samples[index, 3:] = np.nan
    return {
        name: tuple(
            np.nanquantile(samples[:, position], [0.025, 0.975])
            if np.isfinite(samples[:, position]).any()
            else (math.nan, math.nan)
        )
        for position, name in enumerate(
            ["mae", "rmse", "bias", "calibration_intercept", "calibration_slope"]
        )
    }


def summarise_continuous(predictions: pd.DataFrame, reps: int) -> pd.DataFrame:
    rows: list[dict] = []
    for index, ((outcome, horizon, model), group) in enumerate(
        predictions.groupby(["outcome", "horizon", "model"], sort=True)
    ):
        error = group["y_pred"] - group["y_true"]
        intercept, slope = calibration_linear(
            group["y_true"].to_numpy(), group["y_pred"].to_numpy()
        )
        ci = month_block_ci_continuous(group, reps, index * 101)
        rows.append(
            {
                "outcome": outcome,
                "horizon": int(horizon),
                "model": model,
                "n_trust_months": int(len(group)),
                "n_target_months": int(group["target_month"].nunique()),
                "n_trusts": int(group["trust_code"].nunique()),
                "mae": float(error.abs().mean()),
                "mae_ci_low": float(ci["mae"][0]),
                "mae_ci_high": float(ci["mae"][1]),
                "rmse": float(np.sqrt(np.mean(error**2))),
                "rmse_ci_low": float(ci["rmse"][0]),
                "rmse_ci_high": float(ci["rmse"][1]),
                "bias": float(error.mean()),
                "bias_ci_low": float(ci["bias"][0]),
                "bias_ci_high": float(ci["bias"][1]),
                "calibration_intercept": intercept,
                "calibration_intercept_ci_low": float(
                    ci["calibration_intercept"][0]
                ),
                "calibration_intercept_ci_high": float(
                    ci["calibration_intercept"][1]
                ),
                "calibration_slope": slope,
                "calibration_slope_ci_low": float(ci["calibration_slope"][0]),
                "calibration_slope_ci_high": float(ci["calibration_slope"][1]),
                "clipped_low_count": int(group["clipped_low"].sum()),
                "clipped_high_count": int(group["clipped_high"].sum()),
            }
        )
    return pd.DataFrame(rows)


def assert_common_evaluation_keys(predictions: pd.DataFrame) -> None:
    key_columns = ["trust_code", "target_month"]
    for (outcome, horizon), group in predictions.groupby(["outcome", "horizon"]):
        reference: set[tuple] | None = None
        for model, model_rows in group.groupby("model"):
            keys = set(model_rows[key_columns].itertuples(index=False, name=None))
            if reference is None:
                reference = keys
            elif keys != reference:
                raise AssertionError(
                    f"Evaluation keys differ for {outcome=} {horizon=} {model=}"
                )
    if not predictions["y_pred"].between(0, 100, inclusive="both").all():
        raise AssertionError("Clipped predictions fall outside 0%-100%")
    if not predictions["training_cutoff"].eq(predictions["origin_month"]).all():
        raise AssertionError("Prediction cutoff differs from forecast origin")


def tune_regression(
    frame: pd.DataFrame,
    horizon: int,
    outcome: str,
    candidate_specs: list[ModelSpec],
    cv_months: list[pd.Timestamp],
) -> tuple[ModelSpec, pd.DataFrame]:
    rows: list[dict] = []
    for spec in candidate_specs:
        prediction = continuous_predictions(
            frame, horizon, cv_months, outcome, [spec]
        )
        learned = prediction[prediction["model"].eq(spec.name)].copy()
        monthly = (
            learned.assign(abs_error=(learned["y_pred"] - learned["y_true"]).abs())
            .groupby("target_month")["abs_error"]
            .mean()
        )
        rows.append(
            {
                "model": spec.name,
                "mean_monthly_mae": float(monthly.mean()),
                "sd_monthly_mae": float(monthly.std(ddof=1)),
                "cv_months": int(monthly.size),
                "n": int(len(learned)),
            }
        )
    scores = pd.DataFrame(rows).sort_values(["mean_monthly_mae", "model"])
    best_name = scores.iloc[0]["model"]
    return next(spec for spec in candidate_specs if spec.name == best_name), scores


def fit_binary_predictions(
    frame: pd.DataFrame,
    horizon: int,
    target_months: list[pd.Timestamp],
    threshold: float,
    model_specs: list[ModelSpec],
) -> pd.DataFrame:
    feature_complete = complete_feature_mask(frame)
    trust_categories = sorted(frame["trust_code"].dropna().astype(str).unique())
    outputs: list[pd.DataFrame] = []
    for target_month in target_months:
        origin_month = target_month - pd.DateOffset(months=horizon)
        test_mask = (
            frame["target_month"].eq(target_month)
            & feature_complete
            & frame["aware_target"].notna()
            & frame["aware_persistence"].notna()
            & frame["aware_rolling3"].notna()
            & frame["aware_seasonal"].notna()
        )
        test = frame.loc[test_mask].copy()
        if test.empty:
            continue
        y_test = test["aware_target"].gt(threshold).astype(int)
        train_mask = (
            frame["target_month"].le(origin_month)
            & feature_complete
            & frame["aware_target"].notna()
        )
        train = frame.loc[train_mask]
        if train.empty or train["target_month"].max() > origin_month:
            raise AssertionError("Binary training outcomes cross the forecast origin")
        if train["target_month"].eq(target_month).any():
            raise AssertionError("Binary target month appears in training")
        y_train = train["aware_target"].gt(threshold).astype(int)
        ids = test[
            [
                "trust_code",
                "trust_name",
                "trust_type",
                "origin_month",
                "target_month",
            ]
        ].copy()
        baseline = ids.copy()
        baseline["y_true"] = y_test.to_numpy()
        baseline["model"] = "persistence_alert"
        baseline["probability"] = test["aware_persistence"].gt(threshold).astype(float).to_numpy()
        baseline["alert"] = baseline["probability"].ge(0.5).astype(int)
        baseline["training_cutoff"] = origin_month
        baseline["model_configuration"] = "hard threshold; probability metrics not applicable"
        baseline["horizon"] = horizon
        outputs.append(baseline)

        train_state = train["aware_persistence"].gt(threshold).astype(int)
        state_counts = (
            pd.DataFrame({"state": train_state, "event": y_train})
            .groupby("state")["event"]
            .agg(["sum", "count"])
        )
        state_probability = {
            state: float((row["sum"] + 0.5) / (row["count"] + 1.0))
            for state, row in state_counts.iterrows()
        }
        overall_probability = float((y_train.sum() + 0.5) / (len(y_train) + 1.0))
        test_state = test["aware_persistence"].gt(threshold).astype(int)
        transition_probability = test_state.map(state_probability).fillna(overall_probability)
        transition = ids.copy()
        transition["y_true"] = y_test.to_numpy()
        transition["model"] = "two_state_probability"
        transition["probability"] = transition_probability.to_numpy()
        transition["alert"] = transition["probability"].ge(0.5).astype(int)
        transition["training_cutoff"] = origin_month
        transition["model_configuration"] = "Jeffreys-smoothed event rate by current alert state"
        transition["horizon"] = horizon
        outputs.append(transition)

        for spec in model_specs:
            model = make_pipeline(spec.factory(), trust_categories=trust_categories)
            model.fit(train[FEATURES], y_train)
            probability = np.clip(model.predict_proba(test[FEATURES])[:, 1], 1e-6, 1 - 1e-6)
            result = ids.copy()
            result["y_true"] = y_test.to_numpy()
            result["model"] = spec.name
            result["probability"] = probability
            result["alert"] = (probability >= 0.5).astype(int)
            result["training_cutoff"] = origin_month
            result["model_configuration"] = spec.configuration or spec.name
            result["horizon"] = horizon
            outputs.append(result)
    return pd.concat(outputs, ignore_index=True) if outputs else pd.DataFrame()


def logistic_calibration(y_true: np.ndarray, probability: np.ndarray) -> tuple[float, float]:
    if len(y_true) != len(probability):
        raise ValueError("Calibration truth and probability arrays must have equal length")
    clipped = np.clip(probability, 1e-6, 1 - 1e-6)
    logit = np.log(clipped / (1 - clipped))
    design = sm.add_constant(logit)
    fitted = sm.GLM(y_true, design, family=sm.families.Binomial()).fit()
    return float(fitted.params[0]), float(fitted.params[1])


def classification_point_metrics(frame: pd.DataFrame) -> dict:
    truth = frame["y_true"].to_numpy(dtype=int)
    alert = frame["alert"].to_numpy(dtype=int)
    probability = frame["probability"].to_numpy(dtype=float)
    tp = int(((truth == 1) & (alert == 1)).sum())
    tn = int(((truth == 0) & (alert == 0)).sum())
    fp = int(((truth == 0) & (alert == 1)).sum())
    fn = int(((truth == 1) & (alert == 0)).sum())

    def ratio(numerator: int, denominator: int) -> float:
        return numerator / denominator if denominator else math.nan

    intercept, slope = logistic_calibration(truth, probability)
    return {
        "event_prevalence": float(np.mean(truth)),
        "mean_predicted_probability": float(np.mean(probability)),
        "sensitivity": ratio(tp, tp + fn),
        "specificity": ratio(tn, tn + fp),
        "ppv": ratio(tp, tp + fp),
        "npv": ratio(tn, tn + fn),
        "brier": float(brier_score_loss(truth, probability)),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def month_block_ci_classification(
    frame: pd.DataFrame, reps: int, seed_offset: int, block_length: int = 3
) -> dict[str, tuple[float, float]]:
    month_frames = [group for _, group in frame.groupby("target_month", sort=True)]
    rng = np.random.default_rng(SEED + 50000 + seed_offset)
    names = [
        "sensitivity",
        "specificity",
        "ppv",
        "npv",
        "brier",
        "calibration_intercept",
        "calibration_slope",
        "event_prevalence",
        "mean_predicted_probability",
    ]
    samples = {name: [] for name in names}
    for _ in range(reps):
        sampled = pd.concat(
            [
                month_frames[index]
                for index in moving_block_indices(
                    len(month_frames), block_length, rng
                )
            ],
            ignore_index=True,
        )
        metrics = classification_point_metrics(sampled)
        for name in names:
            if np.isfinite(metrics[name]):
                samples[name].append(metrics[name])
    return {
        name: tuple(np.quantile(values, [0.025, 0.975]))
        if values
        else (math.nan, math.nan)
        for name, values in samples.items()
    }


def summarise_classification(predictions: pd.DataFrame, reps: int) -> pd.DataFrame:
    rows: list[dict] = []
    for index, ((horizon, model), group) in enumerate(
        predictions.groupby(["horizon", "model"], sort=True)
    ):
        point = classification_point_metrics(group)
        ci = month_block_ci_classification(group, reps, index * 211)
        if model == "persistence_alert":
            point["brier"] = math.nan
            point["calibration_intercept"] = math.nan
            point["calibration_slope"] = math.nan
            point["mean_predicted_probability"] = math.nan
            ci["brier"] = (math.nan, math.nan)
            ci["calibration_intercept"] = (math.nan, math.nan)
            ci["calibration_slope"] = (math.nan, math.nan)
            ci["mean_predicted_probability"] = (math.nan, math.nan)
        row = {
            "horizon": int(horizon),
            "model": model,
            "n_trust_months": int(len(group)),
            "n_target_months": int(group["target_month"].nunique()),
            "n_trusts": int(group["trust_code"].nunique()),
            "event_count": int(group["y_true"].sum()),
            "event_prevalence": float(group["y_true"].mean()),
            "mean_alerts_per_month": float(group.groupby("target_month")["alert"].sum().mean()),
            **point,
        }
        for name in [
            "sensitivity",
            "specificity",
            "ppv",
            "npv",
            "brier",
            "calibration_intercept",
            "calibration_slope",
            "event_prevalence",
            "mean_predicted_probability",
        ]:
            row[f"{name}_ci_low"] = float(ci[name][0])
            row[f"{name}_ci_high"] = float(ci[name][1])
        rows.append(row)
    summary = pd.DataFrame(rows)

    # The Jeffreys-smoothed two-state probability and hard persistence can have
    # different probability outputs while inducing exactly the same 0.50
    # decisions. Their classification intervals must then be identical. The
    # model-wise bootstrap streams above remain independent for genuinely
    # different classifiers; for an exactly duplicated decision rule we reuse
    # the hard-persistence classification intervals so Monte Carlo stream choice
    # cannot create a spurious discrepancy in the reported table.
    classification_metrics = ["sensitivity", "specificity", "ppv", "npv"]
    key_columns = ["trust_code", "target_month"]
    for horizon in sorted(predictions["horizon"].unique()):
        hard = predictions[
            predictions["horizon"].eq(horizon)
            & predictions["model"].eq("persistence_alert")
        ][key_columns + ["y_true", "alert"]]
        two_state = predictions[
            predictions["horizon"].eq(horizon)
            & predictions["model"].eq("two_state_probability")
        ][key_columns + ["y_true", "alert"]]
        if hard.empty or two_state.empty:
            continue
        paired = hard.merge(
            two_state,
            on=key_columns,
            how="outer",
            suffixes=("_hard", "_two_state"),
            validate="one_to_one",
            indicator=True,
        )
        if not paired["_merge"].eq("both").all():
            raise AssertionError(
                "Hard-persistence and two-state classification keys differ"
            )
        identical = (
            paired["y_true_hard"].eq(paired["y_true_two_state"]).all()
            and paired["alert_hard"].eq(paired["alert_two_state"]).all()
        )
        if not identical:
            continue
        hard_mask = summary["horizon"].eq(horizon) & summary["model"].eq(
            "persistence_alert"
        )
        two_state_mask = summary["horizon"].eq(horizon) & summary["model"].eq(
            "two_state_probability"
        )
        if hard_mask.sum() != 1 or two_state_mask.sum() != 1:
            raise AssertionError(
                "Expected one hard-persistence and one two-state summary row"
            )
        for metric in classification_metrics:
            for suffix in ["", "_ci_low", "_ci_high"]:
                column = f"{metric}{suffix}"
                summary.loc[two_state_mask, column] = summary.loc[
                    hard_mask, column
                ].iloc[0]

    return summary


def classification_calibration_table(predictions: pd.DataFrame) -> pd.DataFrame:
    probabilistic = predictions[~predictions["model"].eq("persistence_alert")].copy()
    edges = np.linspace(0, 1, 11)
    probabilistic["probability_bin"] = pd.cut(
        probabilistic["probability"],
        bins=edges,
        include_lowest=True,
        right=True,
        duplicates="drop",
    ).astype(str)
    return (
        probabilistic.groupby(["model", "probability_bin"], as_index=False)
        .agg(
            n=("y_true", "size"),
            mean_predicted_probability=("probability", "mean"),
            observed_event_rate=("y_true", "mean"),
            events=("y_true", "sum"),
        )
        .sort_values(["model", "mean_predicted_probability"])
    )


def tune_classifier(
    frame: pd.DataFrame,
    horizon: int,
    threshold: float,
    specs: list[ModelSpec],
    cv_months: list[pd.Timestamp],
) -> tuple[ModelSpec, pd.DataFrame]:
    rows: list[dict] = []
    for spec in specs:
        prediction = fit_binary_predictions(
            frame, horizon, cv_months, threshold, [spec]
        )
        learned = prediction[prediction["model"].eq(spec.name)].copy()
        monthly = learned.groupby("target_month").apply(
            lambda group: brier_score_loss(group["y_true"], group["probability"]),
            include_groups=False,
        )
        rows.append(
            {
                "model": spec.name,
                "mean_monthly_brier": float(monthly.mean()),
                "sd_monthly_brier": float(monthly.std(ddof=1)),
                "cv_months": int(monthly.size),
                "n": int(len(learned)),
            }
        )
    scores = pd.DataFrame(rows).sort_values(["mean_monthly_brier", "model"])
    best_name = scores.iloc[0]["model"]
    return next(spec for spec in specs if spec.name == best_name), scores


def paired_month_difference_ci(
    predictions: pd.DataFrame,
    model: str,
    reference: str,
    reps: int,
) -> dict:
    subset = predictions[predictions["model"].isin([model, reference])]
    wide = subset.pivot_table(
        index=["trust_code", "target_month"],
        columns="model",
        values=["y_true", "y_pred"],
        aggfunc="first",
    )
    y_true = wide[("y_true", model)].rename("y_true")
    model_abs = (wide[("y_pred", model)] - y_true).abs()
    ref_abs = (wide[("y_pred", reference)] - y_true).abs()
    paired = pd.DataFrame(
        {
            "target_month": wide.index.get_level_values("target_month"),
            "difference": model_abs.to_numpy() - ref_abs.to_numpy(),
        }
    )
    by_month = paired.groupby("target_month")["difference"].mean().to_numpy()
    rng = np.random.default_rng(SEED + 90000 + sum(map(ord, model + reference)))
    samples = np.empty(reps)
    for index in range(reps):
        samples[index] = by_month[
            moving_block_indices(len(by_month), 3, rng)
        ].mean()
    return {
        "model": model,
        "reference": reference,
        "mean_monthly_mae_difference": float(by_month.mean()),
        "ci_low": float(np.quantile(samples, 0.025)),
        "ci_high": float(np.quantile(samples, 0.975)),
        "months": int(len(by_month)),
        "interpretation": "negative favours model",
    }


def main() -> None:
    args = parse_args()
    package_dir = args.package_dir.resolve()
    processed_dir = package_dir / "data" / "processed"
    results_dir = package_dir / "results"
    tables_dir = results_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    panel = pd.read_csv(
        processed_dir / "acute_trust_month_panel.csv", parse_dates=["month"]
    )
    threshold_period = panel[
        panel["month"].between("2019-01-01", "2023-09-01")
        & panel["aware_pct"].notna()
    ]
    alert_threshold = float(threshold_period["aware_pct"].quantile(0.75))

    cv_months = list(pd.date_range("2022-01-01", "2023-10-01", freq="3MS"))
    validation_months = list(pd.date_range("2024-01-01", "2024-12-01", freq="MS"))
    model_selection_cutoff = pd.Timestamp("2024-10-01")
    test_months = list(pd.date_range("2025-01-01", "2026-04-01", freq="MS"))

    frames = {horizon: build_origin_frame(panel, horizon) for horizon in [1, 2, 3]}
    tuning_tables: list[pd.DataFrame] = []
    validation_predictions: list[pd.DataFrame] = []
    test_predictions: list[pd.DataFrame] = []
    selected_ridge: dict[int, float] = {}

    for horizon in [1, 2, 3]:
        ridge_candidates = [
            ModelSpec(
                name=f"ridge_alpha_{alpha:g}",
                factory=lambda alpha=alpha: Ridge(alpha=alpha),
            )
            for alpha in [0.1, 1.0, 10.0, 100.0, 1000.0]
        ]
        best_ridge, tuning = tune_regression(
            frames[horizon], horizon, "aware", ridge_candidates, cv_months
        )
        alpha = float(best_ridge.name.rsplit("_", 1)[1])
        selected_ridge[horizon] = alpha
        tuning.insert(0, "outcome", "aware")
        tuning.insert(1, "horizon", horizon)
        tuning_tables.append(tuning)

        learned = [
            ModelSpec(
                "ridge",
                lambda alpha=alpha: Ridge(alpha=alpha),
                configuration=f"alpha={alpha:g}",
            )
        ]
        if horizon == 3:
            learned.append(
                ModelSpec(
                    "ols",
                    lambda: LinearRegression(),
                    configuration="OLS with ODS Trust fixed effects",
                )
            )
            hgb_candidates = [
                ModelSpec(
                    name=f"hgb_leaf_{leaf}_l2_{l2:g}",
                    factory=lambda leaf=leaf, l2=l2: HistGradientBoostingRegressor(
                        learning_rate=0.05,
                        max_iter=200,
                        max_leaf_nodes=leaf,
                        min_samples_leaf=30,
                        l2_regularization=l2,
                        early_stopping=False,
                        random_state=SEED,
                    ),
                )
                for leaf in [7, 15]
                for l2 in [1.0, 10.0]
            ]
            best_hgb, hgb_tuning = tune_regression(
                frames[horizon], horizon, "aware", hgb_candidates, cv_months
            )
            hgb_tuning.insert(0, "outcome", "aware")
            hgb_tuning.insert(1, "horizon", horizon)
            tuning_tables.append(hgb_tuning)
            learned.append(
                ModelSpec("hgb", best_hgb.factory, configuration=best_hgb.name)
            )

        validation_predictions.append(
            continuous_predictions(
                frames[horizon], horizon, validation_months, "aware", learned
            )
        )
        test_predictions.append(
            continuous_predictions(
                frames[horizon], horizon, test_months, "aware", learned
            )
        )

    # Secondary IV outcome at the publication-lag-aligned horizon using separately tuned Ridge.
    iv_candidates = [
        ModelSpec(
            name=f"ridge_alpha_{alpha:g}",
            factory=lambda alpha=alpha: Ridge(alpha=alpha),
        )
        for alpha in [0.1, 1.0, 10.0, 100.0, 1000.0]
    ]
    best_iv, iv_tuning = tune_regression(
        frames[3], 3, "iv", iv_candidates, cv_months
    )
    iv_alpha = float(best_iv.name.rsplit("_", 1)[1])
    iv_tuning.insert(0, "outcome", "iv")
    iv_tuning.insert(1, "horizon", 3)
    tuning_tables.append(iv_tuning)
    iv_learned = [
        ModelSpec(
            "ridge",
            lambda: Ridge(alpha=iv_alpha),
            configuration=f"alpha={iv_alpha:g}",
        )
    ]
    validation_predictions.append(
        continuous_predictions(frames[3], 3, validation_months, "iv", iv_learned)
    )
    test_predictions.append(
        continuous_predictions(frames[3], 3, test_months, "iv", iv_learned)
    )

    validation = pd.concat(validation_predictions, ignore_index=True)
    test = pd.concat(test_predictions, ignore_index=True)
    tuning_all = pd.concat(tuning_tables, ignore_index=True)
    assert_common_evaluation_keys(validation)
    assert_common_evaluation_keys(test)
    validation.to_csv(tables_dir / "continuous_predictions_validation.csv", index=False)
    test.to_csv(tables_dir / "continuous_predictions_locked_test.csv", index=False)
    tuning_all.to_csv(tables_dir / "development_tuning_results.csv", index=False)

    validation_metrics = summarise_continuous(validation, args.bootstrap_reps)
    test_metrics = summarise_continuous(test, args.bootstrap_reps)
    validation_metrics.to_csv(
        tables_dir / "continuous_performance_validation.csv", index=False
    )
    test_metrics.to_csv(
        tables_dir / "continuous_performance_locked_test.csv", index=False
    )

    h3_validation = validation[
        validation["outcome"].eq("aware")
        & validation["horizon"].eq(3)
        & validation["target_month"].le(model_selection_cutoff)
    ]
    h3_validation_metrics = summarise_continuous(
        h3_validation, args.bootstrap_reps
    )
    h3_validation_metrics.to_csv(
        tables_dir / "continuous_performance_model_selection_2024_jan_oct.csv",
        index=False,
    )
    learned_names = ["ridge", "ols", "hgb"]
    selected_learned = (
        h3_validation_metrics[h3_validation_metrics["model"].isin(learned_names)]
        .sort_values(["mae", "model"])
        .iloc[0]["model"]
    )
    selected_overall = h3_validation_metrics.sort_values(["mae", "model"]).iloc[0][
        "model"
    ]

    # Binary probability models, tuned only in development.
    logistic_candidates = [
        ModelSpec(
            name=f"logistic_c_{c:g}",
            factory=lambda c=c: LogisticRegression(
                C=c, max_iter=3000, solver="lbfgs", random_state=SEED
            ),
        )
        for c in [0.001, 0.01, 0.1, 1.0, 10.0]
    ]
    best_logistic, logistic_tuning = tune_classifier(
        frames[3], 3, alert_threshold, logistic_candidates, cv_months
    )
    hgbc_candidates = [
        ModelSpec(
            name=f"hgbc_leaf_{leaf}_l2_{l2:g}",
            factory=lambda leaf=leaf, l2=l2: HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_iter=200,
                max_leaf_nodes=leaf,
                min_samples_leaf=30,
                l2_regularization=l2,
                early_stopping=False,
                random_state=SEED,
            ),
        )
        for leaf in [7, 15]
        for l2 in [1.0, 10.0]
    ]
    best_hgbc, hgbc_tuning = tune_classifier(
        frames[3], 3, alert_threshold, hgbc_candidates, cv_months
    )
    classifier_specs = [
        ModelSpec(
            "logistic", best_logistic.factory, configuration=best_logistic.name
        ),
        ModelSpec(
            "hgb_classifier", best_hgbc.factory, configuration=best_hgbc.name
        ),
    ]
    binary_validation = fit_binary_predictions(
        frames[3], 3, validation_months, alert_threshold, classifier_specs
    )
    binary_test = fit_binary_predictions(
        frames[3], 3, test_months, alert_threshold, classifier_specs
    )
    for binary_name, binary_frame in [
        ("validation", binary_validation),
        ("test", binary_test),
    ]:
        key_counts = binary_frame.groupby("model").size()
        if key_counts.nunique() != 1:
            raise AssertionError(f"Binary evaluation rows differ in {binary_name}")
        if not binary_frame["training_cutoff"].eq(binary_frame["origin_month"]).all():
            raise AssertionError(f"Binary cutoff differs from origin in {binary_name}")
    binary_validation.to_csv(
        tables_dir / "alert_predictions_validation.csv", index=False
    )
    binary_test.to_csv(tables_dir / "alert_predictions_locked_test.csv", index=False)
    classification_calibration_table(binary_validation).to_csv(
        tables_dir / "alert_calibration_bins_validation.csv", index=False
    )
    classification_calibration_table(binary_test).to_csv(
        tables_dir / "alert_calibration_bins_locked_test.csv", index=False
    )
    binary_validation_metrics = summarise_classification(
        binary_validation, args.bootstrap_reps
    )
    binary_test_metrics = summarise_classification(binary_test, args.bootstrap_reps)
    binary_validation_metrics.to_csv(
        tables_dir / "alert_performance_validation.csv", index=False
    )
    binary_test_metrics.to_csv(
        tables_dir / "alert_performance_locked_test.csv", index=False
    )
    classifier_tuning = pd.concat(
        [
            logistic_tuning.assign(family="logistic"),
            hgbc_tuning.assign(family="hgb_classifier"),
        ],
        ignore_index=True,
    )
    classifier_tuning.to_csv(
        tables_dir / "alert_development_tuning_results.csv", index=False
    )

    h3_test = test[test["outcome"].eq("aware") & test["horizon"].eq(3)]
    comparisons = []
    for model in ["ridge", "ols", "hgb", selected_overall]:
        if model not in set(h3_test["model"]):
            continue
        for reference in ["persistence", "rolling3"]:
            comparisons.append(
                paired_month_difference_ci(
                    h3_test, model, reference, args.bootstrap_reps
                )
            )
    pd.DataFrame(comparisons).drop_duplicates().to_csv(
        tables_dir / "paired_mae_differences_locked_test.csv", index=False
    )

    threshold_summary = {
        "calibration_period": ["2019-01-01", "2023-09-01"],
        "quantile_method": "pandas/numpy linear interpolation (R type 7 equivalent)",
        "q75_threshold_pct": alert_threshold,
        "n_valid_trust_months": int(len(threshold_period)),
        "policy_reference_30pct_role": "descriptive only; not a Trust compliance threshold",
    }
    (results_dir / "alert_threshold.json").write_text(
        json.dumps(threshold_summary, indent=2), encoding="utf-8"
    )

    model_selection = {
        "primary_horizon": 3,
        "ridge_alpha_by_horizon": selected_ridge,
        "iv_ridge_alpha_h3": iv_alpha,
        "model_selection_target_month_start": "2024-01-01",
        "model_selection_target_month_end": "2024-10-01",
        "model_selection_target_month_count": 10,
        "selected_learned_model_by_2024_jan_oct_mae": selected_learned,
        "selected_overall_model_by_2024_jan_oct_mae": selected_overall,
        "selected_logistic_candidate_by_development_brier": best_logistic.name,
        "selected_hgb_classifier_candidate_by_development_brier": best_hgbc.name,
        "alert_threshold_pct": alert_threshold,
        "random_seed": SEED,
        "bootstrap_reps": args.bootstrap_reps,
        "primary_moving_block_length_months": 3,
    }
    (results_dir / "model_selection.json").write_text(
        json.dumps(model_selection, indent=2), encoding="utf-8"
    )

    summary = {
        "model_selection": model_selection,
        "threshold": threshold_summary,
        "validation_primary_h3": h3_validation_metrics.to_dict(orient="records"),
        "locked_test_primary_h3": test_metrics[
            test_metrics["outcome"].eq("aware") & test_metrics["horizon"].eq(3)
        ].to_dict(orient="records"),
        "locked_test_alert": binary_test_metrics.to_dict(orient="records"),
    }
    (results_dir / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(model_selection, indent=2))
    print("Primary h=3 locked-test performance")
    print(
        test_metrics[
            test_metrics["outcome"].eq("aware") & test_metrics["horizon"].eq(3)
        ][["model", "n_trust_months", "n_target_months", "mae", "rmse", "bias"]]
        .sort_values("mae")
        .to_string(index=False)
    )
    print("Locked-test alert performance")
    print(
        binary_test_metrics[
            ["model", "event_prevalence", "sensitivity", "specificity", "ppv", "npv", "brier"]
        ]
        .sort_values("brier")
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
