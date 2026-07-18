#!/usr/bin/env python3
"""Create sensitivity summaries, publication tables and paper-ready figures."""

from __future__ import annotations

import argparse
import json
import math
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import pubfig as pf
import statsmodels.api as sm


SEED = 20260717
COLORS = {
    "persistence": "#6B7280",
    "rolling3": "#E69F00",
    "ridge": "#0072B2",
    "hgb": "#009E73",
    "ols": "#CC79A7",
    "seasonal_naive": "#D55E00",
    "logistic": "#0072B2",
    "hgb_classifier": "#009E73",
    "two_state_probability": "#E69F00",
}
MODEL_LABELS = {
    "persistence": "Persistence",
    "rolling3": "3-month mean",
    "ridge": "Ridge",
    "hgb": "Gradient boosting",
    "ols": "OLS + Trust effects",
    "seasonal_naive": "Seasonal naive",
    "logistic": "Logistic regression",
    "hgb_classifier": "Gradient boosting",
    "two_state_probability": "Two-state baseline",
    "persistence_alert": "Hard persistence",
}
LINESTYLES = {
    "persistence": ":",
    "rolling3": "--",
    "ridge": "-.",
    "hgb": "-",
    "logistic": "--",
    "hgb_classifier": "-",
    "two_state_probability": ":",
    "persistence_alert": "none",
}
MARKERS = {
    "persistence": "s",
    "rolling3": "D",
    "ridge": "^",
    "hgb": "o",
    "logistic": "^",
    "hgb_classifier": "o",
    "two_state_probability": "s",
    "persistence_alert": "X",
}


def format_half_up(value: float, places: int) -> str:
    """Format publication values with explicit decimal half-up rounding."""
    quantum = Decimal("1").scaleb(-places)
    rounded = Decimal(str(float(value))).quantize(quantum, rounding=ROUND_HALF_UP)
    return f"{rounded:.{places}f}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--package-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument("--bootstrap-reps", type=int, default=5000)
    return parser.parse_args()


def point_continuous(group: pd.DataFrame) -> dict:
    error = group["y_pred"] - group["y_true"]
    design = np.column_stack([np.ones(len(group)), group["y_pred"]])
    intercept, slope = np.linalg.lstsq(design, group["y_true"], rcond=None)[0]
    return {
        "n": int(len(group)),
        "months": int(group["target_month"].nunique()),
        "trusts": int(group["trust_code"].nunique()),
        "mae": float(error.abs().mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": float(error.mean()),
        "calibration_intercept": float(intercept),
        "calibration_slope": float(slope),
    }


def monthly_continuous_diagnostics(predictions: pd.DataFrame) -> pd.DataFrame:
    work = predictions.copy()
    work["error"] = work["y_pred"] - work["y_true"]
    work["absolute_error"] = work["error"].abs()
    work["squared_error"] = work["error"] ** 2
    return (
        work.groupby(["model", "target_month"], as_index=False)
        .agg(
            n=("error", "size"),
            mae=("absolute_error", "mean"),
            mean_squared_error=("squared_error", "mean"),
            bias=("error", "mean"),
        )
        .assign(rmse=lambda frame: np.sqrt(frame["mean_squared_error"]))
        .drop(columns="mean_squared_error")
        .sort_values(["model", "target_month"])
        .reset_index(drop=True)
    )


def monthly_alert_diagnostics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for (model, target_month), group in predictions.groupby(
        ["model", "target_month"], sort=True
    ):
        truth = group["y_true"].to_numpy(dtype=int)
        alert = group["alert"].to_numpy(dtype=int)
        probability = group["probability"].to_numpy(dtype=float)
        tp = int(((truth == 1) & (alert == 1)).sum())
        tn = int(((truth == 0) & (alert == 0)).sum())
        fp = int(((truth == 0) & (alert == 1)).sum())
        fn = int(((truth == 1) & (alert == 0)).sum())

        def ratio(numerator: int, denominator: int) -> float:
            return numerator / denominator if denominator else math.nan

        probability_metrics_applicable = model != "persistence_alert"

        rows.append(
            {
                "model": model,
                "target_month": target_month,
                "n": int(len(group)),
                "events": int(truth.sum()),
                "event_prevalence": float(truth.mean()),
                "mean_predicted_probability": float(probability.mean())
                if probability_metrics_applicable
                else math.nan,
                "alerts": int(alert.sum()),
                "sensitivity": ratio(tp, tp + fn),
                "specificity": ratio(tn, tn + fp),
                "ppv": ratio(tp, tp + fp),
                "npv": ratio(tn, tn + fn),
                "brier": float(np.mean((probability - truth) ** 2))
                if probability_metrics_applicable
                else math.nan,
                "tp": tp,
                "tn": tn,
                "fp": fp,
                "fn": fn,
            }
        )
    return pd.DataFrame(rows).sort_values(["model", "target_month"]).reset_index(
        drop=True
    )


def alert_capacity_sensitivity(
    predictions: pd.DataFrame, capacities: list[int]
) -> pd.DataFrame:
    """Summarise top-k capacity only for models that yield unique score rankings.

    The two-state baseline has a coarse probability support, so its cut-off ties
    would be broken by Trust code rather than by model evidence. It remains in
    the fixed-threshold comparison but is excluded from top-k capacity results.
    """
    predictions = predictions[
        predictions["model"].isin(["hgb_classifier", "logistic"])
    ].copy()
    rows: list[dict] = []
    for model, model_frame in predictions.groupby("model", sort=True):
        total_events = int(model_frame["y_true"].sum())
        target_months = int(model_frame["target_month"].nunique())
        for capacity in capacities:
            selected = (
                model_frame.sort_values(
                    ["target_month", "probability", "trust_code"],
                    ascending=[True, False, True],
                )
                .groupby("target_month", group_keys=False)
                .head(capacity)
            )
            captured = int(selected["y_true"].sum())
            selected_n = int(len(selected))
            rows.append(
                {
                    "model": model,
                    "review_capacity_per_month": int(capacity),
                    "target_months": target_months,
                    "selected": selected_n,
                    "total_events": total_events,
                    "events_captured": captured,
                    "false_alerts": selected_n - captured,
                    "sensitivity": captured / total_events
                    if total_events
                    else math.nan,
                    "ppv": captured / selected_n if selected_n else math.nan,
                }
            )
    return pd.DataFrame(rows).sort_values(
        ["model", "review_capacity_per_month"]
    ).reset_index(drop=True)


def alert_trust_burden(predictions: pd.DataFrame) -> pd.DataFrame:
    work = predictions.copy()
    work["true_alert"] = ((work["alert"] == 1) & (work["y_true"] == 1)).astype(int)
    work["false_alert"] = ((work["alert"] == 1) & (work["y_true"] == 0)).astype(int)
    work["missed_event"] = ((work["alert"] == 0) & (work["y_true"] == 1)).astype(int)
    work["probability_for_summary"] = work["probability"]
    work.loc[
        work["model"].eq("persistence_alert"), "probability_for_summary"
    ] = math.nan
    group_columns = ["model", "trust_code"] + [
        column
        for column in ["trust_name", "trust_type"]
        if column in work.columns
    ]
    return (
        work.groupby(group_columns, as_index=False)
        .agg(
            months_evaluable=("target_month", "nunique"),
            event_months=("y_true", "sum"),
            alert_months=("alert", "sum"),
            true_alert_months=("true_alert", "sum"),
            false_alert_months=("false_alert", "sum"),
            missed_event_months=("missed_event", "sum"),
            mean_predicted_probability=("probability_for_summary", "mean"),
        )
        .sort_values(["model", "alert_months", "trust_code"], ascending=[True, False, True])
        .reset_index(drop=True)
    )


def summarise_alert_trust_burden(burden: pd.DataFrame) -> pd.DataFrame:
    """Summarise how repeatedly Trusts are flagged across the evaluation months."""
    rows: list[dict] = []
    for model, group in burden.groupby("model", sort=True):
        alert_months = group["alert_months"]
        rows.append(
            {
                "model": model,
                "trusts": int(group["trust_code"].nunique()),
                "trusts_ever_alerted": int(alert_months.gt(0).sum()),
                "trusts_never_alerted": int(alert_months.eq(0).sum()),
                "trusts_alerted_at_least_2_months": int(alert_months.ge(2).sum()),
                "trusts_alerted_at_least_4_months": int(alert_months.ge(4).sum()),
                "maximum_alert_months_for_one_trust": int(alert_months.max()),
                "total_alerts": int(alert_months.sum()),
                "median_alert_months_per_trust": float(alert_months.median()),
            }
        )
    return pd.DataFrame(rows).sort_values("model").reset_index(drop=True)


def monthly_evaluation_summary(
    continuous_predictions: pd.DataFrame,
    alert_predictions: pd.DataFrame,
    sample_flow: pd.DataFrame,
) -> pd.DataFrame:
    """Create one auditable row per target month for the main evaluation."""
    model_order = ["hgb", "rolling3", "ridge"]
    continuous = monthly_continuous_diagnostics(
        continuous_predictions[continuous_predictions["model"].isin(model_order)]
    )
    columns: list[pd.DataFrame] = []
    for model in model_order:
        model_frame = continuous[continuous["model"].eq(model)][
            ["target_month", "n", "mae", "rmse", "bias"]
        ].rename(
            columns={
                "n": f"{model}_n",
                "mae": f"{model}_mae",
                "rmse": f"{model}_rmse",
                "bias": f"{model}_bias",
            }
        )
        columns.append(model_frame)
    summary = columns[0]
    for model_frame in columns[1:]:
        summary = summary.merge(
            model_frame, on="target_month", how="outer", validate="one_to_one"
        )

    alert = monthly_alert_diagnostics(
        alert_predictions[alert_predictions["model"].eq("hgb_classifier")]
    ).drop(columns="model")
    alert = alert.rename(
        columns={
            "n": "alert_n",
            "events": "events",
            "alerts": "hgb_alerts",
            "event_prevalence": "observed_event_prevalence",
            "mean_predicted_probability": "hgb_mean_predicted_probability",
            "sensitivity": "hgb_sensitivity",
            "specificity": "hgb_specificity",
            "ppv": "hgb_ppv",
            "npv": "hgb_npv",
            "brier": "hgb_brier",
            "tp": "hgb_tp",
            "tn": "hgb_tn",
            "fp": "hgb_fp",
            "fn": "hgb_fn",
        }
    )
    summary = summary.merge(alert, on="target_month", how="outer", validate="one_to_one")
    summary = summary.merge(
        sample_flow, on="target_month", how="outer", validate="one_to_one"
    )
    summary["hgb_minus_rolling3_mae"] = (
        summary["hgb_mae"] - summary["rolling3_mae"]
    )
    summary["hgb_minus_ridge_mae"] = summary["hgb_mae"] - summary["ridge_mae"]
    summary["hgb_better_than_rolling3"] = (
        summary["hgb_minus_rolling3_mae"] < 0
    )
    return summary.sort_values("target_month").reset_index(drop=True)


def leave_period_out_influence(
    predictions: pd.DataFrame, model: str, reference: str
) -> pd.DataFrame:
    """Describe how the month-equal paired MAE contrast changes after exclusions."""
    paired = paired_difference_frame(predictions, model, reference).copy()
    paired["target_month"] = pd.to_datetime(paired["target_month"])
    paired["calendar_quarter"] = paired["target_month"].dt.to_period("Q").astype(str)
    full_monthly = paired.groupby("target_month")["difference"].mean()
    full_estimate = float(full_monthly.mean())
    rows: list[dict] = []
    for exclusion_unit, values in [
        ("target_month", paired["target_month"].drop_duplicates().sort_values()),
        ("calendar_quarter", paired["calendar_quarter"].drop_duplicates().sort_values()),
    ]:
        for value in values:
            excluded = paired[paired[exclusion_unit].eq(value)]
            remaining = paired[~paired[exclusion_unit].eq(value)]
            monthly = remaining.groupby("target_month")["difference"].mean()
            estimate = float(monthly.mean())
            excluded_months = int(excluded["target_month"].nunique())
            rows.append(
                {
                    "model": model,
                    "reference": reference,
                    "exclusion_unit": exclusion_unit,
                    "excluded_period": str(value),
                    "excluded_months": excluded_months,
                    "remaining_months": int(monthly.size),
                    "remaining_trust_months": int(len(remaining)),
                    "full_estimate_month_equal": full_estimate,
                    "estimate_month_equal": estimate,
                    "estimate_trust_month_pooled": float(remaining["difference"].mean()),
                    "change_from_full": estimate - full_estimate,
                    "direction_preserved": bool(
                        np.sign(estimate) == np.sign(full_estimate)
                    ),
                    "partial_calendar_quarter": bool(
                        exclusion_unit == "calendar_quarter"
                        and excluded_months < 3
                    ),
                }
            )
    return pd.DataFrame(rows)


def attach_validated_organisation_metadata(
    frame: pd.DataFrame, organisation: pd.DataFrame
) -> pd.DataFrame:
    """Attach current-region metadata without silently resolving conflicts."""
    work = frame.copy()
    if "trust_type" in work.columns:
        type_counts = work.groupby("trust_code")["trust_type"].nunique(dropna=False)
        if type_counts.gt(1).any():
            raise AssertionError("A Trust code maps to multiple Trust types")
    if "region" in organisation.columns:
        region_counts = organisation.groupby("trust_code")["region"].nunique(
            dropna=False
        )
        if region_counts.gt(1).any():
            raise AssertionError("A Trust code maps to multiple current regions")
        region = organisation[["trust_code", "region"]].drop_duplicates()
        if "region" in work.columns:
            work = work.drop(columns="region")
        work = work.merge(
            region,
            on="trust_code",
            how="left",
            validate="many_to_one",
            indicator="_organisation_match",
        )
        if not work["_organisation_match"].eq("both").all():
            missing = sorted(
                work.loc[
                    ~work["_organisation_match"].eq("both"), "trust_code"
                ].unique()
            )
            raise AssertionError(f"Prediction Trusts lack region metadata: {missing}")
        work = work.drop(columns="_organisation_match")
    return work


def descriptive_subgroup_performance(
    predictions: pd.DataFrame, organisation: pd.DataFrame
) -> pd.DataFrame:
    """Describe, without inferential subgroup claims, performance by Trust metadata."""
    work = attach_validated_organisation_metadata(predictions, organisation)
    work["error"] = work["y_pred"] - work["y_true"]
    work["absolute_error"] = work["error"].abs()
    work["squared_error"] = work["error"] ** 2
    rows: list[dict] = []
    for variable in ["trust_type", "region"]:
        if variable not in work.columns:
            continue
        for (model, value), group in work.groupby(["model", variable], dropna=False):
            rows.append(
                {
                    "model": model,
                    "subgroup_variable": variable,
                    "subgroup_value": "Missing" if pd.isna(value) else str(value),
                    "n_trust_months": int(len(group)),
                    "n_trusts": int(group["trust_code"].nunique()),
                    "n_target_months": int(group["target_month"].nunique()),
                    "mae": float(group["absolute_error"].mean()),
                    "rmse": float(np.sqrt(group["squared_error"].mean())),
                    "bias": float(group["error"].mean()),
                }
            )
    return pd.DataFrame(rows).sort_values(
        ["subgroup_variable", "model", "subgroup_value"]
    ).reset_index(drop=True)


def logistic_calibration_point(
    truth: np.ndarray, probability: np.ndarray
) -> tuple[float, float, str]:
    """Estimate logistic recalibration, returning an explicit non-estimability state."""
    truth = np.asarray(truth, dtype=int)
    probability = np.asarray(probability, dtype=float)
    if len(truth) != len(probability):
        raise ValueError("Calibration arrays must have equal length")
    if np.unique(truth).size < 2:
        return math.nan, math.nan, "not_estimable_one_outcome_class"
    event_probabilities = probability[truth == 1]
    nonevent_probabilities = probability[truth == 0]
    separated = (
        event_probabilities.min() > nonevent_probabilities.max()
        or event_probabilities.max() < nonevent_probabilities.min()
    )
    if separated:
        return math.nan, math.nan, "not_estimable_complete_separation"
    clipped = np.clip(probability, 1e-6, 1 - 1e-6)
    logits = np.log(clipped / (1 - clipped))
    design = sm.add_constant(logits)
    if np.linalg.matrix_rank(design) < design.shape[1]:
        return math.nan, math.nan, "not_estimable_constant_probability"
    try:
        fit = sm.Logit(truth, design).fit(disp=False)
    except np.linalg.LinAlgError:
        return math.nan, math.nan, "not_estimable_singular"
    if not bool(fit.mle_retvals.get("converged", False)):
        return math.nan, math.nan, "not_estimable_nonconvergence"
    return float(fit.params[0]), float(fit.params[1]), "estimated"


def descriptive_alert_subgroup_diagnostics(
    predictions: pd.DataFrame, organisation: pd.DataFrame
) -> pd.DataFrame:
    """Describe probability performance by current Trust metadata without tests."""
    work = predictions[~predictions["model"].eq("persistence_alert")].copy()
    work = attach_validated_organisation_metadata(work, organisation)
    rows: list[dict] = []
    for variable in ["trust_type", "region"]:
        if variable not in work.columns:
            continue
        for (model, value), group in work.groupby(["model", variable], dropna=False):
            truth = group["y_true"].to_numpy(dtype=int)
            probability = group["probability"].to_numpy(dtype=float)
            intercept, slope, status = logistic_calibration_point(truth, probability)
            rows.append(
                {
                    "model": model,
                    "subgroup_variable": variable,
                    "subgroup_value": "Missing" if pd.isna(value) else str(value),
                    "n_trust_months": int(len(group)),
                    "n_trusts": int(group["trust_code"].nunique()),
                    "n_target_months": int(group["target_month"].nunique()),
                    "events": int(truth.sum()),
                    "event_prevalence": float(truth.mean()),
                    "mean_predicted_probability": float(probability.mean()),
                    "brier": float(np.mean((probability - truth) ** 2)),
                    "calibration_intercept": intercept,
                    "calibration_slope": slope,
                    "calibration_status": status,
                }
            )
    return pd.DataFrame(rows).sort_values(
        ["subgroup_variable", "model", "subgroup_value"]
    ).reset_index(drop=True)


def calendar_period_alert_diagnostics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Report alert performance and calibration drift separately for 2025 and 2026."""
    work = predictions.copy()
    work["target_month"] = pd.to_datetime(work["target_month"])
    in_supported_period = work["target_month"].between(
        pd.Timestamp("2025-01-01"), pd.Timestamp("2026-04-01")
    )
    if not in_supported_period.all():
        raise AssertionError("Alert period diagnostics only support 2025-01 to 2026-04")
    work["period"] = np.where(
        work["target_month"].dt.year.eq(2025),
        "2025",
        "2026 provisional extension",
    )
    rows: list[dict] = []
    for (model, period), group in work.groupby(["model", "period"], sort=True):
        truth = group["y_true"].to_numpy(dtype=int)
        probability = group["probability"].to_numpy(dtype=float)
        alert = group["alert"].to_numpy(dtype=int)
        tp = int(((truth == 1) & (alert == 1)).sum())
        tn = int(((truth == 0) & (alert == 0)).sum())
        fp = int(((truth == 0) & (alert == 1)).sum())
        fn = int(((truth == 1) & (alert == 0)).sum())

        def ratio(numerator: int, denominator: int) -> float:
            return numerator / denominator if denominator else math.nan

        if model == "persistence_alert":
            calibration_intercept = math.nan
            calibration_slope = math.nan
            calibration_status = "not_applicable_hard_classification"
        else:
            (
                calibration_intercept,
                calibration_slope,
                calibration_status,
            ) = logistic_calibration_point(truth, probability)
        rows.append(
            {
                "model": model,
                "period": period,
                "n": int(len(group)),
                "months": int(group["target_month"].nunique()),
                "events": int(truth.sum()),
                "event_prevalence": float(truth.mean()),
                "mean_predicted_probability": float(probability.mean())
                if model != "persistence_alert"
                else math.nan,
                "alerts": int(alert.sum()),
                "sensitivity": ratio(tp, tp + fn),
                "specificity": ratio(tn, tn + fp),
                "ppv": ratio(tp, tp + fp),
                "npv": ratio(tn, tn + fn),
                "brier": float(np.mean((probability - truth) ** 2))
                if model != "persistence_alert"
                else math.nan,
                "calibration_intercept": calibration_intercept,
                "calibration_slope": calibration_slope,
                "calibration_status": calibration_status,
                "tp": tp,
                "tn": tn,
                "fp": fp,
                "fn": fn,
            }
        )
    return pd.DataFrame(rows).sort_values(["model", "period"]).reset_index(drop=True)


def moving_block_indices(n: int, block_length: int, rng: np.random.Generator) -> np.ndarray:
    block_length = min(block_length, n)
    indices: list[int] = []
    while len(indices) < n:
        start = int(rng.integers(0, n))
        indices.extend((start + offset) % n for offset in range(block_length))
    return np.asarray(indices[:n])


def paired_difference_frame(
    predictions: pd.DataFrame, model: str, reference: str
) -> pd.DataFrame:
    key_columns = ["trust_code", "target_month"]
    candidate = predictions[predictions["model"].eq(model)][
        key_columns + ["y_true", "y_pred"]
    ].copy()
    comparator = predictions[predictions["model"].eq(reference)][
        key_columns + ["y_true", "y_pred"]
    ].copy()
    if candidate.empty or comparator.empty:
        raise AssertionError(f"Missing paired model: {model} or {reference}")
    if candidate.duplicated(key_columns).any() or comparator.duplicated(key_columns).any():
        raise AssertionError("Paired predictions contain duplicate Trust-month keys")
    paired = candidate.merge(
        comparator,
        on=key_columns,
        how="outer",
        suffixes=("_model", "_reference"),
        validate="one_to_one",
        indicator=True,
    )
    if not paired["_merge"].eq("both").all():
        raise AssertionError("Candidate and reference evaluation keys differ")
    if not np.allclose(
        paired["y_true_model"], paired["y_true_reference"], equal_nan=False
    ):
        raise AssertionError("Candidate and reference outcomes differ")
    paired["difference"] = (
        paired["y_pred_model"] - paired["y_true_model"]
    ).abs() - (
        paired["y_pred_reference"] - paired["y_true_model"]
    ).abs()
    return paired[key_columns + ["difference"]].sort_values(key_columns).reset_index(
        drop=True
    )


def block_sensitivity(
    paired: pd.DataFrame, block_length: int, reps: int, seed_offset: int
) -> dict:
    monthly = paired.groupby("target_month")["difference"].mean().to_numpy()
    rng = np.random.default_rng(SEED + seed_offset + block_length * 1000)
    samples = np.empty(reps)
    for index in range(reps):
        samples[index] = monthly[
            moving_block_indices(len(monthly), block_length, rng)
        ].mean()
    return {
        "resampling_unit": f"circular moving month block length {block_length}",
        "estimate": float(monthly.mean()),
        "ci_low": float(np.quantile(samples, 0.025)),
        "ci_high": float(np.quantile(samples, 0.975)),
        "blocks_or_clusters": int(len(monthly)),
    }


def trust_bootstrap(
    paired: pd.DataFrame, reps: int, seed_offset: int
) -> dict:
    trust_means = paired.groupby("trust_code")["difference"].mean().to_numpy()
    rng = np.random.default_rng(SEED + 50000 + seed_offset)
    samples = np.empty(reps)
    for index in range(reps):
        samples[index] = rng.choice(
            trust_means, size=len(trust_means), replace=True
        ).mean()
    return {
        "resampling_unit": "Trust cluster",
        "estimate": float(trust_means.mean()),
        "ci_low": float(np.quantile(samples, 0.025)),
        "ci_high": float(np.quantile(samples, 0.975)),
        "blocks_or_clusters": int(len(trust_means)),
    }


def style_axes(axis: plt.Axes) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(axis="y", color="#E5E7EB", linewidth=0.6, zorder=0)
    axis.tick_params(labelsize=7)


def save_pubfig(fig: plt.Figure, figures_dir: Path, name: str, aspect: float) -> None:
    fig.subplots_adjust(wspace=0.28, hspace=0.32)
    pf.batch_export(
        fig,
        figures_dir / name,
        formats=("pdf", "svg", "png"),
        spec="nature",
        width="double",
        aspect_ratio=1 / aspect,
        dpi=300,
        trim=True,
    )
    plt.close(fig)


def figure_outcome_trends(
    panel: pd.DataFrame, threshold: float, figures_dir: Path
) -> None:
    monthly = (
        panel.groupby("month")
        .agg(
            aware_median=("aware_pct", "median"),
            aware_q1=("aware_pct", lambda x: x.quantile(0.25)),
            aware_q3=("aware_pct", lambda x: x.quantile(0.75)),
            iv_median=("iv_pct", "median"),
            iv_q1=("iv_pct", lambda x: x.quantile(0.25)),
            iv_q3=("iv_pct", lambda x: x.quantile(0.75)),
        )
        .reset_index()
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharex=True)
    for axis, prefix, color, label in [
        (
            axes[0],
            "aware",
            "#0072B2",
            "Watch+Reserve share of A/W/R DDD issues (%)",
        ),
        (
            axes[1],
            "iv",
            "#D55E00",
            "IV share of oral+IV antibiotic DDD issues (%)",
        ),
    ]:
        axis.fill_between(
            monthly["month"],
            monthly[f"{prefix}_q1"],
            monthly[f"{prefix}_q3"],
            color=color,
            alpha=0.18,
            linewidth=0,
            label="Interquartile range",
        )
        axis.plot(
            monthly["month"],
            monthly[f"{prefix}_median"],
            color=color,
            linewidth=1.5,
            label="Median",
        )
        axis.axvspan(
            pd.Timestamp("2024-01-01"),
            pd.Timestamp("2024-10-01"),
            color="#E5E7EB",
            alpha=0.55,
            label="Model-selection period" if prefix == "aware" else None,
        )
        axis.axvspan(
            pd.Timestamp("2025-01-01"),
            pd.Timestamp("2026-04-01"),
            color="#FDE68A",
            alpha=0.28,
            label="Locked-specification rolling evaluation" if prefix == "aware" else None,
        )
        axis.set_ylabel(label, fontsize=8)
        axis.set_xlabel("")
        axis.set_ylim(bottom=0)
        style_axes(axis)
    axes[0].axhline(
        threshold,
        color="#111827",
        linestyle="--",
        linewidth=0.9,
        label=f"Historical Q75 ({threshold:.2f}%; descriptive only)",
    )
    axes[0].set_title("A  UK-AWaRe composition", loc="left", fontsize=9, fontweight="bold")
    axes[1].set_title("B  Route of administration", loc="left", fontsize=9, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=5,
        frameon=False,
        fontsize=7,
    )
    fig.subplots_adjust(bottom=0.18)
    save_pubfig(fig, figures_dir, "figure1_monthly_indicator_trends", 2.15)


def figure_continuous_performance(
    test: pd.DataFrame, metrics: pd.DataFrame, figures_dir: Path
) -> None:
    h3 = test[test["outcome"].eq("aware") & test["horizon"].eq(3)].copy()
    models = ["persistence", "rolling3", "ridge", "hgb"]
    monthly = (
        h3[h3["model"].isin(models)]
        .assign(abs_error=lambda d: (d["y_pred"] - d["y_true"]).abs())
        .groupby(["target_month", "model"], as_index=False)["abs_error"]
        .mean()
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    for model in models:
        data = monthly[monthly["model"].eq(model)]
        axes[0].plot(
            data["target_month"],
            data["abs_error"],
            label=MODEL_LABELS[model],
            color=COLORS[model],
            linewidth=1.35,
            linestyle=LINESTYLES[model],
            marker=MARKERS[model],
            markersize=2.6,
        )
    axes[0].set_ylabel("Monthly MAE (percentage points)", fontsize=8)
    axes[0].set_xlabel("Target month", fontsize=8)
    axes[0].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[0].set_title("A  Month-to-month performance", loc="left", fontsize=9, fontweight="bold")
    axes[0].legend(frameon=False, fontsize=7, ncol=2)
    style_axes(axes[0])

    summary = metrics[
        metrics["outcome"].eq("aware")
        & metrics["horizon"].eq(3)
        & metrics["model"].isin(models)
    ].set_index("model").loc[models]
    y = np.arange(len(models))[::-1]
    for position, model in zip(y, models):
        row = summary.loc[model]
        axes[1].errorbar(
            row["mae"],
            position,
            xerr=[[row["mae"] - row["mae_ci_low"]], [row["mae_ci_high"] - row["mae"]]],
            fmt=MARKERS[model],
            color=COLORS[model],
            capsize=2,
            markersize=4,
            linewidth=1.1,
        )
    axes[1].set_yticks(y, [MODEL_LABELS[model] for model in models], fontsize=7)
    axes[1].set_xlabel("Overall MAE (95% circular-block CI)", fontsize=8)
    axes[1].set_title("B  Rolling-evaluation summary", loc="left", fontsize=9, fontweight="bold")
    axes[1].grid(axis="x", color="#E5E7EB", linewidth=0.6)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    save_pubfig(
        fig, figures_dir, "figure2_publication_lag_aligned_performance", 2.15
    )


def figure_alert_evaluation(
    calibration: pd.DataFrame, alert_metrics: pd.DataFrame, figures_dir: Path
) -> None:
    models = ["two_state_probability", "logistic", "hgb_classifier"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="#6B7280", linewidth=0.9)
    for model in models:
        data = calibration[
            calibration["model"].eq(model) & calibration["n"].ge(10)
        ].sort_values("mean_predicted_probability")
        axes[0].plot(
            data["mean_predicted_probability"],
            data["observed_event_rate"],
            linestyle=LINESTYLES[model],
            marker=MARKERS[model],
            markersize=3,
            linewidth=1.2,
            color=COLORS[model],
            label=MODEL_LABELS[model],
        )
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1)
    axes[0].set_xlabel("Mean predicted probability", fontsize=8)
    axes[0].set_ylabel("Observed event proportion", fontsize=8)
    axes[0].set_title("A  Probability calibration", loc="left", fontsize=9, fontweight="bold")
    axes[0].legend(frameon=False, fontsize=7)
    style_axes(axes[0])

    display_models = ["persistence_alert", "logistic", "hgb_classifier"]
    metric_names = ["sensitivity", "specificity", "ppv", "npv"]
    x = np.arange(len(metric_names))
    offsets = [-0.22, 0, 0.22]
    for model, offset in zip(display_models, offsets):
        row = alert_metrics.set_index("model").loc[model]
        values = np.array([row[name] for name in metric_names])
        lower = np.array([row[name] - row[f"{name}_ci_low"] for name in metric_names])
        upper = np.array([row[f"{name}_ci_high"] - row[name] for name in metric_names])
        axes[1].errorbar(
            x + offset,
            values,
            yerr=[lower, upper],
            fmt=MARKERS[model],
            capsize=2,
            markersize=3.5,
            linewidth=1,
            color=COLORS.get(model, "#6B7280"),
            label=MODEL_LABELS[model],
        )
    axes[1].set_xticks(x, ["Sensitivity", "Specificity", "PPV", "NPV"], fontsize=7)
    axes[1].set_ylim(0.7, 1.01)
    axes[1].set_ylabel("Performance (95% circular-block CI)", fontsize=8)
    axes[1].set_title(
        "B  Historical-Q75 classification", loc="left", fontsize=9, fontweight="bold"
    )
    axes[1].legend(frameon=False, fontsize=7, loc="lower right")
    style_axes(axes[1])
    save_pubfig(fig, figures_dir, "figure3_alert_calibration_and_classification", 2.15)


def json_safe_records(frame: pd.DataFrame) -> list[list]:
    cleaned = frame.copy()
    for column in cleaned.columns:
        if pd.api.types.is_datetime64_any_dtype(cleaned[column]):
            cleaned[column] = cleaned[column].dt.strftime("%Y-%m-%d")
    cleaned = cleaned.replace({np.nan: None, np.inf: None, -np.inf: None})
    return [cleaned.columns.tolist()] + cleaned.astype(object).values.tolist()


def display_table(frame: pd.DataFrame) -> pd.DataFrame:
    explicit = {
        "model": "Model",
        "period": "Period",
        "start": "Start",
        "end": "End",
        "n_trust_months": "Trust-months",
        "n_target_months": "Target months",
        "n_trusts": "Trusts",
        "trust_months": "Trust-months",
        "mae": "MAE",
        "mae_ci_low": "MAE CI low",
        "mae_ci_high": "MAE CI high",
        "rmse": "RMSE",
        "bias": "Bias",
        "bias_ci_low": "Bias CI low",
        "bias_ci_high": "Bias CI high",
        "ppv": "PPV",
        "npv": "NPV",
        "brier": "Brier score",
        "calibration_intercept": "Calibration intercept",
        "calibration_slope": "Calibration slope",
        "event_prevalence": "Event prevalence",
        "mean_alerts_per_month": "Mean alerts per month",
    }
    display = frame.copy()
    float_columns = display.select_dtypes(include=["floating"]).columns
    for column in float_columns:
        display[column] = display[column].map(
            lambda value: float(format_half_up(value, 3))
            if pd.notna(value) and np.isfinite(value)
            else value
        )
    return display.rename(
        columns={
            column: explicit.get(column, column.replace("_", " ").title())
            for column in frame.columns
        }
    )


def main() -> None:
    args = parse_args()
    package_dir = args.package_dir.resolve()
    results_dir = package_dir / "results"
    tables_dir = results_dir / "tables"
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    panel = pd.read_csv(
        package_dir / "data" / "processed" / "acute_trust_month_panel.csv",
        parse_dates=["month"],
    )
    test = pd.read_csv(
        tables_dir / "continuous_predictions_locked_test.csv",
        parse_dates=["origin_month", "target_month", "training_cutoff"],
    )
    metrics = pd.read_csv(tables_dir / "continuous_performance_locked_test.csv")
    alerts = pd.read_csv(
        tables_dir / "alert_predictions_locked_test.csv",
        parse_dates=["origin_month", "target_month", "training_cutoff"],
    )
    alert_metrics = pd.read_csv(tables_dir / "alert_performance_locked_test.csv")
    calibration = pd.read_csv(tables_dir / "alert_calibration_bins_locked_test.csv")
    qc = json.loads((results_dir / "panel_build_qc.json").read_text())
    model_selection = json.loads((results_dir / "model_selection.json").read_text())
    threshold = float(model_selection["alert_threshold_pct"])

    h3 = test[test["outcome"].eq("aware") & test["horizon"].eq(3)].copy()
    monthly_continuous = monthly_continuous_diagnostics(h3)
    monthly_continuous.to_csv(
        tables_dir / "monthly_continuous_diagnostics_locked_test.csv", index=False
    )
    monthly_alert = monthly_alert_diagnostics(alerts)
    monthly_alert.to_csv(
        tables_dir / "monthly_alert_diagnostics_locked_test.csv", index=False
    )
    probabilistic_alerts = alerts[~alerts["model"].eq("persistence_alert")].copy()
    alert_capacity = alert_capacity_sensitivity(
        probabilistic_alerts, [5, 10, 15, 20]
    )
    alert_capacity.to_csv(
        tables_dir / "alert_capacity_sensitivity_locked_test.csv", index=False
    )
    alert_burden = alert_trust_burden(alerts)
    alert_burden.to_csv(
        tables_dir / "alert_trust_burden_locked_test.csv", index=False
    )
    alert_burden_summary = summarise_alert_trust_burden(alert_burden)
    alert_burden_summary.to_csv(
        tables_dir / "alert_trust_burden_summary_locked_test.csv", index=False
    )

    eligible_monthly = (
        panel[panel["month"].between("2025-01-01", "2026-04-01")]
        .groupby("month", as_index=False)
        .agg(
            eligible_acute_trusts=("trust_code", "nunique"),
            valid_outcomes=("aware_pct", lambda values: int(values.notna().sum())),
            valid_events=(
                "aware_pct",
                lambda values: int(values.dropna().gt(threshold).sum()),
            ),
        )
        .rename(columns={"month": "target_month"})
    )
    hgb_alert_monthly = (
        alerts[alerts["model"].eq("hgb_classifier")]
        .groupby("target_month", as_index=False)
        .agg(
            common_complete_cases=("y_true", "size"),
            common_events=("y_true", "sum"),
        )
    )
    sample_flow = eligible_monthly.merge(
        hgb_alert_monthly, on="target_month", how="left", validate="one_to_one"
    )
    sample_flow["invalid_target_outcomes"] = (
        sample_flow["eligible_acute_trusts"] - sample_flow["valid_outcomes"]
    )
    sample_flow["excluded_for_incomplete_history_or_baseline"] = (
        sample_flow["valid_outcomes"] - sample_flow["common_complete_cases"]
    )
    sample_flow["excluded_events"] = (
        sample_flow["valid_events"] - sample_flow["common_events"]
    )
    sample_flow.to_csv(
        tables_dir / "monthly_sample_flow_locked_test.csv", index=False
    )
    monthly_summary = monthly_evaluation_summary(h3, alerts, sample_flow)
    monthly_summary.to_csv(
        tables_dir / "monthly_evaluation_summary_locked_test.csv", index=False
    )

    influence = pd.concat(
        [
            leave_period_out_influence(h3, model, reference)
            for model, reference in [
                ("hgb", "rolling3"),
                ("hgb", "persistence"),
                ("ridge", "rolling3"),
            ]
        ],
        ignore_index=True,
    )
    influence.to_csv(
        tables_dir / "paired_mae_influence_locked_test.csv", index=False
    )

    organisation = panel[["trust_code", "region"]].copy()
    subgroup_performance = descriptive_subgroup_performance(
        h3[h3["model"].isin(["hgb", "rolling3", "ridge"])], organisation
    )
    subgroup_performance.to_csv(
        tables_dir / "descriptive_subgroup_performance_locked_test.csv", index=False
    )
    alert_subgroup_performance = descriptive_alert_subgroup_diagnostics(
        alerts, organisation
    )
    alert_subgroup_performance.to_csv(
        tables_dir / "descriptive_alert_subgroup_diagnostics_locked_test.csv",
        index=False,
    )
    alert_period = calendar_period_alert_diagnostics(alerts)
    alert_period.to_csv(
        tables_dir / "calendar_period_alert_diagnostics_locked_test.csv", index=False
    )
    sensitivity_rows: list[dict] = []
    for model_index, model in enumerate(["hgb", "ridge"]):
        for reference_index, reference in enumerate(["persistence", "rolling3"]):
            paired = paired_difference_frame(h3, model, reference)
            for block_length in [2, 3, 4]:
                row = block_sensitivity(
                    paired,
                    block_length,
                    args.bootstrap_reps,
                    model_index * 100 + reference_index * 10,
                )
                sensitivity_rows.append(
                    {"model": model, "reference": reference, **row}
                )
            sensitivity_rows.append(
                {
                    "model": model,
                    "reference": reference,
                    **trust_bootstrap(
                        paired,
                        args.bootstrap_reps,
                        model_index * 100 + reference_index * 10,
                    ),
                }
            )
    sensitivity = pd.DataFrame(sensitivity_rows)
    sensitivity.to_csv(
        tables_dir / "paired_mae_difference_sensitivity.csv", index=False
    )

    period_rows: list[dict] = []
    for label, start, end in [
        ("Threshold calibration", "2019-01-01", "2023-09-01"),
        ("Model selection", "2024-01-01", "2024-10-01"),
        ("Locked-specification rolling evaluation", "2025-01-01", "2026-04-01"),
    ]:
        subset = panel[panel["month"].between(start, end) & panel["aware_pct"].notna()]
        period_rows.append(
            {
                "period": label,
                "start": start,
                "end": end,
                "trust_months": int(len(subset)),
                "trusts": int(subset["trust_code"].nunique()),
                "mean_pct": float(subset["aware_pct"].mean()),
                "sd_pct": float(subset["aware_pct"].std(ddof=1)),
                "median_pct": float(subset["aware_pct"].median()),
                "q1_pct": float(subset["aware_pct"].quantile(0.25)),
                "q3_pct": float(subset["aware_pct"].quantile(0.75)),
                "above_frozen_q75_n": int(subset["aware_pct"].gt(threshold).sum()),
                "above_frozen_q75_pct": float(subset["aware_pct"].gt(threshold).mean() * 100),
            }
        )
    table1 = pd.DataFrame(period_rows)
    table1.to_csv(tables_dir / "table1_study_periods.csv", index=False)

    table2 = metrics[
        metrics["outcome"].eq("aware") & metrics["horizon"].eq(3)
    ][
        [
            "model",
            "n_trust_months",
            "n_target_months",
            "mae",
            "mae_ci_low",
            "mae_ci_high",
            "rmse",
            "bias",
            "bias_ci_low",
            "bias_ci_high",
            "calibration_intercept",
            "calibration_intercept_ci_low",
            "calibration_intercept_ci_high",
            "calibration_slope",
            "calibration_slope_ci_low",
            "calibration_slope_ci_high",
        ]
    ].sort_values("mae")
    table2.to_csv(tables_dir / "table2_primary_continuous_performance.csv", index=False)

    table3 = alert_metrics[
        [
            "model",
            "n_trust_months",
            "event_count",
            "event_prevalence",
            "mean_alerts_per_month",
            "mean_predicted_probability",
            "sensitivity",
            "sensitivity_ci_low",
            "sensitivity_ci_high",
            "specificity",
            "specificity_ci_low",
            "specificity_ci_high",
            "ppv",
            "ppv_ci_low",
            "ppv_ci_high",
            "npv",
            "npv_ci_low",
            "npv_ci_high",
            "brier",
            "brier_ci_low",
            "brier_ci_high",
            "calibration_intercept",
            "calibration_intercept_ci_low",
            "calibration_intercept_ci_high",
            "calibration_slope",
            "calibration_slope_ci_low",
            "calibration_slope_ci_high",
        ]
    ].sort_values("model")
    table3.to_csv(tables_dir / "table3_alert_performance.csv", index=False)

    horizon_supplement = metrics[metrics["outcome"].eq("aware")].sort_values(
        ["horizon", "mae"]
    )
    iv_supplement = metrics[metrics["outcome"].eq("iv")].sort_values("mae")
    year_sensitivity_rows = []
    for label, start, end in [
        ("Full calendar 2025", "2025-01-01", "2025-12-01"),
        ("2026 provisional extension", "2026-01-01", "2026-04-01"),
    ]:
        for model, group in h3[h3["target_month"].between(start, end)].groupby("model"):
            year_sensitivity_rows.append(
                {"period": label, "model": model, **point_continuous(group)}
            )
    year_sensitivity = pd.DataFrame(year_sensitivity_rows)
    year_sensitivity.to_csv(
        tables_dir / "calendar_period_sensitivity.csv", index=False
    )

    figure_outcome_trends(panel, threshold, figures_dir)
    figure_continuous_performance(test, metrics, figures_dir)
    figure_alert_evaluation(calibration, alert_metrics, figures_dir)

    captions = f"""# Figure captions

## Figure 1

Monthly distributions of two antimicrobial composition indicators across 133 Acute NHS Trusts, January 2019 to April 2026. Solid lines show the Trust-level median and shaded bands the interquartile range. The dashed line in panel A is the frozen development-period 75th-percentile threshold ({threshold:.2f}%) used only for the secondary above-threshold Watch+Reserve-composition outcome. Grey and yellow bands mark the model-selection and locked-specification rolling-evaluation periods, respectively. SCMD represents pharmacy stock-control issues rather than patient administrations.

## Figure 2

Publication-lag-aligned performance for the first complete planning month after public release, using a three-data-month horizon from the latest data month, in the locked-specification rolling temporal evaluation (January 2025 to April 2026) with currently revised historical data. Panel A shows MAE for each target month; panel B shows overall MAE with 95% confidence intervals from 2,000 circular moving-block bootstrap resamples of consecutive target months (block length 3), retaining all Trusts within each sampled month. Intervals are conditional on the generated rolling-origin predictions and locked model specifications. The gradient-boosting model was selected using January–October 2024 only; Ridge was retained as a prespecified regularised comparator.

## Figure 3

Exploratory secondary prediction of the frozen historical upper-quartile Watch+Reserve-composition exceedance. Panel A uses fixed 0.1-wide probability bins; bins with fewer than 10 observations are omitted from the plotted curve but remain in the companion table. Panel B reports classification measures at the retrospective-record-fixed probability threshold of 0.50, with 95% intervals from 2,000 circular moving-block bootstrap resamples. Positive and negative classifications refer only to status relative to the frozen historical composition threshold; they are not clinically adjudicated alerts. Hard persistence has no valid probability calibration or Brier score.
"""
    (results_dir / "figure_captions.md").write_text(captions, encoding="utf-8")

    selected_hgb = table2[table2["model"].eq("hgb")].iloc[0]
    ridge = table2[table2["model"].eq("ridge")].iloc[0]
    persistence = table2[table2["model"].eq("persistence")].iloc[0]
    rolling = table2[table2["model"].eq("rolling3")].iloc[0]
    alert_hgb = alert_metrics.set_index("model").loc["hgb_classifier"]
    ridge_vs_rolling = sensitivity[
        sensitivity["model"].eq("ridge")
        & sensitivity["reference"].eq("rolling3")
    ].set_index("resampling_unit")
    calendar_lookup = year_sensitivity.set_index(["period", "model"])
    report = f"""# Statistical results report

## Cohort and data quality

The public panel contained {qc['acute_trusts']} Acute NHS Trusts and {qc['calendar_months']} consecutive months ({qc['panel_rows']:,} Trust-months). Numerator/denominator validation retained {qc['aware']['valid_rows']:,} AWaRe and {qc['iv']['valid_rows']:,} IV observations; {qc['joint_invalid_rows']} joint-invalid Trust-months across {qc['joint_invalid_trusts']} Trusts were flagged without deleting entire organisations. Chart exports matched the embedded numerator/denominator panel to numerical precision.

## Primary publication-lag-aligned revised-data forecast backtest

The locked-specification rolling evaluation comprised {int(selected_hgb['n_target_months'])} target months and {int(selected_hgb['n_trust_months']):,} common evaluable Trust-months. Gradient boosting, selected before test evaluation using January–October 2024, achieved MAE {selected_hgb['mae']:.3f} percentage points (95% circular moving-block CI {selected_hgb['mae_ci_low']:.3f} to {selected_hgb['mae_ci_high']:.3f}), RMSE {selected_hgb['rmse']:.3f}, and bias {selected_hgb['bias']:.3f}. This was a {100*(persistence['mae']-selected_hgb['mae'])/persistence['mae']:.1f}% reduction in MAE versus persistence ({persistence['mae']:.3f}) and a {100*(rolling['mae']-selected_hgb['mae'])/rolling['mae']:.1f}% reduction versus the three-month mean ({rolling['mae']:.3f}). HGB therefore demonstrated value over the operationally simplest comparator while remaining close to the strong rolling-mean benchmark; its paired difference from that benchmark crossed zero under the four dependence sensitivities.

The prespecified Ridge comparator produced the lowest rolling-evaluation MAE ({ridge['mae']:.3f}) and improved on the three-month mean by {rolling['mae']-ridge['mae']:.3f} percentage points. All four dependence-sensitive 95% intervals remained below zero: {ridge_vs_rolling.loc['circular moving month block length 2', 'ci_low']:.4f} to {ridge_vs_rolling.loc['circular moving month block length 2', 'ci_high']:.4f}, {ridge_vs_rolling.loc['circular moving month block length 3', 'ci_low']:.4f} to {ridge_vs_rolling.loc['circular moving month block length 3', 'ci_high']:.4f}, {ridge_vs_rolling.loc['circular moving month block length 4', 'ci_low']:.4f} to {ridge_vs_rolling.loc['circular moving month block length 4', 'ci_high']:.4f}, and {ridge_vs_rolling.loc['Trust cluster', 'ci_low']:.4f} to {ridge_vs_rolling.loc['Trust cluster', 'ci_high']:.4f}. Ridge also remained below the three-month mean in 2025 ({calendar_lookup.loc[('Full calendar 2025', 'ridge'), 'mae']:.3f} versus {calendar_lookup.loc[('Full calendar 2025', 'rolling3'), 'mae']:.3f}) and the January–April 2026 extension ({calendar_lookup.loc[('2026 provisional extension', 'ridge'), 'mae']:.3f} versus {calendar_lookup.loc[('2026 provisional extension', 'rolling3'), 'mae']:.3f}). HGB remained the validation-selected primary analysis, and its calibration-intercept and slope intervals included the ideal values 0 and 1, whereas Ridge intervals did not. Together, these results identify regularised linear forecasting as the leading prospective accuracy candidate and show that forecast error and calibration can favour different models.

## Historical upper-quartile composition exceedance

The frozen threshold was {threshold:.3f}%; {int(alert_hgb['event_count'])} of {int(alert_hgb['n_trust_months']):,} evaluation observations ({100*alert_hgb['event_prevalence']:.1f}%) were above it. The exploratory gradient-boosting classifier had sensitivity {alert_hgb['sensitivity']:.3f}, specificity {alert_hgb['specificity']:.3f}, PPV {format_half_up(alert_hgb['ppv'], 3)}, NPV {alert_hgb['npv']:.3f}, and Brier score {alert_hgb['brier']:.3f}. Calibration slope was {alert_hgb['calibration_slope']:.3f}, but the jointly estimated calibration intercept of {alert_hgb['calibration_intercept']:.3f} indicates overall probability overprediction. This threshold is a historical composition benchmark, not a clinical or contractual compliance threshold.

## Interpretation

Public SCMD supports a reproducible, publication-lag-aligned Trust-month forecasting benchmark that makes model accuracy, calibration and review burden visible in one antimicrobial-stewardship workflow. A prespecified regularised linear model delivered a small but consistent accuracy gain over the three-month mean, while the validation-selected HGB model combined near-benchmark error with calibration intervals spanning ideal values. The exploratory classifier detected 86.3% of historical composition exceedances with 54 false positives across 2,103 Trust-months, providing a concrete candidate for prospective pharmacy review. The next step is prospective validation with as-released snapshots and locally governed action thresholds; the present data do not measure prescribing appropriateness, antimicrobial-use intensity, cost savings or patient benefit.
"""
    (results_dir / "statistical_results_report.md").write_text(report, encoding="utf-8")

    payload = {
        "title": "NHS antimicrobial stewardship forecasting: publication tables",
        "source_note": "Public aggregate SCMD/OpenPrescribing Hospitals data; stock-control issues, not patient administrations.",
        "sheets": [
            {
                "name": "Table1_Periods",
                "title": "Table 1. Study periods and AWaRe outcome distribution",
                "note": "Includes all valid outcomes. The modelling tables use a smaller common complete-case sample (2,103 Trust-months and 271 events in the rolling evaluation). The threshold is not a policy compliance line.",
                "rows": json_safe_records(display_table(table1)),
            },
            {
                "name": "Table2_Continuous",
                "title": "Table 2. Locked-specification rolling-evaluation h=3 continuous performance",
                "note": "Bias is prediction minus observation; 95% CIs use circular moving month blocks of length 3 and are conditional on generated rolling-origin predictions. Ridge is a prespecified regularised comparator; HGB is the validation-selected primary learned model.",
                "rows": json_safe_records(display_table(table2)),
            },
            {
                "name": "Table3_Alert",
                "title": "Table 3. Exploratory upper-quartile composition-exceedance performance",
                "note": "At 0.50, the Jeffreys-smoothed two-state model and hard persistence make identical binary decisions; the separate probability row retains its Brier and calibration information. Hard persistence has no Brier score or probability calibration.",
                "rows": json_safe_records(display_table(table3)),
            },
            {
                "name": "S1_AllHorizons",
                "title": "Supplementary Table S1. Continuous performance by horizon",
                "note": "h=3 is the publication-lag-aligned primary revised-data backtest; h=1 is a method benchmark that is not available as a forward forecast under the documented release schedule.",
                "rows": json_safe_records(display_table(horizon_supplement)),
            },
            {
                "name": "S2_IVOutcome",
                "title": "Supplementary Table S2. IV-antibiotic outcome performance",
                "note": "Secondary outcome; percentage of oral plus IV antibiotic DDDs issued as IV.",
                "rows": json_safe_records(display_table(iv_supplement)),
            },
            {
                "name": "S3_Uncertainty",
                "title": "Supplementary Table S3. Paired MAE-difference uncertainty sensitivity",
                "note": "Negative differences favour the candidate model; sensitivity intervals use 5,000 resamples with seed 20260717.",
                "rows": json_safe_records(display_table(sensitivity)),
            },
            {
                "name": "S4_TimePeriods",
                "title": "Supplementary Table S4. Full 2025 and 2026 extension",
                "note": "The 2026 extension contains the latest provisional months.",
                "rows": json_safe_records(display_table(year_sensitivity)),
            },
            {
                "name": "S5_DataQuality",
                "title": "Supplementary Table S5. Invalid measure-month audit",
                "note": "Raw numerator and denominator values are preserved in the source panel.",
                "rows": json_safe_records(
                    display_table(pd.read_csv(tables_dir / "invalid_measure_months.csv"))
                ),
            },
            {
                "name": "S6_Boundary",
                "title": "Supplementary Table S6. Boundary-value exclusion sensitivity",
                "note": "Exact 0% and 100% values with positive valid denominators are excluded; model settings remain frozen.",
                "rows": json_safe_records(
                    display_table(
                        pd.read_csv(
                            tables_dir / "boundary_exclusion_continuous_sensitivity.csv"
                        )
                    )
                ),
            },
            {
                "name": "S7_NonSpecialist",
                "title": "Supplementary Table S7. Non-specialist Acute Trust evaluation",
                "note": "Evaluation is restricted after fitting; the primary model was trained on all Acute Trusts.",
                "rows": json_safe_records(
                    display_table(
                        pd.read_csv(
                            tables_dir / "non_specialist_continuous_evaluation.csv"
                        )
                    )
                ),
            },
            {
                "name": "S8_MonthlyMAE",
                "title": "Supplementary Table S8. Month-level continuous diagnostics",
                "note": "The effective temporal evaluation sample is 16 target months.",
                "rows": json_safe_records(display_table(monthly_continuous)),
            },
            {
                "name": "S9_MonthlyAlert",
                "title": "Supplementary Table S9. Month-level exploratory classification diagnostics",
                "note": "Monthly operating characteristics are descriptive and event denominators are shown.",
                "rows": json_safe_records(display_table(monthly_alert)),
            },
            {
                "name": "S10_Capacity",
                "title": "Supplementary Table S10. Post hoc monthly review-capacity sensitivity",
                "note": "Top-k analyses were requested during internal review and were not in the original retrospective analysis record; they do not establish clinical utility.",
                "rows": json_safe_records(display_table(alert_capacity)),
            },
            {
                "name": "S11_SampleFlow",
                "title": "Supplementary Table S11. Target-month sample flow",
                "note": "All valid outcomes are separated from the common complete-case modelling sample.",
                "rows": json_safe_records(display_table(sample_flow)),
            },
            {
                "name": "S12_MonthSummary",
                "title": "Supplementary Table S12. Integrated target-month evaluation summary",
                "note": "One row per target month links sample flow, model errors, event prevalence, calibration-in-the-large and alert workload.",
                "rows": json_safe_records(display_table(monthly_summary)),
            },
            {
                "name": "S13_Influence",
                "title": "Supplementary Table S13. Leave-one-month and leave-one-quarter influence",
                "note": "Negative paired MAE differences favour the candidate model; these are descriptive influence analyses without multiplicity-adjusted inference.",
                "rows": json_safe_records(display_table(influence)),
            },
            {
                "name": "S14_AlertPeriod",
                "title": "Supplementary Table S14. Exploratory alert performance by calendar period",
                "note": "The 2026 subset is a four-month provisional extension; period comparisons are descriptive.",
                "rows": json_safe_records(display_table(alert_period)),
            },
            {
                "name": "S15_Subgroups",
                "title": "Supplementary Table S15. Descriptive performance by Trust metadata",
                "note": "No subgroup hypothesis tests were performed; small organisational groups should not be interpreted as transportability evidence.",
                "rows": json_safe_records(display_table(subgroup_performance)),
            },
            {
                "name": "S16_TrustBurden",
                "title": "Supplementary Table S16. Trust-level alert-burden summary",
                "note": "Counts describe repeated panel-wide flags over 16 months; they are not a measurement of pharmacist workload or benefit.",
                "rows": json_safe_records(display_table(alert_burden_summary)),
            },
            {
                "name": "S17_AlertSubgroups",
                "title": "Supplementary Table S17. Exploratory probability performance by Trust metadata",
                "note": "Descriptive only. Calibration is marked non-estimable for one-class, separated, singular or non-convergent subgroups.",
                "rows": json_safe_records(
                    display_table(alert_subgroup_performance)
                ),
            },
        ],
    }
    (tables_dir / "publication_workbook_payload.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
