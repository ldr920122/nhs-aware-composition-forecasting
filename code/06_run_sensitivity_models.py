#!/usr/bin/env python3
"""Run prespecified cohort/measurement sensitivity analyses without retuning."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge


SEED = 20260717


def load_model_module(path: Path):
    spec = importlib.util.spec_from_file_location("forecast_models", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load forecast model module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    package_dir = Path(__file__).resolve().parents[1]
    tables_dir = package_dir / "results" / "tables"
    model_module = load_model_module(Path(__file__).with_name("03_run_models.py"))
    selection = json.loads(
        (package_dir / "results" / "model_selection.json").read_text()
    )
    threshold = float(selection["alert_threshold_pct"])
    ridge_alpha = float(selection["ridge_alpha_by_horizon"]["3"])
    test_months = list(pd.date_range("2025-01-01", "2026-04-01", freq="MS"))

    panel = pd.read_csv(
        package_dir / "data" / "processed" / "acute_trust_month_panel.csv",
        parse_dates=["month"],
    )
    boundary = panel.copy()
    aware_boundary = boundary["aware_pct_raw"].isin([0.0, 100.0]) & boundary["aware_valid"]
    iv_boundary = boundary["iv_pct_raw"].isin([0.0, 100.0]) & boundary["iv_valid"]
    boundary.loc[aware_boundary, "aware_pct"] = np.nan
    boundary.loc[iv_boundary, "iv_pct"] = np.nan
    frame = model_module.build_origin_frame(boundary, 3)

    continuous_specs = [
        model_module.ModelSpec(
            "ridge",
            lambda: Ridge(alpha=ridge_alpha),
            configuration=f"alpha={ridge_alpha:g}; boundary-exclusion sensitivity",
        ),
        model_module.ModelSpec(
            "hgb",
            lambda: HistGradientBoostingRegressor(
                learning_rate=0.05,
                max_iter=200,
                max_leaf_nodes=7,
                min_samples_leaf=30,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=SEED,
            ),
            configuration="hgb_leaf_7_l2_1; boundary-exclusion sensitivity",
        ),
    ]
    continuous = model_module.continuous_predictions(
        frame, 3, test_months, "aware", continuous_specs
    )
    model_module.assert_common_evaluation_keys(continuous)
    continuous_metrics = model_module.summarise_continuous(continuous, 2000)
    continuous_metrics.insert(0, "sensitivity", "exclude valid exact 0% and 100%")
    continuous_metrics.to_csv(
        tables_dir / "boundary_exclusion_continuous_sensitivity.csv", index=False
    )

    classifier_specs = [
        model_module.ModelSpec(
            "logistic",
            lambda: LogisticRegression(
                C=10.0, max_iter=3000, solver="lbfgs", random_state=SEED
            ),
            configuration="logistic_c_10; boundary-exclusion sensitivity",
        ),
        model_module.ModelSpec(
            "hgb_classifier",
            lambda: HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_iter=200,
                max_leaf_nodes=7,
                min_samples_leaf=30,
                l2_regularization=10.0,
                early_stopping=False,
                random_state=SEED,
            ),
            configuration="hgbc_leaf_7_l2_10; boundary-exclusion sensitivity",
        ),
    ]
    alerts = model_module.fit_binary_predictions(
        frame, 3, test_months, threshold, classifier_specs
    )
    alert_metrics = model_module.summarise_classification(alerts, 2000)
    alert_metrics.insert(
        0, "analysis_sensitivity", "exclude valid exact 0% and 100%"
    )
    alert_metrics.to_csv(
        tables_dir / "boundary_exclusion_alert_sensitivity.csv", index=False
    )

    # Restrict evaluation only; training remains the primary all-Acute cohort.
    main_predictions = pd.read_csv(
        tables_dir / "continuous_predictions_locked_test.csv",
        parse_dates=["origin_month", "target_month", "training_cutoff"],
    )
    non_specialist = main_predictions[
        ~main_predictions["trust_type"].eq("Acute - Specialist")
    ]
    non_specialist_metrics = model_module.summarise_continuous(non_specialist, 2000)
    non_specialist_metrics.insert(
        0, "sensitivity", "evaluation restricted to non-specialist Acute Trusts"
    )
    non_specialist_metrics.to_csv(
        tables_dir / "non_specialist_continuous_evaluation.csv", index=False
    )

    main_alerts = pd.read_csv(
        tables_dir / "alert_predictions_locked_test.csv",
        parse_dates=["origin_month", "target_month", "training_cutoff"],
    )
    non_specialist_alerts = main_alerts[
        ~main_alerts["trust_type"].eq("Acute - Specialist")
    ]
    non_specialist_alert_metrics = model_module.summarise_classification(
        non_specialist_alerts, 2000
    )
    non_specialist_alert_metrics.insert(
        0,
        "analysis_sensitivity",
        "evaluation restricted to non-specialist Acute Trusts",
    )
    non_specialist_alert_metrics.to_csv(
        tables_dir / "non_specialist_alert_evaluation.csv", index=False
    )
    print(
        continuous_metrics[
            continuous_metrics["model"].isin(["hgb", "ridge", "rolling3", "persistence"])
        ][["model", "n_trust_months", "mae", "rmse", "bias"]]
        .sort_values("mae")
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
