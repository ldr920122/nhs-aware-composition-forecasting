#!/usr/bin/env python3
"""Unit tests for forecast-horizon and leakage-critical feature alignment."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


MODULE_PATH = Path(__file__).with_name("03_run_models.py")
SPEC = importlib.util.spec_from_file_location("run_models", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("Cannot load model module")
RUN_MODELS = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = RUN_MODELS
SPEC.loader.exec_module(RUN_MODELS)

POST_ANALYSIS_PATH = Path(__file__).with_name("04_post_analysis.py")
POST_SPEC = importlib.util.spec_from_file_location("post_analysis", POST_ANALYSIS_PATH)
if POST_SPEC is None or POST_SPEC.loader is None:
    raise RuntimeError("Cannot load post-analysis module")
POST_ANALYSIS = importlib.util.module_from_spec(POST_SPEC)
sys.modules[POST_SPEC.name] = POST_ANALYSIS
POST_SPEC.loader.exec_module(POST_ANALYSIS)


class TimeAlignmentTests(unittest.TestCase):
    def make_panel(self) -> pd.DataFrame:
        months = pd.date_range("2019-01-01", periods=30, freq="MS")
        values = np.arange(1, len(months) + 1, dtype=float)
        return pd.DataFrame(
            {
                "trust_code": "AAA",
                "trust_name": "Synthetic Trust",
                "trust_type": "Acute - Teaching",
                "month": months,
                "aware_pct": values,
                "iv_pct": values + 10,
                "aware_denominator_ddd": values * 100,
            }
        )

    def test_h3_target_and_lags(self) -> None:
        frame = RUN_MODELS.build_origin_frame(self.make_panel(), 3)
        row = frame.loc[frame["origin_month"].eq("2020-01-01")].iloc[0]
        self.assertEqual(row["aware_lag0"], 13)
        self.assertEqual(row["aware_lag1"], 12)
        self.assertEqual(row["aware_lag2"], 11)
        self.assertEqual(row["aware_lag3"], 10)
        self.assertEqual(row["aware_roll3_mean"], 12)
        self.assertEqual(row["aware_slope3"], 1)
        self.assertEqual(row["aware_target"], 16)
        self.assertEqual(row["target_month"], pd.Timestamp("2020-04-01"))
        self.assertEqual(row["aware_seasonal"], 4)

    def test_missing_month_is_not_compressed(self) -> None:
        panel = self.make_panel()
        panel.loc[panel["month"].eq("2019-12-01"), "aware_pct"] = np.nan
        frame = RUN_MODELS.build_origin_frame(panel, 3)
        january = frame.loc[frame["origin_month"].eq("2020-01-01")].iloc[0]
        self.assertTrue(np.isnan(january["aware_lag1"]))
        self.assertEqual(january["aware_lag2"], 11)
        self.assertTrue(np.isnan(january["aware_roll3_mean"]))

    def test_moving_blocks_are_in_range(self) -> None:
        rng = np.random.default_rng(123)
        indices = RUN_MODELS.moving_block_indices(16, 3, rng)
        self.assertEqual(len(indices), 16)
        self.assertTrue(((indices >= 0) & (indices < 16)).all())

    def test_moving_blocks_give_each_month_equal_marginal_weight(self) -> None:
        rng = np.random.default_rng(20260717)
        counts = np.zeros(16, dtype=int)
        for _ in range(5_000):
            indices = RUN_MODELS.moving_block_indices(16, 3, rng)
            np.add.at(counts, indices, 1)
        relative_range = (counts.max() - counts.min()) / counts.mean()
        self.assertLess(
            relative_range,
            0.10,
            msg=f"Month inclusion weights are not approximately equal: {counts.tolist()}",
        )

    def test_post_analysis_blocks_give_each_month_equal_marginal_weight(self) -> None:
        rng = np.random.default_rng(20260717)
        counts = np.zeros(16, dtype=int)
        for _ in range(5_000):
            indices = POST_ANALYSIS.moving_block_indices(16, 3, rng)
            np.add.at(counts, indices, 1)
        relative_range = (counts.max() - counts.min()) / counts.mean()
        self.assertLess(
            relative_range,
            0.10,
            msg=f"Post-analysis month weights are not approximately equal: {counts.tolist()}",
        )

    def test_continuous_month_bootstrap_reports_calibration_intervals(self) -> None:
        frame = pd.DataFrame(
            {
                "target_month": np.repeat(pd.date_range("2025-01-01", periods=6, freq="MS"), 4),
                "y_true": np.tile([40.0, 45.0, 50.0, 55.0], 6),
                "y_pred": np.tile([41.0, 44.0, 51.0, 54.0], 6),
            }
        )
        intervals = RUN_MODELS.month_block_ci_continuous(
            frame, reps=50, seed_offset=0, block_length=3
        )
        self.assertIn("calibration_intercept", intervals)
        self.assertIn("calibration_slope", intervals)

    def test_classification_month_bootstrap_reports_calibration_intervals(self) -> None:
        months = np.repeat(pd.date_range("2025-01-01", periods=6, freq="MS"), 8)
        truth = np.tile([0, 0, 0, 1, 0, 1, 1, 1], 6)
        probability = np.tile([0.05, 0.20, 0.60, 0.40, 0.30, 0.55, 0.80, 0.90], 6)
        frame = pd.DataFrame(
            {
                "target_month": months,
                "y_true": truth,
                "probability": probability,
                "alert": (probability >= 0.5).astype(int),
            }
        )
        intervals = RUN_MODELS.month_block_ci_classification(
            frame, reps=30, seed_offset=0, block_length=3
        )
        self.assertIn("calibration_intercept", intervals)
        self.assertIn("calibration_slope", intervals)
        self.assertIn("event_prevalence", intervals)
        self.assertIn("mean_predicted_probability", intervals)

    def test_logistic_calibration_does_not_silently_swallow_invalid_input(self) -> None:
        with self.assertRaises(ValueError):
            RUN_MODELS.logistic_calibration(
                np.asarray([0, 1], dtype=int),
                np.asarray([0.20], dtype=float),
            )

    def test_unseen_trust_code_fails_explicitly(self) -> None:
        training = pd.DataFrame(
            {
                **{
                    feature: np.asarray([0.0, 1.0], dtype=float)
                    for feature in RUN_MODELS.NUMERIC_FEATURES
                },
                "trust_code": ["AAA", "BBB"],
            }
        )
        model = RUN_MODELS.make_pipeline(RUN_MODELS.Ridge(alpha=1.0))
        model.fit(training[RUN_MODELS.FEATURES], np.asarray([40.0, 60.0]))
        unseen = training.iloc[[0]].copy()
        unseen["trust_code"] = "CCC"
        with self.assertRaises(ValueError):
            model.predict(unseen[RUN_MODELS.FEATURES])

    def test_known_cohort_trust_can_be_absent_from_an_earlier_training_fold(self) -> None:
        training = pd.DataFrame(
            {
                **{
                    feature: np.asarray([0.0, 1.0], dtype=float)
                    for feature in RUN_MODELS.NUMERIC_FEATURES
                },
                "trust_code": ["AAA", "BBB"],
            }
        )
        model = RUN_MODELS.make_pipeline(
            RUN_MODELS.Ridge(alpha=1.0),
            trust_categories=["AAA", "BBB", "RRV"],
        )
        model.fit(training[RUN_MODELS.FEATURES], np.asarray([40.0, 60.0]))
        later_known = training.iloc[[0]].copy()
        later_known["trust_code"] = "RRV"
        prediction = model.predict(later_known[RUN_MODELS.FEATURES])
        self.assertEqual(len(prediction), 1)

    def test_review_requested_monthly_and_capacity_diagnostics(self) -> None:
        for name in [
            "monthly_continuous_diagnostics",
            "monthly_alert_diagnostics",
            "alert_capacity_sensitivity",
            "alert_trust_burden",
        ]:
            if not hasattr(POST_ANALYSIS, name):
                self.fail(f"Post-analysis is missing {name}")

        months = np.repeat(pd.date_range("2025-01-01", periods=2, freq="MS"), 3)
        trust_codes = ["A", "B", "C"] * 2
        continuous = pd.DataFrame(
            {
                "target_month": months,
                "trust_code": trust_codes,
                "model": "hgb",
                "y_true": [10.0, 20.0, 30.0, 11.0, 19.0, 31.0],
                "y_pred": [11.0, 18.0, 30.0, 10.0, 20.0, 29.0],
            }
        )
        monthly_continuous = POST_ANALYSIS.monthly_continuous_diagnostics(continuous)
        self.assertEqual(monthly_continuous["n"].tolist(), [3, 3])
        self.assertAlmostEqual(monthly_continuous.iloc[0]["mae"], 1.0)

        alerts = pd.DataFrame(
            {
                "target_month": months,
                "trust_code": trust_codes,
                "model": "hgb_classifier",
                "y_true": [1, 0, 0, 0, 1, 1],
                "probability": [0.90, 0.80, 0.20, 0.70, 0.60, 0.10],
                "alert": [1, 1, 0, 1, 1, 0],
            }
        )
        monthly_alert = POST_ANALYSIS.monthly_alert_diagnostics(alerts)
        self.assertEqual(monthly_alert["events"].tolist(), [1, 2])
        self.assertEqual(monthly_alert["alerts"].tolist(), [2, 2])

        hard_alerts = alerts.copy()
        hard_alerts["model"] = "persistence_alert"
        hard_alerts["probability"] = hard_alerts["alert"].astype(float)
        hard_monthly = POST_ANALYSIS.monthly_alert_diagnostics(hard_alerts)
        self.assertTrue(hard_monthly["mean_predicted_probability"].isna().all())
        self.assertTrue(hard_monthly["brier"].isna().all())

        capacity = POST_ANALYSIS.alert_capacity_sensitivity(alerts, [1])
        row = capacity.iloc[0]
        self.assertEqual(row["review_capacity_per_month"], 1)
        self.assertEqual(row["selected"], 2)
        self.assertEqual(row["events_captured"], 1)
        self.assertAlmostEqual(row["sensitivity"], 1 / 3)
        self.assertAlmostEqual(row["ppv"], 0.5)

        burden = POST_ANALYSIS.alert_trust_burden(alerts)
        trust_a = burden[burden["trust_code"].eq("A")].iloc[0]
        self.assertEqual(trust_a["alert_months"], 2)
        self.assertEqual(trust_a["true_alert_months"], 1)
        self.assertEqual(trust_a["false_alert_months"], 1)
        burden_summary = POST_ANALYSIS.summarise_alert_trust_burden(burden)
        self.assertEqual(burden_summary.iloc[0]["trusts_ever_alerted"], 2)
        self.assertEqual(burden_summary.iloc[0]["trusts_never_alerted"], 1)

    def test_continuous_figure_has_no_hidden_analysis_globals(self) -> None:
        models = ["persistence", "rolling3", "ridge", "hgb"]
        months = pd.date_range("2025-01-01", periods=2, freq="MS")
        predictions = pd.DataFrame(
            [
                {
                    "outcome": "aware",
                    "horizon": 3,
                    "model": model,
                    "target_month": month,
                    "y_true": 50.0,
                    "y_pred": 50.0 + model_index * 0.1,
                }
                for model_index, model in enumerate(models)
                for month in months
            ]
        )
        metrics = pd.DataFrame(
            [
                {
                    "outcome": "aware",
                    "horizon": 3,
                    "model": model,
                    "mae": 1.0 + index * 0.1,
                    "mae_ci_low": 0.8 + index * 0.1,
                    "mae_ci_high": 1.2 + index * 0.1,
                }
                for index, model in enumerate(models)
            ]
        )
        with tempfile.TemporaryDirectory(dir="/private/tmp") as temporary:
            output = Path(temporary)
            original_export = POST_ANALYSIS.save_pubfig
            POST_ANALYSIS.save_pubfig = lambda fig, directory, name, aspect: (
                fig.savefig(directory / f"{name}.png", dpi=50),
                POST_ANALYSIS.plt.close(fig),
            )
            try:
                POST_ANALYSIS.figure_continuous_performance(predictions, metrics, output)
            except NameError as exc:
                self.fail(f"Figure function depends on an undeclared analysis global: {exc}")
            finally:
                POST_ANALYSIS.save_pubfig = original_export
            self.assertTrue(
                (output / "figure2_publication_lag_aligned_performance.png").is_file()
            )

    def test_review_requested_monthly_summary_and_influence_outputs(self) -> None:
        months = pd.date_range("2025-01-01", periods=4, freq="MS")
        continuous_rows = []
        for month_index, month in enumerate(months):
            for trust_code, truth in [("A", 10.0), ("B", 20.0)]:
                for model, offset in [
                    ("hgb", 1.0 if month_index < 3 else 3.0),
                    ("rolling3", 2.0),
                    ("ridge", 0.5),
                ]:
                    continuous_rows.append(
                        {
                            "target_month": month,
                            "trust_code": trust_code,
                            "trust_type": "Acute - Teaching",
                            "model": model,
                            "y_true": truth,
                            "y_pred": truth + offset,
                        }
                    )
        continuous = pd.DataFrame(continuous_rows)
        alerts = pd.DataFrame(
            [
                {
                    "target_month": month,
                    "trust_code": trust_code,
                    "trust_type": "Acute - Teaching"
                    if trust_code == "A"
                    else "Acute - Small",
                    "model": "hgb_classifier",
                    "y_true": int(trust_code == "A"),
                    "probability": 0.8 if trust_code == "A" else 0.2,
                    "alert": int(trust_code == "A"),
                }
                for month in months
                for trust_code in ["A", "B"]
            ]
        )
        sample_flow = pd.DataFrame(
            {
                "target_month": months,
                "valid_outcomes": 2,
                "valid_events": 1,
                "common_complete_cases": 2,
                "common_events": 1,
                "excluded_for_incomplete_history_or_baseline": 0,
                "excluded_events": 0,
            }
        )
        summary = POST_ANALYSIS.monthly_evaluation_summary(
            continuous, alerts, sample_flow
        )
        self.assertEqual(len(summary), 4)
        self.assertIn("hgb_minus_rolling3_mae", summary.columns)
        self.assertEqual(summary["hgb_better_than_rolling3"].tolist(), [True, True, True, False])
        self.assertEqual(summary["events"].tolist(), [1, 1, 1, 1])

        influence = POST_ANALYSIS.leave_period_out_influence(
            continuous, "hgb", "rolling3"
        )
        self.assertEqual(
            set(influence["exclusion_unit"]), {"target_month", "calendar_quarter"}
        )
        self.assertIn("remaining_months", influence.columns)
        self.assertTrue((influence["remaining_months"] < 4).all())
        for column in [
            "full_estimate_month_equal",
            "change_from_full",
            "excluded_months",
            "direction_preserved",
            "partial_calendar_quarter",
        ]:
            self.assertIn(column, influence.columns)

        duplicated = pd.concat([continuous, continuous.iloc[[0]]], ignore_index=True)
        with self.assertRaises(AssertionError):
            POST_ANALYSIS.paired_difference_frame(
                duplicated, "hgb", "rolling3"
            )

    def test_descriptive_subgroup_and_alert_period_diagnostics(self) -> None:
        months = pd.date_range("2025-12-01", periods=2, freq="MS")
        continuous = pd.DataFrame(
            [
                {
                    "target_month": month,
                    "trust_code": trust_code,
                    "trust_type": trust_type,
                    "model": "hgb",
                    "y_true": 10.0,
                    "y_pred": 11.0,
                }
                for month in months
                for trust_code, trust_type in [
                    ("A", "Acute - Teaching"),
                    ("B", "Acute - Small"),
                ]
            ]
        )
        organisation = pd.DataFrame(
            {
                "trust_code": ["A", "B"],
                "region": ["North", "South"],
            }
        )
        subgroup = POST_ANALYSIS.descriptive_subgroup_performance(
            continuous, organisation
        )
        self.assertEqual(set(subgroup["subgroup_variable"]), {"trust_type", "region"})
        self.assertTrue((subgroup["mae"] == 1.0).all())

        alerts = pd.DataFrame(
            [
                {
                    "target_month": month,
                    "trust_code": trust_code,
                    "trust_type": "Acute - Teaching"
                    if trust_code == "A"
                    else "Acute - Small",
                    "model": "hgb_classifier",
                    "y_true": int(trust_code == "A"),
                    "probability": 0.8 if trust_code == "A" else 0.2,
                    "alert": int(trust_code == "A"),
                }
                for month in months
                for trust_code in ["A", "B"]
            ]
        )
        period = POST_ANALYSIS.calendar_period_alert_diagnostics(alerts)
        self.assertEqual(set(period["period"]), {"2025", "2026 provisional extension"})
        self.assertEqual(period["events"].tolist(), [1, 1])
        self.assertTrue(
            period["calibration_status"].eq(
                "not_estimable_complete_separation"
            ).all()
        )

        one_class = alerts.copy()
        one_class["y_true"] = 0
        one_class_period = POST_ANALYSIS.calendar_period_alert_diagnostics(one_class)
        self.assertTrue(
            one_class_period["calibration_status"].eq(
                "not_estimable_one_outcome_class"
            ).all()
        )

        outside_period = alerts.copy()
        outside_period.loc[outside_period.index[0], "target_month"] = pd.Timestamp(
            "2024-12-01"
        )
        with self.assertRaises(AssertionError):
            POST_ANALYSIS.calendar_period_alert_diagnostics(outside_period)

        alert_subgroups = POST_ANALYSIS.descriptive_alert_subgroup_diagnostics(
            alerts, organisation
        )
        self.assertEqual(
            set(alert_subgroups["subgroup_variable"]), {"trust_type", "region"}
        )
        self.assertIn("calibration_status", alert_subgroups.columns)

        conflicting_organisation = pd.DataFrame(
            {
                "trust_code": ["A", "A", "B"],
                "region": ["North", "South", "South"],
            }
        )
        with self.assertRaises(AssertionError):
            POST_ANALYSIS.descriptive_subgroup_performance(
                continuous, conflicting_organisation
            )


if __name__ == "__main__":
    unittest.main()
