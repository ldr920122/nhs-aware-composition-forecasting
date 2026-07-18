#!/usr/bin/env python3
"""Audit OpenPrescribing Hospitals antimicrobial stewardship chart exports.

The input files are wide CSV exports: one row per calendar month and one
column per NHS Trust. This script converts them to Trust-month panels and
reports only descriptive data-quality findings. It does not fit or select a
prediction model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


INDICATORS = {
    "aware": "aware_watch_reserve_percentage_acute_trust_month.csv",
    "iv": "iv_antibiotic_percentage_acute_trust_month.csv",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--package-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Study package root.",
    )
    return parser.parse_args()


def read_wide(path: Path, indicator: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    wide = pd.read_csv(path, encoding="utf-8-sig")
    if wide.columns[0] != "DateTime":
        raise ValueError(f"Unexpected first column in {path}: {wide.columns[0]!r}")
    wide["DateTime"] = pd.to_datetime(wide["DateTime"], errors="raise")
    if wide["DateTime"].duplicated().any():
        raise ValueError(f"Duplicate months in {path}")
    wide = wide.sort_values("DateTime").reset_index(drop=True)
    value_columns = [column for column in wide.columns if column != "DateTime"]
    wide[value_columns] = wide[value_columns].apply(pd.to_numeric, errors="coerce")
    long = wide.melt(
        id_vars="DateTime",
        var_name="trust_name",
        value_name="value",
    ).rename(columns={"DateTime": "month"})
    long.insert(0, "indicator", indicator)
    return wide, long


def audit_indicator(wide: pd.DataFrame, long: pd.DataFrame) -> dict:
    expected_months = pd.date_range(
        wide["DateTime"].min(), wide["DateTime"].max(), freq="MS"
    )
    values = long["value"]
    finite = np.isfinite(values)
    in_range = finite & values.between(0, 100, inclusive="both")
    trust_quality = (
        long.assign(
            finite=finite,
            in_range=in_range,
            boundary=finite & (values.eq(0) | values.eq(100)),
            out_of_range=finite & ~values.between(0, 100, inclusive="both"),
        )
        .groupby("trust_name", as_index=False)
        .agg(
            months=("month", "size"),
            finite_months=("finite", "sum"),
            valid_months=("in_range", "sum"),
            boundary_months=("boundary", "sum"),
            out_of_range_months=("out_of_range", "sum"),
        )
    )
    trust_quality["valid_fraction"] = (
        trust_quality["valid_months"] / trust_quality["months"]
    )
    trust_quality["boundary_fraction"] = (
        trust_quality["boundary_months"] / trust_quality["months"]
    )
    month_quality = (
        long.assign(finite=finite, in_range=in_range)
        .groupby("month", as_index=False)
        .agg(
            trust_count=("trust_name", "size"),
            finite_trusts=("finite", "sum"),
            valid_trusts=("in_range", "sum"),
        )
    )
    return {
        "first_month": wide["DateTime"].min().date().isoformat(),
        "last_month": wide["DateTime"].max().date().isoformat(),
        "observed_months": int(wide.shape[0]),
        "expected_months": int(len(expected_months)),
        "missing_calendar_months": [
            date.date().isoformat()
            for date in expected_months.difference(wide["DateTime"])
        ],
        "trusts": int(wide.shape[1] - 1),
        "trust_month_rows": int(long.shape[0]),
        "missing_values": int(values.isna().sum()),
        "nonfinite_values": int((~finite & values.notna()).sum()),
        "negative_values": int((finite & values.lt(0)).sum()),
        "over_100_values": int((finite & values.gt(100)).sum()),
        "zero_values": int((finite & values.eq(0)).sum()),
        "exact_100_values": int((finite & values.eq(100)).sum()),
        "valid_0_100_values": int(in_range.sum()),
        "trusts_with_at_least_80_valid_months": int(
            trust_quality["valid_months"].ge(80).sum()
        ),
        "trusts_with_at_least_70_valid_months": int(
            trust_quality["valid_months"].ge(70).sum()
        ),
        "trusts_with_no_out_of_range_values": int(
            trust_quality["out_of_range_months"].eq(0).sum()
        ),
        "trusts_with_boundary_fraction_le_5pct": int(
            trust_quality["boundary_fraction"].le(0.05).sum()
        ),
        "trust_quality": trust_quality,
        "month_quality": month_quality,
    }


def threshold_summary(aware_long: pd.DataFrame) -> dict:
    valid = aware_long[
        np.isfinite(aware_long["value"])
        & aware_long["value"].between(0, 100, inclusive="both")
    ].copy()
    development = valid[valid["month"].le("2023-12-01")]
    validation = valid[valid["month"].between("2024-01-01", "2024-12-01")]
    test = valid[valid["month"].ge("2025-01-01")]
    pooled_q75 = float(development["value"].quantile(0.75))

    def prevalence(frame: pd.DataFrame, threshold: float) -> dict:
        return {
            "n": int(len(frame)),
            "events": int(frame["value"].gt(threshold).sum()),
            "prevalence": float(frame["value"].gt(threshold).mean()),
        }

    return {
        "development_period": ["2019-01-01", "2023-12-01"],
        "validation_period": ["2024-01-01", "2024-12-01"],
        "locked_test_period": ["2025-01-01", "2026-04-01"],
        "development_pooled_q75": pooled_q75,
        "development_distribution": {
            str(q): float(development["value"].quantile(q))
            for q in [0.05, 0.25, 0.5, 0.75, 0.95]
        },
        "policy_reference_30pct": {
            "development": prevalence(development, 30.0),
            "validation": prevalence(validation, 30.0),
            "test": prevalence(test, 30.0),
        },
        "development_q75_alert": {
            "development": prevalence(development, pooled_q75),
            "validation": prevalence(validation, pooled_q75),
            "test": prevalence(test, pooled_q75),
        },
    }


def make_markdown(summary: dict) -> str:
    lines = [
        "# Public data quality audit",
        "",
        "This report is generated from the unmodified OpenPrescribing Hospitals chart exports.",
        "Values outside 0%-100% are retained in the raw files and flagged as invalid for a bounded percentage outcome.",
        "",
    ]
    for indicator, label in [("aware", "AWaRe Watch+Reserve percentage"), ("iv", "IV antibiotic percentage")]:
        item = summary["indicators"][indicator]
        lines.extend(
            [
                f"## {label}",
                "",
                f"- Period: {item['first_month']} to {item['last_month']} ({item['observed_months']} observed months).",
                f"- Acute Trusts: {item['trusts']}.",
                f"- Trust-month cells: {item['trust_month_rows']}.",
                f"- Missing: {item['missing_values']}; negative: {item['negative_values']}; >100%: {item['over_100_values']}.",
                f"- Exact 0%: {item['zero_values']}; exact 100%: {item['exact_100_values']}.",
                f"- Trusts with at least 80 valid months: {item['trusts_with_at_least_80_valid_months']}.",
                "",
            ]
        )
    threshold = summary["thresholds"]
    lines.extend(
        [
            "## Threshold feasibility (descriptive only)",
            "",
            f"- Development-period pooled 75th percentile: {threshold['development_pooled_q75']:.3f}%.",
            f"- WHO policy-reference 30% event prevalence in the locked test period: {threshold['policy_reference_30pct']['test']['prevalence']:.3f}.",
            f"- Development-Q75 event prevalence in the locked test period: {threshold['development_q75_alert']['test']['prevalence']:.3f}.",
            "- The 30% value is a policy reference, not a validated hospital-level clinical appropriateness threshold.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    package_dir = args.package_dir.resolve()
    raw_dir = package_dir / "data" / "raw"
    processed_dir = package_dir / "data" / "processed"
    results_dir = package_dir / "results"
    processed_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    wide_frames: dict[str, pd.DataFrame] = {}
    long_frames: dict[str, pd.DataFrame] = {}
    audits: dict[str, dict] = {}
    for indicator, filename in INDICATORS.items():
        wide, long = read_wide(raw_dir / filename, indicator)
        wide_frames[indicator] = wide
        long_frames[indicator] = long
        audits[indicator] = audit_indicator(wide, long)

    trust_set_match = set(wide_frames["aware"].columns[1:]) == set(
        wide_frames["iv"].columns[1:]
    )
    month_set_match = set(wide_frames["aware"]["DateTime"]) == set(
        wide_frames["iv"]["DateTime"]
    )

    combined = long_frames["aware"].merge(
        long_frames["iv"],
        on=["trust_name", "month"],
        how="outer",
        suffixes=("_aware", "_iv"),
        validate="one_to_one",
    )
    combined = combined.drop(columns=["indicator_aware", "indicator_iv"])
    combined = combined.rename(
        columns={
            "value_aware": "aware_watch_reserve_pct",
            "value_iv": "iv_antibiotic_pct",
        }
    ).sort_values(["trust_name", "month"])
    combined.to_csv(processed_dir / "trust_month_panel_unfiltered.csv", index=False)

    serialisable_audits = {}
    for indicator, audit in audits.items():
        trust_quality = audit.pop("trust_quality")
        month_quality = audit.pop("month_quality")
        trust_quality.to_csv(
            results_dir / "tables" / f"data_quality_by_trust_{indicator}.csv",
            index=False,
        )
        month_quality.to_csv(
            results_dir / "tables" / f"data_quality_by_month_{indicator}.csv",
            index=False,
        )
        serialisable_audits[indicator] = audit

    summary = {
        "source_files": INDICATORS,
        "trust_column_sets_match": trust_set_match,
        "month_sets_match": month_set_match,
        "duplicate_trust_month_rows": int(
            combined.duplicated(["trust_name", "month"]).sum()
        ),
        "indicators": serialisable_audits,
        "thresholds": threshold_summary(long_frames["aware"]),
    }
    (results_dir / "data_quality_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (results_dir / "data_quality_report.md").write_text(
        make_markdown(summary), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
