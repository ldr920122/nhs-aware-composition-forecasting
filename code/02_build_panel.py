#!/usr/bin/env python3
"""Build the auditable Acute NHS Trust-month analysis panel.

The source JSON is embedded in the public OpenPrescribing Hospitals measure
pages. It contains the displayed percentage and its DDD numerator and
denominator. Raw values are never overwritten; mathematically invalid measure
months are flagged and the corresponding analysis value is set to missing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


TOLERANCE = 1e-7


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--package-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_measure(path: Path, prefix: str) -> tuple[pd.DataFrame, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    trust_types = payload["trust_types"]
    rows: list[dict] = []
    for organisation in payload["organisations"]:
        name = organisation["name"]
        for item in organisation["data"]:
            rows.append(
                {
                    "trust_code": organisation["ods_code"],
                    "trust_name": name,
                    "trust_type": trust_types.get(name),
                    "region": organisation.get("region"),
                    "icb": organisation.get("icb"),
                    "month": item["month"],
                    f"{prefix}_pct_raw": item.get("quantity"),
                    f"{prefix}_numerator_ddd": item.get("numerator"),
                    f"{prefix}_denominator_ddd": item.get("denominator"),
                    f"{prefix}_organisation_available": organisation.get(
                        "available"
                    ),
                }
            )
    frame = pd.DataFrame(rows)
    frame["month"] = pd.to_datetime(frame["month"], errors="raise")
    if frame.duplicated(["trust_code", "month"]).any():
        raise ValueError(f"Duplicate organisation-month keys in {path}")
    metadata = {
        "source_path": str(path),
        "source_sha256": sha256(path),
        "organisation_records": int(len(payload["organisations"])),
        "trust_types": int(len(trust_types)),
        "months_per_first_organisation": int(
            len(payload["organisations"][0]["data"])
        ),
    }
    return frame, metadata


def add_validity(frame: pd.DataFrame, prefix: str) -> pd.DataFrame:
    pct = pd.to_numeric(frame[f"{prefix}_pct_raw"], errors="coerce")
    numerator = pd.to_numeric(
        frame[f"{prefix}_numerator_ddd"], errors="coerce"
    )
    denominator = pd.to_numeric(
        frame[f"{prefix}_denominator_ddd"], errors="coerce"
    )
    finite = np.isfinite(pct) & np.isfinite(numerator) & np.isfinite(denominator)
    positive_denominator = denominator > 0
    numerator_nonnegative = numerator >= -TOLERANCE
    numerator_within_denominator = numerator <= denominator + TOLERANCE
    pct_in_range = pct.between(-TOLERANCE, 100 + TOLERANCE, inclusive="both")
    recomputed = pd.Series(np.nan, index=frame.index, dtype=float)
    mask = finite & positive_denominator
    recomputed.loc[mask] = 100 * numerator.loc[mask] / denominator.loc[mask]
    formula_match = (pct - recomputed).abs().le(1e-6)
    valid = (
        finite
        & positive_denominator
        & numerator_nonnegative
        & numerator_within_denominator
        & pct_in_range
        & formula_match
    )

    frame[f"{prefix}_pct_recomputed"] = recomputed
    frame[f"{prefix}_valid"] = valid
    frame[f"{prefix}_invalid_nonfinite"] = ~finite
    frame[f"{prefix}_invalid_denominator_nonpositive"] = ~positive_denominator
    frame[f"{prefix}_invalid_numerator_negative"] = ~numerator_nonnegative
    frame[f"{prefix}_invalid_numerator_gt_denominator"] = (
        ~numerator_within_denominator
    )
    frame[f"{prefix}_invalid_pct_out_of_range"] = ~pct_in_range
    frame[f"{prefix}_invalid_formula_mismatch"] = finite & positive_denominator & ~formula_match
    frame[f"{prefix}_pct"] = pct.where(valid)
    return frame


def read_chart_export(path: Path, value_name: str) -> pd.DataFrame:
    wide = pd.read_csv(path, encoding="utf-8-sig")
    wide["DateTime"] = pd.to_datetime(wide["DateTime"], errors="raise")
    return wide.melt(
        id_vars="DateTime", var_name="trust_name", value_name=value_name
    ).rename(columns={"DateTime": "month"})


def validity_summary(frame: pd.DataFrame, prefix: str) -> dict:
    raw = frame[f"{prefix}_pct_raw"]
    valid = frame[f"{prefix}_valid"]
    return {
        "rows": int(len(frame)),
        "valid_rows": int(valid.sum()),
        "invalid_rows": int((~valid).sum()),
        "valid_zero_rows": int((valid & raw.eq(0)).sum()),
        "valid_exact_100_rows": int((valid & raw.eq(100)).sum()),
        "invalid_nonfinite": int(frame[f"{prefix}_invalid_nonfinite"].sum()),
        "invalid_denominator_nonpositive": int(
            frame[f"{prefix}_invalid_denominator_nonpositive"].sum()
        ),
        "invalid_numerator_negative": int(
            frame[f"{prefix}_invalid_numerator_negative"].sum()
        ),
        "invalid_numerator_gt_denominator": int(
            frame[f"{prefix}_invalid_numerator_gt_denominator"].sum()
        ),
        "invalid_pct_out_of_range": int(
            frame[f"{prefix}_invalid_pct_out_of_range"].sum()
        ),
        "invalid_formula_mismatch": int(
            frame[f"{prefix}_invalid_formula_mismatch"].sum()
        ),
    }


def make_dictionary() -> pd.DataFrame:
    entries = [
        ("trust_code", "string", "ODS code; primary organisation identifier"),
        ("trust_name", "string", "Current platform Trust name"),
        ("trust_type", "string", "OpenPrescribing Hospitals Trust type"),
        ("region", "string", "NHS region"),
        ("icb", "string", "Integrated Care Board"),
        ("month", "date", "Calendar month represented by the stock-control issue data"),
        ("aware_pct_raw", "float", "Displayed Watch+Reserve DDD percentage; unmodified"),
        ("aware_numerator_ddd", "float", "Watch+Reserve DDDs"),
        ("aware_denominator_ddd", "float", "Access+Watch+Reserve DDDs"),
        ("aware_valid", "boolean", "Passes frozen numerator/denominator validity rule"),
        ("aware_pct", "float", "Analysis value; missing when aware_valid is false"),
        ("iv_pct_raw", "float", "Displayed IV-antibiotic DDD percentage; unmodified"),
        ("iv_numerator_ddd", "float", "IV antibiotic DDDs"),
        ("iv_denominator_ddd", "float", "Oral plus IV antibiotic DDDs"),
        ("iv_valid", "boolean", "Passes frozen numerator/denominator validity rule"),
        ("iv_pct", "float", "Analysis value; missing when iv_valid is false"),
        ("joint_valid", "boolean", "Both primary and secondary measures valid"),
    ]
    return pd.DataFrame(entries, columns=["variable", "type", "definition"])


def main() -> None:
    args = parse_args()
    package_dir = args.package_dir.resolve()
    raw_dir = package_dir / "data" / "raw"
    processed_dir = package_dir / "data" / "processed"
    results_dir = package_dir / "results"
    tables_dir = results_dir / "tables"
    evidence_dir = package_dir / "evidence"
    for directory in [processed_dir, results_dir, tables_dir, evidence_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    aware, aware_meta = parse_measure(
        raw_dir / "aware_measure_orgdata.json", "aware"
    )
    iv, iv_meta = parse_measure(raw_dir / "iv_measure_orgdata.json", "iv")

    identity = ["trust_code", "month"]
    panel = aware.merge(
        iv,
        on=identity,
        how="outer",
        suffixes=("_aware_meta", "_iv_meta"),
        validate="one_to_one",
        indicator=True,
    )
    if not panel["_merge"].eq("both").all():
        raise ValueError("AWaRe and IV organisation-month keys do not fully match")
    panel = panel.drop(columns="_merge")

    for field in ["trust_name", "trust_type", "region", "icb"]:
        left = f"{field}_aware_meta"
        right = f"{field}_iv_meta"
        mismatch = panel[left].fillna("<NA>").ne(panel[right].fillna("<NA>"))
        if mismatch.any():
            raise ValueError(f"Metadata mismatch for {field}: {int(mismatch.sum())}")
        panel[field] = panel[left]
        panel = panel.drop(columns=[left, right])

    panel = panel[panel["trust_type"].str.startswith("Acute", na=False)].copy()
    panel = add_validity(panel, "aware")
    panel = add_validity(panel, "iv")
    panel["joint_valid"] = panel["aware_valid"] & panel["iv_valid"]
    panel = panel.sort_values(["trust_code", "month"]).reset_index(drop=True)

    if panel["trust_code"].nunique() != 133:
        raise ValueError(f"Expected 133 Acute Trusts, got {panel['trust_code'].nunique()}")
    expected_months = pd.date_range("2019-01-01", "2026-04-01", freq="MS")
    if set(panel["month"].unique()) != set(expected_months):
        raise ValueError("Unexpected month coverage")

    # Independent chart-export cross-check.
    chart_checks: dict[str, dict] = {}
    for prefix, filename in [
        ("aware", "aware_watch_reserve_percentage_acute_trust_month.csv"),
        ("iv", "iv_antibiotic_percentage_acute_trust_month.csv"),
    ]:
        chart = read_chart_export(raw_dir / filename, f"{prefix}_pct_chart")
        check = panel[["trust_name", "month", f"{prefix}_pct_raw"]].merge(
            chart,
            on=["trust_name", "month"],
            how="outer",
            validate="one_to_one",
            indicator=True,
        )
        matched_keys = check["_merge"].eq("both")
        difference = (
            check[f"{prefix}_pct_raw"] - check[f"{prefix}_pct_chart"]
        ).abs()
        chart_checks[prefix] = {
            "rows": int(len(check)),
            "key_mismatches": int((~matched_keys).sum()),
            "numeric_mismatches_gt_1e_9": int((difference > 1e-9).sum()),
            "maximum_absolute_difference": float(difference.max(skipna=True)),
        }

    preferred_columns = [
        "trust_code",
        "trust_name",
        "trust_type",
        "region",
        "icb",
        "month",
        "aware_pct_raw",
        "aware_pct_recomputed",
        "aware_numerator_ddd",
        "aware_denominator_ddd",
        "aware_valid",
        "aware_pct",
        "iv_pct_raw",
        "iv_pct_recomputed",
        "iv_numerator_ddd",
        "iv_denominator_ddd",
        "iv_valid",
        "iv_pct",
        "joint_valid",
    ]
    flag_columns = [column for column in panel.columns if "_invalid_" in column]
    other_columns = [
        column
        for column in panel.columns
        if column not in preferred_columns and column not in flag_columns
    ]
    panel = panel[preferred_columns + flag_columns + other_columns]
    panel.to_csv(processed_dir / "acute_trust_month_panel.csv", index=False)

    invalid_rows = panel.loc[
        ~panel["joint_valid"],
        [
            "trust_code",
            "trust_name",
            "trust_type",
            "month",
            "aware_pct_raw",
            "aware_numerator_ddd",
            "aware_denominator_ddd",
            "aware_valid",
            "iv_pct_raw",
            "iv_numerator_ddd",
            "iv_denominator_ddd",
            "iv_valid",
        ]
        + flag_columns,
    ]
    invalid_rows.to_csv(tables_dir / "invalid_measure_months.csv", index=False)

    dictionary = make_dictionary()
    dictionary.to_csv(processed_dir / "data_dictionary.csv", index=False)
    dictionary_md = [
        "# Data dictionary",
        "",
        "| Variable | Type | Definition |",
        "|---|---|---|",
    ]
    dictionary_md.extend(
        f"| {row.variable} | {row.type} | {row.definition} |"
        for row in dictionary.itertuples(index=False)
    )
    dictionary_md.append("")
    (processed_dir / "data_dictionary.md").write_text(
        "\n".join(dictionary_md), encoding="utf-8"
    )

    qc = {
        "panel_rows": int(len(panel)),
        "acute_trusts": int(panel["trust_code"].nunique()),
        "first_month": panel["month"].min().date().isoformat(),
        "last_month": panel["month"].max().date().isoformat(),
        "calendar_months": int(panel["month"].nunique()),
        "duplicate_keys": int(panel.duplicated(identity).sum()),
        "aware": validity_summary(panel, "aware"),
        "iv": validity_summary(panel, "iv"),
        "joint_invalid_rows": int((~panel["joint_valid"]).sum()),
        "joint_invalid_trusts": int(
            panel.loc[~panel["joint_valid"], "trust_code"].nunique()
        ),
        "chart_cross_checks": chart_checks,
        "source_metadata": {"aware": aware_meta, "iv": iv_meta},
    }
    (results_dir / "panel_build_qc.json").write_text(
        json.dumps(qc, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(qc, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
