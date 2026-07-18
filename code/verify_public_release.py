from __future__ import annotations

import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_PARTS = {
    ".DS_Store",
    "__pycache__",
    "manuscript",
    "reviews",
    "submission",
    "docx_rendered",
}

FORBIDDEN_SUFFIXES = {".docx", ".xls", ".xlsx"}

FORBIDDEN_EXACT = {
    "data/raw/aware_measure_orgdata.json",
    "data/raw/iv_measure_orgdata.json",
    "data/processed/acute_trust_month_panel.csv",
    "evidence/aware_antibiotics_definition.yaml",
    "evidence/aware_antibiotics_vmps.sql",
    "evidence/abx_iv_definition.yaml",
}

FORBIDDEN_NAME_PATTERNS = (
    re.compile(r"predictions.*\.csv$", re.I),
    re.compile(r"publication_tables.*\.(xlsx|csv)$", re.I),
)

FORBIDDEN_TEXT = (
    "/Users/",
    "[REPOSITORY_URL_PENDING]",
    "[DOI_PENDING]",
    "[AUTHOR_PENDING]",
)


def main() -> int:
    errors: list[str] = []
    files = sorted(
        path
        for path in ROOT.rglob("*")
        if path.is_file() and ".git" not in path.relative_to(ROOT).parts
    )

    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if any(part in FORBIDDEN_PARTS for part in path.relative_to(ROOT).parts):
            errors.append(f"forbidden path: {rel}")
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            errors.append(f"forbidden file type: {rel}")
        if rel in FORBIDDEN_EXACT:
            errors.append(f"third-party data/definition must not be released: {rel}")
        if any(pattern.search(path.name) for pattern in FORBIDDEN_NAME_PATTERNS):
            errors.append(f"data-bearing result file must not be released: {rel}")

        if rel == "code/verify_public_release.py":
            continue

        if path.suffix.lower() in {".md", ".txt", ".py", ".sh", ".json", ".yaml", ".yml", ".cff", ""}:
            try:
                content = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for token in FORBIDDEN_TEXT:
                if token in content:
                    errors.append(f"unresolved or local-only token {token!r}: {rel}")

    required = {
        "README.md",
        "CITATION.cff",
        "LICENSE",
        "THIRD_PARTY_NOTICE.md",
        "code/02_build_panel.py",
        "code/03_run_models.py",
        "code/04_post_analysis.py",
        "code/06_run_sensitivity_models.py",
        "code/test_time_alignment.py",
        "code/run_analysis.sh",
        "code/requirements-lock.txt",
        "data/README.md",
        "docs/REPRODUCIBILITY.md",
        "manifests/source_file_checksums.sha256",
        "results/README.md",
    }
    present = {path.relative_to(ROOT).as_posix() for path in files}
    errors.extend(f"missing required file: {item}" for item in sorted(required - present))

    if errors:
        print("PUBLIC RELEASE VERIFY: FAIL")
        for error in errors:
            print(f"- {error}")
        return 1

    print(f"PUBLIC RELEASE VERIFY: PASS ({len(files)} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
