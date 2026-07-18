#!/usr/bin/env bash
set -euo pipefail

PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MAIN_BOOTSTRAP_REPS="${MAIN_BOOTSTRAP_REPS:-2000}"
POST_BOOTSTRAP_REPS="${POST_BOOTSTRAP_REPS:-5000}"

cd "${PACKAGE_DIR}"

shasum -a 256 -c manifests/source_file_checksums.sha256

export MPLCONFIGDIR="${MPLCONFIGDIR:-${PACKAGE_DIR}/.mplconfig}"
mkdir -p "${MPLCONFIGDIR}"

"${PYTHON_BIN}" code/02_build_panel.py --package-dir "${PACKAGE_DIR}"
"${PYTHON_BIN}" code/test_time_alignment.py
"${PYTHON_BIN}" code/03_run_models.py --package-dir "${PACKAGE_DIR}" --bootstrap-reps "${MAIN_BOOTSTRAP_REPS}"
"${PYTHON_BIN}" code/06_run_sensitivity_models.py --package-dir "${PACKAGE_DIR}"
"${PYTHON_BIN}" code/04_post_analysis.py --package-dir "${PACKAGE_DIR}" --bootstrap-reps "${POST_BOOTSTRAP_REPS}"

printf '%s\n' "Scientific analysis completed: ${PACKAGE_DIR}"
