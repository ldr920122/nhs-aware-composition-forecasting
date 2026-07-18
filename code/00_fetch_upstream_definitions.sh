#!/usr/bin/env bash
set -euo pipefail

PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMMIT="9915dcd4dceaa5098eebee8c2072221a6f497cd7"
BASE="https://raw.githubusercontent.com/bennettoxford/openprescribing-hospitals/${COMMIT}/viewer/measures"

mkdir -p "${PACKAGE_DIR}/evidence"

curl -fsSL "${BASE}/aware_antibiotics/definition.yaml" -o "${PACKAGE_DIR}/evidence/aware_antibiotics_definition.yaml"
curl -fsSL "${BASE}/abx_iv/definition.yaml" -o "${PACKAGE_DIR}/evidence/abx_iv_definition.yaml"
curl -fsSL "${BASE}/aware_antibiotics/vmps.sql" -o "${PACKAGE_DIR}/evidence/aware_antibiotics_vmps.sql"

printf '%s\n' "Downloaded fixed upstream definitions from ${COMMIT}."
printf '%s\n' "Run: shasum -a 256 -c manifests/source_file_checksums.sha256"
