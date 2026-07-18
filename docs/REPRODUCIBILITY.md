# Reproducibility guide

## Environment

The locked run used Python 3.12.13 with the dependency versions in `code/requirements-lock.txt`. Install with:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r code/requirements-lock.txt
```

Set a writable Matplotlib configuration directory when needed:

```bash
export MPLCONFIGDIR="${TMPDIR:-/tmp}/nhs-aware-matplotlib"
```

## Authoritative order

After obtaining and verifying the eight excluded public-source files:

```bash
PYTHON_BIN=python ./code/run_analysis.sh
```

The script performs:

1. archived input checksum verification;
2. denominator-based panel construction;
3. 14 synthetic/time-alignment unit tests;
4. model selection and locked rolling evaluation;
5. prespecified sensitivity analyses;
6. uncertainty, summary-table and figure generation.

Default uncertainty runs use 2,000 main and 5,000 sensitivity bootstrap resamples. For a non-authoritative smoke test only, reduce them with `MAIN_BOOTSTRAP_REPS` and `POST_BOOTSTRAP_REPS`.

## Leakage controls

- For a target month `y` and horizon `h`, the forecast origin is `y-h` calendar months.
- Training outcomes must be no later than the forecast origin.
- All Trusts in a target month remain in the same temporal fold.
- Lagged and rolling features are constructed within Trust and use only the origin month or earlier.
- Scaling, coefficients and outcome-dependent parameters are fitted inside each expanding training window.
- January–October 2024 selects the primary continuous model family; January 2025–April 2026 is the locked rolling evaluation.

## Reproducibility boundary

This reproduces the analysis only when the original bytes are available. The source is one currently revised historical snapshot, not a collection of as-released monthly vintages. A later live export can validly produce different values. Do not describe the design as prospective, real-time, external validation or strict historical-vintage backtesting.

The omitted JavaScript workbook generator is not required for scientific results. It depended on a local private package and is intentionally outside this open software release.
