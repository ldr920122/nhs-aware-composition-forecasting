# Internal retrospective analysis protocol

Protocol version: 1.4  
Internal freeze and amendments recorded: 2026-07-17. This document is an internal retrospective specification record, not a prospective registration or preregistration; the January 2025-April 2026 evaluation outcomes already existed when it was created. Version 1.1 corrected the validation cutoff before model fitting. Version 1.2 implemented items raised by an independent code audit before the first model run was reviewed. Version 1.3 records a post-review correction from non-circular to circular month blocks, withdraws every interval produced by the superseded implementation, and adopts publication-lag-aligned revised-data framing because historical as-released vintages were unavailable. Version 1.4 distinguishes a locked-cohort Trust absent from an early training fold from a genuinely new out-of-cohort ODS code. The full chronology is in `protocol_deviation_log.md`.

## Study design and estimand

Retrospective longitudinal organisational forecasting study using public, aggregate English secondary-care medicines data. The statistical unit is the Acute NHS Trust—calendar month. Repeated months within the same Trust are correlated; row-wise random splitting is prohibited.

The primary estimand is the out-of-time error of a publication-lag-aligned forecast of the proportion of UK-AWaRe antibiotic DDDs classified Watch or Reserve at horizon `h=3`, where the latest data month is `t` and the target month is `t+3`. The horizon aligns calendar months to the documented approximately two-month SCMD publication delay. Performance is evaluated over all eligible Acute Trust—month observations in each target calendar month. Because the analysis uses currently revised/backtracked history rather than archived as-released snapshots, this estimand does not represent strict historical time-zero or prospective performance.

## Data sources and cohort

- OpenPrescribing Hospitals AWaRe measure and IV-antibiotic measure, based on NHSBSA Secondary Care Medicines Data.
- Observation months: 2019-01 through 2026-04.
- Cohort: organisations whose platform Trust type starts with `Acute`.
- Organisation identity: ODS Trust code; names are descriptive only.
- UK-AWaRe product mapping: platform definition reviewed 2026-04-08 and first published 2026-04-01, applied consistently to the entire historical series.

No organisation is excluded because of its observed outcome level. Individual indicator-months are invalid only when the raw calculation is mathematically invalid: missing/non-finite values; denominator `<=0`; numerator `<0`; numerator greater than denominator beyond numerical tolerance; percentage outside 0%–100%; or disagreement between the displayed percentage and `100*numerator/denominator` beyond tolerance. Mathematically valid exact 0% or 100% values with positive denominators are retained. Outcomes are not imputed.

## Outcomes

Primary continuous outcome: target-month Watch+Reserve DDD percentage among Access+Watch+Reserve DDDs. The numerator contains Watch+Reserve DDDs and the denominator contains Access+Watch+Reserve DDDs. UK-AWaRe "Other" products and relevant products without an assigned WHO DDD are excluded from both. A DDD is a technical standard-dose unit, not the prescribed or administered dose for an individual patient; the composition can change because of either numerator or denominator movement.

Secondary continuous outcome: target-month IV-antibiotic DDD percentage among oral+IV antibiotic DDDs.

Secondary binary outcome: primary continuous outcome greater than the pooled 75th percentile calculated with the standard linear/type-7 quantile from valid outcomes in the threshold-calibration period 2019-01 through 2023-09. This is a historical upper-quartile Watch+Reserve-composition exceedance, not a measure of absolute antibiotic use, clinical appropriateness, policy compliance, or a regulatory or contractual threshold. The 30% Watch+Reserve policy-related reference is descriptive only.

## Forecast horizons

- Primary: `h=3`, intended to approximate prediction of the next complete calendar planning month after the approximately two-month publication delay. It aligns the calendar lag only; it does not restore historical data vintages.
- Secondary: `h=2`, a current/near-current-month nowcast.
- Benchmark: `h=1`, a historical method comparison that is not available as a forward forecast under the documented publication schedule.

## Time partitions and rolling evaluation

- Historical feature warm-up: 2019-01 onward.
- Development/model tuning: forecast target months through 2023-12, with expanding rolling-origin folds restricted to information available at each origin.
- Temporal validation/model selection: target months 2024-01 through 2024-10. October 2024 is the latest outcome available at the forecast origin for the earliest rolling-evaluation target (2025-01 at `h=3`).
- Sequential updating buffer: 2024-11 and 2024-12 are not used to select the model family or hyperparameters. They may enter expanding-window coefficient fitting only for later forecasts once their outcomes would be available at the relevant origin.
- Locked-specification rolling/prequential evaluation: target months 2025-01 through 2026-04. The specification is locked, but learned models are refitted for each target month using an expanding eligible history.
- Full-calendar sensitivity: 2025-01 through 2025-12.
- Latest provisional extension: 2026-01 through 2026-04, reported separately.

For every target month `y` and horizon `h`, the forecast origin is `t=y-h`. Training rows must have target month no later than `t`; consequently their outcomes are no later than the latest eligible data month at that origin. All Trusts in the same target month enter the same fold. Preprocessing, encoding, feature scaling, regularisation, calibration and model fitting are performed within the expanding training window only. Hyperparameters and family-selection rules are not reselected from the January 2025-April 2026 evaluation results.

The first primary evaluation target, January 2025, has origin October 2024 and a maximum training-outcome month of October 2024. The last target, April 2026, has origin January 2026; outcomes from earlier evaluation months may therefore enter that later expanding fit once they are no later than January 2026. This is not one fitted model held fixed for 16 untouched months.

As a concrete publication-calendar example, NHSBSA records April 2026 SCMD as released on 20 June 2026. Treating April as the latest data month `t`, the `h=3` target is July 2026, the next complete month after that release. This example illustrates the calendar alignment only and does not establish a permanent release date for all months.

## Predictors

All predictors are computed at or before forecast origin `t`:

- AWaRe percentage lags 0, 1, 2, 3, 6 and 12 months;
- 3-, 6- and 12-month trailing means and 3-/6-month trailing standard deviations;
- recent changes and 3-month slope;
- IV percentage lags 0, 1, 2, 3 and trailing 3-month mean;
- log1p total AWaRe DDD denominator and recent volume change;
- calendar-month sine/cosine and linear time index;
- ODS Trust identifier for models explicitly targeting future months in the locked eligible Trust cohort. The category vocabulary is fixed from that cohort without using outcomes: a cohort Trust may remain representable even if it has no complete row in an early training fold, whereas a genuinely out-of-cohort ODS code is unsupported and must fail explicitly. Trust type is retained for description and sensitivity analysis but is not entered simultaneously with Trust fixed effects because it is redundant with Trust identity.

No cross-Trust feature may use values from the target month. No centred rolling average, backward fill, interpolation using future values or whole-dataset standardisation is allowed. Complete-case analysis is used for the predictor set fixed in this retrospective record; reduced-feature sensitivity analyses, if used, are labelled as such.

## Models and baselines

Continuous forecasts:

1. Persistence: latest available AWaRe value.
2. Three-month trailing mean.
3. Seasonal naive: target month’s value from 12 months earlier (`t+h-12`).
4. Pooled ordinary least-squares autoregression.
5. Ridge regression; alpha selected in development rolling-origin folds.
6. HistGradientBoostingRegressor as a secondary nonlinear model, only because the cohort exceeds 100 Trusts and spans 88 months; complexity is restricted, random internal early stopping is disabled, and it cannot replace simple baselines.

All continuous predictions are clipped to 0%–100% using the same rule fixed in this retrospective record.

Binary alert forecasts:

1. Persistence alert based on latest available value (hard decision metrics only; no probability calibration or Brier score).
2. Two-state empirical probability baseline based on development-window event rates conditional on whether the latest available value already exceeds the threshold, with Jeffreys smoothing.
3. Ridge-penalised logistic regression with development-only tuning.
4. HistGradientBoostingClassifier as a secondary model with random internal early stopping disabled.

Probability decision threshold defaults to 0.50. A development-only threshold optimised for balanced accuracy may be reported as a sensitivity analysis but cannot replace the primary threshold after validation/test inspection.

## Metrics and uncertainty

Continuous: MAE, RMSE, mean signed error (bias), calibration intercept and slope, overall and by target month. Report errors in percentage points.

Binary: sensitivity, specificity, PPV, NPV, Brier score, calibration intercept and slope, calibration table/plot and number of alerts per month. Undefined cells are reported as not estimable rather than replaced.

Primary continuous-model comparisons use paired target-month error differences and a **circular** moving-block bootstrap over consecutive target months (block length 3; 2 and 4 as sensitivity analyses). A block start is sampled uniformly from every target month and indices wrap modulo the number of months, giving boundary months the same marginal treatment as interior months. Each sampled month retains all Trusts. Trust-level bootstrap is a secondary dependence check. Intervals are conditional on the generated locked-specification rolling predictions and do not repeat family selection or the full fitting process within each resample. The number of calendar evaluation months is stated explicitly, and no row-level p-value is interpreted as if all Trust—months were independent. If confidence intervals are wide, conclusions remain descriptive.

The previous non-circular truncated-block intervals are invalid and withdrawn. Only same-version outputs generated after the Version 1.3 circular correction may be reported. The correction changes resampled month indices and interval estimates, not model fits, row-level predictions or direct point estimates; the supporting verification and affected-output list are recorded in `protocol_deviation_log.md`.

The fixed final exceedance threshold is used in development folds as a study-level outcome definition. Those early folds are used for algorithm tuning and are not described as literal historical deployment simulations. Logistic and HGB alert hyperparameters were tuned within family; no cross-family confirmatory primary alert model was locked before evaluation. All binary comparisons are secondary and exploratory.

## Model selection rule

Hyperparameters are selected from development rolling-origin folds. Among the continuous comparator families fixed in this retrospective record, the candidate with the lowest January-October 2024 validation MAE is designated the primary learned model before local inspection of the January 2025-April 2026 evaluation results. November-December 2024 cannot influence that choice, although those outcomes may enter later expanding fits when temporally eligible. This workflow ordering is not prospective registration because all evaluation outcomes already existed at the internal freeze.

Continuous performance is interpreted against persistence and the three-month mean, with Ridge retained as a secondary learned model under this retrospective record. A small or dependence-sensitive gain over the three-month mean is described as analytical performance only, not demonstrated operational or clinical utility. The exploratory alert families are presented symmetrically; no family is retroactively promoted to a confirmatory primary alert model using evaluation performance.

## Sensitivity analyses

- Primary `h=3` versus `h=1` and `h=2`.
- Full 2025 evaluation period versus 2026 provisional extension.
- Exclude mathematically valid boundary values (0% or 100%) and compare with the main denominator-based validity rule.
- Exclude specialist Acute Trusts, defined only by platform Trust type.
- Evaluate secondary IV-percentage outcome.

## Interpretation limits

SCMD records pharmacy stock-control issues, not prescriptions, administrations, patient exposure or appropriateness. The primary outcome is a composition percentage among Access+Watch+Reserve DDDs, not antimicrobial use intensity. The study does not measure patient outcomes, resistance, causality, savings or drug costs. OpenPrescribing Hospitals is a beta platform. Historical values are current revised/backtracked data rather than archived as-released vintages; the current UK-AWaRe mapping is applied retrospectively. This is a publication-lag-aligned revised-data backtest, not a strict historical-vintage backtest, prospective deployment study, external validation or demonstration of clinical utility.

The intended modelling population is the locked cohort of Acute NHS Trusts represented on the same platform with sufficient historical data. ODS Trust identity is used by some models. A locked-cohort Trust absent from a particular early training fold is not the same as a new external Trust and remains a permitted category; a genuinely out-of-cohort ODS code must fail explicitly rather than silently inherit a reference category. Transport to new Trusts, other health systems, patient-level decisions or different data platforms is not evaluated.
