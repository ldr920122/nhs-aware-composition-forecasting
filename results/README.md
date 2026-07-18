# Locked result summary

This directory contains no Trust-level observations or row-level predictions. It records only the principal non-reversible estimates reported in the manuscript.

## Continuous prediction

Locked rolling evaluation covered 16 target months from January 2025 to April 2026 and 2,103 common complete Trust–months.

| Model | MAE | RMSE | Bias |
|---|---:|---:|---:|
| Ridge, prespecified comparator | 1.895 | 2.790 | 0.156 |
| Histogram gradient boosting, validation-selected | 1.942 | 2.873 | 0.227 |
| Three-month mean | 1.996 | 2.975 | 0.578 |
| Persistence | 2.168 | 3.207 | 0.447 |

Ridge improved on the three-month mean by 0.101 percentage points in MAE. Four dependence-sensitive paired intervals were below zero. HGB retained its validation-selected analysis identity and produced continuous calibration estimates closer to ideal values than Ridge.

## Exploratory historical-upper-quartile classification

Among 271 historical threshold exceedances, the exploratory HGB classifier at probability 0.50 produced TP 234, TN 1,778, FP 54 and FN 37: sensitivity 0.863, specificity 0.971, PPV 0.813, NPV 0.980 and Brier score 0.033.

The 56.038% threshold is the historical development-period upper quartile of Watch+Reserve composition. It is not a clinical, policy, regulatory or contractual threshold, and a positive label does not establish inappropriate prescribing.

## Interpretation

The results support a prospective pharmacist-led workflow comparison of Ridge, HGB and the three-month mean. They do not establish clinical utility, patient benefit, cost savings or treatment guidance.
