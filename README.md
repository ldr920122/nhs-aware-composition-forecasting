# NHS UK-AWaRe composition forecasting

This repository contains the author-created analysis code and reproducibility documentation for a publication-lag-aligned forecasting study of UK-AWaRe Watch+Reserve composition across English Acute NHS Trusts.

**Creators:** Dongrui Liu and Xiaohua Sun  
**Software version:** 1.0.0
**Repository:** https://github.com/ldr920122/nhs-aware-composition-forecasting
**Archived release:** https://doi.org/10.5281/zenodo.21431583

## Study question

Can the latest publicly visible hospital pharmacy stock-control history forecast each established Acute NHS Trust's Watch+Reserve share for the first complete planning month after the usual public-data release delay?

The repeated statistical unit is the **NHS Trust–calendar-month**. The primary horizon uses data month `t` to predict `t+3`. Model selection and evaluation use whole calendar months, expanding training windows and no future-derived predictors.

## Locked study snapshot

- 133 Acute NHS Trusts.
- January 2019 to April 2026 (88 months; 11,704 Trust–months).
- Locked rolling evaluation: January 2025 to April 2026 (16 target months; 2,103 common complete Trust–months).
- Prespecified Ridge comparator MAE: 1.895 percentage points.
- Strong three-month-mean baseline MAE: 1.996 percentage points.
- Validation-selected histogram gradient boosting MAE: 1.942 percentage points.
- Exploratory HGB historical-upper-quartile classifier: sensitivity 0.863, specificity 0.971, PPV 0.813 and NPV 0.980.

These are organisation-level stock-control composition results. They are not antimicrobial-use intensity, prescribing appropriateness, patient exposure, clinical utility, resistance outcomes or treatment recommendations.

## What is included

- Original Python analysis code for data audit, panel construction, model evaluation, sensitivity analyses and publication summaries.
- A locked Python dependency specification.
- The retrospective protocol and deviation record.
- Public-source provenance, acquisition notes, source URLs and SHA-256 identities.
- A field-level data dictionary without Trust–month observations.
- A non-reversible summary of the locked findings.

## What is deliberately excluded

This is a **code-only software release**. It does not redistribute:

- raw or processed Trust–month data;
- OpenPrescribing Hospitals measure-definition snapshots;
- Trust-level predictions or data-bearing workbooks;
- the unpublished manuscript, submission forms, simulated reviews or local quality-control renders;
- local Python/Node runtimes or the private `@oai/artifact-tool` dependency.

The exclusions prevent the project MIT licence from being misread as a relicence of NHSBSA, ODS, dm+d, UK-AWaRe, OpenPrescribing Hospitals or WHO ATC/DDD materials. See [THIRD_PARTY_NOTICE.md](THIRD_PARTY_NOTICE.md) and [data/README.md](data/README.md).

## Reproduction

1. Verify the release bundle with `shasum -a 256 -c SHA256SUMS`.
2. Create a Python 3.12 environment and install `code/requirements-lock.txt`.
3. Obtain the public source exports described in [data/README.md](data/README.md).
4. Run `code/00_fetch_upstream_definitions.sh` to retrieve the three fixed upstream definition files from the audited OpenPrescribing Hospitals commit.
5. Verify the eight source files against `manifests/source_file_checksums.sha256`.
6. Run `code/run_analysis.sh`.

The exact 17 July 2026 revised snapshot may not be reconstructable from a later live platform export because historical values can be backtracked. The archived hashes identify the analysed inputs; they do not imply that excluded third-party files are hosted here.

## Licence and attribution

Original project analysis code under `code/` is released under the MIT licence in [LICENSE](LICENSE). The licence does not apply to third-party data, definitions or derived data products. Required attributions and source-specific restrictions are recorded in [THIRD_PARTY_NOTICE.md](THIRD_PARTY_NOTICE.md).

Contains public sector information from NHS Business Services Authority Secondary Care Medicines Data, licensed under the Open Government Licence v3.0. OpenPrescribing Hospitals should be cited and linked when its data or graphs are used. ATC classification and DDD information are maintained by the WHO Collaborating Centre for Drug Statistics Methodology, Oslo, Norway.

## Version status

Version 1.0.0 is the citable public software release and is archived at [Zenodo](https://doi.org/10.5281/zenodo.21431583). Use the version-specific DOI `10.5281/zenodo.21431583` when citing the exact software snapshot used for this study.
