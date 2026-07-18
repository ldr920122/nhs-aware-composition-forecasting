# Source provenance and data-use boundary

> Audit date: 17 July 2026 (Asia/Shanghai)  
> Scope: the public aggregate inputs and measure-definition snapshots used in this study. No patient-level or local-hospital data are included.

## Provenance chain

The local analytical inputs are a **single current snapshot** of two OpenPrescribing Hospitals measures. The relevant provenance chain is:

1. NHS Business Services Authority (NHSBSA) publishes Secondary Care Medicines Data (SCMD), which describe processed pharmacy stock-control issues by NHS Trust.
2. OpenPrescribing Hospitals combines SCMD with dm+d product information, Organisation Data Service metadata, ATC/DDD information and measure-specific logic.
3. The measure pages expose organisation-month percentages and their numerator/denominator values in the page's embedded `orgdata` payload. The chart can separately export the displayed Trust series as CSV.
4. This project captured those public aggregate outputs on 17 July 2026 and froze them by SHA-256.

The canonical measure pages are:

- [Access, Watch and Reserve (AWaRe) antibiotics](https://hospitals.openprescribing.net/measures/aware_antibiotics/)
- [Intravenous antibiotics](https://hospitals.openprescribing.net/measures/abx_iv/)

The upstream SCMD dataset is [Provisional Secondary Care Medicines Data with indicative price](https://opendata.nhsbsa.net/dataset/secondary-care-medicines-data-indicative-price). The OpenPrescribing Hospitals [About page](https://hospitals.openprescribing.net/about/) documents the upstream sources and attribution request.

## Snapshot and vintage boundary

The files are not archived **as-released** vintages for each historical forecast origin. They are values visible in one platform snapshot captured on 17 July 2026. Historical months may therefore include backtracking or later corrections. The snapshot supports a publication-delay-aligned, revised-data backtest; it does not reconstruct what a user would have seen at every historical release date.

No HTTP archive, HAR file, ETag or Last-Modified header was retained at acquisition. Local filesystem timestamps are recorded in `evidence/acquisition_metadata.json` as the best available acquisition-time proxies, and the SHA-256 values are the authoritative identity controls. A later command-line re-fetch attempt returned HTTP 403 from the site's edge protection, so missing response headers could not be reconstructed.

## Local source roles

| File | Role in this study | Audited content |
|---|---|---|
| `data/raw/aware_measure_orgdata.json` | Authoritative AWaRe panel source | 193 current organisations in metadata, 191 with data; 16,808 organisation-month records; Jan 2019–Apr 2026; percentage, numerator and denominator |
| `data/raw/iv_measure_orgdata.json` | Authoritative IV panel source | Same organisation/month frame and fields as the AWaRe JSON |
| `data/raw/aware_watch_reserve_percentage_by_trust_month.csv` | Full-platform chart-export cross-check; not read by the modelling pipeline | 191 Trust series × 88 months |
| `data/raw/aware_watch_reserve_percentage_acute_trust_month.csv` | Acute-Trust chart-export audit and independent numeric cross-check | 133 Trust series × 88 months |
| `data/raw/iv_antibiotic_percentage_acute_trust_month.csv` | Acute-Trust chart-export audit and independent numeric cross-check | 133 Trust series × 88 months |

The 133 columns in the acute AWaRe CSV are an exact subset of the 191-Trust AWaRe CSV: all shared cells are identical. The full 191-Trust file is therefore a useful pre-filter provenance asset even though it is not a model input.

## Measure-definition snapshot

The definition repository is [bennettoxford/openprescribing-hospitals](https://github.com/bennettoxford/openprescribing-hospitals). A shallow local clone was inspected at:

- commit: `9915dcd4dceaa5098eebee8c2072221a6f497cd7`
- commit time: `2026-07-16T10:48:37+01:00`
- tree: `4cb9c5c514ae0d04bcc7a6f469915b7c843bde9d`
- local `HEAD` and local `origin/main`: exact match at audit time

The following project evidence files are byte-for-byte identical to the corresponding files at that commit:

- `evidence/aware_antibiotics_definition.yaml`
- `evidence/aware_antibiotics_vmps.sql`
- `evidence/abx_iv_definition.yaml`

The current UK-AWaRe mapping is applied retrospectively across the historical series. `Other` antibiotics and products without a WHO DDD are excluded as stated in the captured measure definitions. This is a measure-definition choice, not evidence that the same mapping was available at every historical origin.

## Licensing boundary

- NHSBSA SCMD, dm+d and ODS inputs are described by the platform and NHSBSA as used under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/), with source attribution required.
- The [UK-AWaRe publication](https://www.gov.uk/government/publications/uk-aware-antibiotic-classification/uk-access-watch-reserve-and-other-classification-for-antibiotics-uk-aware-antibiotic-classification) is Crown copyright 2025 and licensed under OGL v3.0 except where otherwise stated.
- OpenPrescribing Hospitals permits academic use of its data or graphs with attribution, asks users to cite the platform paper, and asks online/report users to link back to the site. Its **software code** is MIT-licensed; that MIT licence does not automatically relicense platform data.
- ATC and DDD material is subject to the separate [WHO Collaborating Centre copyright/disclaimer](https://atcddd.fhi.no/copyright_disclaimer/): the Centre requires attribution, prohibits commercial copying/distribution, and prohibits changing or manipulating its material. This package does not contain a standalone ATC/DDD index. Its measure outputs are nevertheless DDD-derived, so no project licence should purport to sublicense ATC/DDD content.

The project-level `LICENSE` applies only to original analysis code under `code/`. Third-party data, captured definitions, mappings, source-code snapshots and derived measure outputs remain governed by their own terms; see `THIRD_PARTY_NOTICE.md`.

## Required attribution

For scholarly use, cite both the underlying dataset and the platform. The platform requests the following citation:

> Fisher L, Wood C, Brown A, Croker R, Black S, Curtis HJ, et al. OpenPrescribing Hospitals: An open access analytics platform for hospital medicines use in England. medRxiv. 2025. doi:10.1101/2025.11.13.25340060.

The platform article is a preprint and must be identified as such. NHSBSA SCMD, UK-AWaRe and the WHO Collaborating Centre should be attributed separately where their data or definitions are used.

