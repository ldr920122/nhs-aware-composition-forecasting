# Data access and non-redistribution notice

No Trust–month observations are distributed in this code release.

## Public sources used by the study

- NHSBSA Secondary Care Medicines Data: <https://opendata.nhsbsa.net/dataset/secondary-care-medicines-data-indicative-price>
- OpenPrescribing Hospitals AWaRe measure: <https://hospitals.openprescribing.net/measures/aware_antibiotics/>
- OpenPrescribing Hospitals intravenous-antibiotic measure: <https://hospitals.openprescribing.net/measures/abx_iv/>
- Audited OpenPrescribing Hospitals code commit: <https://github.com/bennettoxford/openprescribing-hospitals/tree/9915dcd4dceaa5098eebee8c2072221a6f497cd7>

The study captured a single revised platform snapshot on 17 July 2026. OpenPrescribing Hospitals describes SCMD as provisional and subject to backtracking. A later download may therefore differ from the analysed bytes.

## Files expected by the analysis

Place the following source exports under `data/raw/`:

- `aware_measure_orgdata.json`
- `iv_measure_orgdata.json`
- `aware_watch_reserve_percentage_by_trust_month.csv`
- `aware_watch_reserve_percentage_acute_trust_month.csv`
- `iv_antibiotic_percentage_acute_trust_month.csv`

The JSON files are the organisation-month `orgdata` payloads embedded in the two public measure pages. The CSV files correspond to the chart-data exports described in the platform FAQ. The original acquisition did not retain a HAR file, ETag, Last-Modified header or stable public API endpoint; this release therefore does not claim one-command acquisition of the exact historical snapshot.

Run `code/00_fetch_upstream_definitions.sh` to download the following fixed files into `evidence/` from the audited upstream commit:

- `aware_antibiotics_definition.yaml`
- `abx_iv_definition.yaml`
- `aware_antibiotics_vmps.sql`

Then run:

```bash
shasum -a 256 -c manifests/source_file_checksums.sha256
```

All eight checks must return `OK` before reproducing the locked results. A hash mismatch means the input is a different data or definition version and must be analysed as a new snapshot, not silently substituted.

## Data rights

The source chain combines materials with different terms. NHSBSA SCMD, ODS and UK-AWaRe include Open Government Licence material; OpenPrescribing Hospitals welcomes attributed academic use; WHO ATC/DDD material has separate conditions. The authors do not claim ownership of, or grant a new licence to, the excluded source or derived Trust–month files. See `THIRD_PARTY_NOTICE.md`.
