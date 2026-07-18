# Public-source acquisition record

> Record created: 17 July 2026 (Asia/Shanghai)  
> Acquisition class: public, organisation-level aggregate data  
> Privacy status: no patient-level, department-level or local-hospital confidential data

## What was acquired

The study uses two published OpenPrescribing Hospitals measures:

- `aware_antibiotics`: percentage of classified antibiotic DDDs in the UK-AWaRe Watch or Reserve groups;
- `abx_iv`: percentage of oral-plus-intravenous antibiotic DDDs supplied intravenously.

The source pages are HTML measure pages, not stable versioned data-release endpoints. At the captured source commit, `MeasureItemView` serialises organisation-month measure values into the page's `orgdata` payload and the `measure_item.html` template embeds that JSON in `<measure-component orgdata="...">`. The site's **Download Chart Data** control uses the chart export function to create the wide CSV representation.

## Per-file audit

| Local file | Local time proxy (UTC+08:00) | Bytes | Shape / coverage | SHA-256 | Acquisition route and role |
|---|---:|---:|---|---|---|
| `data/raw/aware_watch_reserve_percentage_by_trust_month.csv` | 2026-07-17 00:24:47 | 313,994 | 88 months × 191 available Trust series; Jan 2019–Apr 2026 | `3f46bc5ddcc7bb466d1898fd2f1ea66be9306139e9df41449349d1e3c0919ba6` | Wide file consistent with the AWaRe page's **Download Chart Data** export. Retained as the pre-filter/full-platform cross-check; not read by the modelling pipeline. The exact click log was not retained. |
| `data/raw/aware_watch_reserve_percentage_acute_trust_month.csv` | 2026-07-17 00:26:36 | 220,009 | 88 months × 133 acute Trust series | `413a25999adb37136de448b74f58aa200ad7922211caa4757fdaa9ee2ad33e2b` | Wide file consistent with chart export; content audit establishes the acute-Trust filter. Used by the data audit and as an independent numeric cross-check. The exact click/filter log was not retained. |
| `data/raw/iv_antibiotic_percentage_acute_trust_month.csv` | 2026-07-17 00:27:30 | 224,155 | 88 months × 133 acute Trust series | `bd4262cd592f77f5eb449248c85f454d9b193158dba11d31ed895cfdced3e0b3` | Wide file consistent with chart export; content audit establishes the acute-Trust filter. Used by the data audit and as an independent numeric cross-check. The exact click/filter log was not retained. |
| `data/raw/aware_measure_orgdata.json` | birth 00:34:30; last write 00:35:19 | 2,156,088 | 193 current organisations in metadata, 191 available; 16,808 records; 88 months | `2fcf4ba3cb3714793fb01874fd47a254cbb299e43a7fdfeee575c63c60853aa6` | JSON extracted from the AWaRe page's embedded `orgdata`; authoritative panel source. |
| `data/raw/iv_measure_orgdata.json` | 2026-07-17 00:38:02 | 2,111,846 | 193 current organisations in metadata, 191 available; 16,808 records; 88 months | `2f8ece8ef858bdaaa8852003f252f91b2502dd1e9f96f8221b28068aff9f5010` | JSON extracted from the IV page's embedded `orgdata`; authoritative panel source. |
| `evidence/aware_antibiotics_definition.yaml` | 2026-07-17 00:31:25 | 4,872 | Captured measure definition | `e171ad8d78f03a39a4d37296e535e6fbe8b03684beda831ef18b26d47f92842e` | Byte-identical copy from the pinned source repository commit. |
| `evidence/aware_antibiotics_vmps.sql` | 2026-07-17 00:31:29 | 965 | AWaRe product-classification query | `4dca6490a04582e862129a48b9f456794ad685dc9ecdb304a29499ebd87d1e28` | Byte-identical copy from the pinned source repository commit. |
| `evidence/abx_iv_definition.yaml` | 2026-07-17 00:31:34 | 2,868 | Captured measure definition | `57af1fa5fa488a70b6948cf2456c4eb6eed86c019ac3ef685fead6c11bd75baf` | Byte-identical copy from the pinned source repository commit. |

The CSV files are uncompressed UTF-8 with a BOM and a `DateTime` first column. The JSON files are uncompressed single-line UTF-8 JSON. The JSON record schema is `organisation -> data[] -> {month, quantity, numerator, denominator}`, supplemented by ODS code, current Trust-type, region and ICB lookup objects.

## Source-code and definition capture

Repository: <https://github.com/bennettoxford/openprescribing-hospitals>  
Pinned commit: `9915dcd4dceaa5098eebee8c2072221a6f497cd7`  
Commit time: `2026-07-16T10:48:37+01:00`  
Tree: `4cb9c5c514ae0d04bcc7a6f469915b7c843bde9d`  
Clone state: shallow clone; local `HEAD` and local `origin/main` both resolved to the pinned commit at audit time.  
Upstream licence file SHA-256: `e958b4d9eb0bcdeec862239008c3c8c281619fd0dd683b24e8c60f1aa1d0582c` (MIT licence, University of Oxford copyright notice).

## Acquisition gaps that cannot be reconstructed

The original browser request log was not preserved. Consequently, the following are **unknown**, not assumed:

- exact browser version and click sequence;
- HTTP request headers and cookies;
- HTTP response ETag and Last-Modified values;
- server-side cache identifier or database build identifier;
- an exact platform release/version identifier separate from the source-code commit;
- a command that reproduces the original page extraction byte-for-byte.

An audit-time `curl -I` re-fetch of both measure pages returned HTTP 403 because of edge protection. This does not invalidate the frozen files, whose identity is fixed by checksum, but it prevents retrospective recovery of response headers. Future acquisitions should retain a HAR or scripted response-header log alongside the raw payload.

## Vintage interpretation

This is one 17 July 2026 platform snapshot covering January 2019 through April 2026. It mixes finalised and provisional/updatable historical source periods as presented by the platform. It is not a collection of 88 historical release vintages. Any fresh download may differ because SCMD submissions, organisational mappings, DDD data or measure logic can be revised.

## Checksum-manifest action

The first manifest inspected during this audit covered the two JSON files, both acute CSV files and all three captured definition/query files, but omitted `data/raw/aware_watch_reserve_percentage_by_trust_month.csv`. Because that file is retained as a provenance asset, the following entry was supplied to the main workflow and added there:

```text
3f46bc5ddcc7bb466d1898fd2f1ea66be9306139e9df41449349d1e3c0919ba6  data/raw/aware_watch_reserve_percentage_by_trust_month.csv
```

The resulting eight-entry manifest was verified from the package root with `shasum -a 256 -c evidence/source_file_checksums.sha256`; all eight entries passed on 17 July 2026.
