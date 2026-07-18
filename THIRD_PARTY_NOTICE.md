# Third-party materials and licence boundaries

This file records third-party materials used by the study. It is a provenance notice, not legal advice and not a replacement for the underlying terms.

## 1. NHSBSA Secondary Care Medicines Data

- Source: [Provisional Secondary Care Medicines Data with indicative price](https://opendata.nhsbsa.net/dataset/secondary-care-medicines-data-indicative-price)
- Publisher: NHS Business Services Authority on behalf of NHS England
- Content used: public Trust-level processed pharmacy stock-control data, indirectly through OpenPrescribing Hospitals measure outputs
- Licence: [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/)
- Required practice: attribute NHSBSA, include or link to the OGL, indicate material changes where applicable, do not imply official endorsement, and do not present stock-control issues as patient prescriptions, administrations or net procurement cost.

Suggested acknowledgement:

> Contains public sector information from NHS Business Services Authority Secondary Care Medicines Data, licensed under the Open Government Licence v3.0.

## 2. dm+d and Organisation Data Service metadata

OpenPrescribing Hospitals states that dm+d product information and Organisation Data Service information are used under OGL v3.0. This project uses their derived product and organisation mappings through the measure outputs and current organisation metadata. Attribution should be retained; the project code licence does not relicense these data.

## 3. UK-AWaRe classification

- Source: [UK Access, Watch, Reserve, and Other classification for antibiotics](https://www.gov.uk/government/publications/uk-aware-antibiotic-classification/uk-access-watch-reserve-and-other-classification-for-antibiotics-uk-aware-antibiotic-classification)
- Publisher: UK Health Security Agency
- Copyright: Crown copyright 2025
- Licence: OGL v3.0 except where otherwise stated; third-party material may require separate permission

The project uses the current UK-AWaRe mapping through the captured OpenPrescribing definition and query. It must not imply that this mapping was historically available throughout 2019–2026.

## 4. ATC/DDD material

- Maintainer: WHO Collaborating Centre for Drug Statistics Methodology, Norwegian Institute of Public Health
- Terms: [Copyright/Disclaimer](https://atcddd.fhi.no/copyright_disclaimer/)

The Centre's terms require a reference to the Centre when all or part of its material is used, prohibit copying/distribution for commercial purposes, and prohibit changing or manipulating its material. The Centre also disclaims legal responsibility for accuracy, completeness and interpretation.

This package does **not** contain a standalone ATC/DDD index or purport to grant any licence to it. The OpenPrescribing measure values are nevertheless DDD-derived. Public redistribution must preserve attribution and these restrictions; commercial reuse or redistribution of underlying ATC/DDD material requires separate rights review.

Suggested acknowledgement:

> ATC classification and DDD information are maintained by the WHO Collaborating Centre for Drug Statistics Methodology, Oslo, Norway.

## 5. OpenPrescribing Hospitals platform and code

- Platform: [OpenPrescribing Hospitals](https://hospitals.openprescribing.net/)
- About/licensing statement: [About OpenPrescribing Hospitals](https://hospitals.openprescribing.net/about/)
- Source repository: [bennettoxford/openprescribing-hospitals](https://github.com/bennettoxford/openprescribing-hospitals)
- Source commit audited: `9915dcd4dceaa5098eebee8c2072221a6f497cd7`
- Software licence: MIT; copyright notice held by the University of Oxford

The platform welcomes academic use of its data or graphs with attribution, asks academic users to cite its platform paper, and asks users of online/report materials to link back to the site. The platform's MIT licence applies to its software code; it does not by itself relicense SCMD, UK-AWaRe, ATC/DDD or the platform's derived data outputs.

Requested citation:

> Fisher L, Wood C, Brown A, Croker R, Black S, Curtis HJ, et al. OpenPrescribing Hospitals: An open access analytics platform for hospital medicines use in England. medRxiv. 2025. doi:10.1101/2025.11.13.25340060.

The source is a preprint and must be labelled as such.

## 6. Files excluded from this public software release

The following third-party or third-party-derived materials were used in the local analysis but are **not distributed in this public software release** and are **excluded** from the project `LICENSE`:

- `data/raw/*`
- `evidence/aware_antibiotics_definition.yaml`
- `evidence/aware_antibiotics_vmps.sql`
- `evidence/abx_iv_definition.yaml`
- tables, figures and processed outputs to the extent they reproduce or derive from the above materials

No user of this package should infer that the project authors own or can sublicense these materials. The repository provides source URLs, acquisition records and SHA-256 identities so authorised users can compare locally obtained inputs. Re-hosting the excluded assets requires a separate source-specific rights assessment.
