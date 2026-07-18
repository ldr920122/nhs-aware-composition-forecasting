# Data dictionary

| Variable | Type | Definition |
|---|---|---|
| trust_code | string | ODS code; primary organisation identifier |
| trust_name | string | Current platform Trust name |
| trust_type | string | OpenPrescribing Hospitals Trust type |
| region | string | NHS region |
| icb | string | Integrated Care Board |
| month | date | Calendar month represented by the stock-control issue data |
| aware_pct_raw | float | Displayed Watch+Reserve DDD percentage; unmodified |
| aware_numerator_ddd | float | Watch+Reserve DDDs |
| aware_denominator_ddd | float | Access+Watch+Reserve DDDs |
| aware_valid | boolean | Passes frozen numerator/denominator validity rule |
| aware_pct | float | Analysis value; missing when aware_valid is false |
| iv_pct_raw | float | Displayed IV-antibiotic DDD percentage; unmodified |
| iv_numerator_ddd | float | IV antibiotic DDDs |
| iv_denominator_ddd | float | Oral plus IV antibiotic DDDs |
| iv_valid | boolean | Passes frozen numerator/denominator validity rule |
| iv_pct | float | Analysis value; missing when iv_valid is false |
| joint_valid | boolean | Both primary and secondary measures valid |
