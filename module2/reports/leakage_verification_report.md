# Leakage Verification Report

The listed model input columns are checked against excluded identifiers, targets, post-outcome fields, and temporal proxies.

| task | target | target_excluded_from_inputs | future_outcome_fields_excluded | existing_split_preserved | chronology_status | prediction_as_of | forbidden_columns_present_in_source | forbidden_columns_in_model_inputs | customer_snapshot_limitation | leakage_notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| customer_retention | no_purchase_next_90d | True | True | True | not applicable; existing stratified split retained | snapshot_date | customer_id, no_purchase_next_90d, snapshot_date |  | all rows share 2024-01-01; chronological validation unavailable | snapshot_date and customer identifier are excluded |
| delivery_delay | late_delivery | True | True | True | not applicable; existing stratified split retained | dispatch for synthetic data; carrier handoff for Olist approval-to-carrier duration feature | actual_delivery_days, delay_days, delivery_id, late_delivery |  |  | actual customer-delivery timestamp is target-only; the carrier handoff timestamp is used only for elapsed-time features and defines the Olist scoring cutoff |
| product_demand | units_sold | True | True | True | strict chronological split | each product-date forecast origin | units_sold |  |  | lags and rolling windows are shifted to use past values only |
| marketing_conversion | converted_to_closed_deal | True | True | True | strict chronological split | first_contact_date | conversion_target_available, converted_to_closed_deal, mql_id, won_date |  |  | conversion_target_available is a target proxy and is excluded; closed-deal attributes are not inputs; zeros may be right-censored |
| review_sentiment | sentiment_label | True | True | True | not applicable; existing stratified split retained | review text observation | review_id, sentiment_label |  |  | review labels are excluded; text and derived text statistics only |

Marketing conversion zeros are based on absence of a linked closed deal in the supplied export and may include right-censored leads; establish a fixed follow-up window before model training.
