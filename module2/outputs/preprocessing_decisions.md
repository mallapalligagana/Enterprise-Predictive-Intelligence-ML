# Module 2 Preprocessing Decisions

All transformations are fitted on training data only.

## General decisions

- Numerical missing values: training-data median.
- Categorical missing values: training-data most-frequent value.
- Selected skewed features: train-data 1st/99th percentile clipping.
- Numerical scaling: RobustScaler fitted on training data.
- Categorical encoding: one-hot encoding with unknown categories ignored.
- Random splits use `random_state=42` and target stratification.
- Time-series and funnel splits are chronological by unique dates.

## Task decisions

### customer_retention

- Split: stratified random split; all rows share one snapshot date
- Target: `no_purchase_next_90d`
- Features: tenure_months, orders_last_180d, avg_order_value, days_since_last_order, discount_order_share, returns_last_180d, support_tickets_last_180d, sessions_last_30d, marketing_email_opt_in
- Excluded: customer_id, snapshot_date, no_purchase_next_90d

### delivery_delay

- Split: stratified random split; no timestamp available
- Target: `late_delivery`
- Features: distance_km, package_weight_g, seller_historical_rating, carrier_load_index, order_weekday, promised_delivery_days, weather_at_dispatch, region
- Excluded: delivery_id, actual_delivery_days, delay_days, late_delivery

### product_demand

- Split: chronological split by unique date
- Target: `units_sold`
- Features: date_year, date_month, date_day, date_day_of_week, date_week_of_year, date_day_of_year, date_is_month_end, date_is_month_start, promotion_flag, product_id
- Excluded: date, day_of_week, month, units_sold

### review_sentiment

- Split: stratified random split
- Target: `sentiment_label`
- Features: review_text
- Excluded: review_id, language, source_type, sentiment_label

### marketing_conversion

- Split: chronological split by first-contact date
- Target: `converted_to_closed_deal`
- Features: contact_year, contact_month, contact_day, contact_day_of_week, contact_week_of_year, contact_day_of_year, contact_is_month_end, contact_is_month_start, landing_page_id, origin
- Excluded: mql_id, first_contact_date, won_date, seller_id, sdr_id, sr_id, business_segment, lead_type, lead_behaviour_profile, has_company, has_gtin, average_stock, business_type, declared_product_catalog_size, declared_monthly_revenue, converted_to_closed_deal

## Marketing conversion target

The target is `converted_to_closed_deal`: 1 when an MQL has a closed-deal record and `won_date` is on/after `first_contact_date`; otherwise 0.

Closed-deal attributes are excluded because they are observed after conversion and would leak the target. One row with `won_date` before `first_contact_date` is excluded as temporally inconsistent.
