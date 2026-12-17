# Advanced Feature Engineering Report

Generated from existing Module 2 preprocessing outputs and source datasets.

## Safety decisions

- Customer features use only values available at snapshot date.
- Olist delivery target is derived only from actual and estimated delivery dates.
- Olist actual delivery date and carrier handoff date are excluded from input features.
- Demand lag and rolling features use only earlier observations.
- Marketing closed-deal attributes are excluded; only `won_date` is used to derive the target.
- Review sentiment labels are never used as input features.

## Engineered feature groups

- Customer retention: frequency, spending, recency, activity, returns, support, and interaction features.
- Delivery delay: purchase calendar, estimated duration, process timing, item, weight, volume, and interaction features.
- Product demand: 1/7/14-day lags, 7/14-day past-only rolling statistics, and calendar/seasonal features.
- Marketing conversion: source groups, source indicators, source/landing-page interaction, and contact calendar features.
- Review sentiment: improved cleaning, text length, lexical, punctuation, capitalization, and sentiment-word features.

## Verification summary

- **customer_retention:** 30000 rows, 21 verified feature columns, 0 columns with missing values, 0 columns with infinite values.
- **delivery_delay_synthetic:** 40000 rows, 6 verified feature columns, 0 columns with missing values, 0 columns with infinite values.
- **delivery_delay_olist:** 96470 rows, 28 verified feature columns, 4 columns with missing values, 0 columns with infinite values.
- **product_demand:** 107400 rows, 24 verified feature columns, 0 columns with missing values, 0 columns with infinite values.
- **marketing_conversion:** 7999 rows, 23 verified feature columns, 0 columns with missing values, 0 columns with infinite values.
- **review_sentiment_training:** 20000 rows, 13 verified feature columns, 0 columns with missing values, 0 columns with infinite values.
- **review_sentiment_unlabeled:** 2000 rows, 13 verified feature columns, 0 columns with missing values, 0 columns with infinite values.

### Missing-value handling

- Olist delivery has 14 missing purchase-to-approval values and 1,365 missing approval-to-carrier values.
- Olist delivery has 16 missing maximum-weight and average-volume values.
- Missing numerical features remain explicit in the engineered dataset and are handled by the reusable training-fitted median imputer.
- Demand initial-history rows are removed rather than filled with future observations.


## Feature catalog

| Task | Feature | Purpose | Source | Availability | Role |
| --- | --- | --- | --- | --- | --- |
| customer_retention | purchase_frequency_per_month | Orders in the 180-day window divided by six months. | orders_last_180d | snapshot | input |
| customer_retention | purchase_frequency_per_tenure_month | Recent order frequency normalized by customer tenure. | orders_last_180d, tenure_months | snapshot | input |
| customer_retention | total_spending_estimate | Estimated total spending from order count and average order value. | orders_last_180d, avg_order_value | snapshot | input |
| customer_retention | spending_per_tenure_month | Estimated spending normalized by customer tenure. | total_spending_estimate, tenure_months | snapshot | input |
| customer_retention | recency_score | Inverse recency; larger values indicate more recent activity. | days_since_last_order | snapshot | input |
| customer_retention | recency_ratio_180d | Days since purchase relative to the 180-day window. | days_since_last_order | snapshot | input |
| customer_retention | sessions_per_day_30d | Average sessions per day in the 30-day window. | sessions_last_30d | snapshot | input |
| customer_retention | customer_activity_index | Combined recent session and purchase activity. | sessions_last_30d, orders_last_180d | snapshot | input |
| customer_retention | returns_per_order | Returns normalized by recent order count. | returns_last_180d, orders_last_180d | snapshot | input |
| customer_retention | support_tickets_per_order | Support tickets normalized by recent order count. | support_tickets_last_180d, orders_last_180d | snapshot | input |
| customer_retention | discount_x_recency | Interaction between discount share and recency. | discount_order_share, days_since_last_order | snapshot | input |
| customer_retention | recent_orders_per_tenure | Recent order count normalized by tenure in days. | orders_last_180d, tenure_months | snapshot | input |
| delivery_delay_synthetic | estimated_duration_days | Promised delivery duration at dispatch. | promised_delivery_days | pre-dispatch | input |
| delivery_delay_synthetic | estimated_duration_log1p | Log-scaled promised duration. | promised_delivery_days | pre-dispatch | input |
| delivery_delay_synthetic | distance_per_promised_day | Distance normalized by promised duration. | distance_km, promised_delivery_days | pre-dispatch | input |
| delivery_delay_synthetic | weight_per_promised_day | Package weight normalized by promised duration. | package_weight_g, promised_delivery_days | pre-dispatch | input |
| delivery_delay_synthetic | carrier_load_x_distance | Interaction between carrier load and distance. | carrier_load_index, distance_km | pre-dispatch | input |
| delivery_delay_synthetic | rating_x_promised_days | Seller rating multiplied by promised duration. | seller_historical_rating, promised_delivery_days | pre-dispatch | input |
| delivery_delay_olist | purchase_weekday | Calendar weekday of purchase. | order_purchase_timestamp | pre-delivery | input |
| delivery_delay_olist | purchase_month | Calendar month of purchase. | order_purchase_timestamp | pre-delivery | input |
| delivery_delay_olist | purchase_quarter | Calendar quarter of purchase. | order_purchase_timestamp | pre-delivery | input |
| delivery_delay_olist | purchase_week_of_year | ISO week of purchase. | order_purchase_timestamp | pre-delivery | input |
| delivery_delay_olist | purchase_day_of_year | Day of year of purchase. | order_purchase_timestamp | pre-delivery | input |
| delivery_delay_olist | purchase_hour | Hour of purchase. | order_purchase_timestamp | pre-delivery | input |
| delivery_delay_olist | purchase_is_weekend | Indicator for Saturday or Sunday purchase. | order_purchase_timestamp | pre-delivery | input |
| delivery_delay_olist | estimated_duration_days | Estimated duration from purchase to promised delivery. | order_estimated_delivery_date, order_purchase_timestamp | pre-delivery | input |
| delivery_delay_olist | estimated_duration_log1p | Log-scaled estimated delivery duration. | estimated_duration_days | pre-delivery | input |
| delivery_delay_olist | purchase_to_approval_hours | Hours from purchase to order approval. | order_approved_at, order_purchase_timestamp | pre-delivery | input |
| delivery_delay_olist | approval_to_carrier_hours | Hours from approval to carrier handoff. | order_delivered_carrier_date, order_approved_at | pre-delivery | input |
| delivery_delay_olist | purchase_to_approval_missing | Indicator for unavailable purchase-to-approval time. | purchase_to_approval_hours | pre-delivery | input |
| delivery_delay_olist | approval_to_carrier_missing | Indicator for unavailable approval-to-carrier time. | approval_to_carrier_hours | pre-delivery | input |
| delivery_delay_olist | item_count | Number of order items. | olist_order_items_dataset | pre-delivery | input |
| delivery_delay_olist | total_price | Sum of item prices. | price | pre-delivery | input |
| delivery_delay_olist | total_freight | Sum of freight values. | freight_value | pre-delivery | input |
| delivery_delay_olist | average_item_price | Mean item price. | price | pre-delivery | input |
| delivery_delay_olist | average_freight | Mean freight value. | freight_value | pre-delivery | input |
| delivery_delay_olist | distinct_sellers | Number of distinct sellers in the order. | seller_id | pre-delivery | input |
| delivery_delay_olist | distinct_products | Number of distinct products in the order. | product_id | pre-delivery | input |
| delivery_delay_olist | total_weight_g | Sum of product weights. | product_weight_g | pre-delivery | input |
| delivery_delay_olist | maximum_weight_g | Maximum item weight. | product_weight_g | pre-delivery | input |
| delivery_delay_olist | total_volume_cm3 | Sum of item volumes. | product dimensions | pre-delivery | input |
| delivery_delay_olist | average_volume_cm3 | Mean item volume. | product dimensions | pre-delivery | input |
| delivery_delay_olist | distinct_categories | Number of distinct product categories. | product_category_name | pre-delivery | input |
| delivery_delay_olist | total_order_value | Item price plus freight. | total_price, total_freight | pre-delivery | input |
| delivery_delay_olist | estimated_duration_x_item_count | Estimated duration multiplied by item count. | estimated_duration_days, item_count | pre-delivery | input |
| delivery_delay_olist | estimated_duration_x_total_weight | Estimated duration multiplied by total weight. | estimated_duration_days, total_weight_g | pre-delivery | input |
| product_demand | lag_1 | Units sold one day earlier for the same product. | units_sold | past | input |
| product_demand | lag_7 | Units sold seven days earlier for the same product. | units_sold | past | input |
| product_demand | lag_14 | Units sold fourteen days earlier for the same product. | units_sold | past | input |
| product_demand | rolling_7_mean | Mean of the preceding seven product observations. | units_sold | past | input |
| product_demand | rolling_14_mean | Mean of the preceding fourteen product observations. | units_sold | past | input |
| product_demand | rolling_7_std | Standard deviation of the preceding seven observations. | units_sold | past | input |
| product_demand | rolling_14_std | Standard deviation of the preceding fourteen observations. | units_sold | past | input |
| product_demand | rolling_7_min | Minimum of the preceding seven observations. | units_sold | past | input |
| product_demand | rolling_14_max | Maximum of the preceding fourteen observations. | units_sold | past | input |
| product_demand | weekday | Calendar weekday. | date | past | input |
| product_demand | month | Calendar month. | date | past | input |
| product_demand | quarter | Calendar quarter. | date | past | input |
| product_demand | week_of_year | ISO week of year. | date | past | input |
| product_demand | day_of_year | Day of year. | date | past | input |
| product_demand | is_weekend | Indicator for Saturday or Sunday. | date | past | input |
| product_demand | is_month_start | Indicator for the first calendar day. | date | past | input |
| product_demand | is_month_end | Indicator for the final calendar day. | date | past | input |
| product_demand | season | Meteorological season. | date | past | input |
| product_demand | weekday_sin | Sine encoding of weekday. | weekday | past | input |
| product_demand | weekday_cos | Cosine encoding of weekday. | weekday | past | input |
| product_demand | month_sin | Sine encoding of month. | month | past | input |
| product_demand | month_cos | Cosine encoding of month. | month | past | input |
| product_demand | promotion_flag | Existing promotion indicator. | promotion_flag | past | input |
| product_demand | product_id | Product identifier used as a categorical feature. | product_id | past | input |
| marketing_conversion | origin | Original first-contact source. | origin | first contact | input |
| marketing_conversion | landing_page_id | Landing page identifier from the MQL record. | landing_page_id | first contact | input |
| marketing_conversion | lead_source_group | Normalized lead source group. | origin | first contact | input |
| marketing_conversion | lead_source_is_paid | Indicator for paid lead source. | origin | first contact | input |
| marketing_conversion | lead_source_is_organic | Indicator for organic lead source. | origin | first contact | input |
| marketing_conversion | lead_source_is_social | Indicator for social lead source. | origin | first contact | input |
| marketing_conversion | lead_source_is_direct | Indicator for direct lead source. | origin | first contact | input |
| marketing_conversion | lead_source_is_referral | Indicator for referral lead source. | origin | first contact | input |
| marketing_conversion | lead_source_is_email | Indicator for email lead source. | origin | first contact | input |
| marketing_conversion | lead_source_is_unknown | Indicator for unknown lead source. | origin | first contact | input |
| marketing_conversion | origin_landing_page_interaction | Interaction between source and landing page. | origin, landing_page_id | first contact | input |
| marketing_conversion | contact_weekday | Calendar weekday of first contact. | first_contact_date | first contact | input |
| marketing_conversion | contact_month | Calendar month of first contact. | first_contact_date | first contact | input |
| marketing_conversion | contact_quarter | Calendar quarter of first contact. | first_contact_date | first contact | input |
| marketing_conversion | contact_week_of_year | ISO week of first contact. | first_contact_date | first contact | input |
| marketing_conversion | contact_day_of_year | Day of year of first contact. | first_contact_date | first contact | input |
| marketing_conversion | contact_is_weekend | Indicator for weekend first contact. | first_contact_date | first contact | input |
| marketing_conversion | contact_is_month_start | Indicator for first-contact month start. | first_contact_date | first contact | input |
| marketing_conversion | contact_is_month_end | Indicator for first-contact month end. | first_contact_date | first contact | input |
| marketing_conversion | contact_weekday_sin | Sine encoding of contact weekday. | contact_weekday | first contact | input |
| marketing_conversion | contact_weekday_cos | Cosine encoding of contact weekday. | contact_weekday | first contact | input |
| marketing_conversion | contact_month_sin | Sine encoding of contact month. | contact_month | first contact | input |
| marketing_conversion | contact_month_cos | Cosine encoding of contact month. | contact_month | first contact | input |
| review_sentiment | review_text_cleaned | Normalized review text used for TF-IDF. | review_text | review time | input |
| review_sentiment | text_length_chars | Number of cleaned characters. | review_text | review time | input |
| review_sentiment | text_length_words | Number of cleaned words. | review_text | review time | input |
| review_sentiment | unique_word_count | Number of distinct cleaned words. | review_text | review time | input |
| review_sentiment | avg_word_length | Mean character length of cleaned words. | review_text | review time | input |
| review_sentiment | sentence_count | Count of punctuation-delimited sentences. | review_text | review time | input |
| review_sentiment | exclamation_count | Count of exclamation marks. | review_text | review time | input |
| review_sentiment | question_count | Count of question marks. | review_text | review time | input |
| review_sentiment | uppercase_ratio | Share of alphabetic characters that are uppercase. | review_text | review time | input |
| review_sentiment | negation_word_count | Count of negation words. | review_text | review time | input |
| review_sentiment | positive_word_count | Count of fixed positive sentiment words. | review_text | review time | input |
| review_sentiment | negative_word_count | Count of fixed negative sentiment words. | review_text | review time | input |
| review_sentiment | sentiment_word_ratio | Positive and negative lexicon words divided by word count. | positive_word_count, negative_word_count | review time | input |
| marketing_conversion | converted_to_closed_deal | Target: closed deal at or after first contact. | won_date, first_contact_date | target | target |

## Notes

- The synthetic delivery table has no purchase timestamps, so purchase-date extraction is performed on the Olist delivery dataset.
- The Olist delivery target is `late_delivery`; actual delivery date is not retained as an input.
- Business segment is unavailable in the MQL table and is intentionally excluded because closed-deal attributes are post-conversion.
- Initial demand rows are removed because their required 14-day history is unavailable.
