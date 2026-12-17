# Module 2: Dataset Exploration Report

Generated from **17 CSV datasets** under the project root.
No source datasets were modified.

## Executive summary

- Four supplementary datasets have explicit supervised targets: delivery delay, review sentiment, daily demand, and customer retention.
- The model-monitoring sample is not a supervised training table: it has no explicit target or drift label.
- The Olist datasets provide rich relational context for joins, but the supplementary task tables are already feature-engineered and can support baseline modelling.
- The most important leakage risks are `actual_delivery_days`/`delay_days` for delivery delay and future information in the 90-day retention label.
- The demand table supports chronological splitting. The retention table has only one snapshot date, so it cannot support chronological holdout validation as currently structured.

## Dataset inventory

| dataset | relative_path | purpose | rows | columns | full_duplicate_records | key_duplicate_records | key_columns_checked | missing_cells | missing_percent | first_date | last_date |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| olist_customers_dataset.csv | archive (3)/olist_customers_dataset.csv | Customer identifiers and customer location. | 99441 | 5 | 0 | 0 | customer_id | 0 | 0.0 |  |  |
| olist_geolocation_dataset.csv | archive (3)/olist_geolocation_dataset.csv | ZIP-prefix latitude/longitude and location names. | 1000163 | 5 | 261831 | 411716 | geolocation_zip_code_prefix, geolocation_lat, geolocation_lng | 0 | 0.0 |  |  |
| olist_order_items_dataset.csv | archive (3)/olist_order_items_dataset.csv | Order-item product, seller, price, and freight details. | 112650 | 7 | 0 | 0 | order_id, order_item_id | 0 | 0.0 | 2016-09-19 00:15:34 | 2020-04-09 22:35:08 |
| olist_order_payments_dataset.csv | archive (3)/olist_order_payments_dataset.csv | Order payment method, installments, and values. | 103886 | 5 | 0 | 0 | order_id, payment_sequential | 0 | 0.0 |  |  |
| olist_order_reviews_dataset.csv | archive (3)/olist_order_reviews_dataset.csv | Order review scores and optional review text. | 99224 | 7 | 0 | 1603 | review_id | 145903 | 21.0063 | 2016-10-02 00:00:00 | 2018-10-29 12:27:35 |
| olist_orders_dataset.csv | archive (3)/olist_orders_dataset.csv | Order lifecycle timestamps and order status. | 99441 | 8 | 0 | 0 | order_id | 4908 | 0.6169 | 2016-09-04 21:15:19 | 2018-11-12 00:00:00 |
| olist_products_dataset.csv | archive (3)/olist_products_dataset.csv | Product attributes, category, dimensions, and weight. | 32951 | 9 | 0 | 0 | product_id | 2448 | 0.8255 |  |  |
| olist_sellers_dataset.csv | archive (3)/olist_sellers_dataset.csv | Seller identifiers and seller location. | 3095 | 4 | 0 | 0 | seller_id | 0 | 0.0 |  |  |
| product_category_name_translation.csv | archive (3)/product_category_name_translation.csv | Portuguese-to-English product category mapping. | 71 | 2 | 0 | 0 | product_category_name | 0 | 0.0 |  |  |
| olist_closed_deals_dataset.csv | archive (4)/olist_closed_deals_dataset.csv | Won-deal seller and sales qualification attributes. | 842 | 14 | 0 | 0 | mql_id | 3300 | 27.9946 | 2017-12-05 02:00:00 | 2018-11-14 18:04:19 |
| olist_marketing_qualified_leads_dataset.csv | archive (4)/olist_marketing_qualified_leads_dataset.csv | Marketing-qualified lead acquisition details. | 8000 | 4 | 0 | 0 | mql_id | 60 | 0.1875 | 2017-06-14 00:00:00 | 2018-05-31 00:00:00 |
| customer_retention_features.csv | customer_retention_features.csv | Customer snapshot features and 90-day purchase label. | 30000 | 12 | 0 | 0 | customer_id, snapshot_date | 0 | 0.0 | 2024-01-01 00:00:00 | 2024-01-01 00:00:00 |
| daily_product_demand.csv | daily_product_demand.csv | Daily synthetic product demand observations. | 109500 | 6 | 0 | 0 | product_id, date | 0 | 0.0 | 2023-01-01 00:00:00 | 2024-12-30 00:00:00 |
| delivery_delay_training.csv | delivery_delay_training.csv | Synthetic delivery-delay baseline training data. | 40000 | 12 | 0 | 0 | delivery_id | 0 | 0.0 |  |  |
| model_monitoring_drift_sample.csv | model_monitoring_drift_sample.csv | Monthly feature-summary monitoring observations. | 80 | 4 | 0 | 0 | monitoring_month, feature_name | 0 | 0.0 | 2024-01-01 00:00:00 | 2024-08-01 00:00:00 |
| review_sentiment_training.csv | review_sentiment_training.csv | Labeled synthetic review sentiment examples. | 20000 | 5 | 0 | 0 | review_id | 0 | 0.0 |  |  |
| review_sentiment_unlabeled.csv | review_sentiment_unlabeled.csv | Unlabeled synthetic review text for inference. | 2000 | 4 | 0 | 0 | review_id | 0 | 0.0 |  |  |

## Five prediction-task target assessment

| Prediction task | Dataset | Target | Target type | Evidence |
| --- | --- | --- | --- | --- |
| Delivery delay | delivery_delay_training.csv | late_delivery | binary classification | The column is a 0/1 label; delay_days is an outcome-derived companion. |
| Review sentiment | review_sentiment_training.csv | sentiment_label | multiclass classification | The labeled training table contains sentiment_label; review_sentiment_unlabeled.csv has no label. |
| Daily product demand | daily_product_demand.csv | units_sold | daily regression / forecasting | units_sold is the only outcome-like numeric column. |
| Customer retention | customer_retention_features.csv | no_purchase_next_90d | binary classification | The column is a 0/1 target for no purchase in the next 90 days. |
| Model monitoring / drift | model_monitoring_drift_sample.csv | None explicit | monitoring, not supervised prediction | The table contains monitoring_month, feature_name, mean_value, and sample_count; there is no drift label or prediction target. |

### Target distributions

| task | dataset | target | target_value | count | percent |
| --- | --- | --- | --- | --- | --- |
| Customer retention | customer_retention_features.csv | no_purchase_next_90d | 0 | 19562 | 65.2067 |
| Customer retention | customer_retention_features.csv | no_purchase_next_90d | 1 | 10438 | 34.7933 |
| Delivery delay | delivery_delay_training.csv | late_delivery | 1 | 23717 | 59.2925 |
| Delivery delay | delivery_delay_training.csv | late_delivery | 0 | 16283 | 40.7075 |
| Review sentiment | review_sentiment_training.csv | sentiment_label | positive | 11555 | 57.775 |
| Review sentiment | review_sentiment_training.csv | sentiment_label | negative | 5008 | 25.04 |
| Review sentiment | review_sentiment_training.csv | sentiment_label | neutral | 3437 | 17.185 |

Demand target statistics:

| task | target | minimum | maximum | mean | median | standard_deviation |
| --- | --- | --- | --- | --- | --- | --- |
| Daily product demand | units_sold | 0 | 109 | 18.6514 | 16.0 | 12.3589 |

The full per-value distribution, including all demand values, is in `target_summary.csv`.

## Feature sufficiency

| Task | Dataset | Rows | Columns | Assessment |
| --- | --- | --- | --- | --- |
| Delivery delay | delivery_delay_training.csv | 40000 | 12 | Sufficient for a baseline: distance, weight, seller rating, carrier load, weekday, weather, region, and promised duration. |
| Review sentiment | review_sentiment_training.csv | 20000 | 5 | Sufficient for a text baseline from review_text; language and source_type are ancillary metadata. |
| Daily product demand | daily_product_demand.csv | 109500 | 6 | Sufficient for a simple baseline: product, date, weekday, month, and promotion flag. It lacks price, inventory, and external demand drivers. |
| Customer retention | customer_retention_features.csv | 30000 | 12 | Sufficient for a baseline: tenure, recent orders, value, recency, discounts, returns, support, sessions, and email opt-in. |
| Model monitoring / drift | model_monitoring_drift_sample.csv | 80 | 4 | Not sufficient for supervised modelling. It can support descriptive drift monitoring only if a reference distribution or explicit drift label is added. |

## Leakage and temporal-risk assessment

### Delivery delay

- **Target:** `late_delivery` (binary classification)
- **Target leakage:** actual_delivery_days and delay_days directly encode the outcome and must not be used to predict late_delivery.
- **Temporal leakage:** No timestamps exist. Actual delivery duration is post-outcome; use only pre-dispatch features and a time-aware validation split where timestamps become available.

### Review sentiment

- **Target:** `sentiment_label` (multiclass classification)
- **Target leakage:** No separate feature directly repeats the label. Sentiment words in review_text are the intended signal.
- **Temporal leakage:** No review timestamp exists, so chronology cannot be enforced. Avoid random splitting only if future review data is expected; otherwise use a document-level split.

### Daily product demand

- **Target:** `units_sold` (daily regression / forecasting)
- **Target leakage:** No obvious target leakage. day_of_week and month are date-derived features, not outcomes.
- **Temporal leakage:** Use chronological train/validation/test splits by date. Random splits would allow future observations to influence training.

### Customer retention

- **Target:** `no_purchase_next_90d` (binary classification)
- **Target leakage:** No obvious direct target copy. Verify that all feature aggregates are strictly as of snapshot_date.
- **Temporal leakage:** The label is future-looking. Split chronologically by snapshot_date and prevent customer overlap across splits where possible.

### Model monitoring / drift

- **Target:** `None explicit` (monitoring, not supervised prediction)
- **Target leakage:** Not applicable until a target is defined. mean_value is an observed summary metric, not a label.
- **Temporal leakage:** monitoring_month is temporal, but there is no reference period or label. Define baseline/reference windows before drift analysis.

## Column schemas and data types

| dataset | column | dtype | missing_count | missing_percent | unique_count |
| --- | --- | --- | --- | --- | --- |
| olist_customers_dataset.csv | customer_id | object | 0 | 0.0 | 99441 |
| olist_customers_dataset.csv | customer_unique_id | object | 0 | 0.0 | 96096 |
| olist_customers_dataset.csv | customer_zip_code_prefix | int64 | 0 | 0.0 | 14994 |
| olist_customers_dataset.csv | customer_city | object | 0 | 0.0 | 4119 |
| olist_customers_dataset.csv | customer_state | object | 0 | 0.0 | 27 |
| olist_geolocation_dataset.csv | geolocation_zip_code_prefix | int64 | 0 | 0.0 | 19015 |
| olist_geolocation_dataset.csv | geolocation_lat | float64 | 0 | 0.0 | 717360 |
| olist_geolocation_dataset.csv | geolocation_lng | float64 | 0 | 0.0 | 717613 |
| olist_geolocation_dataset.csv | geolocation_city | object | 0 | 0.0 | 8011 |
| olist_geolocation_dataset.csv | geolocation_state | object | 0 | 0.0 | 27 |
| olist_order_items_dataset.csv | order_id | object | 0 | 0.0 | 98666 |
| olist_order_items_dataset.csv | order_item_id | int64 | 0 | 0.0 | 21 |
| olist_order_items_dataset.csv | product_id | object | 0 | 0.0 | 32951 |
| olist_order_items_dataset.csv | seller_id | object | 0 | 0.0 | 3095 |
| olist_order_items_dataset.csv | shipping_limit_date | object | 0 | 0.0 | 93318 |
| olist_order_items_dataset.csv | price | float64 | 0 | 0.0 | 5968 |
| olist_order_items_dataset.csv | freight_value | float64 | 0 | 0.0 | 6999 |
| olist_order_payments_dataset.csv | order_id | object | 0 | 0.0 | 99440 |
| olist_order_payments_dataset.csv | payment_sequential | int64 | 0 | 0.0 | 29 |
| olist_order_payments_dataset.csv | payment_type | object | 0 | 0.0 | 5 |
| olist_order_payments_dataset.csv | payment_installments | int64 | 0 | 0.0 | 24 |
| olist_order_payments_dataset.csv | payment_value | float64 | 0 | 0.0 | 29077 |
| olist_order_reviews_dataset.csv | review_id | object | 0 | 0.0 | 98410 |
| olist_order_reviews_dataset.csv | order_id | object | 0 | 0.0 | 98673 |
| olist_order_reviews_dataset.csv | review_score | int64 | 0 | 0.0 | 5 |
| olist_order_reviews_dataset.csv | review_comment_title | object | 87656 | 88.3415 | 4527 |
| olist_order_reviews_dataset.csv | review_comment_message | object | 58247 | 58.7025 | 36159 |
| olist_order_reviews_dataset.csv | review_creation_date | object | 0 | 0.0 | 636 |
| olist_order_reviews_dataset.csv | review_answer_timestamp | object | 0 | 0.0 | 98248 |
| olist_orders_dataset.csv | order_id | object | 0 | 0.0 | 99441 |
| olist_orders_dataset.csv | customer_id | object | 0 | 0.0 | 99441 |
| olist_orders_dataset.csv | order_status | object | 0 | 0.0 | 8 |
| olist_orders_dataset.csv | order_purchase_timestamp | object | 0 | 0.0 | 98875 |
| olist_orders_dataset.csv | order_approved_at | object | 160 | 0.1609 | 90733 |
| olist_orders_dataset.csv | order_delivered_carrier_date | object | 1783 | 1.793 | 81018 |
| olist_orders_dataset.csv | order_delivered_customer_date | object | 2965 | 2.9817 | 95664 |
| olist_orders_dataset.csv | order_estimated_delivery_date | object | 0 | 0.0 | 459 |
| olist_products_dataset.csv | product_id | object | 0 | 0.0 | 32951 |
| olist_products_dataset.csv | product_category_name | object | 610 | 1.8512 | 73 |
| olist_products_dataset.csv | product_name_lenght | float64 | 610 | 1.8512 | 66 |
| olist_products_dataset.csv | product_description_lenght | float64 | 610 | 1.8512 | 2960 |
| olist_products_dataset.csv | product_photos_qty | float64 | 610 | 1.8512 | 19 |
| olist_products_dataset.csv | product_weight_g | float64 | 2 | 0.0061 | 2204 |
| olist_products_dataset.csv | product_length_cm | float64 | 2 | 0.0061 | 99 |
| olist_products_dataset.csv | product_height_cm | float64 | 2 | 0.0061 | 102 |
| olist_products_dataset.csv | product_width_cm | float64 | 2 | 0.0061 | 95 |
| olist_sellers_dataset.csv | seller_id | object | 0 | 0.0 | 3095 |
| olist_sellers_dataset.csv | seller_zip_code_prefix | int64 | 0 | 0.0 | 2246 |
| olist_sellers_dataset.csv | seller_city | object | 0 | 0.0 | 611 |
| olist_sellers_dataset.csv | seller_state | object | 0 | 0.0 | 23 |
| product_category_name_translation.csv | product_category_name | object | 0 | 0.0 | 71 |
| product_category_name_translation.csv | product_category_name_english | object | 0 | 0.0 | 71 |
| olist_closed_deals_dataset.csv | mql_id | object | 0 | 0.0 | 842 |
| olist_closed_deals_dataset.csv | seller_id | object | 0 | 0.0 | 842 |
| olist_closed_deals_dataset.csv | sdr_id | object | 0 | 0.0 | 32 |
| olist_closed_deals_dataset.csv | sr_id | object | 0 | 0.0 | 22 |
| olist_closed_deals_dataset.csv | won_date | object | 0 | 0.0 | 824 |
| olist_closed_deals_dataset.csv | business_segment | object | 1 | 0.1188 | 33 |
| olist_closed_deals_dataset.csv | lead_type | object | 6 | 0.7126 | 8 |
| olist_closed_deals_dataset.csv | lead_behaviour_profile | object | 177 | 21.0214 | 9 |
| olist_closed_deals_dataset.csv | has_company | object | 779 | 92.5178 | 2 |
| olist_closed_deals_dataset.csv | has_gtin | object | 778 | 92.399 | 2 |
| olist_closed_deals_dataset.csv | average_stock | object | 776 | 92.1615 | 6 |
| olist_closed_deals_dataset.csv | business_type | object | 10 | 1.1876 | 3 |
| olist_closed_deals_dataset.csv | declared_product_catalog_size | float64 | 773 | 91.8052 | 33 |
| olist_closed_deals_dataset.csv | declared_monthly_revenue | float64 | 0 | 0.0 | 27 |
| olist_marketing_qualified_leads_dataset.csv | mql_id | object | 0 | 0.0 | 8000 |
| olist_marketing_qualified_leads_dataset.csv | first_contact_date | object | 0 | 0.0 | 336 |
| olist_marketing_qualified_leads_dataset.csv | landing_page_id | object | 0 | 0.0 | 495 |
| olist_marketing_qualified_leads_dataset.csv | origin | object | 60 | 0.75 | 10 |
| customer_retention_features.csv | customer_id | object | 0 | 0.0 | 30000 |
| customer_retention_features.csv | snapshot_date | object | 0 | 0.0 | 1 |
| customer_retention_features.csv | tenure_months | int64 | 0 | 0.0 | 60 |
| customer_retention_features.csv | orders_last_180d | int64 | 0 | 0.0 | 20 |
| customer_retention_features.csv | avg_order_value | float64 | 0 | 0.0 | 13789 |
| customer_retention_features.csv | days_since_last_order | int64 | 0 | 0.0 | 181 |
| customer_retention_features.csv | discount_order_share | float64 | 0 | 0.0 | 651 |
| customer_retention_features.csv | returns_last_180d | int64 | 0 | 0.0 | 6 |
| customer_retention_features.csv | support_tickets_last_180d | int64 | 0 | 0.0 | 9 |
| customer_retention_features.csv | sessions_last_30d | int64 | 0 | 0.0 | 17 |
| customer_retention_features.csv | marketing_email_opt_in | int64 | 0 | 0.0 | 2 |
| customer_retention_features.csv | no_purchase_next_90d | int64 | 0 | 0.0 | 2 |
| daily_product_demand.csv | product_id | object | 0 | 0.0 | 150 |
| daily_product_demand.csv | date | object | 0 | 0.0 | 730 |
| daily_product_demand.csv | day_of_week | int64 | 0 | 0.0 | 7 |
| daily_product_demand.csv | month | int64 | 0 | 0.0 | 12 |
| daily_product_demand.csv | promotion_flag | int64 | 0 | 0.0 | 2 |
| daily_product_demand.csv | units_sold | int64 | 0 | 0.0 | 99 |
| delivery_delay_training.csv | delivery_id | object | 0 | 0.0 | 40000 |
| delivery_delay_training.csv | distance_km | float64 | 0 | 0.0 | 9893 |
| delivery_delay_training.csv | package_weight_g | float64 | 0 | 0.0 | 5443 |
| delivery_delay_training.csv | seller_historical_rating | float64 | 0 | 0.0 | 239 |
| delivery_delay_training.csv | carrier_load_index | float64 | 0 | 0.0 | 1001 |
| delivery_delay_training.csv | order_weekday | int64 | 0 | 0.0 | 7 |
| delivery_delay_training.csv | weather_at_dispatch | object | 0 | 0.0 | 4 |
| delivery_delay_training.csv | region | object | 0 | 0.0 | 5 |
| delivery_delay_training.csv | promised_delivery_days | int64 | 0 | 0.0 | 11 |
| delivery_delay_training.csv | actual_delivery_days | float64 | 0 | 0.0 | 224 |
| delivery_delay_training.csv | delay_days | float64 | 0 | 0.0 | 93 |
| delivery_delay_training.csv | late_delivery | int64 | 0 | 0.0 | 2 |
| model_monitoring_drift_sample.csv | monitoring_month | object | 0 | 0.0 | 8 |
| model_monitoring_drift_sample.csv | feature_name | object | 0 | 0.0 | 10 |
| model_monitoring_drift_sample.csv | mean_value | float64 | 0 | 0.0 | 80 |
| model_monitoring_drift_sample.csv | sample_count | int64 | 0 | 0.0 | 75 |
| review_sentiment_training.csv | review_id | object | 0 | 0.0 | 20000 |
| review_sentiment_training.csv | review_text | object | 0 | 0.0 | 12 |
| review_sentiment_training.csv | sentiment_label | object | 0 | 0.0 | 3 |
| review_sentiment_training.csv | language | object | 0 | 0.0 | 1 |
| review_sentiment_training.csv | source_type | object | 0 | 0.0 | 1 |
| review_sentiment_unlabeled.csv | review_id | object | 0 | 0.0 | 2000 |
| review_sentiment_unlabeled.csv | review_text | object | 0 | 0.0 | 12 |
| review_sentiment_unlabeled.csv | language | object | 0 | 0.0 | 1 |
| review_sentiment_unlabeled.csv | source_type | object | 0 | 0.0 | 1 |

## Data-quality findings

The detailed missing-value and duplicate results are in `column_profile.csv` and `duplicate_summary.csv`. The table below summarizes dataset-level findings.

| dataset | rows | columns | missing_cells | missing_percent | full_duplicate_records | key_duplicate_records |
| --- | --- | --- | --- | --- | --- | --- |
| olist_customers_dataset.csv | 99441 | 5 | 0 | 0.0 | 0 | 0 |
| olist_geolocation_dataset.csv | 1000163 | 5 | 0 | 0.0 | 261831 | 411716 |
| olist_order_items_dataset.csv | 112650 | 7 | 0 | 0.0 | 0 | 0 |
| olist_order_payments_dataset.csv | 103886 | 5 | 0 | 0.0 | 0 | 0 |
| olist_order_reviews_dataset.csv | 99224 | 7 | 145903 | 21.0063 | 0 | 1603 |
| olist_orders_dataset.csv | 99441 | 8 | 4908 | 0.6169 | 0 | 0 |
| olist_products_dataset.csv | 32951 | 9 | 2448 | 0.8255 | 0 | 0 |
| olist_sellers_dataset.csv | 3095 | 4 | 0 | 0.0 | 0 | 0 |
| product_category_name_translation.csv | 71 | 2 | 0 | 0.0 | 0 | 0 |
| olist_closed_deals_dataset.csv | 842 | 14 | 3300 | 27.9946 | 0 | 0 |
| olist_marketing_qualified_leads_dataset.csv | 8000 | 4 | 60 | 0.1875 | 0 | 0 |
| customer_retention_features.csv | 30000 | 12 | 0 | 0.0 | 0 | 0 |
| daily_product_demand.csv | 109500 | 6 | 0 | 0.0 | 0 | 0 |
| delivery_delay_training.csv | 40000 | 12 | 0 | 0.0 | 0 | 0 |
| model_monitoring_drift_sample.csv | 80 | 4 | 0 | 0.0 | 0 | 0 |
| review_sentiment_training.csv | 20000 | 5 | 0 | 0.0 | 0 | 0 |
| review_sentiment_unlabeled.csv | 2000 | 4 | 0 | 0.0 | 0 | 0 |

## Modelling recommendations

1. **Delivery delay:** remove `actual_delivery_days` and `delay_days`; use a pre-dispatch-only feature set.
2. **Review sentiment:** use review text; keep `language` and `source_type` only if they are available at inference.
3. **Demand:** use chronological splits by date and include lag/rolling features only if generated from past observations.
4. **Retention:** enforce snapshot-date cutoffs and use chronological, customer-disjoint splits.
5. **Monitoring:** first define a reference baseline and explicit drift label/threshold; the current sample cannot train a supervised classifier.

## Output files

- `dataset_inventory.csv`: dataset purpose, dimensions, missingness, duplicates, and date ranges.
- `column_profile.csv`: per-column dtype, missingness, cardinality, and examples.
- `duplicate_summary.csv`: exact and key duplicate counts.
- `target_and_leakage_assessment.csv`: target, sufficiency, leakage, and temporal risk by task.
- `target_summary.csv`: target class/value counts and percentages.
- `dataset_exploration_report.md`: this comprehensive report.
