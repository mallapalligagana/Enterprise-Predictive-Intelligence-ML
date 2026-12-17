# Correlation Analysis Report

All correlations use numerical input features from the task training partitions only. Target columns are excluded.

## Customer Retention

- Heatmap: `correlation_heatmaps/customer_retention_correlation_heatmap.png`
- Matrix: `customer_retention_correlation_matrix.csv`

Highest-correlation pairs (|r| >= 0.90):

| feature_1 | feature_2 | correlation |
| --- | --- | --- |
| orders_last_180d | purchase_frequency_per_month | 1.0 |
| days_since_last_order | recency_ratio_180d | 1.0 |
| sessions_last_30d | sessions_per_day_30d | 1.0 |
| sessions_last_30d | customer_activity_index | 0.9776 |
| sessions_per_day_30d | customer_activity_index | 0.9776 |
| purchase_frequency_per_tenure_month | recent_orders_per_tenure | 0.9537 |

## Delivery Delay

- Heatmap: `correlation_heatmaps/delivery_delay_correlation_heatmap.png`
- Matrix: `delivery_delay_correlation_matrix.csv`

Highest-correlation pairs (|r| >= 0.90):

| feature_1 | feature_2 | correlation |
| --- | --- | --- |
| promised_delivery_days | estimated_duration_days | 1.0 |
| promised_delivery_days | estimated_duration_log1p | 0.9798 |
| estimated_duration_days | estimated_duration_log1p | 0.9798 |
| promised_delivery_days | rating_x_promised_days | 0.9696 |
| estimated_duration_days | rating_x_promised_days | 0.9696 |
| estimated_duration_log1p | rating_x_promised_days | 0.9502 |

## Product Demand

- Heatmap: `correlation_heatmaps/product_demand_correlation_heatmap.png`
- Matrix: `product_demand_correlation_matrix.csv`

Highest-correlation pairs (|r| >= 0.90):

| feature_1 | feature_2 | correlation |
| --- | --- | --- |
| week_of_year | day_of_year | 0.9998 |
| month | day_of_year | 0.9964 |
| month | week_of_year | 0.9962 |
| rolling_7_mean | rolling_14_mean | 0.9883 |
| month | quarter | 0.9712 |
| rolling_14_std | rolling_14_max | 0.9699 |
| quarter | day_of_year | 0.9685 |
| quarter | week_of_year | 0.9685 |
| rolling_14_mean | rolling_14_max | 0.9542 |
| rolling_7_mean | rolling_14_max | 0.9427 |
| rolling_7_mean | rolling_7_min | 0.9233 |
| rolling_14_mean | rolling_7_min | 0.9105 |
| rolling_14_mean | rolling_14_std | 0.9033 |
| rolling_7_std | rolling_14_std | 0.9014 |

## Marketing Conversion

- Heatmap: `correlation_heatmaps/marketing_conversion_correlation_heatmap.png`
- Matrix: `marketing_conversion_correlation_matrix.csv`

Highest-correlation pairs (|r| >= 0.90):

| feature_1 | feature_2 | correlation |
| --- | --- | --- |
| contact_week_of_year | contact_day_of_year | 0.9999 |
| contact_month | contact_day_of_year | 0.9978 |
| contact_month | contact_week_of_year | 0.9976 |
| contact_month | contact_quarter | 0.9878 |
| contact_quarter | contact_day_of_year | 0.987 |
| contact_quarter | contact_week_of_year | 0.9869 |

## Review Sentiment

- Heatmap: `correlation_heatmaps/review_sentiment_correlation_heatmap.png`
- Matrix: `review_sentiment_correlation_matrix.csv`

Highest-correlation pairs (|r| >= 0.90):

| feature_1 | feature_2 | correlation |
| --- | --- | --- |
| text_length_words | unique_word_count | 0.9782 |
| positive_word_count | sentiment_word_ratio | 0.9124 |
