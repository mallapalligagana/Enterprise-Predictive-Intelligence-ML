# Multicollinearity Report

VIF is calculated on numerical model inputs in each training partition. Values above 10 are flagged severe and values from 5 through 10 are flagged moderate. VIF identifies redundancy, not leakage or feature quality.

| task | feature | vif | multicollinearity_flag |
| --- | --- | --- | --- |
| customer_retention | orders_last_180d | infinity | severe |
| customer_retention | days_since_last_order | infinity | severe |
| customer_retention | purchase_frequency_per_month | infinity | severe |
| customer_retention | sessions_last_30d | infinity | severe |
| customer_retention | customer_activity_index | infinity | severe |
| customer_retention | recency_ratio_180d | infinity | severe |
| customer_retention | sessions_per_day_30d | infinity | severe |
| customer_retention | purchase_frequency_per_tenure_month | 32.30361200930722 | severe |
| customer_retention | recent_orders_per_tenure | 21.335184959188847 | severe |
| customer_retention | discount_x_recency | 6.926702657401103 | moderate |
| customer_retention | spending_per_tenure_month | 5.727512499421342 | moderate |
| customer_retention | total_spending_estimate | 5.6668226179451935 | moderate |
| delivery_delay | estimated_duration_days | infinity | severe |
| delivery_delay | promised_delivery_days | infinity | severe |
| delivery_delay | rating_x_promised_days | 98.86745464032438 | severe |
| delivery_delay | estimated_duration_log1p | 39.64531659580096 | severe |
| delivery_delay | distance_km | 14.366258879795424 | severe |
| delivery_delay | carrier_load_x_distance | 12.87897625915727 | severe |
| delivery_delay | distance_per_promised_day | 7.2545994108083285 | moderate |
| delivery_delay | weight_per_promised_day | 6.686160663452634 | moderate |
| delivery_delay | seller_historical_rating | 5.920818914759753 | moderate |
| delivery_delay | package_weight_g | 5.077495071942062 | moderate |
| product_demand | day_of_year | 73612.58824233018 | severe |
| product_demand | week_of_year | 73361.71432292847 | severe |
| product_demand | month | 184.9469130515988 | severe |
| product_demand | rolling_7_mean | 100.79696069461 | severe |
| product_demand | rolling_14_mean | 77.7715854327946 | severe |
| product_demand | rolling_14_max | 45.34489179999852 | severe |
| product_demand | weekday | 36.46279446264324 | severe |
| product_demand | rolling_14_std | 27.01535656021739 | severe |
| product_demand | quarter | 19.579066849639727 | severe |
| product_demand | rolling_7_min | 16.241344492312905 | severe |
| product_demand | rolling_7_std | 10.288285283793968 | severe |
| product_demand | is_weekend | 8.224298267463103 | moderate |
| marketing_conversion | contact_week_of_year | infinity | severe |
| marketing_conversion | contact_day_of_year | infinity | severe |
| marketing_conversion | contact_weekday | 3291.517678260866 | severe |
| marketing_conversion | contact_month | 341.2653968143476 | severe |
| marketing_conversion | contact_quarter | 68.13841027565536 | severe |
| marketing_conversion | contact_month_sin | 17.26531981368118 | severe |
| marketing_conversion | contact_month_cos | 10.483958369299499 | severe |
| marketing_conversion | lead_source_is_organic | 7.482560477157689 | moderate |
| marketing_conversion | contact_is_weekend | 7.382069400966251 | moderate |
| marketing_conversion | lead_source_is_paid | 6.028650383124845 | moderate |
| marketing_conversion | contact_weekday_cos | 5.801729012094134 | moderate |
| marketing_conversion | lead_source_is_social | 5.068094948695768 | moderate |
| review_sentiment | positive_word_count | 1079.919364713449 | severe |
| review_sentiment | avg_word_length | 1073.6041036106374 | severe |
| review_sentiment | text_length_words | 887.5009671469754 | severe |
| review_sentiment | sentiment_word_ratio | 825.1489230756146 | severe |
| review_sentiment | text_length_chars | 765.3294025686922 | severe |
| review_sentiment | unique_word_count | 444.803881504 | severe |
| review_sentiment | negation_word_count | 162.40966892850088 | severe |
| review_sentiment | negative_word_count | 136.51724172284395 | severe |
| review_sentiment | uppercase_ratio | 5.532287201932983 | moderate |

See `multicollinearity_vif.csv` for every numerical feature.
