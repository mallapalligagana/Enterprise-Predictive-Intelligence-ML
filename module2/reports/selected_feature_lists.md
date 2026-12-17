# Feature Selection Report

Selection scores are fitted on train partitions only. Top-20 univariate features per method are retained alongside protected domain features. Low univariate scores are screening signals, not a basis for blindly deleting domain features.

## Customer Retention

- SelectKBest retained 20 transformed features.
- Mutual Information retained 20 transformed features.
- Domain features preserved: days_since_last_order, orders_last_180d, purchase_frequency_per_month, recency_score, total_spending_estimate
- Lowest-scoring non-protected candidates for review: marketing_email_opt_in_1, marketing_email_opt_in_0, avg_order_value, recent_orders_per_tenure, sessions_per_day_30d
- SelectKBest: avg_order_value, customer_activity_index, days_since_last_order, discount_order_share, discount_x_recency, orders_last_180d, purchase_frequency_per_month, purchase_frequency_per_tenure_month, recency_ratio_180d, recency_score, recent_orders_per_tenure, returns_last_180d, returns_per_order, sessions_last_30d, sessions_per_day_30d, spending_per_tenure_month, support_tickets_last_180d, support_tickets_per_order, tenure_months, total_spending_estimate
- Mutual Information: customer_activity_index, days_since_last_order, discount_order_share, discount_x_recency, marketing_email_opt_in_0, marketing_email_opt_in_1, orders_last_180d, purchase_frequency_per_month, purchase_frequency_per_tenure_month, recency_ratio_180d, recency_score, recent_orders_per_tenure, returns_per_order, sessions_last_30d, sessions_per_day_30d, spending_per_tenure_month, support_tickets_last_180d, support_tickets_per_order, tenure_months, total_spending_estimate

## Delivery Delay

- SelectKBest retained 20 transformed features.
- Mutual Information retained 21 transformed features.
- Domain features preserved: carrier_load_index, distance_km, promised_delivery_days, seller_historical_rating
- Lowest-scoring non-protected candidates for review: estimated_duration_log1p, estimated_duration_days, region_south, order_weekday, rating_x_promised_days
- SelectKBest: carrier_load_index, carrier_load_x_distance, distance_km, distance_per_promised_day, estimated_duration_days, order_weekday, package_weight_g, promised_delivery_days, rating_x_promised_days, region_central, region_east, region_north, region_south, region_west, seller_historical_rating, weather_at_dispatch_clear, weather_at_dispatch_heat, weather_at_dispatch_rain, weather_at_dispatch_storm, weight_per_promised_day
- Mutual Information: carrier_load_index, carrier_load_x_distance, distance_km, distance_per_promised_day, estimated_duration_days, estimated_duration_log1p, order_weekday, package_weight_g, promised_delivery_days, rating_x_promised_days, region_central, region_east, region_north, region_south, region_west, seller_historical_rating, weather_at_dispatch_clear, weather_at_dispatch_heat, weather_at_dispatch_rain, weather_at_dispatch_storm, weight_per_promised_day

## Product Demand

- SelectKBest retained 20 transformed features.
- Mutual Information retained 20 transformed features.
- Domain features preserved: lag_1, lag_14, lag_7, promotion_flag, rolling_14_mean, rolling_7_mean
- Lowest-scoring non-protected candidates for review: product_id_DS_PROD_0123, weekday_cos, product_id_DS_PROD_0065, season_spring, product_id_DS_PROD_0056
- SelectKBest: is_weekend, lag_1, lag_14, lag_7, product_id_DS_PROD_0018, product_id_DS_PROD_0022, product_id_DS_PROD_0049, product_id_DS_PROD_0081, product_id_DS_PROD_0086, product_id_DS_PROD_0122, product_id_DS_PROD_0143, promotion_flag, rolling_14_max, rolling_14_mean, rolling_14_std, rolling_7_mean, rolling_7_min, rolling_7_std, weekday, weekday_sin
- Mutual Information: is_weekend, lag_1, lag_14, lag_7, product_id_DS_PROD_0006, product_id_DS_PROD_0018, product_id_DS_PROD_0060, product_id_DS_PROD_0085, product_id_DS_PROD_0086, product_id_DS_PROD_0100, product_id_DS_PROD_0150, promotion_flag, rolling_14_max, rolling_14_mean, rolling_14_std, rolling_7_mean, rolling_7_min, rolling_7_std, weekday, weekday_sin

## Marketing Conversion

- SelectKBest retained 37 transformed features.
- Mutual Information retained 37 transformed features.
- Domain features preserved: contact_month, contact_weekday, lead_source_group_direct, lead_source_group_email, lead_source_group_organic, lead_source_group_other, lead_source_group_paid, lead_source_group_referral, lead_source_group_social, lead_source_group_unknown, lead_source_is_organic, lead_source_is_paid, origin_direct_traffic, origin_display, origin_email, origin_organic_search, origin_other, origin_other_publicities, origin_paid_search, origin_referral, origin_social, origin_unknown
- Lowest-scoring non-protected candidates for review: landing_page_id_733adfe409c752b5c200bf23fa2f22d0, origin_landing_page_interaction_social__1722481ac9e5371e5099dea226b5421d, landing_page_id_b48ec5f3b04e9068441002a19df93c6c, landing_page_id_007f9098284a86ee80ddeb25d53e0af8, origin_landing_page_interaction_organic_search__007f9098284a86ee80ddeb25d53e0af8
- SelectKBest: contact_day_of_year, contact_month, contact_month_cos, contact_month_sin, contact_quarter, contact_week_of_year, contact_weekday, landing_page_id_22c29808c4f815213303f8933030604c, landing_page_id_40dec9f3d5259a3d2dbcdab2114fae47, landing_page_id_b76ef37428e6799c421989521c0e5077, landing_page_id_ce1a65abd0973638f1c887a6efcfa82d, lead_source_group_direct, lead_source_group_email, lead_source_group_organic, lead_source_group_other, lead_source_group_paid, lead_source_group_referral, lead_source_group_social, lead_source_group_unknown, lead_source_is_email, lead_source_is_organic, lead_source_is_paid, lead_source_is_unknown, origin_direct_traffic, origin_display, origin_email, origin_landing_page_interaction_direct_traffic__30077c17f2ec5010a82e37ad8925b95f, origin_landing_page_interaction_direct_traffic__ce1a65abd0973638f1c887a6efcfa82d, origin_landing_page_interaction_organic_search__22c29808c4f815213303f8933030604c, origin_landing_page_interaction_unknown__b76ef37428e6799c421989521c0e5077, origin_organic_search, origin_other, origin_other_publicities, origin_paid_search, origin_referral, origin_social, origin_unknown
- Mutual Information: contact_day_of_year, contact_is_month_end, contact_is_month_start, contact_is_weekend, contact_month, contact_month_cos, contact_month_sin, contact_quarter, contact_week_of_year, contact_weekday, landing_page_id_22c29808c4f815213303f8933030604c, landing_page_id_40dec9f3d5259a3d2dbcdab2114fae47, landing_page_id_b76ef37428e6799c421989521c0e5077, lead_source_group_direct, lead_source_group_email, lead_source_group_organic, lead_source_group_other, lead_source_group_paid, lead_source_group_referral, lead_source_group_social, lead_source_group_unknown, lead_source_is_email, lead_source_is_organic, lead_source_is_paid, origin_direct_traffic, origin_display, origin_email, origin_landing_page_interaction_direct_traffic__ce1a65abd0973638f1c887a6efcfa82d, origin_landing_page_interaction_organic_search__22c29808c4f815213303f8933030604c, origin_landing_page_interaction_unknown__b76ef37428e6799c421989521c0e5077, origin_organic_search, origin_other, origin_other_publicities, origin_paid_search, origin_referral, origin_social, origin_unknown

## Review Sentiment

- SelectKBest retained 20 transformed features.
- Mutual Information retained 20 transformed features.
- Domain features preserved: negation_word_count, text_length_words
- Lowest-scoring non-protected candidates for review: sentence_count, exclamation_count, question_count, tfidf:for, tfidf:delivery was
- SelectKBest: negation_word_count, negative_word_count, positive_word_count, sentiment_word_ratio, text_length_words, tfidf:is, tfidf:not, tfidf:not recommend, tfidf:poor, tfidf:poor quality, tfidf:price, tfidf:price would, tfidf:product, tfidf:product is, tfidf:quality for, tfidf:recommend it, tfidf:the price, tfidf:would, tfidf:would not, unique_word_count
- Mutual Information: avg_word_length, negation_word_count, negative_word_count, positive_word_count, sentiment_word_ratio, text_length_chars, text_length_words, tfidf:and, tfidf:delivery, tfidf:delivery was, tfidf:for, tfidf:it, tfidf:not, tfidf:product, tfidf:quality, tfidf:the, tfidf:was, tfidf:with, unique_word_count, uppercase_ratio

Detailed scores and low-relevance candidates are in `feature_selection_scores.csv` and `low_relevance_candidates.csv`.
