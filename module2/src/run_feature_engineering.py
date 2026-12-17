from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from module2.src.feature_engineering import (  # noqa: E402
    engineer_customer_retention,
    engineer_delivery_olist,
    engineer_delivery_synthetic,
    engineer_marketing_conversion,
    engineer_product_demand,
    engineer_review_sentiment,
    top_word_frequency,
    verify_feature_frame,
)


OUTPUT_DIR = PROJECT_ROOT / "module2" / "outputs"
ENGINEERED_DIR = OUTPUT_DIR / "engineered_datasets"


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def customer_retention() -> tuple[pd.DataFrame, list[str]]:
    frame = pd.read_csv(PROJECT_ROOT / "customer_retention_features.csv")
    output = engineer_customer_retention(frame)
    features = [
        "tenure_months",
        "orders_last_180d",
        "avg_order_value",
        "days_since_last_order",
        "discount_order_share",
        "returns_last_180d",
        "support_tickets_last_180d",
        "sessions_last_30d",
        "marketing_email_opt_in",
        "purchase_frequency_per_month",
        "purchase_frequency_per_tenure_month",
        "total_spending_estimate",
        "spending_per_tenure_month",
        "recency_score",
        "recency_ratio_180d",
        "sessions_per_day_30d",
        "customer_activity_index",
        "returns_per_order",
        "support_tickets_per_order",
        "discount_x_recency",
        "recent_orders_per_tenure",
    ]
    output.to_csv(
        ENGINEERED_DIR / "customer_retention_engineered.csv",
        index=False,
    )
    return output, features


def delivery_delay() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    synthetic = pd.read_csv(PROJECT_ROOT / "delivery_delay_training.csv")
    synthetic_output = engineer_delivery_synthetic(synthetic)
    synthetic_output.to_csv(
        ENGINEERED_DIR / "delivery_delay_synthetic_engineered.csv",
        index=False,
    )

    orders = pd.read_csv(
        PROJECT_ROOT / "archive (3)" / "olist_orders_dataset.csv"
    )
    items = pd.read_csv(
        PROJECT_ROOT / "archive (3)" / "olist_order_items_dataset.csv"
    )
    products = pd.read_csv(
        PROJECT_ROOT / "archive (3)" / "olist_products_dataset.csv"
    )
    olist_output = engineer_delivery_olist(orders, items, products)
    olist_output.to_csv(
        ENGINEERED_DIR / "delivery_delay_olist_engineered.csv",
        index=False,
    )
    features = [
        "purchase_weekday",
        "purchase_month",
        "purchase_quarter",
        "purchase_week_of_year",
        "purchase_day_of_year",
        "purchase_hour",
        "purchase_is_weekend",
        "estimated_duration_days",
        "estimated_duration_log1p",
        "purchase_to_approval_hours",
        "approval_to_carrier_hours",
        "purchase_to_approval_missing",
        "approval_to_carrier_missing",
        "item_count",
        "total_price",
        "total_freight",
        "average_item_price",
        "average_freight",
        "distinct_sellers",
        "distinct_products",
        "total_weight_g",
        "maximum_weight_g",
        "total_volume_cm3",
        "average_volume_cm3",
        "distinct_categories",
        "total_order_value",
        "estimated_duration_x_item_count",
        "estimated_duration_x_total_weight",
    ]
    return synthetic_output, olist_output, features


def product_demand() -> tuple[pd.DataFrame, list[str]]:
    frame = pd.read_csv(PROJECT_ROOT / "daily_product_demand.csv")
    output = engineer_product_demand(frame)
    output.to_csv(
        ENGINEERED_DIR / "product_demand_engineered.csv",
        index=False,
    )
    features = [
        "product_id",
        "lag_1",
        "lag_7",
        "lag_14",
        "rolling_7_mean",
        "rolling_14_mean",
        "rolling_7_std",
        "rolling_14_std",
        "rolling_7_min",
        "rolling_14_max",
        "weekday",
        "month",
        "quarter",
        "week_of_year",
        "day_of_year",
        "is_weekend",
        "is_month_start",
        "is_month_end",
        "season",
        "weekday_sin",
        "weekday_cos",
        "month_sin",
        "month_cos",
        "promotion_flag",
    ]
    return output, features


def marketing_conversion() -> tuple[pd.DataFrame, list[str]]:
    leads = pd.read_csv(
        PROJECT_ROOT
        / "archive (4)"
        / "olist_marketing_qualified_leads_dataset.csv"
    )
    closed = pd.read_csv(
        PROJECT_ROOT
        / "archive (4)"
        / "olist_closed_deals_dataset.csv"
    )
    output = engineer_marketing_conversion(leads, closed)
    output.to_csv(
        ENGINEERED_DIR / "marketing_conversion_engineered.csv",
        index=False,
    )
    features = [
        "origin",
        "landing_page_id",
        "lead_source_group",
        "lead_source_is_paid",
        "lead_source_is_organic",
        "lead_source_is_social",
        "lead_source_is_direct",
        "lead_source_is_referral",
        "lead_source_is_email",
        "lead_source_is_unknown",
        "origin_landing_page_interaction",
        "contact_weekday",
        "contact_month",
        "contact_quarter",
        "contact_week_of_year",
        "contact_day_of_year",
        "contact_is_weekend",
        "contact_is_month_start",
        "contact_is_month_end",
        "contact_weekday_sin",
        "contact_weekday_cos",
        "contact_month_sin",
        "contact_month_cos",
    ]
    return output, features


def review_sentiment() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    training = pd.read_csv(PROJECT_ROOT / "review_sentiment_training.csv")
    unlabeled = pd.read_csv(PROJECT_ROOT / "review_sentiment_unlabeled.csv")
    training_output = engineer_review_sentiment(training)
    unlabeled_output = engineer_review_sentiment(unlabeled)
    training_output.to_csv(
        ENGINEERED_DIR / "review_sentiment_training_engineered.csv",
        index=False,
    )
    unlabeled_output.to_csv(
        ENGINEERED_DIR / "review_sentiment_unlabeled_engineered.csv",
        index=False,
    )
    features = [
        "review_text_cleaned",
        "text_length_chars",
        "text_length_words",
        "unique_word_count",
        "avg_word_length",
        "sentence_count",
        "exclamation_count",
        "question_count",
        "uppercase_ratio",
        "negation_word_count",
        "positive_word_count",
        "negative_word_count",
        "sentiment_word_ratio",
    ]
    return training_output, unlabeled_output, features


def build_feature_catalog() -> pd.DataFrame:
    feature_specs = {
        "customer_retention": {
            "purchase_frequency_per_month": ("Orders in the 180-day window divided by six months.", "orders_last_180d"),
            "purchase_frequency_per_tenure_month": ("Recent order frequency normalized by customer tenure.", "orders_last_180d, tenure_months"),
            "total_spending_estimate": ("Estimated total spending from order count and average order value.", "orders_last_180d, avg_order_value"),
            "spending_per_tenure_month": ("Estimated spending normalized by customer tenure.", "total_spending_estimate, tenure_months"),
            "recency_score": ("Inverse recency; larger values indicate more recent activity.", "days_since_last_order"),
            "recency_ratio_180d": ("Days since purchase relative to the 180-day window.", "days_since_last_order"),
            "sessions_per_day_30d": ("Average sessions per day in the 30-day window.", "sessions_last_30d"),
            "customer_activity_index": ("Combined recent session and purchase activity.", "sessions_last_30d, orders_last_180d"),
            "returns_per_order": ("Returns normalized by recent order count.", "returns_last_180d, orders_last_180d"),
            "support_tickets_per_order": ("Support tickets normalized by recent order count.", "support_tickets_last_180d, orders_last_180d"),
            "discount_x_recency": ("Interaction between discount share and recency.", "discount_order_share, days_since_last_order"),
            "recent_orders_per_tenure": ("Recent order count normalized by tenure in days.", "orders_last_180d, tenure_months"),
        },
        "delivery_delay_synthetic": {
            "estimated_duration_days": ("Promised delivery duration at dispatch.", "promised_delivery_days"),
            "estimated_duration_log1p": ("Log-scaled promised duration.", "promised_delivery_days"),
            "distance_per_promised_day": ("Distance normalized by promised duration.", "distance_km, promised_delivery_days"),
            "weight_per_promised_day": ("Package weight normalized by promised duration.", "package_weight_g, promised_delivery_days"),
            "carrier_load_x_distance": ("Interaction between carrier load and distance.", "carrier_load_index, distance_km"),
            "rating_x_promised_days": ("Seller rating multiplied by promised duration.", "seller_historical_rating, promised_delivery_days"),
        },
        "delivery_delay_olist": {
            "purchase_weekday": ("Calendar weekday of purchase.", "order_purchase_timestamp"),
            "purchase_month": ("Calendar month of purchase.", "order_purchase_timestamp"),
            "purchase_quarter": ("Calendar quarter of purchase.", "order_purchase_timestamp"),
            "purchase_week_of_year": ("ISO week of purchase.", "order_purchase_timestamp"),
            "purchase_day_of_year": ("Day of year of purchase.", "order_purchase_timestamp"),
            "purchase_hour": ("Hour of purchase.", "order_purchase_timestamp"),
            "purchase_is_weekend": ("Indicator for Saturday or Sunday purchase.", "order_purchase_timestamp"),
            "estimated_duration_days": ("Estimated duration from purchase to promised delivery.", "order_estimated_delivery_date, order_purchase_timestamp"),
            "estimated_duration_log1p": ("Log-scaled estimated delivery duration.", "estimated_duration_days"),
            "purchase_to_approval_hours": ("Hours from purchase to order approval.", "order_approved_at, order_purchase_timestamp"),
            "approval_to_carrier_hours": ("Hours from approval to carrier handoff.", "order_delivered_carrier_date, order_approved_at"),
            "purchase_to_approval_missing": ("Indicator for unavailable purchase-to-approval time.", "purchase_to_approval_hours"),
            "approval_to_carrier_missing": ("Indicator for unavailable approval-to-carrier time.", "approval_to_carrier_hours"),
            "item_count": ("Number of order items.", "olist_order_items_dataset"),
            "total_price": ("Sum of item prices.", "price"),
            "total_freight": ("Sum of freight values.", "freight_value"),
            "average_item_price": ("Mean item price.", "price"),
            "average_freight": ("Mean freight value.", "freight_value"),
            "distinct_sellers": ("Number of distinct sellers in the order.", "seller_id"),
            "distinct_products": ("Number of distinct products in the order.", "product_id"),
            "total_weight_g": ("Sum of product weights.", "product_weight_g"),
            "maximum_weight_g": ("Maximum item weight.", "product_weight_g"),
            "total_volume_cm3": ("Sum of item volumes.", "product dimensions"),
            "average_volume_cm3": ("Mean item volume.", "product dimensions"),
            "distinct_categories": ("Number of distinct product categories.", "product_category_name"),
            "total_order_value": ("Item price plus freight.", "total_price, total_freight"),
            "estimated_duration_x_item_count": ("Estimated duration multiplied by item count.", "estimated_duration_days, item_count"),
            "estimated_duration_x_total_weight": ("Estimated duration multiplied by total weight.", "estimated_duration_days, total_weight_g"),
        },
        "product_demand": {
            "lag_1": ("Units sold one day earlier for the same product.", "units_sold"),
            "lag_7": ("Units sold seven days earlier for the same product.", "units_sold"),
            "lag_14": ("Units sold fourteen days earlier for the same product.", "units_sold"),
            "rolling_7_mean": ("Mean of the preceding seven product observations.", "units_sold"),
            "rolling_14_mean": ("Mean of the preceding fourteen product observations.", "units_sold"),
            "rolling_7_std": ("Standard deviation of the preceding seven observations.", "units_sold"),
            "rolling_14_std": ("Standard deviation of the preceding fourteen observations.", "units_sold"),
            "rolling_7_min": ("Minimum of the preceding seven observations.", "units_sold"),
            "rolling_14_max": ("Maximum of the preceding fourteen observations.", "units_sold"),
            "weekday": ("Calendar weekday.", "date"),
            "month": ("Calendar month.", "date"),
            "quarter": ("Calendar quarter.", "date"),
            "week_of_year": ("ISO week of year.", "date"),
            "day_of_year": ("Day of year.", "date"),
            "is_weekend": ("Indicator for Saturday or Sunday.", "date"),
            "is_month_start": ("Indicator for the first calendar day.", "date"),
            "is_month_end": ("Indicator for the final calendar day.", "date"),
            "season": ("Meteorological season.", "date"),
            "weekday_sin": ("Sine encoding of weekday.", "weekday"),
            "weekday_cos": ("Cosine encoding of weekday.", "weekday"),
            "month_sin": ("Sine encoding of month.", "month"),
            "month_cos": ("Cosine encoding of month.", "month"),
            "promotion_flag": ("Existing promotion indicator.", "promotion_flag"),
            "product_id": ("Product identifier used as a categorical feature.", "product_id"),
        },
        "marketing_conversion": {
            "origin": ("Original first-contact source.", "origin"),
            "landing_page_id": ("Landing page identifier from the MQL record.", "landing_page_id"),
            "lead_source_group": ("Normalized lead source group.", "origin"),
            "lead_source_is_paid": ("Indicator for paid lead source.", "origin"),
            "lead_source_is_organic": ("Indicator for organic lead source.", "origin"),
            "lead_source_is_social": ("Indicator for social lead source.", "origin"),
            "lead_source_is_direct": ("Indicator for direct lead source.", "origin"),
            "lead_source_is_referral": ("Indicator for referral lead source.", "origin"),
            "lead_source_is_email": ("Indicator for email lead source.", "origin"),
            "lead_source_is_unknown": ("Indicator for unknown lead source.", "origin"),
            "origin_landing_page_interaction": ("Interaction between source and landing page.", "origin, landing_page_id"),
            "contact_weekday": ("Calendar weekday of first contact.", "first_contact_date"),
            "contact_month": ("Calendar month of first contact.", "first_contact_date"),
            "contact_quarter": ("Calendar quarter of first contact.", "first_contact_date"),
            "contact_week_of_year": ("ISO week of first contact.", "first_contact_date"),
            "contact_day_of_year": ("Day of year of first contact.", "first_contact_date"),
            "contact_is_weekend": ("Indicator for weekend first contact.", "first_contact_date"),
            "contact_is_month_start": ("Indicator for first-contact month start.", "first_contact_date"),
            "contact_is_month_end": ("Indicator for first-contact month end.", "first_contact_date"),
            "contact_weekday_sin": ("Sine encoding of contact weekday.", "contact_weekday"),
            "contact_weekday_cos": ("Cosine encoding of contact weekday.", "contact_weekday"),
            "contact_month_sin": ("Sine encoding of contact month.", "contact_month"),
            "contact_month_cos": ("Cosine encoding of contact month.", "contact_month"),
        },
        "review_sentiment": {
            "review_text_cleaned": ("Normalized review text used for TF-IDF.", "review_text"),
            "text_length_chars": ("Number of cleaned characters.", "review_text"),
            "text_length_words": ("Number of cleaned words.", "review_text"),
            "unique_word_count": ("Number of distinct cleaned words.", "review_text"),
            "avg_word_length": ("Mean character length of cleaned words.", "review_text"),
            "sentence_count": ("Count of punctuation-delimited sentences.", "review_text"),
            "exclamation_count": ("Count of exclamation marks.", "review_text"),
            "question_count": ("Count of question marks.", "review_text"),
            "uppercase_ratio": ("Share of alphabetic characters that are uppercase.", "review_text"),
            "negation_word_count": ("Count of negation words.", "review_text"),
            "positive_word_count": ("Count of fixed positive sentiment words.", "review_text"),
            "negative_word_count": ("Count of fixed negative sentiment words.", "review_text"),
            "sentiment_word_ratio": ("Positive and negative lexicon words divided by word count.", "positive_word_count, negative_word_count"),
        },
    }
    availability = {
        "customer_retention": "snapshot",
        "delivery_delay_synthetic": "pre-dispatch",
        "delivery_delay_olist": "pre-delivery",
        "product_demand": "past",
        "marketing_conversion": "first contact",
        "review_sentiment": "review time",
    }
    rows = []
    for task, features in feature_specs.items():
        for feature, (purpose, source) in features.items():
            rows.append(
                (
                    task,
                    feature,
                    purpose,
                    source,
                    availability[task],
                    "input",
                )
            )
    rows.append(
        (
            "marketing_conversion",
            "converted_to_closed_deal",
            "Target: closed deal at or after first contact.",
            "won_date, first_contact_date",
            "target",
            "target",
        )
    )
    return pd.DataFrame(
        rows,
        columns=[
            "task",
            "feature",
            "purpose",
            "source",
            "availability",
            "role",
        ],
    )


def write_report(
    verification: dict[str, Any],
    catalog: pd.DataFrame,
) -> None:
    lines = [
        "# Advanced Feature Engineering Report",
        "",
        "Generated from existing Module 2 preprocessing outputs and source datasets.",
        "",
        "## Safety decisions",
        "",
        "- Customer features use only values available at snapshot date.",
        "- Olist delivery target is derived only from actual and estimated delivery dates.",
        "- Olist actual delivery date and carrier handoff date are excluded from input features.",
        "- Demand lag and rolling features use only earlier observations.",
        "- Marketing closed-deal attributes are excluded; only `won_date` is used to derive the target.",
        "- Review sentiment labels are never used as input features.",
        "",
        "## Engineered feature groups",
        "",
        "- Customer retention: frequency, spending, recency, activity, returns, support, and interaction features.",
        "- Delivery delay: purchase calendar, estimated duration, process timing, item, weight, volume, and interaction features.",
        "- Product demand: 1/7/14-day lags, 7/14-day past-only rolling statistics, and calendar/seasonal features.",
        "- Marketing conversion: source groups, source indicators, source/landing-page interaction, and contact calendar features.",
        "- Review sentiment: improved cleaning, text length, lexical, punctuation, capitalization, and sentiment-word features.",
        "",
        "## Verification summary",
        "",
    ]
    for task, result in verification.items():
        lines.append(
            f"- **{task}:** {result['row_count']} rows, "
            f"{result['feature_count']} verified feature columns, "
            f"{len(result['missing_values'])} columns with missing values, "
            f"{len(result['infinite_values'])} columns with infinite values."
        )
    lines.extend(
        [
            "",
            "### Missing-value handling",
            "",
            "- Olist delivery has 14 missing purchase-to-approval values and 1,365 missing approval-to-carrier values.",
            "- Olist delivery has 16 missing maximum-weight and average-volume values.",
            "- Missing numerical features remain explicit in the engineered dataset and are handled by the reusable training-fitted median imputer.",
            "- Demand initial-history rows are removed rather than filled with future observations.",
            "",
        ]
    )
    lines.extend(
        [
            "",
            "## Feature catalog",
            "",
            "| Task | Feature | Purpose | Source | Availability | Role |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in catalog.itertuples(index=False):
        lines.append(
            "| " + " | ".join(str(value).replace("|", "\\|") for value in row)
            + " |"
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- The synthetic delivery table has no purchase timestamps, so purchase-date extraction is performed on the Olist delivery dataset.",
            "- The Olist delivery target is `late_delivery`; actual delivery date is not retained as an input.",
            "- Business segment is unavailable in the MQL table and is intentionally excluded because closed-deal attributes are post-conversion.",
            "- Initial demand rows are removed because their required 14-day history is unavailable.",
            "",
        ]
    )
    (OUTPUT_DIR / "feature_engineering_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    ENGINEERED_DIR.mkdir(parents=True, exist_ok=True)

    customer, customer_features = customer_retention()
    synthetic_delivery, olist_delivery, delivery_features = delivery_delay()
    demand, demand_features = product_demand()
    marketing, marketing_features = marketing_conversion()
    review_training, review_unlabeled, review_features = review_sentiment()

    verification = {
        "customer_retention": verify_feature_frame(
            customer, customer_features
        ),
        "delivery_delay_synthetic": verify_feature_frame(
            synthetic_delivery,
            [
                "estimated_duration_days",
                "estimated_duration_log1p",
                "distance_per_promised_day",
                "weight_per_promised_day",
                "carrier_load_x_distance",
                "rating_x_promised_days",
            ],
        ),
        "delivery_delay_olist": verify_feature_frame(
            olist_delivery,
            delivery_features,
            [
                "estimated_duration_days",
                "purchase_to_approval_hours",
                "approval_to_carrier_hours",
            ],
        ),
        "product_demand": verify_feature_frame(
            demand, demand_features
        ),
        "marketing_conversion": verify_feature_frame(
            marketing, marketing_features
        ),
        "review_sentiment_training": verify_feature_frame(
            review_training, review_features
        ),
        "review_sentiment_unlabeled": verify_feature_frame(
            review_unlabeled, review_features
        ),
    }
    write_json(
        OUTPUT_DIR / "feature_verification.json",
        verification,
    )

    catalog = build_feature_catalog()
    catalog.to_csv(
        OUTPUT_DIR / "feature_catalog.csv",
        index=False,
    )
    write_report(verification, catalog)

    word_frequency = top_word_frequency(review_training)
    word_frequency.to_csv(
        OUTPUT_DIR / "review_word_frequency.csv",
        index=False,
    )

    manifest = {
        "customer_retention": {
            "output": "module2/outputs/engineered_datasets/customer_retention_engineered.csv",
            "features": customer_features,
        },
        "delivery_delay_synthetic": {
            "output": "module2/outputs/engineered_datasets/delivery_delay_synthetic_engineered.csv",
            "features": [
                "estimated_duration_days",
                "estimated_duration_log1p",
                "distance_per_promised_day",
                "weight_per_promised_day",
                "carrier_load_x_distance",
                "rating_x_promised_days",
            ],
        },
        "delivery_delay_olist": {
            "output": "module2/outputs/engineered_datasets/delivery_delay_olist_engineered.csv",
            "features": delivery_features,
        },
        "product_demand": {
            "output": "module2/outputs/engineered_datasets/product_demand_engineered.csv",
            "features": demand_features,
        },
        "marketing_conversion": {
            "output": "module2/outputs/engineered_datasets/marketing_conversion_engineered.csv",
            "features": marketing_features,
        },
        "review_sentiment": {
            "training_output": "module2/outputs/engineered_datasets/review_sentiment_training_engineered.csv",
            "unlabeled_output": "module2/outputs/engineered_datasets/review_sentiment_unlabeled_engineered.csv",
            "features": review_features,
        },
    }
    write_json(
        OUTPUT_DIR / "feature_engineering_manifest.json",
        manifest,
    )

    print(
        json.dumps(
            {
                "engineered_dir": str(ENGINEERED_DIR),
                "tasks": list(manifest),
                "verification": verification,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
