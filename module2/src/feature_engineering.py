from __future__ import annotations

import html
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


POSITIVE_WORDS = {
    "amazing", "excellent", "good", "great", "happy", "love", "nice",
    "perfect", "recommend", "satisfied", "works",
}
NEGATIVE_WORDS = {
    "bad", "broken", "damaged", "disappointed", "hate", "poor", "refund",
    "terrible", "unhappy", "useless", "wrong",
}
NEGATION_WORDS = {
    "not", "never", "no", "neither", "nor", "hardly", "barely",
}


def clean_review_text(text: Any) -> str:
    """Clean review text while preserving sentiment-bearing negation."""
    if pd.isna(text):
        return ""
    cleaned = html.unescape(str(text))
    cleaned = unicodedata.normalize("NFKC", cleaned).lower()
    cleaned = re.sub(r"https?://\S+|www\.\S+", " url ", cleaned)
    cleaned = re.sub(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", " email ", cleaned)
    cleaned = re.sub(r"won't", "will not", cleaned)
    cleaned = re.sub(r"can't", "can not", cleaned)
    cleaned = re.sub(r"n't", " not", cleaned)
    cleaned = re.sub(r"'re", " are", cleaned)
    cleaned = re.sub(r"'ve", " have", cleaned)
    cleaned = re.sub(r"'ll", " will", cleaned)
    cleaned = re.sub(r"'d", " would", cleaned)
    cleaned = re.sub(r"'m", " am", cleaned)
    cleaned = re.sub(r"([a-z])\1{2,}", r"\1\1", cleaned)
    cleaned = re.sub(r"[^a-z0-9\s']", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def engineer_customer_retention(frame: pd.DataFrame) -> pd.DataFrame:
    """Add customer behavior features using only snapshot-available values."""
    output = frame.copy()
    output["snapshot_date"] = pd.to_datetime(
        output["snapshot_date"], errors="raise"
    )
    orders = output["orders_last_180d"].clip(lower=0)
    tenure_months = output["tenure_months"].clip(lower=0)
    recency = output["days_since_last_order"].clip(lower=0)

    output["purchase_frequency_per_month"] = orders / 6.0
    output["purchase_frequency_per_tenure_month"] = orders / (
        tenure_months + 1.0
    )
    output["total_spending_estimate"] = (
        orders * output["avg_order_value"]
    )
    output["spending_per_tenure_month"] = (
        output["total_spending_estimate"] / (tenure_months + 1.0)
    )
    output["recency_score"] = 1.0 / (recency + 1.0)
    output["recency_ratio_180d"] = recency / 180.0
    output["sessions_per_day_30d"] = (
        output["sessions_last_30d"] / 30.0
    )
    output["customer_activity_index"] = (
        output["sessions_per_day_30d"] + orders / 180.0
    )
    output["returns_per_order"] = (
        output["returns_last_180d"] / (orders + 1.0)
    )
    output["support_tickets_per_order"] = (
        output["support_tickets_last_180d"] / (orders + 1.0)
    )
    output["discount_x_recency"] = (
        output["discount_order_share"] * output["recency_ratio_180d"]
    )
    output["recent_orders_per_tenure"] = orders / (
        tenure_months * 30.0 + 1.0
    )
    return output


def engineer_delivery_synthetic(frame: pd.DataFrame) -> pd.DataFrame:
    """Add safe delivery features to the synthetic task table."""
    output = frame.copy()
    promised = output["promised_delivery_days"].clip(lower=0)
    distance = output["distance_km"].clip(lower=0)
    weight = output["package_weight_g"].clip(lower=0)
    output["estimated_duration_days"] = promised
    output["estimated_duration_log1p"] = np.log1p(promised)
    output["distance_per_promised_day"] = distance / (promised + 1.0)
    output["weight_per_promised_day"] = weight / (promised + 1.0)
    output["carrier_load_x_distance"] = (
        output["carrier_load_index"] * distance
    )
    output["rating_x_promised_days"] = (
        output["seller_historical_rating"] * promised
    )
    return output


def _aggregate_items(
    items: pd.DataFrame,
    products: pd.DataFrame,
) -> pd.DataFrame:
    item_aggregates = items.groupby("order_id", as_index=False).agg(
        item_count=("order_item_id", "count"),
        total_price=("price", "sum"),
        total_freight=("freight_value", "sum"),
        average_item_price=("price", "mean"),
        average_freight=("freight_value", "mean"),
        distinct_sellers=("seller_id", "nunique"),
        distinct_products=("product_id", "nunique"),
    )
    item_product = items.merge(
        products[
            [
                "product_id",
                "product_category_name",
                "product_weight_g",
                "product_length_cm",
                "product_height_cm",
                "product_width_cm",
            ]
        ],
        on="product_id",
        how="left",
    )
    item_product["volume_cm3"] = (
        item_product["product_length_cm"]
        * item_product["product_height_cm"]
        * item_product["product_width_cm"]
    )
    product_aggregates = item_product.groupby(
        "order_id", as_index=False
    ).agg(
        total_weight_g=("product_weight_g", "sum"),
        maximum_weight_g=("product_weight_g", "max"),
        total_volume_cm3=("volume_cm3", "sum"),
        average_volume_cm3=("volume_cm3", "mean"),
        distinct_categories=("product_category_name", "nunique"),
    )
    return item_aggregates.merge(
        product_aggregates, on="order_id", how="outer"
    )


def engineer_delivery_olist(
    orders: pd.DataFrame,
    items: pd.DataFrame,
    products: pd.DataFrame,
) -> pd.DataFrame:
    """Create a leakage-safe Olist delivery dataset."""
    orders = orders.copy()
    for column in [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]:
        orders[column] = pd.to_datetime(orders[column], errors="coerce")

    delivered = orders.loc[
        (orders["order_status"] == "delivered")
        & orders["order_delivered_customer_date"].notna()
        & orders["order_estimated_delivery_date"].notna()
    ].copy()
    delivered["late_delivery"] = (
        delivered["order_delivered_customer_date"]
        > delivered["order_estimated_delivery_date"]
    ).astype(int)

    delivered["purchase_date"] = delivered[
        "order_purchase_timestamp"
    ].dt.normalize()
    delivered["purchase_weekday"] = delivered[
        "order_purchase_timestamp"
    ].dt.dayofweek
    delivered["purchase_month"] = delivered[
        "order_purchase_timestamp"
    ].dt.month
    delivered["purchase_quarter"] = delivered[
        "order_purchase_timestamp"
    ].dt.quarter
    delivered["purchase_week_of_year"] = delivered[
        "order_purchase_timestamp"
    ].dt.isocalendar().week.astype(int)
    delivered["purchase_day_of_year"] = delivered[
        "order_purchase_timestamp"
    ].dt.dayofyear
    delivered["purchase_hour"] = delivered[
        "order_purchase_timestamp"
    ].dt.hour
    delivered["purchase_is_weekend"] = (
        delivered["purchase_weekday"] >= 5
    ).astype(int)
    delivered["estimated_duration_days"] = (
        delivered["order_estimated_delivery_date"]
        - delivered["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400.0
    delivered["estimated_duration_log1p"] = np.log1p(
        delivered["estimated_duration_days"].clip(lower=0)
    )
    delivered["purchase_to_approval_hours"] = (
        delivered["order_approved_at"]
        - delivered["order_purchase_timestamp"]
    ).dt.total_seconds() / 3600.0
    delivered["approval_to_carrier_hours"] = (
        delivered["order_delivered_carrier_date"]
        - delivered["order_approved_at"]
    ).dt.total_seconds() / 3600.0

    for column in [
        "estimated_duration_days",
        "purchase_to_approval_hours",
        "approval_to_carrier_hours",
    ]:
        delivered.loc[delivered[column] < 0, column] = np.nan

    item_features = _aggregate_items(items, products)
    output = delivered.merge(
        item_features, on="order_id", how="left"
    )
    output["total_order_value"] = (
        output["total_price"].fillna(0)
        + output["total_freight"].fillna(0)
    )
    output["estimated_duration_x_item_count"] = (
        output["estimated_duration_days"] * output["item_count"]
    )
    output["estimated_duration_x_total_weight"] = (
        output["estimated_duration_days"] * output["total_weight_g"]
    )
    output["purchase_to_approval_missing"] = (
        output["purchase_to_approval_hours"].isna().astype(int)
    )
    output["approval_to_carrier_missing"] = (
        output["approval_to_carrier_hours"].isna().astype(int)
    )

    return output[
        [
            "order_id",
            "customer_id",
            "purchase_date",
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
            "late_delivery",
        ]
    ]


def engineer_product_demand(frame: pd.DataFrame) -> pd.DataFrame:
    """Create chronological, past-only demand features."""
    output = frame.copy()
    output["date"] = pd.to_datetime(output["date"], errors="raise")
    output = output.sort_values(["product_id", "date"]).reset_index(drop=True)
    grouped = output.groupby("product_id", sort=False)["units_sold"]
    output["lag_1"] = grouped.shift(1)
    output["lag_7"] = grouped.shift(7)
    output["lag_14"] = grouped.shift(14)

    past = grouped.shift(1)
    output["_past_units"] = past
    output["rolling_7_mean"] = output.groupby(
        "product_id", sort=False
    )["_past_units"].transform(
        lambda values: values.rolling(7, min_periods=7).mean()
    )
    output["rolling_14_mean"] = output.groupby(
        "product_id", sort=False
    )["_past_units"].transform(
        lambda values: values.rolling(14, min_periods=14).mean()
    )
    output["rolling_7_std"] = output.groupby(
        "product_id", sort=False
    )["_past_units"].transform(
        lambda values: values.rolling(7, min_periods=7).std()
    )
    output["rolling_14_std"] = output.groupby(
        "product_id", sort=False
    )["_past_units"].transform(
        lambda values: values.rolling(14, min_periods=14).std()
    )
    output["rolling_7_min"] = output.groupby(
        "product_id", sort=False
    )["_past_units"].transform(
        lambda values: values.rolling(7, min_periods=7).min()
    )
    output["rolling_14_max"] = output.groupby(
        "product_id", sort=False
    )["_past_units"].transform(
        lambda values: values.rolling(14, min_periods=14).max()
    )
    output.drop(columns=["_past_units"], inplace=True)

    output["weekday"] = output["date"].dt.dayofweek
    output["month"] = output["date"].dt.month
    output["quarter"] = output["date"].dt.quarter
    output["week_of_year"] = output["date"].dt.isocalendar().week.astype(int)
    output["day_of_year"] = output["date"].dt.dayofyear
    output["is_weekend"] = (output["weekday"] >= 5).astype(int)
    output["is_month_start"] = output["date"].dt.is_month_start.astype(int)
    output["is_month_end"] = output["date"].dt.is_month_end.astype(int)
    output["season"] = output["month"].map(
        {12: "winter", 1: "winter", 2: "winter",
         3: "spring", 4: "spring", 5: "spring",
         6: "summer", 7: "summer", 8: "summer",
         9: "fall", 10: "fall", 11: "fall"}
    )
    output["weekday_sin"] = np.sin(2 * np.pi * output["weekday"] / 7)
    output["weekday_cos"] = np.cos(2 * np.pi * output["weekday"] / 7)
    output["month_sin"] = np.sin(2 * np.pi * output["month"] / 12)
    output["month_cos"] = np.cos(2 * np.pi * output["month"] / 12)

    required_history = [
        "lag_1", "lag_7", "lag_14", "rolling_7_mean",
        "rolling_14_mean", "rolling_7_std", "rolling_14_std",
        "rolling_7_min", "rolling_14_max",
    ]
    output = output.dropna(subset=required_history).reset_index(drop=True)
    output = output.sort_values(["date", "product_id"]).reset_index(drop=True)
    return output


def _lead_source_group(origin: Any) -> str:
    value = str(origin).lower().strip()
    if value in {"paid_search", "display"}:
        return "paid"
    if value == "organic_search":
        return "organic"
    if value == "social":
        return "social"
    if value == "direct_traffic":
        return "direct"
    if value == "referral":
        return "referral"
    if value == "email":
        return "email"
    if value in {"unknown", "nan", ""}:
        return "unknown"
    return "other"


def engineer_marketing_conversion(
    leads: pd.DataFrame,
    closed_deals: pd.DataFrame,
) -> pd.DataFrame:
    """Create first-contact features and a closed-deal conversion target."""
    output = leads.copy()
    output["first_contact_date"] = pd.to_datetime(
        output["first_contact_date"], errors="raise"
    )
    output["origin"] = output["origin"].fillna("unknown")
    output["lead_source_group"] = output["origin"].map(_lead_source_group)
    output["lead_source_is_paid"] = (
        output["lead_source_group"] == "paid"
    ).astype(int)
    output["lead_source_is_organic"] = (
        output["lead_source_group"] == "organic"
    ).astype(int)
    output["lead_source_is_social"] = (
        output["lead_source_group"] == "social"
    ).astype(int)
    output["lead_source_is_direct"] = (
        output["lead_source_group"] == "direct"
    ).astype(int)
    output["lead_source_is_referral"] = (
        output["lead_source_group"] == "referral"
    ).astype(int)
    output["lead_source_is_email"] = (
        output["lead_source_group"] == "email"
    ).astype(int)
    output["lead_source_is_unknown"] = (
        output["lead_source_group"] == "unknown"
    ).astype(int)
    output["origin_landing_page_interaction"] = (
        output["origin"].astype(str)
        + "__"
        + output["landing_page_id"].astype(str)
    )

    parsed = output["first_contact_date"]
    output["contact_weekday"] = parsed.dt.dayofweek
    output["contact_month"] = parsed.dt.month
    output["contact_quarter"] = parsed.dt.quarter
    output["contact_week_of_year"] = parsed.dt.isocalendar().week.astype(int)
    output["contact_day_of_year"] = parsed.dt.dayofyear
    output["contact_is_weekend"] = (output["contact_weekday"] >= 5).astype(int)
    output["contact_is_month_start"] = parsed.dt.is_month_start.astype(int)
    output["contact_is_month_end"] = parsed.dt.is_month_end.astype(int)
    output["contact_weekday_sin"] = np.sin(
        2 * np.pi * output["contact_weekday"] / 7
    )
    output["contact_weekday_cos"] = np.cos(
        2 * np.pi * output["contact_weekday"] / 7
    )
    output["contact_month_sin"] = np.sin(
        2 * np.pi * output["contact_month"] / 12
    )
    output["contact_month_cos"] = np.cos(
        2 * np.pi * output["contact_month"] / 12
    )

    closed = closed_deals[["mql_id", "won_date"]].copy()
    closed["won_date"] = pd.to_datetime(closed["won_date"], errors="raise")
    output = output.merge(closed, on="mql_id", how="left")
    output["converted_to_closed_deal"] = (
        output["won_date"].notna()
        & (output["won_date"] >= output["first_contact_date"])
    ).astype(int)
    temporally_invalid = (
        output["won_date"].notna()
        & (output["won_date"] < output["first_contact_date"])
    )
    output = output.loc[~temporally_invalid].copy()
    output["conversion_target_available"] = (
        output["won_date"].notna()
    ).astype(int)
    return output


def engineer_review_sentiment(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Clean review text and add reusable text-statistical features."""
    output = frame.copy()
    output["review_text_cleaned"] = output["review_text"].map(
        clean_review_text
    )
    cleaned = output["review_text_cleaned"]
    tokens = cleaned.str.split()
    output["text_length_chars"] = cleaned.str.len()
    output["text_length_words"] = tokens.map(len)
    output["unique_word_count"] = tokens.map(lambda values: len(set(values)))
    output["avg_word_length"] = tokens.map(
        lambda values: (
            float(np.mean([len(value) for value in values]))
            if values else 0.0
        )
    )
    output["sentence_count"] = output["review_text"].fillna("").map(
        lambda text: max(1, len(re.findall(r"[.!?]+", str(text))))
    )
    output["exclamation_count"] = output["review_text"].fillna("").map(
        lambda text: str(text).count("!")
    )
    output["question_count"] = output["review_text"].fillna("").map(
        lambda text: str(text).count("?")
    )
    output["uppercase_ratio"] = output["review_text"].fillna("").map(
        lambda text: (
            sum(character.isupper() for character in str(text))
            / max(1, sum(character.isalpha() for character in str(text)))
        )
    )
    output["negation_word_count"] = tokens.map(
        lambda values: sum(value in NEGATION_WORDS for value in values)
    )
    output["positive_word_count"] = tokens.map(
        lambda values: sum(value in POSITIVE_WORDS for value in values)
    )
    output["negative_word_count"] = tokens.map(
        lambda values: sum(value in NEGATIVE_WORDS for value in values)
    )
    output["sentiment_word_ratio"] = (
        output["positive_word_count"] + output["negative_word_count"]
    ) / (output["text_length_words"] + 1.0)
    return output


def top_word_frequency(
    frame: pd.DataFrame,
    text_column: str = "review_text_cleaned",
    limit: int = 100,
) -> pd.DataFrame:
    """Compute training-only word frequency and document frequency."""
    counter: Counter[str] = Counter()
    document_counter: Counter[str] = Counter()
    for text in frame[text_column].fillna(""):
        words = str(text).split()
        counter.update(words)
        document_counter.update(set(words))
    rows = [
        {
            "word": word,
            "frequency": count,
            "document_frequency": document_counter[word],
        }
        for word, count in counter.most_common(limit)
    ]
    return pd.DataFrame(rows)


def verify_feature_frame(
    frame: pd.DataFrame,
    feature_columns: list[str],
    invalid_negative_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Return concrete missing, infinite, duplicate, and invalid checks."""
    invalid_negative_columns = invalid_negative_columns or []
    missing = frame[feature_columns].isna().sum()
    infinite = frame[feature_columns].select_dtypes(
        include=[np.number]
    ).apply(lambda values: np.isinf(values).sum())
    invalid_negative = {}
    for column in invalid_negative_columns:
        if column in frame.columns:
            invalid_negative[column] = int(
                (pd.to_numeric(frame[column], errors="coerce") < 0).sum()
            )
    return {
        "row_count": int(len(frame)),
        "column_count": int(len(frame.columns)),
        "feature_count": int(len(feature_columns)),
        "missing_values": {
            column: int(value)
            for column, value in missing.items()
            if value > 0
        },
        "infinite_values": {
            column: int(value)
            for column, value in infinite.items()
            if value > 0
        },
        "invalid_negative_values": invalid_negative,
        "exact_duplicate_rows": int(frame.duplicated().sum()),
    }
