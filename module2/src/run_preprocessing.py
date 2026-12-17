from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from module2.src.preprocessing import (  # noqa: E402
    RANDOM_STATE,
    add_date_features,
    build_tabular_pipeline,
    build_text_pipeline,
    chronological_split,
    clean_text_series,
    save_pipeline,
    save_splits,
    write_json,
)


MODULE2_DIR = PROJECT_ROOT / "module2"
OUTPUT_DIR = MODULE2_DIR / "outputs"
PIPELINE_DIR = OUTPUT_DIR / "pipelines"
DATA_DIR = OUTPUT_DIR / "cleaned_datasets"


def random_splits(
    frame: pd.DataFrame,
    target: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train, temporary = train_test_split(
        frame,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=frame[target],
    )
    validation, test = train_test_split(
        temporary,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=temporary[target],
    )
    return train, validation, test


def fit_and_save_tabular(
    task_name: str,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    target: str,
    features: list[str],
    numerical_columns: list[str],
    categorical_columns: list[str],
    clip_columns: list[str],
) -> dict[str, Any]:
    pipeline = build_tabular_pipeline(
        numerical_columns=numerical_columns,
        categorical_columns=categorical_columns,
        clip_columns=clip_columns,
    )
    pipeline.fit(train[features])
    pipeline_path = PIPELINE_DIR / f"{task_name}_pipeline.joblib"
    save_pipeline(pipeline, pipeline_path)

    splits = {
        "train": train[features + [target]],
        "validation": validation[features + [target]],
        "test": test[features + [target]],
    }
    save_splits(DATA_DIR, task_name, splits)
    return {
        "pipeline": pipeline_path.relative_to(PROJECT_ROOT).as_posix(),
        "features": features,
        "target": target,
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,
        "clip_columns": clip_columns,
    }


def customer_retention() -> dict[str, Any]:
    frame = pd.read_csv(PROJECT_ROOT / "customer_retention_features.csv")
    target = "no_purchase_next_90d"
    numerical = [
        "tenure_months",
        "orders_last_180d",
        "avg_order_value",
        "days_since_last_order",
        "discount_order_share",
        "returns_last_180d",
        "support_tickets_last_180d",
        "sessions_last_30d",
    ]
    categorical = ["marketing_email_opt_in"]
    features = numerical + categorical
    train, validation, test = random_splits(frame, target)
    manifest = fit_and_save_tabular(
        "customer_retention",
        train,
        validation,
        test,
        target,
        features,
        numerical,
        categorical,
        ["avg_order_value", "days_since_last_order"],
    )
    manifest["split_method"] = (
        "stratified random split; all rows share one snapshot date"
    )
    manifest["boundary"] = "target predicts no purchase in next 90 days"
    manifest["excluded_columns"] = ["customer_id", "snapshot_date", target]
    return manifest


def delivery_delay() -> dict[str, Any]:
    frame = pd.read_csv(PROJECT_ROOT / "delivery_delay_training.csv")
    target = "late_delivery"
    numerical = [
        "distance_km",
        "package_weight_g",
        "seller_historical_rating",
        "carrier_load_index",
        "order_weekday",
        "promised_delivery_days",
    ]
    categorical = ["weather_at_dispatch", "region"]
    features = numerical + categorical
    train, validation, test = random_splits(frame, target)
    manifest = fit_and_save_tabular(
        "delivery_delay",
        train,
        validation,
        test,
        target,
        features,
        numerical,
        categorical,
        ["distance_km", "package_weight_g"],
    )
    manifest["split_method"] = "stratified random split; no timestamp available"
    manifest["excluded_columns"] = [
        "delivery_id",
        "actual_delivery_days",
        "delay_days",
        target,
    ]
    return manifest


def product_demand() -> dict[str, Any]:
    frame = pd.read_csv(PROJECT_ROOT / "daily_product_demand.csv")
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    frame = add_date_features(frame, "date", "date")
    target = "units_sold"
    numerical = [
        "date_year",
        "date_month",
        "date_day",
        "date_day_of_week",
        "date_week_of_year",
        "date_day_of_year",
        "date_is_month_end",
        "date_is_month_start",
        "promotion_flag",
    ]
    categorical = ["product_id"]
    features = numerical + categorical
    train, validation, test = chronological_split(frame, "date")
    manifest = fit_and_save_tabular(
        "product_demand",
        train,
        validation,
        test,
        target,
        features,
        numerical,
        categorical,
        [],
    )
    manifest["split_method"] = "chronological split by unique date"
    manifest["excluded_columns"] = ["date", "day_of_week", "month", target]
    manifest["date_range"] = {
        "train": [str(train["date"].min()), str(train["date"].max())],
        "validation": [
            str(validation["date"].min()),
            str(validation["date"].max()),
        ],
        "test": [str(test["date"].min()), str(test["date"].max())],
    }
    return manifest


def review_sentiment() -> dict[str, Any]:
    training = pd.read_csv(PROJECT_ROOT / "review_sentiment_training.csv")
    unlabeled = pd.read_csv(PROJECT_ROOT / "review_sentiment_unlabeled.csv")
    training["review_text"] = clean_text_series(training["review_text"])
    unlabeled["review_text"] = clean_text_series(unlabeled["review_text"])
    target = "sentiment_label"
    train, validation, test = random_splits(training, target)
    pipeline = build_text_pipeline()
    pipeline.fit(train["review_text"])
    pipeline_path = PIPELINE_DIR / "review_sentiment_pipeline.joblib"
    save_pipeline(pipeline, pipeline_path)
    save_splits(
        DATA_DIR,
        "review_sentiment",
        {
            "train": train[["review_id", "review_text", target]],
            "validation": validation[["review_id", "review_text", target]],
            "test": test[["review_id", "review_text", target]],
        },
    )
    unlabeled.to_csv(
        DATA_DIR / "review_sentiment_unlabeled_cleaned.csv",
        index=False,
    )
    return {
        "pipeline": pipeline_path.relative_to(PROJECT_ROOT).as_posix(),
        "features": ["review_text"],
        "target": target,
        "split_method": "stratified random split",
        "excluded_columns": ["review_id", "language", "source_type", target],
        "cleaning": "lowercase, HTML/URL removal, punctuation removal, whitespace normalization",
        "tfidf": "1-2 grams, min_df=2, max_df=.95, sublinear TF",
    }


def marketing_conversion() -> dict[str, Any]:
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
    leads["first_contact_date"] = pd.to_datetime(
        leads["first_contact_date"], errors="raise"
    )
    closed["won_date"] = pd.to_datetime(closed["won_date"], errors="raise")
    closed_key = closed[["mql_id", "won_date"]]
    joined = leads.merge(closed_key, on="mql_id", how="left")
    joined["converted_to_closed_deal"] = (
        joined["won_date"].notna()
        & (joined["won_date"] >= joined["first_contact_date"])
    ).astype(int)
    temporally_invalid = (
        joined["won_date"].notna()
        & (joined["won_date"] < joined["first_contact_date"])
    )
    joined = joined.loc[~temporally_invalid].copy()
    joined = add_date_features(
        joined, "first_contact_date", "contact"
    )
    target = "converted_to_closed_deal"
    numerical = [
        "contact_year",
        "contact_month",
        "contact_day",
        "contact_day_of_week",
        "contact_week_of_year",
        "contact_day_of_year",
        "contact_is_month_end",
        "contact_is_month_start",
    ]
    categorical = ["landing_page_id", "origin"]
    features = numerical + categorical
    train, validation, test = chronological_split(
        joined, "first_contact_date"
    )
    manifest = fit_and_save_tabular(
        "marketing_conversion",
        train,
        validation,
        test,
        target,
        features,
        numerical,
        categorical,
        [],
    )
    manifest["split_method"] = "chronological split by first-contact date"
    manifest["target_definition"] = (
        "1 when a closed-deal record exists for mql_id and won_date is "
        "on or after first_contact_date; otherwise 0"
    )
    manifest["excluded_columns"] = [
        "mql_id",
        "first_contact_date",
        "won_date",
        "seller_id",
        "sdr_id",
        "sr_id",
        "business_segment",
        "lead_type",
        "lead_behaviour_profile",
        "has_company",
        "has_gtin",
        "average_stock",
        "business_type",
        "declared_product_catalog_size",
        "declared_monthly_revenue",
        target,
    ]
    manifest["temporally_invalid_rows_excluded"] = int(
        temporally_invalid.sum()
    )
    manifest["target_counts"] = {
        str(key): int(value)
        for key, value in joined[target].value_counts().sort_index().items()
    }
    return manifest


def write_decisions(manifests: dict[str, Any]) -> None:
    decisions = {
        "random_state": RANDOM_STATE,
        "train_fraction": 0.70,
        "validation_fraction": 0.15,
        "test_fraction": 0.15,
        "missing_values": (
            "Numerical columns use training-data median imputation; "
            "categorical columns use training-data most-frequent imputation."
        ),
        "outliers": (
            "Selected skewed numerical columns are clipped to training-data "
            "1st/99th percentiles, then RobustScaler is fitted."
        ),
        "encoding": "OneHotEncoder(handle_unknown='ignore')",
        "training_only": (
            "Every imputer, quantile threshold, scaler, encoder, and TF-IDF "
            "vocabulary is fitted on training partitions only."
        ),
        "tasks": manifests,
    }
    write_json(OUTPUT_DIR / "preprocessing_decisions.json", decisions)

    lines = [
        "# Module 2 Preprocessing Decisions",
        "",
        "All transformations are fitted on training data only.",
        "",
        "## General decisions",
        "",
        "- Numerical missing values: training-data median.",
        "- Categorical missing values: training-data most-frequent value.",
        "- Selected skewed features: train-data 1st/99th percentile clipping.",
        "- Numerical scaling: RobustScaler fitted on training data.",
        "- Categorical encoding: one-hot encoding with unknown categories ignored.",
        "- Random splits use `random_state=42` and target stratification.",
        "- Time-series and funnel splits are chronological by unique dates.",
        "",
        "## Task decisions",
        "",
    ]
    for task_name, manifest in manifests.items():
        lines.extend(
            [
                f"### {task_name}",
                "",
                f"- Split: {manifest['split_method']}",
                f"- Target: `{manifest['target']}`",
                f"- Features: {', '.join(manifest['features'])}",
                f"- Excluded: {', '.join(manifest['excluded_columns'])}",
                "",
            ]
        )
    lines.extend(
        [
            "## Marketing conversion target",
            "",
            "The target is `converted_to_closed_deal`: 1 when an MQL has a "
            "closed-deal record and `won_date` is on/after "
            "`first_contact_date`; otherwise 0.",
            "",
            "Closed-deal attributes are excluded because they are observed "
            "after conversion and would leak the target. One row with "
            "`won_date` before `first_contact_date` is excluded as "
            "temporally inconsistent.",
            "",
        ]
    )
    (OUTPUT_DIR / "preprocessing_decisions.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PIPELINE_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    manifests = {
        "customer_retention": customer_retention(),
        "delivery_delay": delivery_delay(),
        "product_demand": product_demand(),
        "review_sentiment": review_sentiment(),
        "marketing_conversion": marketing_conversion(),
    }
    write_json(
        OUTPUT_DIR / "pipeline_manifest.json",
        {"pipelines": manifests},
    )
    write_decisions(manifests)

    print(
        json.dumps(
            {
                "output_dir": str(OUTPUT_DIR),
                "tasks": list(manifests),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
