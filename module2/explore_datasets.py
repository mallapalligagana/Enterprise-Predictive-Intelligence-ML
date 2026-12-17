from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(__file__).resolve().parent


PURPOSES = {
    "olist_customers_dataset.csv": "Customer identifiers and customer location.",
    "olist_geolocation_dataset.csv": "ZIP-prefix latitude/longitude and location names.",
    "olist_orders_dataset.csv": "Order lifecycle timestamps and order status.",
    "olist_order_items_dataset.csv": "Order-item product, seller, price, and freight details.",
    "olist_order_payments_dataset.csv": "Order payment method, installments, and values.",
    "olist_order_reviews_dataset.csv": "Order review scores and optional review text.",
    "olist_products_dataset.csv": "Product attributes, category, dimensions, and weight.",
    "olist_sellers_dataset.csv": "Seller identifiers and seller location.",
    "product_category_name_translation.csv": "Portuguese-to-English product category mapping.",
    "olist_marketing_qualified_leads_dataset.csv": "Marketing-qualified lead acquisition details.",
    "olist_closed_deals_dataset.csv": "Won-deal seller and sales qualification attributes.",
    "delivery_delay_training.csv": "Synthetic delivery-delay baseline training data.",
    "review_sentiment_training.csv": "Labeled synthetic review sentiment examples.",
    "review_sentiment_unlabeled.csv": "Unlabeled synthetic review text for inference.",
    "daily_product_demand.csv": "Daily synthetic product demand observations.",
    "customer_retention_features.csv": "Customer snapshot features and 90-day purchase label.",
    "model_monitoring_drift_sample.csv": "Monthly feature-summary monitoring observations.",
}


KEY_COLUMNS = {
    "olist_customers_dataset.csv": ["customer_id"],
    "olist_geolocation_dataset.csv": [
        "geolocation_zip_code_prefix",
        "geolocation_lat",
        "geolocation_lng",
    ],
    "olist_orders_dataset.csv": ["order_id"],
    "olist_order_items_dataset.csv": ["order_id", "order_item_id"],
    "olist_order_payments_dataset.csv": ["order_id", "payment_sequential"],
    "olist_order_reviews_dataset.csv": ["review_id"],
    "olist_products_dataset.csv": ["product_id"],
    "olist_sellers_dataset.csv": ["seller_id"],
    "product_category_name_translation.csv": ["product_category_name"],
    "olist_marketing_qualified_leads_dataset.csv": ["mql_id"],
    "olist_closed_deals_dataset.csv": ["mql_id"],
    "delivery_delay_training.csv": ["delivery_id"],
    "review_sentiment_training.csv": ["review_id"],
    "review_sentiment_unlabeled.csv": ["review_id"],
    "daily_product_demand.csv": ["product_id", "date"],
    "customer_retention_features.csv": ["customer_id", "snapshot_date"],
    "model_monitoring_drift_sample.csv": ["monitoring_month", "feature_name"],
}


TASK_ASSESSMENTS = [
    {
        "task": "Delivery delay",
        "dataset": "delivery_delay_training.csv",
        "target": "late_delivery",
        "target_type": "binary classification",
        "target_evidence": "The column is a 0/1 label; delay_days is an outcome-derived companion.",
        "feature_sufficiency": "Sufficient for a baseline: distance, weight, seller rating, carrier load, weekday, weather, region, and promised duration.",
        "target_leakage": "actual_delivery_days and delay_days directly encode the outcome and must not be used to predict late_delivery.",
        "temporal_leakage": "No timestamps exist. Actual delivery duration is post-outcome; use only pre-dispatch features and a time-aware validation split where timestamps become available.",
    },
    {
        "task": "Review sentiment",
        "dataset": "review_sentiment_training.csv",
        "target": "sentiment_label",
        "target_type": "multiclass classification",
        "target_evidence": "The labeled training table contains sentiment_label; review_sentiment_unlabeled.csv has no label.",
        "feature_sufficiency": "Sufficient for a text baseline from review_text; language and source_type are ancillary metadata.",
        "target_leakage": "No separate feature directly repeats the label. Sentiment words in review_text are the intended signal.",
        "temporal_leakage": "No review timestamp exists, so chronology cannot be enforced. Avoid random splitting only if future review data is expected; otherwise use a document-level split.",
    },
    {
        "task": "Daily product demand",
        "dataset": "daily_product_demand.csv",
        "target": "units_sold",
        "target_type": "daily regression / forecasting",
        "target_evidence": "units_sold is the only outcome-like numeric column.",
        "feature_sufficiency": "Sufficient for a simple baseline: product, date, weekday, month, and promotion flag. It lacks price, inventory, and external demand drivers.",
        "target_leakage": "No obvious target leakage. day_of_week and month are date-derived features, not outcomes.",
        "temporal_leakage": "Use chronological train/validation/test splits by date. Random splits would allow future observations to influence training.",
    },
    {
        "task": "Customer retention",
        "dataset": "customer_retention_features.csv",
        "target": "no_purchase_next_90d",
        "target_type": "binary classification",
        "target_evidence": "The column is a 0/1 target for no purchase in the next 90 days.",
        "feature_sufficiency": "Sufficient for a baseline: tenure, recent orders, value, recency, discounts, returns, support, sessions, and email opt-in.",
        "target_leakage": "No obvious direct target copy. Verify that all feature aggregates are strictly as of snapshot_date.",
        "temporal_leakage": "The label is future-looking. Split chronologically by snapshot_date and prevent customer overlap across splits where possible.",
    },
    {
        "task": "Model monitoring / drift",
        "dataset": "model_monitoring_drift_sample.csv",
        "target": "None explicit",
        "target_type": "monitoring, not supervised prediction",
        "target_evidence": "The table contains monitoring_month, feature_name, mean_value, and sample_count; there is no drift label or prediction target.",
        "feature_sufficiency": "Not sufficient for supervised modelling. It can support descriptive drift monitoring only if a reference distribution or explicit drift label is added.",
        "target_leakage": "Not applicable until a target is defined. mean_value is an observed summary metric, not a label.",
        "temporal_leakage": "monitoring_month is temporal, but there is no reference period or label. Define baseline/reference windows before drift analysis.",
    },
]


def format_example(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = str(value)
    return text[:120]


def summarize_column(series: pd.Series) -> dict[str, Any]:
    non_null = series.dropna()
    examples = non_null.head(3).map(format_example).tolist()
    return {
        "dtype": str(series.dtype),
        "missing_count": int(series.isna().sum()),
        "missing_percent": round(float(series.isna().mean() * 100), 4),
        "non_null_count": int(series.notna().sum()),
        "unique_count": int(series.nunique(dropna=True)),
        "example_values": " | ".join(examples),
    }


def date_range(frame: pd.DataFrame) -> tuple[str, str]:
    date_columns = [
        column
        for column in frame.columns
        if "date" in column.lower()
        or "timestamp" in column.lower()
        or column.lower() == "monitoring_month"
    ]
    dates: list[pd.Series] = []
    for column in date_columns:
        parsed = pd.to_datetime(frame[column], errors="coerce")
        if parsed.notna().any():
            dates.append(parsed)
    if not dates:
        return "", ""
    combined = pd.concat(dates, ignore_index=True).dropna()
    return str(combined.min()), str(combined.max())


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows._"
    headers = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        values = [str(value).replace("|", "\\|").replace("\n", " ") for value in row]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_files = sorted(
        path
        for path in ROOT.rglob("*.csv")
        if OUTPUT_DIR not in path.parents
    )
    if not csv_files:
        raise RuntimeError(f"No CSV files found under {ROOT}")

    inventory_rows: list[dict[str, Any]] = []
    profile_rows: list[dict[str, Any]] = []
    duplicate_rows: list[dict[str, Any]] = []
    target_rows: list[dict[str, Any]] = []
    target_summary_rows: list[dict[str, Any]] = []
    demand_stats_rows: list[dict[str, Any]] = []

    for csv_path in csv_files:
        frame = pd.read_csv(csv_path, low_memory=False)
        name = csv_path.name
        relative_path = csv_path.relative_to(ROOT).as_posix()
        duplicate_count = int(frame.duplicated().sum())
        key_columns = KEY_COLUMNS.get(name, [])
        key_duplicates = 0
        key_duplicate_detail = ""
        if key_columns and all(column in frame.columns for column in key_columns):
            key_duplicates = int(frame.duplicated(subset=key_columns, keep=False).sum())
            key_duplicate_detail = ", ".join(key_columns)

        first_date, last_date = date_range(frame)
        inventory_rows.append(
            {
                "dataset": name,
                "relative_path": relative_path,
                "purpose": PURPOSES.get(name, "Purpose not defined."),
                "rows": len(frame),
                "columns": len(frame.columns),
                "full_duplicate_records": duplicate_count,
                "key_duplicate_records": key_duplicates,
                "key_columns_checked": key_duplicate_detail,
                "missing_cells": int(frame.isna().sum().sum()),
                "missing_percent": round(float(frame.isna().mean().mean() * 100), 4),
                "first_date": first_date,
                "last_date": last_date,
            }
        )

        for column in frame.columns:
            summary = summarize_column(frame[column])
            profile_rows.append(
                {
                    "dataset": name,
                    "column": column,
                    **summary,
                }
            )

        for task in TASK_ASSESSMENTS:
            if task["dataset"] != name or task["target"] == "None explicit":
                continue
            target_column = task["target"]
            if target_column not in frame.columns:
                continue
            for value, count in frame[target_column].value_counts(dropna=False).items():
                target_summary_rows.append(
                    {
                        "task": task["task"],
                        "dataset": name,
                        "target": target_column,
                        "target_value": str(value),
                        "count": int(count),
                        "percent": round(float(count / len(frame) * 100), 4),
                    }
                )
            if task["dataset"] == "daily_product_demand.csv":
                demand_values = frame[target_column].dropna()
                demand_stats_rows.append(
                    {
                        "task": task["task"],
                        "target": target_column,
                        "minimum": int(demand_values.min()),
                        "maximum": int(demand_values.max()),
                        "mean": round(float(demand_values.mean()), 4),
                        "median": round(float(demand_values.median()), 4),
                        "standard_deviation": round(float(demand_values.std()), 4),
                    }
                )

        duplicate_rows.append(
            {
                "dataset": name,
                "exact_duplicate_rows": duplicate_count,
                "key_duplicate_rows": key_duplicates,
                "key_columns": key_duplicate_detail,
            }
        )

    inventory = pd.DataFrame(inventory_rows)
    profiles = pd.DataFrame(profile_rows)
    duplicates = pd.DataFrame(duplicate_rows)
    targets = pd.DataFrame(TASK_ASSESSMENTS)
    target_summary = pd.DataFrame(target_summary_rows)
    demand_stats = pd.DataFrame(demand_stats_rows)

    inventory.to_csv(OUTPUT_DIR / "dataset_inventory.csv", index=False)
    profiles.to_csv(OUTPUT_DIR / "column_profile.csv", index=False)
    duplicates.to_csv(OUTPUT_DIR / "duplicate_summary.csv", index=False)
    targets.to_csv(OUTPUT_DIR / "target_and_leakage_assessment.csv", index=False)
    target_summary.to_csv(OUTPUT_DIR / "target_summary.csv", index=False)

    task_overview = targets[
        ["task", "dataset", "target", "target_type", "target_evidence"]
    ].copy()
    task_overview.columns = [
        "Prediction task",
        "Dataset",
        "Target",
        "Target type",
        "Evidence",
    ]

    five_task_datasets = {
        row["dataset"]: row
        for row in TASK_ASSESSMENTS
    }
    feature_sufficiency_rows = []
    for row in TASK_ASSESSMENTS:
        dataset = row["dataset"]
        dataset_info = inventory.loc[inventory["dataset"] == dataset].iloc[0]
        feature_sufficiency_rows.append(
            {
                "Task": row["task"],
                "Dataset": dataset,
                "Rows": int(dataset_info["rows"]),
                "Columns": int(dataset_info["columns"]),
                "Assessment": row["feature_sufficiency"],
            }
        )

    report_lines = [
        "# Module 2: Dataset Exploration Report",
        "",
        f"Generated from **{len(csv_files)} CSV datasets** under the project root.",
        "No source datasets were modified.",
        "",
        "## Executive summary",
        "",
        "- Four supplementary datasets have explicit supervised targets: delivery delay, review sentiment, daily demand, and customer retention.",
        "- The model-monitoring sample is not a supervised training table: it has no explicit target or drift label.",
        "- The Olist datasets provide rich relational context for joins, but the supplementary task tables are already feature-engineered and can support baseline modelling.",
        "- The most important leakage risks are `actual_delivery_days`/`delay_days` for delivery delay and future information in the 90-day retention label.",
        "- The demand table supports chronological splitting. The retention table has only one snapshot date, so it cannot support chronological holdout validation as currently structured.",
        "",
        "## Dataset inventory",
        "",
        markdown_table(inventory),
        "",
        "## Five prediction-task target assessment",
        "",
        markdown_table(task_overview),
        "",
        "### Target distributions",
        "",
        markdown_table(target_summary[target_summary["target"] != "units_sold"]),
        "",
        "Demand target statistics:",
        "",
        markdown_table(demand_stats),
        "",
        "The full per-value distribution, including all demand values, is in `target_summary.csv`.",
        "",
        "## Feature sufficiency",
        "",
        markdown_table(pd.DataFrame(feature_sufficiency_rows)),
        "",
        "## Leakage and temporal-risk assessment",
        "",
    ]
    for row in TASK_ASSESSMENTS:
        report_lines.extend(
            [
                f"### {row['task']}",
                "",
                f"- **Target:** `{row['target']}` ({row['target_type']})",
                f"- **Target leakage:** {row['target_leakage']}",
                f"- **Temporal leakage:** {row['temporal_leakage']}",
                "",
            ]
        )

    report_lines.extend(
        [
            "## Column schemas and data types",
            "",
            markdown_table(
                profiles[
                    [
                        "dataset",
                        "column",
                        "dtype",
                        "missing_count",
                        "missing_percent",
                        "unique_count",
                    ]
                ]
            ),
            "",
            "## Data-quality findings",
            "",
            "The detailed missing-value and duplicate results are in `column_profile.csv` and `duplicate_summary.csv`. "
            "The table below summarizes dataset-level findings.",
            "",
            markdown_table(
                inventory[
                    [
                        "dataset",
                        "rows",
                        "columns",
                        "missing_cells",
                        "missing_percent",
                        "full_duplicate_records",
                        "key_duplicate_records",
                    ]
                ]
            ),
            "",
            "## Modelling recommendations",
            "",
            "1. **Delivery delay:** remove `actual_delivery_days` and `delay_days`; use a pre-dispatch-only feature set.",
            "2. **Review sentiment:** use review text; keep `language` and `source_type` only if they are available at inference.",
            "3. **Demand:** use chronological splits by date and include lag/rolling features only if generated from past observations.",
            "4. **Retention:** enforce snapshot-date cutoffs and use chronological, customer-disjoint splits.",
            "5. **Monitoring:** first define a reference baseline and explicit drift label/threshold; the current sample cannot train a supervised classifier.",
            "",
            "## Output files",
            "",
            "- `dataset_inventory.csv`: dataset purpose, dimensions, missingness, duplicates, and date ranges.",
            "- `column_profile.csv`: per-column dtype, missingness, cardinality, and examples.",
            "- `duplicate_summary.csv`: exact and key duplicate counts.",
            "- `target_and_leakage_assessment.csv`: target, sufficiency, leakage, and temporal risk by task.",
            "- `target_summary.csv`: target class/value counts and percentages.",
            "- `dataset_exploration_report.md`: this comprehensive report.",
            "",
        ]
    )

    (OUTPUT_DIR / "dataset_exploration_report.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
