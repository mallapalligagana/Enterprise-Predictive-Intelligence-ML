from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_selection import (
    SelectKBest,
    f_classif,
    f_regression,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from module2.src.preprocessing import RANDOM_STATE  # noqa: E402


MODULE2_DIR = PROJECT_ROOT / "module2"
OUTPUT_DIR = MODULE2_DIR / "outputs"
ENGINEERED_DIR = OUTPUT_DIR / "engineered_datasets"
CLEANED_DIR = OUTPUT_DIR / "cleaned_datasets"
PIPELINE_DIR = OUTPUT_DIR / "pipelines"
REPORT_DIR = MODULE2_DIR / "reports"
HEATMAP_DIR = REPORT_DIR / "correlation_heatmaps"
SELECTION_DIR = REPORT_DIR / "selected_features"


TASK_SPECS: dict[str, dict[str, Any]] = {
    "customer_retention": {
        "target": "no_purchase_next_90d",
        "task_type": "classification",
        "source": "customer_retention_engineered.csv",
        "numeric": [
            "tenure_months", "orders_last_180d", "avg_order_value",
            "days_since_last_order", "discount_order_share",
            "returns_last_180d", "support_tickets_last_180d",
            "sessions_last_30d", "purchase_frequency_per_month",
            "purchase_frequency_per_tenure_month", "total_spending_estimate",
            "spending_per_tenure_month", "recency_score",
            "recency_ratio_180d", "sessions_per_day_30d",
            "customer_activity_index", "returns_per_order",
            "support_tickets_per_order", "discount_x_recency",
            "recent_orders_per_tenure",
        ],
        "categorical": ["marketing_email_opt_in"],
        "domain_keep": [
            "orders_last_180d", "days_since_last_order",
            "total_spending_estimate", "purchase_frequency_per_month",
            "recency_score",
        ],
        "leakage_columns": [
            "customer_id", "snapshot_date", "no_purchase_next_90d",
        ],
        "preserve_random_split": True,
        "base_columns": [
            "tenure_months", "orders_last_180d", "avg_order_value",
            "days_since_last_order", "discount_order_share",
            "returns_last_180d", "support_tickets_last_180d",
            "sessions_last_30d", "marketing_email_opt_in",
            "no_purchase_next_90d",
        ],
    },
    "delivery_delay": {
        "target": "late_delivery",
        "task_type": "classification",
        "source": "delivery_delay_synthetic_engineered.csv",
        "numeric": [
            "distance_km", "package_weight_g", "seller_historical_rating",
            "carrier_load_index", "order_weekday",
            "promised_delivery_days", "estimated_duration_days",
            "estimated_duration_log1p", "distance_per_promised_day",
            "weight_per_promised_day", "carrier_load_x_distance",
            "rating_x_promised_days",
        ],
        "categorical": ["weather_at_dispatch", "region"],
        "domain_keep": [
            "distance_km", "seller_historical_rating", "carrier_load_index",
            "promised_delivery_days",
        ],
        "leakage_columns": [
            "delivery_id", "actual_delivery_days", "delay_days", "late_delivery",
        ],
        "preserve_random_split": True,
        "base_columns": [
            "distance_km", "package_weight_g", "seller_historical_rating",
            "carrier_load_index", "order_weekday", "weather_at_dispatch",
            "region", "promised_delivery_days", "late_delivery",
        ],
    },
    "product_demand": {
        "target": "units_sold",
        "task_type": "regression",
        "source": "product_demand_engineered.csv",
        "numeric": [
            "lag_1", "lag_7", "lag_14", "rolling_7_mean",
            "rolling_14_mean", "rolling_7_std", "rolling_14_std",
            "rolling_7_min", "rolling_14_max", "weekday", "month",
            "quarter", "week_of_year", "day_of_year", "is_weekend",
            "is_month_start", "is_month_end", "weekday_sin",
            "weekday_cos", "month_sin", "month_cos", "promotion_flag",
        ],
        "categorical": ["product_id", "season"],
        "domain_keep": [
            "lag_1", "lag_7", "lag_14", "rolling_7_mean",
            "rolling_14_mean", "promotion_flag",
        ],
        "leakage_columns": ["units_sold"],
        "preserve_random_split": False,
    },
    "marketing_conversion": {
        "target": "converted_to_closed_deal",
        "task_type": "classification",
        "source": "marketing_conversion_engineered.csv",
        "numeric": [
            "lead_source_is_paid", "lead_source_is_organic",
            "lead_source_is_social", "lead_source_is_direct",
            "lead_source_is_referral", "lead_source_is_email",
            "lead_source_is_unknown", "contact_weekday", "contact_month",
            "contact_quarter", "contact_week_of_year",
            "contact_day_of_year", "contact_is_weekend",
            "contact_is_month_start", "contact_is_month_end",
            "contact_weekday_sin", "contact_weekday_cos",
            "contact_month_sin", "contact_month_cos",
        ],
        "categorical": [
            "origin", "landing_page_id", "lead_source_group",
            "origin_landing_page_interaction",
        ],
        "domain_keep": [
            "lead_source_group", "origin", "contact_month",
            "contact_weekday", "lead_source_is_paid",
            "lead_source_is_organic",
        ],
        "leakage_columns": [
            "mql_id", "won_date", "seller_id", "sdr_id", "sr_id",
            "business_segment", "lead_type", "lead_behaviour_profile",
            "has_company", "has_gtin", "average_stock", "business_type",
            "declared_product_catalog_size", "declared_monthly_revenue",
            "conversion_target_available", "converted_to_closed_deal",
        ],
        "preserve_random_split": False,
    },
    "review_sentiment": {
        "target": "sentiment_label",
        "task_type": "classification",
        "source": "review_sentiment_training_engineered.csv",
        "numeric": [
            "text_length_chars", "text_length_words", "unique_word_count",
            "avg_word_length", "sentence_count", "exclamation_count",
            "question_count", "uppercase_ratio", "negation_word_count",
            "positive_word_count", "negative_word_count",
            "sentiment_word_ratio",
        ],
        "categorical": [],
        "domain_keep": [
            "text_length_words", "negation_word_count",
        ],
        "leakage_columns": ["review_id", "sentiment_label"],
        "preserve_random_split": True,
        "base_columns": ["review_id", "review_text", "sentiment_label"],
    },
}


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
    return train.copy(), validation.copy(), test.copy()


def _read_existing_split(task: str, split: str) -> pd.DataFrame:
    return pd.read_csv(CLEANED_DIR / f"{task}_{split}_cleaned.csv")


def _assert_same_frame(
    candidate: pd.DataFrame,
    existing: pd.DataFrame,
    columns: list[str],
    task: str,
    split: str,
) -> None:
    actual = candidate[columns].reset_index(drop=True)
    expected = existing[columns].reset_index(drop=True)
    if not actual.equals(expected):
        raise AssertionError(
            f"{task} {split} split differs from existing preprocessing output"
        )


def make_task_splits(
    task: str,
    frame: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    spec = TASK_SPECS[task]
    target = spec["target"]
    if spec["preserve_random_split"]:
        if task == "review_sentiment":
            frame = frame.copy()
            frame["review_text"] = frame["review_text_cleaned"]
        train, validation, test = random_splits(frame, target)
        if "base_columns" in spec:
            for name, candidate in [
                ("train", train),
                ("validation", validation),
                ("test", test),
            ]:
                _assert_same_frame(
                    candidate,
                    _read_existing_split(task, name),
                    spec["base_columns"],
                    task,
                    name,
                )
        return {
            "train": train,
            "validation": validation,
            "test": test,
        }

    if task == "product_demand":
        saved = {
            name: _read_existing_split(task, name)
            for name in ("train", "validation", "test")
        }
        date_sets: dict[str, set[pd.Timestamp]] = {}
        for name, split_frame in saved.items():
            date_sets[name] = set(
                pd.to_datetime(
                    split_frame[["date_year", "date_month", "date_day"]]
                    .rename(
                        columns={
                            "date_year": "year",
                            "date_month": "month",
                            "date_day": "day",
                        }
                    )
                    .assign(day=lambda value: value["day"].astype(int))
                    .assign(month=lambda value: value["month"].astype(int))
                    .assign(year=lambda value: value["year"].astype(int)),
                    errors="raise",
                )
            )
        frame = frame.copy()
        frame["date"] = pd.to_datetime(frame["date"], errors="raise")
        return {
            name: frame.loc[frame["date"].isin(dates)].copy()
            for name, dates in date_sets.items()
        }

    if task == "marketing_conversion":
        frame = frame.copy()
        frame["first_contact_date"] = pd.to_datetime(
            frame["first_contact_date"], errors="raise"
        )
        previous = {
            name: _read_existing_split(task, name)
            for name in ("train", "validation", "test")
        }
        split_dates: dict[str, set[pd.Timestamp]] = {}
        for name, split_frame in previous.items():
            split_dates[name] = set(
                pd.to_datetime(
                    {
                        "year": split_frame["contact_year"].astype(int),
                        "month": split_frame["contact_month"].astype(int),
                        "day": split_frame["contact_day"].astype(int),
                    },
                    errors="raise",
                )
            )
        splits = {
            name: frame.loc[
                frame["first_contact_date"].isin(dates)
            ].copy()
            for name, dates in split_dates.items()
        }
        for name, split_frame in splits.items():
            if len(split_frame) != len(previous[name]):
                raise AssertionError(
                    f"Marketing {name} dates/counts do not match previous split"
                )
        return splits

    raise ValueError(f"No split rule defined for {task}")


def _prepare_feature_frame(
    task: str,
    train: pd.DataFrame,
    non_train: list[pd.DataFrame],
) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray]:
    spec = TASK_SPECS[task]
    numeric = spec["numeric"]
    categorical = spec["categorical"]
    for column in numeric + categorical:
        if column not in train.columns:
            raise KeyError(f"{task}: missing configured feature {column}")

    numeric_imputer = SimpleImputer(strategy="median")
    numeric_train = numeric_imputer.fit_transform(
        train[numeric].apply(pd.to_numeric, errors="coerce")
    ) if numeric else np.empty((len(train), 0))
    numeric_others = [
        numeric_imputer.transform(
            split[numeric].apply(pd.to_numeric, errors="coerce")
        )
        if numeric else np.empty((len(split), 0))
        for split in non_train
    ]

    names: list[str] = list(numeric)
    if categorical:
        categorical_imputer = SimpleImputer(strategy="most_frequent")
        categorical_train = categorical_imputer.fit_transform(
            train[categorical].astype("object")
        )
        categorical_others = [
            categorical_imputer.transform(
                split[categorical].astype("object")
            )
            for split in non_train
        ]
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
            drop=None,
        )
        encoded_train = encoder.fit_transform(categorical_train)
        encoded_others = [
            encoder.transform(values) for values in categorical_others
        ]
        encoded_names = encoder.get_feature_names_out(categorical).tolist()
        names.extend(encoded_names)
        x_train = np.hstack([numeric_train, encoded_train])
        x_others = [
            np.hstack([numeric_values, categorical_values])
            for numeric_values, categorical_values in zip(
                numeric_others, encoded_others
            )
        ]
        discrete_mask = np.asarray(
            [False] * len(numeric) + [True] * len(encoded_names)
        )
    else:
        x_train = numeric_train
        x_others = numeric_others
        discrete_mask = np.zeros(len(names), dtype=bool)

    if task == "review_sentiment":
        vectorizer = joblib.load(
            PIPELINE_DIR / "review_sentiment_pipeline.joblib"
        )
        text_train = vectorizer.transform(train["review_text_cleaned"])
        text_others = [
            vectorizer.transform(split["review_text_cleaned"])
            for split in non_train
        ]
        tfidf_names = [
            f"tfidf:{name}"
            for name in vectorizer.named_steps["tfidf"].get_feature_names_out()
        ]
        x_train = sparse.hstack(
            [sparse.csr_matrix(x_train), text_train], format="csr"
        ).toarray()
        x_others = [
            sparse.hstack(
                [sparse.csr_matrix(features), text_features],
                format="csr",
            ).toarray()
            for features, text_features in zip(x_others, text_others)
        ]
        names.extend(tfidf_names)
        discrete_mask = np.concatenate(
            [discrete_mask, np.zeros(len(tfidf_names), dtype=bool)]
        )

    return (
        np.asarray(x_train, dtype=float),
        names,
        discrete_mask,
        np.asarray(x_others[0], dtype=float) if x_others else np.empty((0, len(names))),
    )


def _all_transformed_splits(
    task: str,
    splits: dict[str, pd.DataFrame],
) -> tuple[np.ndarray, list[str], np.ndarray]:
    train = splits["train"]
    non_train = [splits["validation"], splits["test"]]
    x_train, names, discrete_mask, _ = _prepare_feature_frame(
        task, train, non_train
    )
    return x_train, names, discrete_mask


def _selector_scores(
    task: str,
    x_train: np.ndarray,
    y_train: pd.Series,
    names: list[str],
    discrete_mask: np.ndarray,
) -> tuple[pd.DataFrame, int, int]:
    spec = TASK_SPECS[task]
    is_classification = spec["task_type"] == "classification"
    score_function = f_classif if is_classification else f_regression
    k = min(20, x_train.shape[1])
    variable_mask = np.nanstd(x_train, axis=0) > 0
    variable_indices = np.flatnonzero(variable_mask)
    if len(variable_indices):
        selector = SelectKBest(
            score_func=score_function,
            k=min(k, len(variable_indices)),
        )
        selector.fit(x_train[:, variable_indices], y_train)
        variable_scores = np.nan_to_num(
            selector.scores_, nan=0.0, posinf=0.0, neginf=0.0
        )
        f_scores = np.zeros(x_train.shape[1], dtype=float)
        f_scores[variable_indices] = variable_scores
        selected_f = set(
            np.asarray(names)[
                variable_indices[selector.get_support()]
            ].tolist()
        )
    else:
        f_scores = np.zeros(x_train.shape[1], dtype=float)
        selected_f = set()

    mi_sample_size = min(5000, len(y_train))
    if len(y_train) > mi_sample_size:
        row_indices, _ = train_test_split(
            np.arange(len(y_train)),
            train_size=mi_sample_size,
            random_state=RANDOM_STATE,
            stratify=y_train if is_classification else None,
        )
        mi_x = x_train[row_indices]
        mi_y = y_train.iloc[row_indices]
    else:
        mi_x = x_train
        mi_y = y_train

    if is_classification:
        if len(variable_indices):
            variable_mi = mutual_info_classif(
                mi_x[:, variable_indices],
                mi_y,
                discrete_features=discrete_mask[variable_indices],
                random_state=RANDOM_STATE,
            )
        else:
            variable_mi = np.array([])
    else:
        if len(variable_indices):
            variable_mi = mutual_info_regression(
                mi_x[:, variable_indices],
                mi_y,
                discrete_features=discrete_mask[variable_indices],
                random_state=RANDOM_STATE,
            )
        else:
            variable_mi = np.array([])
    mi_scores = np.zeros(x_train.shape[1], dtype=float)
    mi_scores[variable_indices] = variable_mi
    mi_scores = np.nan_to_num(
        mi_scores, nan=0.0, posinf=0.0, neginf=0.0
    )
    mi_top_idx = np.argsort(mi_scores)[::-1][:k]
    selected_mi = set(np.asarray(names)[mi_top_idx].tolist())

    score_frame = pd.DataFrame(
        {
            "task": task,
            "feature": names,
            "selectkbest_score": f_scores,
            "mutual_information_score": mi_scores,
            "selectkbest_selected": [
                name in selected_f for name in names
            ],
            "mutual_information_selected": [
                name in selected_mi for name in names
            ],
        }
    )
    return score_frame, k, len(mi_y)


def _force_domain_features(
    task: str,
    selected: set[str],
    available_names: list[str],
) -> set[str]:
    forced = set()
    for feature in TASK_SPECS[task]["domain_keep"]:
        if feature in available_names:
            forced.add(feature)
            continue
        if feature == "origin":
            forced.update(
                name for name in available_names
                if name.startswith("origin_")
                and not name.startswith(
                    "origin_landing_page_interaction_"
                )
            )
        elif feature == "lead_source_group":
            forced.update(
                name for name in available_names
                if name.startswith("lead_source_group_")
            )
        elif feature in TASK_SPECS[task]["categorical"]:
            forced.update(
                name for name in available_names
                if name.startswith(f"{feature}_")
            )
    return selected | forced


def correlation_analysis(
    task: str,
    train: pd.DataFrame,
    numeric_columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    numeric = train[numeric_columns].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.loc[:, numeric.nunique(dropna=True) > 1]
    numeric = numeric.fillna(numeric.median())
    correlation = numeric.corr(method="pearson").clip(-1.0, 1.0)
    correlation.to_csv(REPORT_DIR / f"{task}_correlation_matrix.csv")

    pairs: list[dict[str, Any]] = []
    columns = correlation.columns.tolist()
    for index, first in enumerate(columns):
        for second in columns[index + 1:]:
            value = float(correlation.loc[first, second])
            if np.isfinite(value):
                pairs.append(
                    {
                        "task": task,
                        "feature_1": first,
                        "feature_2": second,
                        "correlation": value,
                        "absolute_correlation": abs(value),
                        "redundant_candidate": abs(value) >= 0.90,
                    }
                )
    pair_frame = pd.DataFrame(pairs)
    if not pair_frame.empty:
        pair_frame = pair_frame.sort_values(
            "absolute_correlation", ascending=False
        )

    figure_width = min(18, max(8, len(columns) * 0.55))
    fig, axis = plt.subplots(
        figsize=(figure_width, figure_width * 0.82)
    )
    image = axis.imshow(
        correlation.to_numpy(),
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        aspect="auto",
    )
    axis.set_xticks(range(len(columns)))
    axis.set_yticks(range(len(columns)))
    axis.set_xticklabels(columns, rotation=90, fontsize=7)
    axis.set_yticklabels(columns, fontsize=7)
    axis.set_title(f"{task.replace('_', ' ').title()} - train correlation")
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(
        HEATMAP_DIR / f"{task}_correlation_heatmap.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)
    return correlation, pair_frame


def calculate_vif(
    task: str,
    train: pd.DataFrame,
    numeric_columns: list[str],
) -> pd.DataFrame:
    values = train[numeric_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    values = values.loc[:, values.nunique(dropna=True) > 1]
    values = values.fillna(values.median())
    if values.shape[1] < 2:
        return pd.DataFrame(
            columns=["task", "feature", "vif", "multicollinearity_flag"]
        )

    matrix = values.to_numpy(dtype=float)
    means = matrix.mean(axis=0)
    stds = matrix.std(axis=0)
    nonconstant = stds > 0
    matrix = (matrix[:, nonconstant] - means[nonconstant]) / stds[nonconstant]
    names = values.columns[nonconstant].tolist()
    correlation = matrix.T @ matrix / len(matrix)
    result: list[dict[str, Any]] = []
    for index, feature in enumerate(names):
        other_indices = [position for position in range(len(names)) if position != index]
        correlations = correlation[index, other_indices]
        other_correlation = correlation[np.ix_(other_indices, other_indices)]
        r_squared = float(
            correlations
            @ np.linalg.pinv(other_correlation, hermitian=True)
            @ correlations
        )
        r_squared = min(max(r_squared, 0.0), 1.0)
        vif = (
            float("inf")
            if r_squared >= 0.999999
            else 1.0 / max(1.0 - r_squared, 1e-12)
        )
        result.append(
            {
                "task": task,
                "feature": feature,
                "vif": vif,
                "multicollinearity_flag": (
                    "severe" if vif > 10 else "moderate" if vif > 5 else "low"
                ),
            }
        )
    return pd.DataFrame(result).sort_values("vif", ascending=False)


def class_imbalance_report(
    splits: dict[str, pd.DataFrame],
    task: str,
    target: str,
) -> tuple[list[dict[str, Any]], dict[str, float] | None]:
    if TASK_SPECS[task]["task_type"] != "classification":
        return [], None
    results: list[dict[str, Any]] = []
    for split_name, frame in splits.items():
        counts = frame[target].value_counts(dropna=False)
        total = len(frame)
        for label, count in counts.items():
            results.append(
                {
                    "task": task,
                    "split": split_name,
                    "class": str(label),
                    "count": int(count),
                    "percentage": float(count / total * 100),
                    "split_resampled": False,
                }
            )
    train_counts = splits["train"][target].value_counts()
    smallest_share = float(train_counts.min() / train_counts.sum())
    largest_ratio = float(train_counts.max() / train_counts.min())
    use_weights = smallest_share < 0.20 or largest_ratio >= 4
    weights = None
    if use_weights:
        weights = {
            str(label): float(
                len(splits["train"])
                / (len(train_counts) * count)
            )
            for label, count in train_counts.items()
        }
    for row in results:
        row["recommended_training_class_weight"] = (
            weights.get(row["class"]) if weights else None
        )
        row["handling_recommendation"] = (
            "class_weight='balanced' for training only"
            if weights
            else "no class weighting; imbalance does not justify it"
        )
    return results, weights


def target_counts(frame: pd.DataFrame, target: str) -> dict[str, int]:
    return {
        str(label): int(count)
        for label, count in frame[target].value_counts().sort_index().items()
    }


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows._"
    headers = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        values = [
            (
                "n/a"
                if pd.isna(value)
                else str(value).replace("|", "\\|").replace("\n", " ")
            )
            for value in row
        ]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    HEATMAP_DIR.mkdir(parents=True, exist_ok=True)
    SELECTION_DIR.mkdir(parents=True, exist_ok=True)

    all_pairs: list[pd.DataFrame] = []
    all_vif: list[pd.DataFrame] = []
    all_scores: list[pd.DataFrame] = []
    class_rows: list[dict[str, Any]] = []
    split_rows: list[dict[str, Any]] = []
    leakage_rows: list[dict[str, Any]] = []
    selection_manifest: dict[str, Any] = {}
    task_splits: dict[str, dict[str, pd.DataFrame]] = {}

    for task, spec in TASK_SPECS.items():
        frame = pd.read_csv(ENGINEERED_DIR / spec["source"])
        splits = make_task_splits(task, frame)
        task_splits[task] = splits
        train = splits["train"]

        # Demand and marketing split ownership is validated against the
        # established preprocessing artifacts, not re-randomized.
        if task == "product_demand":
            for name, split_frame in splits.items():
                saved = _read_existing_split(task, name)
                expected_dates = pd.to_datetime(
                    {
                        "year": saved["date_year"].astype(int),
                        "month": saved["date_month"].astype(int),
                        "day": saved["date_day"].astype(int),
                    }
                )
                if not set(split_frame["date"]).issubset(set(expected_dates)):
                    raise AssertionError(
                        f"Product demand {name} escaped established date partition"
                    )

        numeric_for_correlation = [
            column for column in spec["numeric"]
            if column in train.columns
        ]
        correlation, pair_frame = correlation_analysis(
            task, train, numeric_for_correlation
        )
        if not pair_frame.empty:
            all_pairs.append(pair_frame)
        vif_frame = calculate_vif(
            task, train, numeric_for_correlation
        )
        if not vif_frame.empty:
            all_vif.append(vif_frame)

        x_train, names, discrete_mask = _all_transformed_splits(
            task, splits
        )
        score_frame, k, mi_sample_size = _selector_scores(
            task,
            x_train,
            train[spec["target"]],
            names,
            discrete_mask,
        )
        domain_features = _force_domain_features(task, set(), names)
        selectk_best = set(
            score_frame.loc[
                score_frame["selectkbest_selected"], "feature"
            ]
        ) | domain_features
        mutual = set(
            score_frame.loc[
                score_frame["mutual_information_selected"], "feature"
            ]
        ) | domain_features
        score_frame["domain_feature_preserved"] = [
            name in domain_features for name in names
        ]
        score_frame["selectkbest_selected"] = [
            name in selectk_best for name in names
        ]
        score_frame["mutual_information_selected"] = [
            name in mutual for name in names
        ]
        score_frame["low_univariate_relevance_candidate"] = (
            score_frame["selectkbest_score"]
            <= score_frame["selectkbest_score"].quantile(0.25)
        ) & ~score_frame["domain_feature_preserved"]
        all_scores.append(score_frame)

        task_selection = {
            "task_type": spec["task_type"],
            "target": spec["target"],
            "training_only_fit": True,
            "top_k_before_domain_preservation": k,
            "mutual_information_training_sample_size": mi_sample_size,
            "selectkbest_selected": sorted(selectk_best),
            "mutual_information_selected": sorted(mutual),
            "domain_features_preserved": sorted(domain_features),
            "not_a_model": True,
        }
        selection_manifest[task] = task_selection
        for method, selected in [
            ("selectkbest", selectk_best),
            ("mutual_information", mutual),
        ]:
            pd.DataFrame(
                {"task": task, "method": method, "selected_feature": sorted(selected)}
            ).to_csv(
                SELECTION_DIR / f"{task}_{method}_selected.csv",
                index=False,
            )

        imbalance, class_weights = class_imbalance_report(
            splits, task, spec["target"]
        )
        class_rows.extend(imbalance)
        if class_weights is not None:
            selection_manifest[task]["recommended_class_weights"] = class_weights

        for split_name, split_frame in splits.items():
            date_col = {
                "product_demand": "date",
                "marketing_conversion": "first_contact_date",
            }.get(task)
            dates = None
            if date_col:
                parsed = pd.to_datetime(split_frame[date_col], errors="coerce")
                dates = (str(parsed.min()), str(parsed.max()))
            split_rows.append(
                {
                    "task": task,
                    "split": split_name,
                    "rows": int(len(split_frame)),
                    "target_counts": target_counts(
                        split_frame, spec["target"]
                    ) if spec["task_type"] == "classification" else {},
                    "date_min": dates[0] if dates else "",
                    "date_max": dates[1] if dates else "",
                    "resampled": False,
                    "preprocessing_fit_on": "train only",
                }
            )

        all_columns = set(frame.columns)
        present_forbidden = sorted(
            all_columns & set(spec["leakage_columns"])
        )
        forbidden_features = sorted(
            set(spec["numeric"] + spec["categorical"])
            & set(spec["leakage_columns"])
        )
        leakage_rows.append(
            {
                "task": task,
                "target": spec["target"],
                "model_input_columns": ", ".join(
                    spec["numeric"] + spec["categorical"]
                ),
                "forbidden_columns_present_in_source": ", ".join(present_forbidden),
                "forbidden_columns_in_model_inputs": ", ".join(forbidden_features),
                "existing_split_preserved": True,
                "target_excluded_from_inputs": spec["target"] not in (
                    spec["numeric"] + spec["categorical"]
                ),
                "future_outcome_fields_excluded": not forbidden_features,
                "chronology_preserved": (
                    task in {"product_demand", "marketing_conversion"}
                ),
                "chronology_status": (
                    "strict chronological split"
                    if task in {"product_demand", "marketing_conversion"}
                    else "not applicable; existing stratified split retained"
                ),
                "prediction_as_of": {
                    "customer_retention": "snapshot_date",
                    "delivery_delay": (
                        "dispatch for synthetic data; carrier handoff for Olist "
                        "approval-to-carrier duration feature"
                    ),
                    "product_demand": "each product-date forecast origin",
                    "marketing_conversion": "first_contact_date",
                    "review_sentiment": "review text observation",
                }[task],
                "customer_snapshot_limitation": (
                    "all rows share 2024-01-01; chronological validation unavailable"
                    if task == "customer_retention"
                    else ""
                ),
                "leakage_notes": (
                    "conversion_target_available is a target proxy and is excluded; "
                    "closed-deal attributes are not inputs; zeros may be right-censored"
                    if task == "marketing_conversion"
                    else (
                        "actual customer-delivery timestamp is target-only; the "
                        "carrier handoff timestamp is used only for elapsed-time "
                        "features and defines the Olist scoring cutoff"
                        if task == "delivery_delay"
                        else (
                            "lags and rolling windows are shifted to use past values only"
                            if task == "product_demand"
                            else (
                                "review labels are excluded; text and derived text statistics only"
                                if task == "review_sentiment"
                                else "snapshot_date and customer identifier are excluded"
                            )
                        )
                    )
                ),
            }
        )

    pd.concat(all_pairs, ignore_index=True).to_csv(
        REPORT_DIR / "correlation_pair_analysis.csv", index=False
    )
    pd.concat(all_vif, ignore_index=True).to_csv(
        REPORT_DIR / "multicollinearity_vif.csv", index=False
    )
    scores = pd.concat(all_scores, ignore_index=True)
    scores.to_csv(REPORT_DIR / "feature_selection_scores.csv", index=False)
    scores.loc[
        scores["low_univariate_relevance_candidate"]
    ].to_csv(REPORT_DIR / "low_relevance_candidates.csv", index=False)
    pd.DataFrame(class_rows).to_csv(
        REPORT_DIR / "class_imbalance_report.csv", index=False
    )
    pd.DataFrame(split_rows).to_csv(
        REPORT_DIR / "final_dataset_split_summary.csv", index=False
    )
    pd.DataFrame(leakage_rows).to_csv(
        REPORT_DIR / "leakage_verification_report.csv", index=False
    )
    (SELECTION_DIR / "selected_features.json").write_text(
        json.dumps(selection_manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    high_pairs = pd.concat(all_pairs, ignore_index=True)
    high_pairs = high_pairs.loc[
        high_pairs["redundant_candidate"]
    ].copy()
    high_pairs.to_csv(
        REPORT_DIR / "redundant_feature_pairs.csv", index=False
    )

    correlation_report = [
        "# Correlation Analysis Report",
        "",
        "All correlations use numerical input features from the task training partitions only. Target columns are excluded.",
        "",
    ]
    for task in TASK_SPECS:
        pairs = high_pairs.loc[high_pairs["task"] == task].head(15)
        correlation_report.extend(
            [
                f"## {task.replace('_', ' ').title()}",
                "",
                f"- Heatmap: `correlation_heatmaps/{task}_correlation_heatmap.png`",
                f"- Matrix: `{task}_correlation_matrix.csv`",
                "",
                "Highest-correlation pairs (|r| >= 0.90):",
                "",
                markdown_table(
                    pairs[
                        ["feature_1", "feature_2", "correlation"]
                    ].round(4)
                ) if not pairs.empty else "_No pairs crossed the threshold._",
                "",
            ]
        )
    (REPORT_DIR / "correlation_analysis_report.md").write_text(
        "\n".join(correlation_report), encoding="utf-8"
    )

    vif_frame = pd.concat(all_vif, ignore_index=True)
    vif_report = [
        "# Multicollinearity Report",
        "",
        "VIF is calculated on numerical model inputs in each training partition. Values above 10 are flagged severe and values from 5 through 10 are flagged moderate. VIF identifies redundancy, not leakage or feature quality.",
        "",
        markdown_table(
            vif_frame.loc[vif_frame["multicollinearity_flag"] != "low"]
            .groupby("task", group_keys=False)
            .head(12)[["task", "feature", "vif", "multicollinearity_flag"]]
            .replace([np.inf], "infinity")
        ),
        "",
        "See `multicollinearity_vif.csv` for every numerical feature.",
        "",
    ]
    (REPORT_DIR / "multicollinearity_report.md").write_text(
        "\n".join(vif_report), encoding="utf-8"
    )

    selection_report = [
        "# Feature Selection Report",
        "",
        "Selection scores are fitted on train partitions only. Top-20 univariate features per method are retained alongside protected domain features. Low univariate scores are screening signals, not a basis for blindly deleting domain features.",
        "",
    ]
    for task, details in selection_manifest.items():
        task_scores = scores.loc[scores["task"] == task]
        low_candidates = (
            task_scores.loc[
                task_scores["low_univariate_relevance_candidate"]
            ]
            .sort_values("selectkbest_score")
            .head(5)["feature"]
            .tolist()
        )
        selection_report.extend(
            [
                f"## {task.replace('_', ' ').title()}",
                "",
                f"- SelectKBest retained {len(details['selectkbest_selected'])} transformed features.",
                f"- Mutual Information retained {len(details['mutual_information_selected'])} transformed features.",
                f"- Domain features preserved: {', '.join(details['domain_features_preserved']) or 'none'}",
                f"- Lowest-scoring non-protected candidates for review: {', '.join(low_candidates) or 'none'}",
                f"- SelectKBest: {', '.join(details['selectkbest_selected'])}",
                f"- Mutual Information: {', '.join(details['mutual_information_selected'])}",
                "",
            ]
        )
    selection_report.extend(
        [
            "Detailed scores and low-relevance candidates are in `feature_selection_scores.csv` and `low_relevance_candidates.csv`.",
            "",
        ]
    )
    (REPORT_DIR / "feature_selection_report.md").write_text(
        "\n".join(selection_report), encoding="utf-8"
    )
    (REPORT_DIR / "selected_feature_lists.md").write_text(
        "\n".join(selection_report), encoding="utf-8"
    )

    class_frame = pd.DataFrame(class_rows)
    class_frame.to_csv(
        REPORT_DIR / "class_imbalance_report.csv", index=False
    )
    class_report = [
        "# Class Imbalance Report",
        "",
        "Class distributions are shown separately for existing train, validation, and test splits. No samples were resampled. Recommended class weights are calculated from training labels only and are recommendations for a future model-training step.",
        "",
        markdown_table(
            class_frame[
                [
                    "task", "split", "class", "count", "percentage",
                    "recommended_training_class_weight",
                    "handling_recommendation",
                ]
            ].drop_duplicates()
        ),
        "",
    ]
    (REPORT_DIR / "class_imbalance_report.md").write_text(
        "\n".join(class_report), encoding="utf-8"
    )

    split_frame = pd.DataFrame(split_rows)
    split_frame.to_csv(
        REPORT_DIR / "final_dataset_split_summary.csv", index=False
    )
    split_report = [
        "# Final Dataset Split Summary",
        "",
        "Existing customer, delivery, and review random splits were reproduced and checked against the saved preprocessing outputs. Product demand uses its established chronological date boundaries; marketing uses its established first-contact date partitions.",
        "",
        markdown_table(split_frame),
        "",
        "No validation or test rows were resampled or used to fit imputers, encoders, or selectors.",
        "",
    ]
    (REPORT_DIR / "final_dataset_split_summary.md").write_text(
        "\n".join(split_report), encoding="utf-8"
    )

    leakage_frame = pd.DataFrame(leakage_rows)
    leakage_frame.to_csv(
        REPORT_DIR / "leakage_verification_report.csv", index=False
    )
    leakage_report = [
        "# Leakage Verification Report",
        "",
        "The listed model input columns are checked against excluded identifiers, targets, post-outcome fields, and temporal proxies.",
        "",
        markdown_table(
            leakage_frame[
                [
                    "task", "target", "target_excluded_from_inputs",
                    "future_outcome_fields_excluded",
                    "existing_split_preserved", "chronology_status",
                    "prediction_as_of",
                    "forbidden_columns_present_in_source",
                    "forbidden_columns_in_model_inputs",
                    "customer_snapshot_limitation", "leakage_notes",
                ]
            ]
        ),
        "",
        "Marketing conversion zeros are based on absence of a linked closed deal in the supplied export and may include right-censored leads; establish a fixed follow-up window before model training.",
        "",
    ]
    (REPORT_DIR / "leakage_verification_report.md").write_text(
        "\n".join(leakage_report), encoding="utf-8"
    )

    class_weights_summary = {
        task: details.get("recommended_class_weights")
        for task, details in selection_manifest.items()
    }
    report_lines = [
        "# Module 2 Step 4: Feature Analysis and Selection",
        "",
        "All statistics, imputers, encoders, SelectKBest scores, and mutual-information scores are calculated from each task's existing training partition only. Validation and test partitions are not resampled or used to fit selection.",
        "",
        "## Correlation analysis",
        "",
        "Training-only Pearson correlation matrices and heatmaps are saved per task. Pairs with absolute correlation at least 0.90 are flagged as redundant candidates, not automatically dropped.",
        "",
        "## Multicollinearity",
        "",
        "VIF is calculated on numerical model-input columns only. VIF > 10 is flagged severe; 5-10 moderate. High VIF is reported for review and does not automatically remove protected domain features.",
        "",
        "## Feature selection",
        "",
        "SelectKBest uses ANOVA F scores for classification and F-regression for demand, using the full training split. Mutual information uses classification or regression scoring as appropriate, with a reproducible maximum 5,000-row sample from the training split for runtime. Top 20 transformed features per method are selected where available, then domain-specific features are retained. Results are univariate screening, not proof of causal or predictive utility.",
        "",
        "Categorical variables are imputed and one-hot encoded using training data only. TF-IDF features are from the existing train-fitted review text pipeline. `conversion_target_available` is deliberately excluded because it is a direct proxy for conversion.",
        "",
        "## Class imbalance",
        "",
        "Class counts and recommended training weights are reported in `class_imbalance_report.csv`. No SMOTE or other resampling was applied; no models are being trained. Any suggested class weights are intended for training only.",
        "",
        "Recommended weights by task:",
        "",
    ]
    for task, weights in class_weights_summary.items():
        report_lines.append(f"- **{task}:** {weights or 'None'}")
    report_lines.extend(
        [
            "",
            "## Temporal and leakage controls",
            "",
            "- Product demand remains split by the exact established date partitions; feature selection uses the training partition only.",
            "- Marketing conversion remains split by the existing first-contact date partitions. Closed-deal fields and `conversion_target_available` are excluded from features.",
            "- Customer retention retains the existing stratified split. Every record has snapshot date 2024-01-01, so a temporal holdout cannot be constructed from the supplied data.",
            "- Demand lags and rolling averages use only preceding product observations; initial rows without a full 14-day history remain excluded.",
            "- Review target labels are excluded from all input feature lists.",
            "- For Olist delivery, `approval_to_carrier_hours` is known at carrier handoff, so this feature set's scoring point is carrier handoff. It must be removed if the intended scoring point is earlier (for example, order purchase). Actual customer-delivery timestamp is target-only.",
            "- See `leakage_verification_report.csv` for column-level safeguards.",
            "",
            "## Reports and artifacts",
            "",
            "- `correlation_analysis_report.md`, `correlation_pair_analysis.csv`, and task-specific correlation matrices/heatmaps",
            "- `multicollinearity_report.md` and `multicollinearity_vif.csv`",
            "- `feature_selection_report.md`, `selected_feature_lists.md`, detailed scores, and `selected_features/`",
            "- `class_imbalance_report.md` and `class_imbalance_report.csv`",
            "- `final_dataset_split_summary.md` and `final_dataset_split_summary.csv`",
            "- `leakage_verification_report.md` and `leakage_verification_report.csv`",
            "- `step4_feature_analysis_manifest.json`",
            "",
        ]
    )
    (REPORT_DIR / "step4_feature_analysis_report.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )
    (REPORT_DIR / "step4_feature_analysis_manifest.json").write_text(
        json.dumps(
            {
                "tasks": selection_manifest,
                "reports_directory": REPORT_DIR.as_posix(),
                "models_trained": False,
                "resampling_applied": False,
                "weights_recommended": class_weights_summary,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "reports_directory": str(REPORT_DIR),
                "tasks_analyzed": list(TASK_SPECS),
                "rows_of_selection_scores": int(len(scores)),
                "heatmaps": len(list(HEATMAP_DIR.glob("*.png"))),
                "models_trained": False,
                "resampling_applied": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
