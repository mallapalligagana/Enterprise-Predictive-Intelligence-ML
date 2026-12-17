from __future__ import annotations

import json
import platform
import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import OneHotEncoder, RobustScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from module2.src.preprocessing import RANDOM_STATE  # noqa: E402


MODULE2_DIR = PROJECT_ROOT / "module2"
OUTPUT_DIR = MODULE2_DIR / "outputs"
CLEANED_DIR = OUTPUT_DIR / "cleaned_datasets"
ENGINEERED_DIR = OUTPUT_DIR / "engineered_datasets"
PIPELINE_DIR = OUTPUT_DIR / "pipelines"
REPORT_DIR = MODULE2_DIR / "reports"
MODEL_DIR = MODULE2_DIR / "models"
CONFUSION_DIR = REPORT_DIR / "confusion_matrices"
FORECAST_DIR = REPORT_DIR / "forecast_comparison"
IMPORTANCE_DIR = REPORT_DIR / "feature_importance"


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )


def selected_names(task: str) -> list[str]:
    selection = load_json(
        REPORT_DIR / "selected_features" / "selected_features.json"
    )[task]
    return sorted(
        set(selection["selectkbest_selected"])
        | set(selection["mutual_information_selected"])
        | set(selection["domain_features_preserved"])
    )


def clean_selected_matrix(
    task: str,
    raw_feature_names: list[str],
    selected: list[str],
) -> tuple[list[int], list[str], list[str]]:
    aliases: dict[str, str] = {}
    if task == "marketing_conversion":
        aliases = {
            "contact_weekday": "contact_day_of_week",
        }
    mapped = [aliases.get(name, name) for name in selected]
    indexes = [
        index for index, name in enumerate(raw_feature_names)
        if name in set(mapped)
    ]
    used = [raw_feature_names[index] for index in indexes]
    available = set(raw_feature_names)
    unmatched = sorted(
        name for name, mapped_name in zip(selected, mapped)
        if mapped_name not in available
    )
    if not indexes:
        raise ValueError(f"No selected transformed features available for {task}")
    return indexes, used, unmatched


def transformed_splits(
    task: str,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, pd.Series],
    list[str],
    list[str],
    dict[str, Any],
]:
    manifest = load_json(OUTPUT_DIR / "pipeline_manifest.json")["pipelines"]
    task_info = manifest[task]
    target = task_info["target"]
    input_columns = task_info["features"]
    preprocessor = joblib.load(
        PIPELINE_DIR / f"{task}_pipeline.joblib"
    )
    transformed_names = preprocessor.get_feature_names_out().tolist()
    selected = selected_names(task)
    aliases = (
        {"contact_weekday": "contact_day_of_week"}
        if task == "marketing_conversion"
        else {}
    )
    mapped_selection = {
        aliases.get(feature, feature): feature
        for feature in selected
    }

    engineered_name = {
        "customer_retention": "customer_retention_engineered.csv",
        "delivery_delay": "delivery_delay_synthetic_engineered.csv",
        "marketing_conversion": "marketing_conversion_engineered.csv",
    }[task]
    frame = pd.read_csv(ENGINEERED_DIR / engineered_name)
    if task == "marketing_conversion":
        frame["first_contact_date"] = pd.to_datetime(
            frame["first_contact_date"], errors="raise"
        )
        original_leads = pd.read_csv(
            PROJECT_ROOT
            / "archive (4)"
            / "olist_marketing_qualified_leads_dataset.csv"
        )
        origin_by_id = original_leads.set_index("mql_id")["origin"]
        frame["origin"] = frame["mql_id"].map(origin_by_id)
        parsed = frame["first_contact_date"]
        frame["contact_year"] = parsed.dt.year
        frame["contact_month"] = parsed.dt.month
        frame["contact_day"] = parsed.dt.day
        frame["contact_day_of_week"] = parsed.dt.dayofweek
        frame["contact_week_of_year"] = parsed.dt.isocalendar().week.astype(int)
        frame["contact_day_of_year"] = parsed.dt.dayofyear
        frame["contact_is_month_end"] = parsed.dt.is_month_end.astype(int)
        frame["contact_is_month_start"] = parsed.dt.is_month_start.astype(int)
        split_summary = pd.read_csv(
            REPORT_DIR / "final_dataset_split_summary.csv"
        )
        split_summary = split_summary[
            split_summary["task"] == "marketing_conversion"
        ].set_index("split")
        splits = {}
        for split_name in ("train", "validation", "test"):
            start = pd.Timestamp(split_summary.loc[split_name, "date_min"])
            end = pd.Timestamp(split_summary.loc[split_name, "date_max"])
            splits[split_name] = frame.loc[
                frame["first_contact_date"].between(start, end)
            ].copy()
    else:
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
        splits = {
            "train": train.copy(),
            "validation": validation.copy(),
            "test": test.copy(),
        }

    targets: dict[str, pd.Series] = {}
    for split_name, split_frame in splits.items():
        existing = pd.read_csv(
            CLEANED_DIR / f"{task}_{split_name}_cleaned.csv"
        )
        if len(existing) != len(split_frame):
            raise AssertionError(
                f"{task} {split_name}: engineered rows differ from existing split"
            )
        if task != "marketing_conversion":
            verify_columns = input_columns + [target]
            if not split_frame[verify_columns].reset_index(drop=True).equals(
                existing[verify_columns].reset_index(drop=True)
            ):
                raise AssertionError(
                    f"{task} {split_name}: existing split membership/order changed"
                )
        else:
            if (
                split_frame[target].value_counts().sort_index().to_dict()
                != existing[target].value_counts().sort_index().to_dict()
            ):
                raise AssertionError(
                    f"Marketing {split_name}: target distribution differs "
                    "from existing split"
                )
        forbidden = set(task_info["excluded_columns"])
        if set(input_columns) & forbidden:
            raise AssertionError(
                f"Forbidden model input detected for {task}: "
                f"{set(input_columns) & forbidden}"
            )
        targets[split_name] = split_frame[target].reset_index(drop=True)

    base_indexes, base_names, unmatched_base = clean_selected_matrix(
        task, transformed_names, selected
    )
    selected_for_auxiliary = set(mapped_selection)
    excluded = set(task_info.get("excluded_columns", [])) | {
        target,
        "customer_id",
        "delivery_id",
        "mql_id",
        "snapshot_date",
        "first_contact_date",
        "won_date",
        "actual_delivery_days",
        "delay_days",
    }
    extra_numeric = sorted(
        feature for feature in selected_for_auxiliary
        if feature in frame.columns
        and feature not in transformed_names
        and feature not in excluded
        and pd.api.types.is_numeric_dtype(frame[feature])
    )
    categorical_candidates = [
        column for column in frame.columns
        if column not in input_columns
        and column not in excluded
        and (
            pd.api.types.is_object_dtype(frame[column])
            or isinstance(frame[column].dtype, pd.CategoricalDtype)
        )
    ]
    extra_categorical = []
    for column in categorical_candidates:
        if any(
            name.startswith(f"{column}_")
            for name in selected_for_auxiliary
        ):
            extra_categorical.append(column)
    extra_categorical.sort()

    aux_numeric_pipeline = None
    aux_categorical_pipeline = None
    aux_categorical_names: list[str] = []
    if extra_numeric:
        aux_numeric_pipeline = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", RobustScaler()),
            ]
        )
        aux_numeric_pipeline.fit(
            splits["train"][extra_numeric].apply(
                pd.to_numeric, errors="coerce"
            )
        )
    if extra_categorical:
        aux_categorical_pipeline = Pipeline(
            [
                ("impute", SimpleImputer(strategy="most_frequent")),
                (
                    "encode",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False,
                    ),
                ),
            ]
        )
        aux_categorical_pipeline.fit(
            splits["train"][extra_categorical].astype("object")
        )
        aux_categorical_names = (
            aux_categorical_pipeline.named_steps["encode"]
            .get_feature_names_out(extra_categorical)
            .tolist()
        )

    base_selected_names = [transformed_names[index] for index in base_indexes]
    aux_numeric_names = list(extra_numeric)
    aux_categorical_indices = [
        index for index, name in enumerate(aux_categorical_names)
        if name in selected_for_auxiliary
    ]
    aux_categorical_selected_names = [
        aux_categorical_names[index]
        for index in aux_categorical_indices
    ]
    feature_names = (
        base_selected_names
        + aux_numeric_names
        + aux_categorical_selected_names
    )
    if not feature_names:
        raise ValueError(f"No selected features available for {task}")

    matrices: dict[str, np.ndarray] = {}
    for split_name, split_frame in splits.items():
        base_matrix = np.asarray(
            preprocessor.transform(split_frame[input_columns])
        )[:, base_indexes]
        parts = [base_matrix]
        if aux_numeric_pipeline is not None:
            parts.append(
                aux_numeric_pipeline.transform(
                    split_frame[extra_numeric].apply(
                        pd.to_numeric, errors="coerce"
                    )
                )
            )
        if aux_categorical_pipeline is not None and aux_categorical_indices:
            encoded = aux_categorical_pipeline.transform(
                split_frame[extra_categorical].astype("object")
            )
            parts.append(encoded[:, aux_categorical_indices])
        matrices[split_name] = np.hstack(parts)

    selected_available = (
        set(base_names)
        | set(aux_numeric_names)
        | set(aux_categorical_selected_names)
    )
    unmatched = sorted(
        original_name
        for mapped_name, original_name in mapped_selection.items()
        if mapped_name not in selected_available
    )
    transform_config = {
        "preprocessor": preprocessor,
        "raw_input_columns": input_columns,
        "base_selected_indices": base_indexes,
        "base_selected_names": base_selected_names,
        "extra_numeric_columns": extra_numeric,
        "extra_numeric_pipeline": aux_numeric_pipeline,
        "extra_categorical_columns": extra_categorical,
        "extra_categorical_pipeline": aux_categorical_pipeline,
        "extra_categorical_selected_indices": aux_categorical_indices,
        "extra_categorical_selected_names": aux_categorical_selected_names,
        "selected_feature_names": feature_names,
    }
    return matrices, targets, feature_names, unmatched, transform_config


def transform_tabular_bundle(
    bundle: dict[str, Any],
    frame: pd.DataFrame,
) -> np.ndarray:
    parts = [
        np.asarray(
            bundle["preprocessor"].transform(
                frame[bundle["raw_input_columns"]]
            )
        )[:, bundle["base_selected_indices"]]
    ]
    numeric_columns = bundle["extra_numeric_columns"]
    if numeric_columns:
        parts.append(
            bundle["extra_numeric_pipeline"].transform(
                frame[numeric_columns].apply(
                    pd.to_numeric, errors="coerce"
                )
            )
        )
    categorical_columns = bundle["extra_categorical_columns"]
    categorical_indices = bundle["extra_categorical_selected_indices"]
    if categorical_columns and categorical_indices:
        encoded = bundle["extra_categorical_pipeline"].transform(
            frame[categorical_columns].astype("object")
        )
        parts.append(encoded[:, categorical_indices])
    return np.hstack(parts)


def class_weight_map(y_train: pd.Series) -> dict[str, float]:
    counts = y_train.value_counts()
    return {
        str(label): float(len(y_train) / (len(counts) * count))
        for label, count in counts.items()
    }


def classification_metrics(
    estimator: Any,
    X: Any,
    y_true: pd.Series,
    task: str,
    split_name: str,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray]:
    predictions = estimator.predict(X)
    labels = list(estimator.classes_)
    matrix = confusion_matrix(y_true, predictions, labels=labels)
    report = classification_report(
        y_true,
        predictions,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    summary: dict[str, Any] = {
        "task": task,
        "split": split_name,
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision_macro": float(
            precision_score(
                y_true, predictions, average="macro", zero_division=0
            )
        ),
        "recall_macro": float(
            recall_score(
                y_true, predictions, average="macro", zero_division=0
            )
        ),
        "f1_macro": float(
            f1_score(y_true, predictions, average="macro", zero_division=0)
        ),
        "precision_weighted": float(
            precision_score(
                y_true, predictions, average="weighted", zero_division=0
            )
        ),
        "recall_weighted": float(
            recall_score(
                y_true, predictions, average="weighted", zero_division=0
            )
        ),
        "f1_weighted": float(
            f1_score(
                y_true, predictions, average="weighted", zero_division=0
            )
        ),
        "roc_auc": np.nan,
        "roc_auc_method": "",
        "rows": int(len(y_true)),
    }
    if hasattr(estimator, "predict_proba"):
        probabilities = estimator.predict_proba(X)
        try:
            if len(labels) == 2:
                positive_label = 1 if 1 in labels else labels[-1]
                positive_index = labels.index(positive_label)
                summary["roc_auc"] = float(
                    roc_auc_score(
                        y_true == positive_label,
                        probabilities[:, positive_index],
                    )
                )
                summary["roc_auc_method"] = (
                    f"binary; positive label={positive_label}"
                )
            else:
                summary["roc_auc"] = float(
                    roc_auc_score(
                        y_true,
                        probabilities,
                        labels=labels,
                        multi_class="ovr",
                        average="macro",
                    )
                )
                summary["roc_auc_method"] = "macro one-vs-rest"
        except ValueError as error:
            summary["roc_auc_method"] = f"unavailable: {error}"
    return summary, report, matrix


def save_confusion_matrix(
    task: str,
    split_name: str,
    labels: list[Any],
    matrix: np.ndarray,
) -> None:
    pd.DataFrame(
        matrix,
        index=[str(label) for label in labels],
        columns=[str(label) for label in labels],
    ).to_csv(CONFUSION_DIR / f"{task}_{split_name}_confusion_matrix.csv")
    figure_size = max(6, min(10, len(labels) * 1.4))
    fig, axis = plt.subplots(figsize=(figure_size, figure_size))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(labels)))
    axis.set_yticks(range(len(labels)))
    axis.set_xticklabels([str(label) for label in labels], rotation=45, ha="right")
    axis.set_yticklabels([str(label) for label in labels])
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    axis.set_title(f"{task.replace('_', ' ').title()} — {split_name}")
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                f"{matrix[row, column]:,}",
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(
        CONFUSION_DIR / f"{task}_{split_name}_confusion_matrix.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)


def save_classification_artifacts(
    task: str,
    estimator: Any,
    matrices: dict[str, np.ndarray],
    targets: dict[str, pd.Series],
) -> list[dict[str, Any]]:
    rows = []
    model_names = {
        "customer_retention": "LogisticRegression",
        "delivery_delay": "DecisionTreeClassifier",
        "marketing_conversion": "LogisticRegression",
        "review_sentiment": "TfidfVectorizer+MultinomialNB",
    }
    for split_name in ("validation", "test"):
        summary, report, matrix = classification_metrics(
            estimator,
            matrices[split_name],
            targets[split_name],
            task,
            split_name,
        )
        summary["model"] = model_names[task]
        rows.append(summary)
        write_json(
            REPORT_DIR / f"{task}_{split_name}_classification_report.json",
            report,
        )
        pd.DataFrame(report).transpose().to_csv(
            REPORT_DIR / f"{task}_{split_name}_classification_report.csv"
        )
        save_confusion_matrix(
            task, split_name, list(estimator.classes_), matrix
        )
    return rows


def save_linear_importance(
    task: str,
    estimator: LogisticRegression,
    feature_names: list[str],
) -> None:
    coefficients = estimator.coef_
    if coefficients.shape[0] == 1:
        labels = [str(estimator.classes_[1])]
    else:
        labels = [str(value) for value in estimator.classes_]
    rows = []
    for class_index, class_label in enumerate(labels):
        for feature, coefficient in zip(
            feature_names, coefficients[class_index]
        ):
            rows.append(
                {
                    "task": task,
                    "class": class_label,
                    "feature": feature,
                    "coefficient": float(coefficient),
                    "absolute_coefficient": float(abs(coefficient)),
                }
            )
    pd.DataFrame(rows).sort_values(
        ["class", "absolute_coefficient"],
        ascending=[True, False],
    ).to_csv(IMPORTANCE_DIR / f"{task}_coefficients.csv", index=False)


def train_tabular_classifiers() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    metrics: list[dict[str, Any]] = []
    metadata: dict[str, Any] = {}

    for task, estimator in [
        ("customer_retention", LogisticRegression(
            solver="lbfgs",
            max_iter=1000,
            random_state=RANDOM_STATE,
        )),
        ("delivery_delay", DecisionTreeClassifier(
            criterion="gini",
            splitter="best",
            random_state=RANDOM_STATE,
        )),
        ("marketing_conversion", LogisticRegression(
            solver="lbfgs",
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )),
    ]:
        matrices, targets, feature_names, unmatched, transform_config = (
            transformed_splits(task)
        )
        estimator.fit(matrices["train"], targets["train"])
        metrics.extend(
            save_classification_artifacts(
                task, estimator, matrices, targets
            )
        )
        if isinstance(estimator, LogisticRegression):
            save_linear_importance(task, estimator, feature_names)
        else:
            pd.DataFrame(
                {
                    "feature": feature_names,
                    "importance": estimator.feature_importances_,
                }
            ).sort_values("importance", ascending=False).to_csv(
                IMPORTANCE_DIR / "delivery_delay_tree_importance.csv",
                index=False,
            )

        model_bundle = {
            "task": task,
            "estimator": estimator,
            **transform_config,
            "target": {
                "customer_retention": "no_purchase_next_90d",
                "delivery_delay": "late_delivery",
                "marketing_conversion": "converted_to_closed_deal",
            }[task],
            "prediction_cutoff": {
                "customer_retention": "snapshot_date; next 90-day outcome",
                "delivery_delay": (
                    "dispatch; only synthetic dispatch-available features"
                ),
                "marketing_conversion": "first_contact_date",
            }[task],
        }
        model_path = MODEL_DIR / f"{task}_baseline.joblib"
        joblib.dump(model_bundle, model_path)
        metadata[task] = {
            "model_path": model_path.relative_to(PROJECT_ROOT).as_posix(),
            "algorithm": type(estimator).__name__,
            "configuration": estimator.get_params(),
            "train_rows": len(targets["train"]),
            "validation_rows": len(targets["validation"]),
            "test_rows": len(targets["test"]),
            "raw_input_columns": transform_config["raw_input_columns"],
            "auxiliary_numeric_columns": transform_config[
                "extra_numeric_columns"
            ],
            "auxiliary_categorical_columns": transform_config[
                "extra_categorical_columns"
            ],
            "selected_transformed_features": feature_names,
            "unmatched_selected_features": unmatched,
            "training_class_distribution": {
                str(key): int(value)
                for key, value in targets["train"].value_counts().items()
            },
            "class_weight": estimator.get_params().get("class_weight"),
            "training_only_class_weights": (
                class_weight_map(targets["train"])
                if task == "marketing_conversion"
                else None
            ),
            "split_sources": "existing saved train/validation/test CSVs",
            "preprocessing_pipeline": (
                f"module2/outputs/pipelines/{task}_pipeline.joblib"
            ),
            "test_used_for_selection_or_tuning": False,
        }
    return metrics, metadata


def review_matrices() -> tuple[
    dict[str, Any],
    dict[str, pd.Series],
    list[str],
    list[str],
]:
    engineered = pd.read_csv(
        ENGINEERED_DIR / "review_sentiment_training_engineered.csv"
    ).set_index("review_id")
    selected = selected_names("review_sentiment")
    vectorizer_pipeline = joblib.load(
        PIPELINE_DIR / "review_sentiment_pipeline.joblib"
    )
    vectorizer = vectorizer_pipeline.named_steps["tfidf"]
    vocabulary_names = vectorizer.get_feature_names_out().tolist()
    tfidf_selected = [
        name.removeprefix("tfidf:")
        for name in selected
        if name.startswith("tfidf:")
    ]
    available_tfidf = [
        name for name in tfidf_selected if name in set(vocabulary_names)
    ]
    numeric_selected = [
        name for name in selected
        if not name.startswith("tfidf:")
        and name in engineered.columns
    ]
    if not available_tfidf:
        raise ValueError("No selected TF-IDF terms match fitted vocabulary")
    if not numeric_selected:
        raise ValueError("No selected text-statistic features are available")

    matrices: dict[str, Any] = {}
    targets: dict[str, pd.Series] = {}
    for split_name in ("train", "validation", "test"):
        split = pd.read_csv(
            CLEANED_DIR
            / f"review_sentiment_{split_name}_cleaned.csv"
        )
        absent = set(split["review_id"]) - set(engineered.index)
        if absent:
            raise AssertionError(
                f"Missing engineered review stats for {len(absent)} ids"
            )
        feature_rows = engineered.loc[split["review_id"]]
        tfidf = vectorizer_pipeline.transform(split["review_text"])
        tfidf_indices = [
            vocabulary_names.index(name) for name in available_tfidf
        ]
        tfidf = tfidf[:, tfidf_indices]
        numeric = feature_rows[numeric_selected].to_numpy(dtype=float)
        if not np.isfinite(numeric).all() or (numeric < 0).any():
            raise ValueError(
                "MultinomialNB numeric review features must be finite and non-negative"
            )
        matrices[split_name] = sparse.hstack(
            [tfidf, sparse.csr_matrix(numeric)],
            format="csr",
        )
        targets[split_name] = split["sentiment_label"].reset_index(drop=True)
    feature_names = [
        f"tfidf:{name}" for name in available_tfidf
    ] + numeric_selected
    unmatched = sorted(
        set(selected)
        - set(feature_names)
    )
    return matrices, targets, feature_names, unmatched


def train_review_sentiment() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    matrices, targets, feature_names, unmatched = review_matrices()
    estimator = MultinomialNB(alpha=1.0, fit_prior=True)
    weights = class_weight_map(targets["train"])
    sample_weights = targets["train"].map(
        lambda value: weights[str(value)]
    ).to_numpy()
    estimator.fit(
        matrices["train"],
        targets["train"],
        sample_weight=sample_weights,
    )
    metrics = save_classification_artifacts(
        "review_sentiment", estimator, matrices, targets
    )
    log_probabilities = estimator.feature_log_prob_
    importance_rows = []
    for class_index, class_label in enumerate(estimator.classes_):
        top_indices = np.argsort(log_probabilities[class_index])[::-1][:30]
        for index in top_indices:
            importance_rows.append(
                {
                    "class": str(class_label),
                    "feature": feature_names[index],
                    "log_probability": float(
                        log_probabilities[class_index, index]
                    ),
                    "rank": int(
                        np.where(
                            np.argsort(log_probabilities[class_index])[::-1]
                            == index
                        )[0][0] + 1
                    ),
                }
            )
    pd.DataFrame(importance_rows).to_csv(
        IMPORTANCE_DIR / "review_sentiment_top_terms_by_class.csv",
        index=False,
    )
    model_path = MODEL_DIR / "review_sentiment_baseline.joblib"
    bundle = {
        "task": "review_sentiment",
        "estimator": estimator,
        "tfidf_pipeline": joblib.load(
            PIPELINE_DIR / "review_sentiment_pipeline.joblib"
        ),
        "tfidf_terms": [
            name.removeprefix("tfidf:")
            for name in feature_names
            if name.startswith("tfidf:")
        ],
        "numeric_feature_names": [
            name for name in feature_names
            if not name.startswith("tfidf:")
        ],
        "target": "sentiment_label",
    }
    joblib.dump(bundle, model_path)
    metadata = {
        "model_path": model_path.relative_to(PROJECT_ROOT).as_posix(),
        "algorithm": "TfidfVectorizer + MultinomialNB",
        "configuration": estimator.get_params(),
        "train_rows": len(targets["train"]),
        "validation_rows": len(targets["validation"]),
        "test_rows": len(targets["test"]),
        "selected_features": feature_names,
        "unmatched_selected_features": unmatched,
        "class_distribution_train": {
            str(key): int(value)
            for key, value in targets["train"].value_counts().items()
        },
        "class_sample_weights_train_only": weights,
        "imbalance_strategy": (
            "sample_weight passed to MultinomialNB.fit; no resampling"
        ),
        "tfidf_pipeline": (
            "reused module2/outputs/pipelines/review_sentiment_pipeline.joblib; "
            "vocabulary fitted on train split"
        ),
        "test_used_for_selection_or_tuning": False,
    }
    return metrics, metadata


def read_demand_splits() -> dict[str, pd.DataFrame]:
    source = pd.read_csv(
        ENGINEERED_DIR / "product_demand_engineered.csv",
        parse_dates=["date"],
    )
    # Confirm the persisted chronological split metadata before assigning rows.
    summary = pd.read_csv(REPORT_DIR / "final_dataset_split_summary.csv")
    demand_summary = summary[summary["task"] == "product_demand"]
    if len(demand_summary) != 3:
        raise AssertionError("Expected three existing product demand splits")
    bounds = {
        row.split: (str(row.date_min)[:10], str(row.date_max)[:10])
        for row in demand_summary.itertuples(index=False)
    }
    for row in demand_summary.itertuples(index=False):
        name = row.split
        if str(row.date_min)[:10] != bounds[name][0] or str(row.date_max)[:10] != bounds[name][1]:
            raise AssertionError(
                "Product demand split bounds differ from existing summary"
            )

    return {
        name: source.loc[
            source["date"].between(
                pd.Timestamp(start), pd.Timestamp(end)
            )
        ].sort_values(["date", "product_id"]).reset_index(drop=True)
        for name, (start, end) in bounds.items()
    }


def forecast_partitions(
    history: dict[str, list[float]],
    frame: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    naive: list[float] = []
    average: list[float] = []
    for row in frame.itertuples(index=False):
        product_history = history.setdefault(row.product_id, [])
        if not product_history:
            raise ValueError(
                f"No past observations available for {row.product_id} "
                f"at {row.date}"
            )
        naive.append(float(product_history[-1]))
        average.append(float(np.mean(product_history)))
        # In a rolling one-step evaluation, an observed previous period is
        # available before forecasting the next date.
        product_history.append(float(row.units_sold))
    return np.asarray(naive), np.asarray(average)


def forecast_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    method: str,
    split: str,
) -> dict[str, Any]:
    nonzero = actual != 0
    return {
        "task": "product_demand",
        "model": method,
        "split": split,
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mape_percent_nonzero_actuals": (
            float(np.mean(np.abs(
                (actual[nonzero] - predicted[nonzero])
                / actual[nonzero]
            )) * 100)
            if nonzero.any()
            else np.nan
        ),
        "mape_excluded_zero_actual_rows": int((~nonzero).sum()),
        "rows": int(len(actual)),
    }


def train_demand_baselines() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    splits = read_demand_splits()
    history: dict[str, list[float]] = {}
    for row in splits["train"].itertuples(index=False):
        history.setdefault(row.product_id, []).append(float(row.units_sold))

    predictions: dict[str, dict[str, np.ndarray]] = {
        "validation": {},
        "test": {},
    }
    metrics: list[dict[str, Any]] = []
    validation_actual = splits["validation"]["units_sold"].to_numpy(dtype=float)
    predictions["validation"]["naive"], predictions["validation"][
        "historical_average"
    ] = forecast_partitions(history, splits["validation"])
    for method, predicted in predictions["validation"].items():
        metrics.append(
            forecast_metrics(
                validation_actual, predicted, method, "validation"
            )
        )

    validation_winner = min(
        predictions["validation"],
        key=lambda method: next(
            row["mae"] for row in metrics
            if row["split"] == "validation" and row["model"] == method
        ),
    )

    # Continue with actual validation history, available before test forecasts.
    test_actual = splits["test"]["units_sold"].to_numpy(dtype=float)
    predictions["test"]["naive"], predictions["test"][
        "historical_average"
    ] = forecast_partitions(history, splits["test"])
    for method, predicted in predictions["test"].items():
        metrics.append(
            forecast_metrics(test_actual, predicted, method, "test")
        )

    forecast_rows: list[pd.DataFrame] = []
    for split_name in ("validation", "test"):
        base = splits[split_name][["date", "product_id", "units_sold"]].copy()
        base.rename(columns={"units_sold": "actual_units_sold"}, inplace=True)
        for method in ("naive", "historical_average"):
            method_frame = base.copy()
            method_frame["model"] = method
            method_frame["prediction"] = predictions[split_name][method]
            method_frame["split"] = split_name
            forecast_rows.append(method_frame)
    forecasts = pd.concat(forecast_rows, ignore_index=True)
    forecasts.to_csv(
        REPORT_DIR / "product_demand_forecasts.csv", index=False
    )

    daily = forecasts.groupby(
        ["split", "date", "model"], as_index=False
    ).agg(
        actual_units_sold=("actual_units_sold", "sum"),
        predicted_units_sold=("prediction", "sum"),
    )
    for split_name in ("validation", "test"):
        figure, axis = plt.subplots(figsize=(13, 5))
        actual = (
            daily[daily["split"] == split_name]
            .drop_duplicates("date")
            .sort_values("date")
        )
        axis.plot(
            actual["date"], actual["actual_units_sold"],
            label="Actual", color="black", linewidth=1.8,
        )
        for method, color in [
            ("naive", "#1f77b4"),
            ("historical_average", "#ff7f0e"),
        ]:
            line = daily[
                (daily["split"] == split_name)
                & (daily["model"] == method)
            ].sort_values("date")
            axis.plot(
                line["date"], line["predicted_units_sold"],
                label=method.replace("_", " ").title(),
                color=color, alpha=0.9,
            )
        axis.set_title(
            f"Product demand {split_name}: actual vs forecast (daily total)"
        )
        axis.set_xlabel("Date")
        axis.set_ylabel("Units sold across products")
        axis.legend()
        axis.grid(alpha=0.2)
        figure.tight_layout()
        figure.savefig(
            FORECAST_DIR / f"product_demand_{split_name}_forecasts.png",
            dpi=160,
        )
        plt.close(figure)

    forecast_bundle = {
        "task": "product_demand",
        "strategies": {
            "naive": "latest observed units for same product",
            "historical_average": "mean of all prior observed units for same product",
        },
        "training_history": {
            str(product_id): [float(value) for value in values]
            for product_id, values in splits["train"].groupby(
                "product_id", sort=False
            )["units_sold"]
        },
        "rolling_one_step": True,
        "selected_by_validation_mae": validation_winner,
        "test_used_for_selection_or_tuning": False,
        "train_date_range": [
            str(splits["train"]["date"].min()),
            str(splits["train"]["date"].max()),
        ],
        "validation_date_range": [
            str(splits["validation"]["date"].min()),
            str(splits["validation"]["date"].max()),
        ],
        "test_date_range": [
            str(splits["test"]["date"].min()),
            str(splits["test"]["date"].max()),
        ],
    }
    model_path = MODEL_DIR / "product_demand_forecasters.joblib"
    joblib.dump(forecast_bundle, model_path)
    metadata = {
        **{
            key: value for key, value in forecast_bundle.items()
            if key != "training_history"
        },
        "model_path": model_path.relative_to(PROJECT_ROOT).as_posix(),
        "train_rows": len(splits["train"]),
        "validation_rows": len(splits["validation"]),
        "test_rows": len(splits["test"]),
        "initial_demand_rows_removed_for_14_day_history": (
            int(109500 - sum(len(frame) for frame in splits.values()))
        ),
        "mape_definition": (
            "mean absolute percentage error over nonzero actual observations; "
            "zero actual rows excluded and counted"
        ),
        "no_future_values_used": True,
    }
    return metrics, metadata


def validate_saved_models() -> dict[str, Any]:
    results: dict[str, Any] = {}
    for task in (
        "customer_retention",
        "delivery_delay",
        "marketing_conversion",
    ):
        model_path = MODEL_DIR / f"{task}_baseline.joblib"
        bundle = joblib.load(model_path)
        task_frame = pd.read_csv(
            ENGINEERED_DIR
            / {
                "customer_retention": "customer_retention_engineered.csv",
                "delivery_delay": "delivery_delay_synthetic_engineered.csv",
                "marketing_conversion": "marketing_conversion_engineered.csv",
            }[task]
        )
        if task == "marketing_conversion":
            task_frame["first_contact_date"] = pd.to_datetime(
                task_frame["first_contact_date"], errors="raise"
            )
            original_leads = pd.read_csv(
                PROJECT_ROOT
                / "archive (4)"
                / "olist_marketing_qualified_leads_dataset.csv"
            )
            task_frame["origin"] = task_frame["mql_id"].map(
                original_leads.set_index("mql_id")["origin"]
            )
            parsed = task_frame["first_contact_date"]
            task_frame["contact_year"] = parsed.dt.year
            task_frame["contact_month"] = parsed.dt.month
            task_frame["contact_day"] = parsed.dt.day
            task_frame["contact_day_of_week"] = parsed.dt.dayofweek
            task_frame["contact_week_of_year"] = (
                parsed.dt.isocalendar().week.astype(int)
            )
            task_frame["contact_day_of_year"] = parsed.dt.dayofyear
            task_frame["contact_is_month_end"] = (
                parsed.dt.is_month_end.astype(int)
            )
            task_frame["contact_is_month_start"] = (
                parsed.dt.is_month_start.astype(int)
            )
            split_summary = pd.read_csv(
                REPORT_DIR / "final_dataset_split_summary.csv"
            )
            test_row = split_summary[
                (split_summary["task"] == task)
                & (split_summary["split"] == "test")
            ].iloc[0]
            task_frame = task_frame.loc[
                task_frame["first_contact_date"].between(
                    pd.Timestamp(test_row["date_min"]),
                    pd.Timestamp(test_row["date_max"]),
                )
            ]
        elif task == "customer_retention":
            _, temporary = train_test_split(
                task_frame,
                test_size=0.30,
                random_state=RANDOM_STATE,
                stratify=task_frame[bundle["target"]],
            )
            _, test_frame = train_test_split(
                temporary,
                test_size=0.50,
                random_state=RANDOM_STATE,
                stratify=temporary[bundle["target"]],
            )
            task_frame = test_frame
        else:
            _, temporary = train_test_split(
                task_frame,
                test_size=0.30,
                random_state=RANDOM_STATE,
                stratify=task_frame[bundle["target"]],
            )
            _, test_frame = train_test_split(
                temporary,
                test_size=0.50,
                random_state=RANDOM_STATE,
                stratify=temporary[bundle["target"]],
            )
            task_frame = test_frame
        selected = transform_tabular_bundle(bundle, task_frame.head(10))
        predictions = bundle["estimator"].predict(selected[:10])
        results[task] = {
            "reloaded": True,
            "predictions_generated": len(predictions),
            "prediction_examples": [str(value) for value in predictions[:5]],
        }

    bundle = joblib.load(MODEL_DIR / "review_sentiment_baseline.joblib")
    review = pd.read_csv(
        CLEANED_DIR / "review_sentiment_test_cleaned.csv"
    ).head(10)
    vectorizer = bundle["tfidf_pipeline"].named_steps["tfidf"]
    names = vectorizer.get_feature_names_out().tolist()
    indexes = [names.index(name) for name in bundle["tfidf_terms"]]
    text = bundle["tfidf_pipeline"].transform(review["review_text"])
    text = text[:, indexes]
    engineered = pd.read_csv(
        ENGINEERED_DIR / "review_sentiment_training_engineered.csv"
    ).set_index("review_id")
    stats = engineered.loc[review["review_id"]][
        bundle["numeric_feature_names"]
    ].to_numpy(dtype=float)
    inputs = sparse.hstack([text, sparse.csr_matrix(stats)], format="csr")
    predictions = bundle["estimator"].predict(inputs)
    results["review_sentiment"] = {
        "reloaded": True,
        "predictions_generated": len(predictions),
        "prediction_examples": [str(value) for value in predictions[:5]],
    }

    forecast_bundle = joblib.load(
        MODEL_DIR / "product_demand_forecasters.joblib"
    )
    validation = read_demand_splits()["validation"].head(10)
    history = {
        product_id: values.copy()
        for product_id, values in forecast_bundle[
            "training_history"
        ].items()
    }
    naive_predictions, average_predictions = forecast_partitions(
        history, validation
    )
    if not (
        np.isfinite(naive_predictions).all()
        and np.isfinite(average_predictions).all()
        and len(naive_predictions) == len(validation)
    ):
        raise AssertionError(
            "Reloaded demand forecast strategies failed prediction validation"
        )
    results["product_demand"] = {
        "reloaded": True,
        "strategies": list(forecast_bundle["strategies"]),
        "selected_by_validation_mae": forecast_bundle[
            "selected_by_validation_mae"
        ],
        "predictions_generated": len(naive_predictions),
        "prediction_examples": {
            "naive": naive_predictions[:5].tolist(),
            "historical_average": average_predictions[:5].tolist(),
        },
    }
    return results


def main() -> None:
    for directory in (
        MODEL_DIR, REPORT_DIR, CONFUSION_DIR,
        FORECAST_DIR, IMPORTANCE_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    metrics, metadata = train_tabular_classifiers()
    review_metrics, review_metadata = train_review_sentiment()
    demand_metrics, demand_metadata = train_demand_baselines()
    metrics.extend(review_metrics)
    metrics.extend(demand_metrics)

    metrics_frame = pd.DataFrame(metrics)
    metrics_frame.to_csv(
        REPORT_DIR / "baseline_model_metrics.csv", index=False
    )
    metrics_frame[
        [
            "task", "model", "split", "accuracy", "precision_macro",
            "recall_macro", "f1_macro", "precision_weighted",
            "recall_weighted", "f1_weighted", "roc_auc", "mae",
            "rmse", "mape_percent_nonzero_actuals",
            "mape_excluded_zero_actual_rows", "rows",
        ]
    ].to_csv(
        REPORT_DIR / "baseline_performance_comparison.csv",
        index=False,
    )
    write_json(
        REPORT_DIR / "baseline_model_metrics.json",
        {"metrics": metrics},
    )

    metadata["review_sentiment"] = review_metadata
    metadata["product_demand"] = demand_metadata
    metadata["random_state"] = RANDOM_STATE
    metadata["runtime"] = {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "joblib": joblib.__version__,
    }
    metadata["modeling_scope"] = (
        "Five prediction tasks; product demand has two baseline strategies."
    )
    metadata["test_policy"] = (
        "All configurations fixed before test scoring; test data used only "
        "for final evaluation."
    )
    metadata_path = MODEL_DIR / "training_metadata.json"
    write_json(metadata_path, metadata)

    validation_results = metrics_frame[
        metrics_frame["split"] == "validation"
    ]
    test_results = metrics_frame[metrics_frame["split"] == "test"]
    report_lines = [
        "# Baseline Model Evaluation Report",
        "",
        "Models are fitted on training partitions. Validation metrics are used for comparison; test metrics are final held-out evaluation only. No test-based tuning was performed.",
        "",
        "## Validation performance",
        "",
        markdown_table(validation_results),
        "",
        "## Test performance",
        "",
        markdown_table(test_results),
        "",
        "## Model notes and limitations",
        "",
        "- Customer retention has one snapshot date (2024-01-01); its existing stratified split cannot establish temporal generalization.",
        "- Delivery delay uses the synthetic dataset's dispatch-available features. Actual delivery duration and delay are excluded; no timestamp exists for a temporal split.",
        "- Marketing conversion uses chronological partitions and balanced Logistic Regression class weights calculated from training labels. Positives depend on available closed-deal records; absent deals may be right-censored because no fixed conversion observation window is present.",
        "- Product demand compares naive previous-observation and expanding per-product historical-average forecasts using validation MAE. Test results are reported after that comparison and did not influence the choice. Forecasts are rolling one-step: previous actual observations are available before each next-date prediction.",
        "- Product demand MAPE excludes zero-actual rows; the excluded count is reported because percentage error is undefined at zero.",
        "- Review sentiment uses the saved training-fitted TF-IDF pipeline plus selected text statistics. MultinomialNB has no `class_weight` argument; balanced sample weights are passed to `fit` using training class frequencies only.",
        "- Feature selection is based on the prior training-only Step 4 analysis; domain-specific selected features are retained. The saved preprocessing pipelines are reused without fitting on validation or test.",
        "- Logistic coefficient magnitudes and tree impurity importances are descriptive and not causal.",
        "",
        "## Artifacts",
        "",
        "- Trained estimators and forecast strategies: `module2/models/`",
        "- Per-split classification reports and confusion matrices: `module2/reports/`",
        "- Coefficients/tree importances/Naive Bayes top terms: `module2/reports/feature_importance/`",
        "- Demand forecast files and plots: `module2/reports/forecast_comparison/`",
        "- Training metadata/configuration: `module2/models/training_metadata.json`",
        "",
    ]
    (REPORT_DIR / "baseline_model_evaluation_report.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )
    reproducibility = [
        "# Baseline Model Reproducibility",
        "",
        "## Run",
        "",
        "From the project root run:",
        "",
        "```powershell",
        "python -m module2.src.train_baseline_models",
        "```",
        "",
        "The script reads source data and existing Module 2 outputs. It writes models to `module2/models/` and evaluation artifacts to `module2/reports/`; it does not modify source CSVs.",
        "",
        "## Determinism and split policy",
        "",
        f"- Random seed: `{RANDOM_STATE}`.",
        "- Uses the existing saved train/validation/test datasets and selected feature lists.",
        "- Reuses existing fitted preprocessing and TF-IDF pipelines. Any additional selected engineered numerical/categorical features are transformed using objects fitted on the training partition only.",
        "- Product demand and marketing conversion preserve chronological split boundaries.",
        "- Validation is for comparison (historical demand choice); test data is only used for final held-out evaluation.",
        "- No model hyperparameter search or test-based tuning is performed.",
        "",
        "## Saved artifacts",
        "",
        "- `module2/models/*_baseline.joblib` contain estimator bundles and the preprocessing components needed for inference.",
        "- `product_demand_forecasters.joblib` contains the two forecast strategies and train-only product histories.",
        "- `training_metadata.json` records estimator configuration, selected features, split sizes, class distributions/weights, package versions, and evaluation boundaries.",
        "- `module2/reports/baseline_performance_comparison.csv` contains the validation/test metric comparison.",
        "- Confusion matrix, classification report, feature importance, forecasts, and reload predictions are saved under `module2/reports/`.",
        "",
        "## Limitations",
        "",
        "- Customer retention has one snapshot date; its stratified split does not measure temporal generalization.",
        "- Marketing lead outcomes can be right-censored because the source export has no fixed follow-up window.",
        "- Product demand MAPE omits zero-actual observations; their counts are included in the comparison table.",
        "- Demand forecasts are evaluated in rolling one-step mode, where each previous actual observation becomes available before the next date forecast.",
        "",
    ]
    (REPORT_DIR / "baseline_model_reproducibility.md").write_text(
        "\n".join(reproducibility), encoding="utf-8"
    )

    reload_results = validate_saved_models()
    write_json(
        REPORT_DIR / "saved_model_reload_verification.json",
        reload_results,
    )
    print(
        json.dumps(
            {
                "models_directory": str(MODEL_DIR),
                "reports_directory": str(REPORT_DIR),
                "metric_rows": len(metrics),
                "saved_model_verification": reload_results,
            },
            indent=2,
        )
    )


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No results._"
    headers = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        values = [
            "n/a" if pd.isna(value) else str(value)
            for value in row
        ]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("default")
        main()
