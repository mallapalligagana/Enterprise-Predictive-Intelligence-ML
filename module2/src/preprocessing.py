from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from module2.src.feature_engineering import clean_review_text


RANDOM_STATE = 42


class OutlierClipper(BaseEstimator, TransformerMixin):
    """Clip selected columns to train-data quantiles."""

    def __init__(self, columns: list[str], lower_quantile: float = 0.01,
                 upper_quantile: float = 0.99) -> None:
        self.columns = columns
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OutlierClipper":
        frame = pd.DataFrame(X).copy()
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.lower_bounds_: dict[str, float] = {}
        self.upper_bounds_: dict[str, float] = {}
        for column in self.columns:
            if column not in frame.columns:
                raise KeyError(f"Outlier clipping column not found: {column}")
            values = pd.to_numeric(frame[column], errors="coerce")
            self.lower_bounds_[column] = float(
                values.quantile(self.lower_quantile)
            )
            self.upper_bounds_[column] = float(
                values.quantile(self.upper_quantile)
            )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = pd.DataFrame(X, columns=self.feature_names_in_).copy()
        for column in self.columns:
            frame[column] = frame[column].clip(
                lower=self.lower_bounds_[column],
                upper=self.upper_bounds_[column],
            )
        return frame

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.feature_names_in_, dtype=object)


def clean_text(text: Any) -> str:
    """Compatibility wrapper for the shared review cleaner."""
    return clean_review_text(text)


def clean_text_series(values: pd.Series) -> pd.Series:
    return values.fillna("").map(clean_text)


def build_tabular_pipeline(
    numerical_columns: list[str],
    categorical_columns: list[str],
    clip_columns: list[str] | None = None,
) -> Pipeline:
    """Create a train-fitted numerical/categorical preprocessing pipeline."""
    clip_columns = clip_columns or []
    numerical_steps: list[tuple[str, Any]] = []
    if clip_columns:
        numerical_steps.append(
            ("clip", OutlierClipper(columns=clip_columns))
        )
    numerical_steps.extend(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", RobustScaler()),
        ]
    )
    numerical_pipeline = Pipeline(numerical_steps)
    categorical_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "encode",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("numerical", numerical_pipeline, numerical_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline([("preprocessor", preprocessor)])


def build_text_pipeline() -> Pipeline:
    """Create a TF-IDF pipeline with cleaning embedded in the vectorizer."""
    vectorizer = TfidfVectorizer(
        preprocessor=clean_text,
        lowercase=False,
        strip_accents="unicode",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )
    return Pipeline([("tfidf", vectorizer)])


def chronological_split(
    frame: pd.DataFrame,
    date_column: str,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by unique dates so every date remains in one partition."""
    sorted_frame = frame.sort_values(date_column).reset_index(drop=True)
    dates = sorted_frame[date_column].drop_duplicates().sort_values()
    train_end = int(len(dates) * train_fraction)
    validation_end = train_end + int(len(dates) * validation_fraction)
    train_dates = set(dates.iloc[:train_end])
    validation_dates = set(dates.iloc[train_end:validation_end])
    train = sorted_frame[sorted_frame[date_column].isin(train_dates)]
    validation = sorted_frame[
        sorted_frame[date_column].isin(validation_dates)
    ]
    test = sorted_frame[
        ~sorted_frame[date_column].isin(train_dates | validation_dates)
    ]
    return train, validation, test


def add_date_features(frame: pd.DataFrame, date_column: str,
                      prefix: str) -> pd.DataFrame:
    """Derive only date features available at prediction time."""
    output = frame.copy()
    parsed = pd.to_datetime(output[date_column], errors="raise")
    output[f"{prefix}_year"] = parsed.dt.year
    output[f"{prefix}_month"] = parsed.dt.month
    output[f"{prefix}_day"] = parsed.dt.day
    output[f"{prefix}_day_of_week"] = parsed.dt.dayofweek
    output[f"{prefix}_week_of_year"] = parsed.dt.isocalendar().week.astype(int)
    output[f"{prefix}_day_of_year"] = parsed.dt.dayofyear
    output[f"{prefix}_is_month_end"] = parsed.dt.is_month_end.astype(int)
    output[f"{prefix}_is_month_start"] = parsed.dt.is_month_start.astype(int)
    return output


def save_pipeline(pipeline: Pipeline, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)


def save_splits(
    output_dir: Path,
    task_name: str,
    splits: dict[str, pd.DataFrame],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, frame in splits.items():
        frame.to_csv(
            output_dir / f"{task_name}_{split_name}_cleaned.csv",
            index=False,
        )


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
