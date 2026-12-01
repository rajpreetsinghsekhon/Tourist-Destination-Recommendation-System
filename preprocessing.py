"""Dataset cleaning and feature preparation for destination recommendation models."""

import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


_NON_FEATURE_NAME_PARTS = (
    "destination_name",
    "latitude",
    "longitude",
    "description",
    "image",
    "url",
    "airport",
    "railway",
    "attraction",
    "activity",
    "language",
    "famous_for",
    "recommended_month",
    "reviews",
    "rating",
)


def clean_dataset(dataframe):
    """Normalize blank values and convert columns that are genuinely numeric."""
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("The tourism dataset must be a pandas DataFrame.")
    if dataframe.empty:
        raise ValueError("The tourism dataset is empty.")

    cleaned = dataframe.copy()
    cleaned = cleaned.dropna(how="all")
    if cleaned.empty:
        raise ValueError("The tourism dataset has no non-empty records.")

    for column in cleaned.columns:
        if pd.api.types.is_object_dtype(cleaned[column]) or pd.api.types.is_string_dtype(cleaned[column]):
            values = cleaned[column].astype("string").str.strip()
            values = values.replace("", pd.NA)
            numeric_values = pd.to_numeric(values.str.replace(",", "", regex=False), errors="coerce")
            populated = values.notna()
            if populated.any() and numeric_values[populated].notna().mean() >= 0.8:
                cleaned[column] = numeric_values
            else:
                cleaned[column] = values

    numeric_columns = cleaned.select_dtypes(include="number").columns
    cleaned[numeric_columns] = cleaned[numeric_columns].replace([np.inf, -np.inf], np.nan)
    return cleaned.reset_index(drop=True)


def _is_excluded_feature(column):
    normalized = re.sub(r"[^a-z0-9]+", "_", str(column).casefold()).strip("_")
    if re.search(r"(^|_)id$", normalized):
        return True
    return any(part in normalized for part in _NON_FEATURE_NAME_PARTS)


def select_model_features(dataframe):
    """Select numeric travel characteristics and low-cardinality categorical features."""
    numeric_columns = [
        column
        for column in dataframe.select_dtypes(include="number").columns
        if not _is_excluded_feature(column)
    ]
    categorical_columns = []
    for column in dataframe.columns:
        if column in numeric_columns or _is_excluded_feature(column):
            continue
        if not (
            pd.api.types.is_object_dtype(dataframe[column])
            or pd.api.types.is_string_dtype(dataframe[column])
            or isinstance(dataframe[column].dtype, pd.CategoricalDtype)
        ):
            continue
        distinct_count = dataframe[column].nunique(dropna=True)
        if 1 < distinct_count <= min(40, max(10, len(dataframe) // 2)):
            categorical_columns.append(column)

    if not numeric_columns and not categorical_columns:
        raise ValueError("No usable numeric or categorical tourism features were found.")
    return numeric_columns, categorical_columns


def build_feature_transformer(dataframe):
    """Build and fit a scaled, imputed, categorical-aware feature matrix."""
    numeric_columns, categorical_columns = select_model_features(dataframe)
    model_data = dataframe.copy()
    transformers = []

    if numeric_columns:
        for column in numeric_columns:
            model_data[column] = pd.to_numeric(model_data[column], errors="coerce").astype(float)
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_columns))

    if categorical_columns:
        for column in categorical_columns:
            values = model_data[column].astype(object)
            model_data[column] = values.where(pd.notna(values), np.nan)
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical_columns))

    transformer = ColumnTransformer(transformers, remainder="drop", sparse_threshold=0)
    matrix = transformer.fit_transform(model_data)
    if matrix.shape[1] == 0:
        raise ValueError("Preprocessing produced no usable model features.")
    return transformer, np.asarray(matrix, dtype=float), numeric_columns, categorical_columns
