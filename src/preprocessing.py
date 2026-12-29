"""Leakage-free preprocessing and train/test splitting for classification and regression."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.feature_engineering import (
    CATEGORICAL_FEATURES,
    ID_COLUMNS,
    TARGET_COLUMNS,
    engineer_features,
)

RANDOM_STATE = 42


def prepare_feature_matrix(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Apply feature engineering and return X (no IDs or targets) plus column lists."""
    df_fe = engineer_features(df)
    drop_cols = [c for c in ID_COLUMNS + TARGET_COLUMNS if c in df_fe.columns]
    X = df_fe.drop(columns=drop_cols)
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in X.columns]
    num_cols = [c for c in X.columns if c not in cat_cols]
    return X, num_cols, cat_cols


def build_preprocessor(
    num_cols: List[str], cat_cols: List[str], scale_numeric: bool = True
) -> ColumnTransformer:
    """Build a scikit-learn ColumnTransformer with optional StandardScaler on numerics."""
    num_transformer = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("num", num_transformer, num_cols),
            (
                "cat",
                OneHotEncoder(
                    drop="first", handle_unknown="ignore", sparse_output=False
                ),
                cat_cols,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_classification_splits(
    df: pd.DataFrame, test_size: float = 0.2, random_state: int = RANDOM_STATE
) -> Dict[str, object]:
    """Create stratified 80:20 train/test splits for loan_default without target leakage."""
    X, num_cols, cat_cols = prepare_feature_matrix(df)
    y = df["loan_default"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    prep_scaled = build_preprocessor(num_cols, cat_cols, scale_numeric=True)
    prep_unscaled = build_preprocessor(num_cols, cat_cols, scale_numeric=False)

    X_train_scaled = pd.DataFrame(
        prep_scaled.fit_transform(X_train),
        columns=prep_scaled.get_feature_names_out(),
        index=X_train.index,
    )
    X_test_scaled = pd.DataFrame(
        prep_scaled.transform(X_test),
        columns=prep_scaled.get_feature_names_out(),
        index=X_test.index,
    )

    X_train_unscaled = pd.DataFrame(
        prep_unscaled.fit_transform(X_train),
        columns=prep_unscaled.get_feature_names_out(),
        index=X_train.index,
    )
    X_test_unscaled = pd.DataFrame(
        prep_unscaled.transform(X_test),
        columns=prep_unscaled.get_feature_names_out(),
        index=X_test.index,
    )

    return {
        "X_train_raw": X_train,
        "X_test_raw": X_test,
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "X_train_unscaled": X_train_unscaled,
        "X_test_unscaled": X_test_unscaled,
        "y_train": y_train,
        "y_test": y_test,
        "prep_scaled": prep_scaled,
        "prep_unscaled": prep_unscaled,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
    }


def get_regression_splits(
    df: pd.DataFrame, test_size: float = 0.2, random_state: int = RANDOM_STATE
) -> Dict[str, object]:
    """Create 80:20 train/test splits for credit_risk_score without target leakage."""
    X, num_cols, cat_cols = prepare_feature_matrix(df)
    y = df["credit_risk_score"].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    prep_scaled = build_preprocessor(num_cols, cat_cols, scale_numeric=True)
    prep_unscaled = build_preprocessor(num_cols, cat_cols, scale_numeric=False)

    X_train_scaled = pd.DataFrame(
        prep_scaled.fit_transform(X_train),
        columns=prep_scaled.get_feature_names_out(),
        index=X_train.index,
    )
    X_test_scaled = pd.DataFrame(
        prep_scaled.transform(X_test),
        columns=prep_scaled.get_feature_names_out(),
        index=X_test.index,
    )

    X_train_unscaled = pd.DataFrame(
        prep_unscaled.fit_transform(X_train),
        columns=prep_unscaled.get_feature_names_out(),
        index=X_train.index,
    )
    X_test_unscaled = pd.DataFrame(
        prep_unscaled.transform(X_test),
        columns=prep_unscaled.get_feature_names_out(),
        index=X_test.index,
    )

    return {
        "X_train_raw": X_train,
        "X_test_raw": X_test,
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "X_train_unscaled": X_train_unscaled,
        "X_test_unscaled": X_test_unscaled,
        "y_train": y_train,
        "y_test": y_test,
        "prep_scaled": prep_scaled,
        "prep_unscaled": prep_unscaled,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
    }
