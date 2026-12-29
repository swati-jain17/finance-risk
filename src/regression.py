"""Regression modeling module for continuous credit_risk_score prediction."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

from src.evaluation import compute_regression_metrics
from src.preprocessing import RANDOM_STATE


def train_all_regressors(
    splits: Dict[str, object],
) -> Tuple[pd.DataFrame, Dict[str, object], Dict[str, np.ndarray]]:
    """Train all 4 required regressors and return sorted comparison table."""
    X_tr_s = splits["X_train_scaled"]
    X_te_s = splits["X_test_scaled"]
    X_tr_u = splits["X_train_unscaled"]
    X_te_u = splits["X_test_unscaled"]
    y_train = splits["y_train"]
    y_test = splits["y_test"]

    configs = {
        "Linear Regression": (LinearRegression(), X_tr_s, X_te_s),
        "Decision Tree Regressor": (
            DecisionTreeRegressor(max_depth=8, random_state=RANDOM_STATE),
            X_tr_u,
            X_te_u,
        ),
        "Random Forest Regressor": (
            RandomForestRegressor(
                n_estimators=300, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1
            ),
            X_tr_u,
            X_te_u,
        ),
        "KNN Regressor": (KNeighborsRegressor(n_neighbors=7, n_jobs=-1), X_tr_s, X_te_s),
    }

    trained_models: Dict[str, object] = {}
    preds_dict: Dict[str, np.ndarray] = {}
    rows = []

    for name, (model, X_tr, X_te) in configs.items():
        model.fit(X_tr, y_train)
        preds = model.predict(X_te)
        train_preds = model.predict(X_tr)
        metrics = compute_regression_metrics(y_test, preds)
        train_metrics = compute_regression_metrics(y_train, train_preds)
        metrics["Train_R2"] = train_metrics["R2"]
        metrics["Model"] = name
        rows.append(metrics)
        trained_models[name] = model
        preds_dict[name] = preds

    comparison_df = (
        pd.DataFrame(rows)
        .set_index("Model")[["R2", "RMSE", "MAE", "Train_R2"]]
        .sort_values(by="R2", ascending=False)
    )
    return comparison_df, trained_models, preds_dict
