"""Hyperparameter tuning module using 5-fold cross-validated GridSearchCV."""

from __future__ import annotations

from typing import Dict

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import GridSearchCV

from src.evaluation import compute_classification_metrics, compute_regression_metrics
from src.preprocessing import RANDOM_STATE


def tune_random_forest_classifier(splits: Dict[str, object]) -> Dict[str, object]:
    """Run 5-fold GridSearchCV (F1) on RandomForestClassifier using training data only."""
    X_train = splits["X_train_unscaled"]
    X_test = splits["X_test_unscaled"]
    y_train = splits["y_train"]
    y_test = splits["y_test"]

    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [6, 10, 14],
        "class_weight": ["balanced", None],
    }
    grid = GridSearchCV(
        estimator=RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        param_grid=param_grid,
        cv=5,
        scoring="f1",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    best_clf = grid.best_estimator_
    preds = best_clf.predict(X_test)
    probs = best_clf.predict_proba(X_test)[:, 1]
    test_metrics = compute_classification_metrics(y_test, preds, probs)

    return {
        "best_estimator": best_clf,
        "best_params": grid.best_params_,
        "best_cv_f1": float(grid.best_score_),
        "test_metrics": test_metrics,
        "test_probs": probs,
        "test_preds": preds,
    }


def tune_random_forest_regressor(splits: Dict[str, object]) -> Dict[str, object]:
    """Run 5-fold GridSearchCV (R2) on RandomForestRegressor using training data only."""
    X_train = splits["X_train_unscaled"]
    X_test = splits["X_test_unscaled"]
    y_train = splits["y_train"]
    y_test = splits["y_test"]

    param_grid = {
        "n_estimators": [150, 300],
        "max_depth": [6, 10, 14, None],
    }
    grid = GridSearchCV(
        estimator=RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        param_grid=param_grid,
        cv=5,
        scoring="r2",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    best_reg = grid.best_estimator_
    preds = best_reg.predict(X_test)
    test_metrics = compute_regression_metrics(y_test, preds)

    return {
        "best_estimator": best_reg,
        "best_params": grid.best_params_,
        "best_cv_r2": float(grid.best_score_),
        "test_metrics": test_metrics,
        "test_preds": preds,
    }
