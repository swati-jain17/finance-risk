"""Unit tests for preprocessing, target leakage prevention, and saved models."""

from pathlib import Path
import joblib
import pandas as pd

from src.preprocessing import get_classification_splits, get_regression_splits


def test_no_target_leakage_in_splits():
    df = pd.read_csv("data/processed/finance_credit_risk_cleaned.csv")
    clf_splits = get_classification_splits(df)
    reg_splits = get_regression_splits(df)

    for forbidden in ("customer_id", "loan_default", "credit_risk_score"):
        assert forbidden not in clf_splits["X_train_raw"].columns
        assert forbidden not in reg_splits["X_train_raw"].columns


def test_saved_models_exist_and_load():
    for fname in [
        "models/best_classifier.pkl",
        "models/best_regressor.pkl",
        "models/classification_pipeline.pkl",
        "models/regression_pipeline.pkl",
    ]:
        assert Path(fname).exists(), f"Missing saved artifact: {fname}"
        obj = joblib.load(fname)
        assert obj is not None
