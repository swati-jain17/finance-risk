"""Unit tests for data cleaning and audit pipeline."""

from pathlib import Path
import pandas as pd

from src.data_cleaning import clean_annual_income, clean_dataset


def test_clean_annual_income_parser():
    assert clean_annual_income("$3,000.00") == 3000.0
    assert clean_annual_income("45655 INR") == 45655.0
    assert pd.isna(clean_annual_income(None))


def test_cleaned_dataset_integrity():
    df_clean, audit = clean_dataset(save_outputs=False)
    assert audit["raw_rows"] == 5566
    assert audit["duplicate_rows"] == 66
    assert audit["unique_rows"] == 5500
    assert df_clean.isna().sum().sum() == 0
    assert df_clean["age"].between(18, 100).all()
    assert df_clean["credit_score"].between(300, 900).all()
    assert set(df_clean["marital_status"].unique()).issubset(
        {"Married", "Single", "Divorced", "Widowed"}
    )
    assert Path("data/processed/finance_credit_risk_cleaned.csv").exists()
