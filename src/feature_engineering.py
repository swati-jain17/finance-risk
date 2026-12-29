"""Feature engineering module for HCL Capital Trust credit risk models."""

from __future__ import annotations

import numpy as np
import pandas as pd


RAW_FEATURE_COLUMNS = [
    "age",
    "employment_type",
    "years_employed",
    "annual_income",
    "credit_score",
    "existing_loans_count",
    "loan_amount_requested",
    "loan_term_months",
    "interest_rate",
    "debt_to_income_ratio",
    "num_credit_inquiries_last_6m",
    "late_payments_last_12m",
    "collateral_value",
    "region",
    "marital_status",
    "num_dependents",
    "education_level",
    "account_tenure_years",
    "previous_default_flag",
    "macroeconomic_index",
    "application_channel",
    "days_since_reference",
]

CATEGORICAL_FEATURES = [
    "employment_type",
    "region",
    "marital_status",
    "education_level",
    "application_channel",
]

TARGET_COLUMNS = ["credit_risk_score", "loan_default"]
ID_COLUMNS = ["customer_id"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-grounded derived features safely without target leakage.

    Works identically on full batch DataFrames and single-row applicant inputs.
    """
    out = df.copy()

    income_safe = np.maximum(out["annual_income"].astype(float), 0.0) + 1.0
    loan_safe = np.maximum(out["loan_amount_requested"].astype(float), 0.0) + 1.0
    term_safe = np.maximum(out["loan_term_months"].astype(float), 1.0)
    working_years_base = np.maximum(out["age"].astype(float) - 17.0, 1.0)

    out["loan_to_income_ratio"] = out["loan_amount_requested"] / income_safe
    out["collateral_coverage_ratio"] = out["collateral_value"] / loan_safe
    out["estimated_annual_debt"] = out["annual_income"] * out["debt_to_income_ratio"]
    out["income_per_dependent"] = out["annual_income"] / (out["num_dependents"] + 1.0)
    out["employment_stability_ratio"] = np.clip(
        out["years_employed"] / working_years_base, 0.0, 1.0
    )
    out["credit_stress_index"] = (
        out["existing_loans_count"] * (1.0 + out["late_payments_last_12m"])
        + out["num_credit_inquiries_last_6m"]
    )
    out["loans_macro_interaction"] = (
        out["existing_loans_count"] * out["macroeconomic_index"]
    )
    out["estimated_monthly_payment"] = (
        out["loan_amount_requested"]
        * (1.0 + (out["interest_rate"] / 100.0) * (term_safe / 12.0))
    ) / term_safe

    return out
