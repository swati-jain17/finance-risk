"""Unit tests for standalone applicant risk prediction module."""

from src.prediction import classify_risk_band, predict_applicant


def test_risk_band_mapping():
    assert classify_risk_band(0.10) == "Low"
    assert classify_risk_band(0.30) == "Moderate"
    assert classify_risk_band(0.50) == "High"
    assert classify_risk_band(0.80) == "Very High"


def test_predict_applicant_end_to_end():
    sample = {
        "age": 35,
        "employment_type": "Salaried",
        "years_employed": 6.0,
        "annual_income": 55000.0,
        "credit_score": 680.0,
        "existing_loans_count": 1,
        "loan_amount_requested": 100000.0,
        "loan_term_months": 60,
        "interest_rate": 10.5,
        "debt_to_income_ratio": 0.30,
        "num_credit_inquiries_last_6m": 1,
        "late_payments_last_12m": 0,
        "collateral_value": 80000.0,
        "region": "West",
        "marital_status": "Married",
        "num_dependents": 1,
        "education_level": "Graduate",
        "account_tenure_years": 5.0,
        "previous_default_flag": 0,
        "macroeconomic_index": 100.0,
        "application_channel": "Online",
        "days_since_reference": 200,
    }
    res = predict_applicant(sample, threshold=0.5)
    assert 0.0 <= res["default_probability"] <= 1.0
    assert res["predicted_default_class"] in (0, 1)
    assert isinstance(res["predicted_credit_risk_score"], float)
    assert res["risk_category"] in ("Low", "Moderate", "High", "Very High")
    assert len(res["key_factors"]) > 0
