"""Standalone applicant risk prediction module loading saved joblib pipelines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

from src.feature_engineering import RAW_FEATURE_COLUMNS, engineer_features


MODELS_DIR = Path("models")
CLF_PIPELINE_PATH = MODELS_DIR / "classification_pipeline.pkl"
REG_PIPELINE_PATH = MODELS_DIR / "regression_pipeline.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

RISK_THRESHOLDS = {
    "Low": (0.0, 0.20),
    "Moderate": (0.20, 0.40),
    "High": (0.40, 0.65),
    "Very High": (0.65, 1.01),
}


def classify_risk_band(prob: float) -> str:
    """Map predicted default probability to an interpretable banking risk band."""
    if prob < 0.20:
        return "Low"
    if prob < 0.40:
        return "Moderate"
    if prob < 0.65:
        return "High"
    return "Very High"


def load_saved_artifacts(
    clf_path: Path = CLF_PIPELINE_PATH,
    reg_path: Path = REG_PIPELINE_PATH,
    meta_path: Path = METADATA_PATH,
) -> Dict[str, Any]:
    """Load saved classification pipeline, regression pipeline, and metadata."""
    clf_pipe = joblib.load(clf_path)
    reg_pipe = joblib.load(reg_path)
    metadata = {}
    if meta_path.exists():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    return {
        "classification_pipeline": clf_pipe,
        "regression_pipeline": reg_pipe,
        "metadata": metadata,
    }


def _explain_applicant_factors(row_fe: pd.Series) -> List[Dict[str, str]]:
    """Generate human-readable underwriting factor explanations for an applicant."""
    factors: List[Dict[str, str]] = []

    if row_fe["previous_default_flag"] == 1:
        factors.append({"factor": "Prior Default Flag", "impact": "Increases Risk", "detail": "Applicant has a recorded previous default."})
    if row_fe["credit_score"] < 620:
        factors.append({"factor": "Low Credit Score", "impact": "Increases Risk", "detail": f"Bureau score ({row_fe['credit_score']:.0f}) is below prime threshold (620)."})
    elif row_fe["credit_score"] >= 740:
        factors.append({"factor": "Strong Credit Score", "impact": "Reduces Risk", "detail": f"Bureau score ({row_fe['credit_score']:.0f}) indicates strong repayment history."})

    if row_fe["debt_to_income_ratio"] >= 0.45:
        factors.append({"factor": "Elevated Debt-to-Income", "impact": "Increases Risk", "detail": f"DTI of {row_fe['debt_to_income_ratio']:.2f} strains monthly repayment capacity."})
    else:
        factors.append({"factor": "Manageable Debt-to-Income", "impact": "Reduces Risk", "detail": f"DTI of {row_fe['debt_to_income_ratio']:.2f} is within conservative underwriting limits."})

    if row_fe["late_payments_last_12m"] >= 2:
        factors.append({"factor": "Recent Delinquencies", "impact": "Increases Risk", "detail": f"{int(row_fe['late_payments_last_12m'])} late payments recorded in the last 12 months."})

    if row_fe["loan_to_income_ratio"] > 2.5:
        factors.append({"factor": "High Loan-to-Income Ratio", "impact": "Increases Risk", "detail": f"Requested loan is {row_fe['loan_to_income_ratio']:.2f}x annual income."})

    if row_fe["collateral_coverage_ratio"] >= 0.8:
        factors.append({"factor": "Strong Collateral Coverage", "impact": "Reduces Risk", "detail": f"Collateral covers {row_fe['collateral_coverage_ratio']*100:.0f}% of requested loan."})

    return factors[:5]


def predict_applicant(
    applicant: Dict[str, Any],
    threshold: float = 0.50,
    artifacts: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Predict loan default probability, class, credit risk score, and explanation."""
    if artifacts is None:
        artifacts = load_saved_artifacts()

    row_dict = {col: applicant[col] for col in RAW_FEATURE_COLUMNS}
    df_input = pd.DataFrame([row_dict])
    df_fe = engineer_features(df_input)

    clf_pipe = artifacts["classification_pipeline"]
    reg_pipe = artifacts["regression_pipeline"]

    default_prob = float(clf_pipe.predict_proba(df_fe)[0, 1])
    predicted_class = int(default_prob >= threshold)
    risk_score = float(reg_pipe.predict(df_fe)[0])
    risk_band = classify_risk_band(default_prob)
    factors = _explain_applicant_factors(df_fe.iloc[0])

    return {
        "default_probability": round(default_prob, 4),
        "predicted_default_class": predicted_class,
        "predicted_default_label": "Default (1)" if predicted_class == 1 else "Non-Default (0)",
        "predicted_credit_risk_score": round(risk_score, 2),
        "risk_category": risk_band,
        "threshold_used": threshold,
        "key_factors": factors,
    }
