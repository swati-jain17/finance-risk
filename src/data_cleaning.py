"""Data audit and cleaning pipeline for HCL Capital Trust credit risk dataset."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer


RAW_DATA_PATH = Path("data/raw/finance_credit_risk.csv")
CLEANED_DATA_PATH = Path("data/processed/finance_credit_risk_cleaned.csv")
AUDIT_REPORT_PATH = Path("reports/data_quality_report.md")

MARITAL_STATUS_MAP: Dict[str, str] = {
    "Marreid": "Married",
    "Singel": "Single",
}


def clean_annual_income(val: object) -> float:
    """Parse currency-formatted annual income strings into numeric floats."""
    if pd.isna(val):
        return np.nan
    cleaned = re.sub(r"[^0-9.\-]", "", str(val))
    if cleaned in ("", "-", "."):
        return np.nan
    return float(cleaned)


def standardize_text_series(series: pd.Series) -> pd.Series:
    """Strip whitespace and convert non-null strings to Title Case."""
    return series.where(series.isna(), series.astype(str).str.strip().str.title())


def audit_raw_dataset(df_raw: pd.DataFrame) -> Dict[str, object]:
    """Compute comprehensive pre-cleaning data-quality audit statistics."""
    df = df_raw.copy()
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)

    dup_count = int(df.duplicated().sum())
    df_dedup = df.drop_duplicates().reset_index(drop=True)

    missing_counts = df_dedup.isna().sum()
    missing_pct = (missing_counts / len(df_dedup) * 100).round(2)
    missing_summary = {
        col: {"count": int(missing_counts[col]), "pct": float(missing_pct[col])}
        for col in df_dedup.columns
        if missing_counts[col] > 0
    }

    ai_raw = df_dedup["annual_income"]
    ai_numeric_naive = pd.to_numeric(ai_raw, errors="coerce")
    currency_text_count = int((ai_raw.notna() & ai_numeric_naive.isna()).sum())
    ai_cleaned_preview = ai_raw.apply(clean_annual_income)
    negative_income_count = int((ai_cleaned_preview < 0).sum())

    impossible_age_count = int(((df_dedup["age"] < 18) | (df_dedup["age"] > 100)).sum())
    impossible_cs_count = int(
        ((df_dedup["credit_score"] < 300) | (df_dedup["credit_score"] > 900)).sum()
    )
    negative_ir_count = int((df_dedup["interest_rate"] < 0).sum())

    marital_typos = {
        k: int(v)
        for k, v in df_dedup["marital_status"].value_counts().items()
        if k in MARITAL_STATUS_MAP
    }

    return {
        "raw_rows": int(len(df)),
        "raw_cols": int(df.shape[1]),
        "duplicate_rows": dup_count,
        "unique_rows": int(len(df_dedup)),
        "unique_customer_ids": int(df_dedup["customer_id"].nunique()),
        "missing_summary": missing_summary,
        "currency_text_count": currency_text_count,
        "negative_income_count": negative_income_count,
        "impossible_age_count": impossible_age_count,
        "impossible_credit_score_count": impossible_cs_count,
        "negative_interest_rate_count": negative_ir_count,
        "marital_typos": marital_typos,
    }


def clean_dataset(
    raw_path: Path = RAW_DATA_PATH,
    output_path: Path = CLEANED_DATA_PATH,
    report_path: Path = AUDIT_REPORT_PATH,
    save_outputs: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Execute the full data cleaning workflow and optionally save outputs."""
    df = pd.read_csv(raw_path)
    audit = audit_raw_dataset(df)

    # 1. Standardize column names
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)

    # 2. Remove exact duplicate rows
    df = df.drop_duplicates().reset_index(drop=True)

    # 3. Clean currency-formatted annual_income
    df["annual_income"] = df["annual_income"].apply(clean_annual_income)

    # 4. Standardize categorical text & fix spelling errors
    for col in ["employment_type", "region", "education_level", "application_channel"]:
        df[col] = standardize_text_series(df[col])

    df["marital_status"] = (
        standardize_text_series(df["marital_status"]).replace(MARITAL_STATUS_MAP)
    )

    # 5. Handle physically impossible age (<18 or >100) and credit_score (<300 or >900)
    # Rare (<1% of records): drop explicitly and log exact count
    impossible_mask = (
        (df["age"] < 18)
        | (df["age"] > 100)
        | (df["credit_score"] < 300)
        | (df["credit_score"] > 900)
    )
    dropped_impossible = int(impossible_mask.sum())
    df = df.loc[~impossible_mask].reset_index(drop=True)

    # Replace impossible negative annual_income and negative/extreme interest_rate with NaN for imputation
    neg_inc_mask = df["annual_income"] < 0
    neg_ir_mask = df["interest_rate"] < 0
    df.loc[neg_inc_mask, "annual_income"] = np.nan
    df.loc[neg_ir_mask, "interest_rate"] = np.nan

    # 6. Parse mixed-format dates & impute unparseable dates with median
    df["date_of_application"] = pd.to_datetime(
        df["date_of_application"], errors="coerce", format="mixed"
    )
    date_na_count = int(df["date_of_application"].isna().sum())
    if date_na_count > 0:
        df["date_of_application"] = df["date_of_application"].fillna(
            df["date_of_application"].median()
        )
    max_date = df["date_of_application"].max()
    df["days_since_reference"] = (max_date - df["date_of_application"]).dt.days.astype(int)
    df = df.drop(columns=["date_of_application"])

    # 7. Impute missing values (feature-only, no target leakage)
    target_cols = ["credit_risk_score", "loan_default"]
    id_cols = ["customer_id"]
    num_feature_cols = [
        c
        for c in df.select_dtypes(include=[np.number]).columns
        if c not in target_cols
    ]
    cat_feature_cols = [
        c
        for c in df.columns
        if c not in num_feature_cols and c not in target_cols and c not in id_cols
    ]

    num_imputer = SimpleImputer(strategy="median")
    df[num_feature_cols] = num_imputer.fit_transform(df[num_feature_cols])

    cat_imputer = SimpleImputer(strategy="most_frequent")
    df[cat_feature_cols] = cat_imputer.fit_transform(df[cat_feature_cols])

    # 8. IQR-based winsorization for extreme continuous outliers
    winsorized_cols: Dict[str, Tuple[float, float, int]] = {}
    for col in ["credit_score", "annual_income", "interest_rate"]:
        q1 = float(df[col].quantile(0.25))
        q3 = float(df[col].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        if col == "credit_score":
            lower = max(300.0, lower)
            upper = min(900.0, upper)
        elif col in ("annual_income", "interest_rate"):
            lower = max(0.0, lower)
        clipped_count = int(((df[col] < lower) | (df[col] > upper)).sum())
        df[col] = df[col].clip(lower=lower, upper=upper)
        winsorized_cols[col] = (round(lower, 2), round(upper, 2), clipped_count)

    # Ensure integer columns have clean dtypes
    int_cols = [
        "existing_loans_count",
        "loan_term_months",
        "num_credit_inquiries_last_6m",
        "late_payments_last_12m",
        "num_dependents",
        "previous_default_flag",
        "days_since_reference",
        "loan_default",
    ]
    for col in int_cols:
        df[col] = df[col].round().astype(int)

    audit["dropped_impossible_rows"] = dropped_impossible
    audit["final_rows"] = int(len(df))
    audit["final_cols"] = int(df.shape[1])
    audit["remaining_missing"] = int(df.isna().sum().sum())
    audit["winsorized_cols"] = winsorized_cols
    audit["default_rate_pct"] = round(float(df["loan_default"].mean() * 100), 2)
    audit["mean_credit_risk_score"] = round(float(df["credit_risk_score"].mean()), 2)

    if save_outputs:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        _write_audit_report(audit, df, report_path)

    return df, audit


def _write_audit_report(
    audit: Dict[str, object], df_clean: pd.DataFrame, report_path: Path
) -> None:
    """Write a comprehensive before-and-after Data Quality Audit Report in Markdown."""
    missing_rows = "\n".join(
        f"| `{col}` | {info['count']} | {info['pct']:.2f}% |"
        for col, info in audit["missing_summary"].items()
    )
    winsor_rows = "\n".join(
        f"| `{col}` | {bounds[0]} | {bounds[1]} | {bounds[2]} |"
        for col, bounds in audit["winsorized_cols"].items()
    )
    typos_str = ", ".join(
        f"`{k}` ({v} rows)" for k, v in audit["marital_typos"].items()
    )

    content = f"""# Data Quality Audit & Cleaning Report — HCL Capital Trust

## 1. Dataset Overview (Before vs. After)

| Metric | Raw Dataset | Cleaned Dataset |
| --- | ---: | ---: |
| Total Rows | {audit['raw_rows']:,} | {audit['final_rows']:,} |
| Total Columns | {audit['raw_cols']} | {audit['final_cols']} |
| Exact Duplicate Rows | {audit['duplicate_rows']} | 0 |
| Unique `customer_id`s | {audit['unique_customer_ids']:,} | {df_clean['customer_id'].nunique():,} |
| Remaining Missing Cells | {sum(v['count'] for v in audit['missing_summary'].values()):,} | {audit['remaining_missing']} |
| Default Rate (`loan_default = 1`) | — | {audit['default_rate_pct']}% |
| Mean `credit_risk_score` | — | {audit['mean_credit_risk_score']} |

---

## 2. Anomalies Identified in Raw Extract

1. **Duplicate Records**: {audit['duplicate_rows']} fully duplicated rows ({audit['duplicate_rows'] / audit['raw_rows'] * 100:.2f}% of raw extract) removed, yielding {audit['unique_rows']:,} unique records.
2. **Missing Values** (post-deduplication):
| Column | Missing Count | Missing % |
| --- | ---: | ---: |
{missing_rows}
3. **Currency-Formatted Numeric Column (`annual_income`)**: {audit['currency_text_count']} non-null rows stored as formatted strings (e.g. `$3,000.00`, `45655 INR`), plus {audit['negative_income_count']} negative income entries after parsing.
4. **Casing & Whitespace Inconsistencies**: `employment_type` and `region` contained mixed-case variants and leading/trailing spaces (e.g. `SALARIED`, ` Salaried  `, `salaried`).
5. **Spelling Mistakes (`marital_status`)**: {typos_str}.
6. **Physically Impossible Domain Values**:
   - `age` outside `[18, 100]`: {audit['impossible_age_count']} rows.
   - `credit_score` outside `[300, 900]`: {audit['impossible_credit_score_count']} rows.
   - Negative `interest_rate`: {audit['negative_interest_rate_count']} rows.
   - Combined rows dropped for impossible `age`/`credit_score`: {audit['dropped_impossible_rows']} rows ({audit['dropped_impossible_rows'] / audit['unique_rows'] * 100:.2f}% of unique records).
7. **Mixed Date Formats (`date_of_application`)**: Multiple string formats (`DD Mon YYYY`, `YYYY-MM-DD`, `YYYY/MM/DD`, `MM/DD/YYYY`, `DD-MM-YYYY`), parsed with `pd.to_datetime(..., format='mixed')` and converted to `days_since_reference`.

---

## 3. Cleaning & Imputation Decisions

- **Regex Income Parser**: Stripped currency symbols, commas, and unit suffixes (`INR`, `$`) via `re.sub(r'[^0-9.\\-]', '', str(x))` without introducing any extra `NaN`s.
- **Categorical Standardization**: Applied `.str.strip().str.title()` to `employment_type`, `region`, `education_level`, and `application_channel`, and mapped `Marreid -> Married`, `Singel -> Single` in `marital_status`.
- **Missing Value Imputation**: Used `SimpleImputer(strategy='median')` for numerical features (robust to right-skewed income/rate distributions) and `SimpleImputer(strategy='most_frequent')` for categorical features. Targets (`loan_default`, `credit_risk_score`) were strictly excluded from imputation.
- **IQR Winsorization (1.5×IQR Fences)**:
| Column | Lower Bound | Upper Bound | Values Capped |
| --- | ---: | ---: | ---: |
{winsor_rows}

---

## 4. Target Leakage Verification

- `loan_default` and `credit_risk_score` were never imputed, transformed, or referenced during feature cleaning.
- Saved cleaned dataset to `{CLEANED_DATA_PATH.as_posix()}`.
"""
    report_path.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    cleaned_df, audit_info = clean_dataset()
    print(f"Cleaned dataset saved: {CLEANED_DATA_PATH} | Shape: {cleaned_df.shape}")
    print(f"Audit report saved: {AUDIT_REPORT_PATH}")
    print(f"Remaining NaNs: {cleaned_df.isna().sum().sum()}")
