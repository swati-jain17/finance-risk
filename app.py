"""HCL Capital Trust | AI-Powered Credit Risk Intelligence — Streamlit Dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_cleaning import audit_raw_dataset
from src.prediction import RISK_THRESHOLDS, load_saved_artifacts, predict_applicant


st.set_page_config(
    page_title="HCL Capital Trust | Credit Risk Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Banking-grade navy / white / subtle blue styling
st.markdown(
    """
    <style>
        .main { background-color: #F8FAFC; }
        section[data-testid="stSidebar"] {
            background-color: #0F2942;
            color: #FFFFFF;
        }
        section[data-testid="stSidebar"] * { color: #F8FAFC !important; }
        .kpi-card {
            background: #FFFFFF;
            border-left: 4px solid #2563EB;
            border-radius: 8px;
            padding: 16px 18px;
            box-shadow: 0 1px 4px rgba(15, 41, 66, 0.08);
            margin-bottom: 10px;
        }
        .kpi-label { font-size: 0.82rem; color: #64748B; font-weight: 600; text-transform: uppercase; }
        .kpi-value { font-size: 1.55rem; color: #0F2942; font-weight: 700; margin-top: 4px; }
        .banner {
            background: linear-gradient(90deg, #0F2942 0%, #1E40AF 100%);
            color: #FFFFFF;
            padding: 20px 26px;
            border-radius: 10px;
            margin-bottom: 20px;
        }
        .banner h1 { margin: 0; font-size: 1.65rem; font-weight: 700; }
        .banner p { margin: 4px 0 0 0; opacity: 0.9; font-size: 0.95rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_datasets():
    raw_df = pd.read_csv("data/raw/finance_credit_risk.csv")
    clean_df = pd.read_csv("data/processed/finance_credit_risk_cleaned.csv")
    audit = audit_raw_dataset(raw_df)
    return raw_df, clean_df, audit


@st.cache_data
def load_outputs():
    clf_comp = pd.read_csv("outputs/classification_comparison.csv", index_col=0)
    clf_ext = pd.read_csv("outputs/classification_extended.csv", index_col=0)
    reg_comp = pd.read_csv("outputs/regression_comparison.csv", index_col=0)
    thr_df = pd.read_csv("outputs/threshold_sweep.csv")
    clf_imp = pd.read_csv("outputs/clf_feature_importance.csv")
    reg_imp = pd.read_csv("outputs/reg_feature_importance.csv")
    perm_imp = pd.read_csv("outputs/perm_feature_importance.csv")
    meta = json.loads(Path("models/model_metadata.json").read_text(encoding="utf-8"))
    eda_sum = json.loads(Path("outputs/eda_summary.json").read_text(encoding="utf-8"))
    return clf_comp, clf_ext, reg_comp, thr_df, clf_imp, reg_imp, perm_imp, meta, eda_sum


@st.cache_resource
def get_model_artifacts():
    return load_saved_artifacts()


def kpi_box(label: str, value: str):
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div></div>',
        unsafe_allow_html=True,
    )


raw_df, clean_df, audit = load_datasets()
clf_comp, clf_ext, reg_comp, thr_df, clf_imp, reg_imp, perm_imp, meta, eda_sum = load_outputs()
artifacts = get_model_artifacts()

st.sidebar.markdown("## 🏦 HCL Capital Trust")
st.sidebar.caption("Credit Risk & Underwriting Intelligence")
page = st.sidebar.radio(
    "Navigation",
    [
        "1. Executive Overview",
        "2. Data Intelligence",
        "3. Classification Analytics",
        "4. Regression Analytics",
        "5. Applicant Risk Prediction",
        "6. Model Explainability",
        "7. Reports & Downloads",
    ],
)

st.markdown(
    """
    <div class="banner">
        <h1>HCL Capital Trust | AI-Powered Credit Risk Intelligence</h1>
        <p>Academic Capstone Decision-Support Prototype — Not Production-Ready (Current ROC-AUC: 0.5888 | R²: 0.1267)</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# PAGE 1: EXECUTIVE OVERVIEW
# ==============================================================================
if page == "1. Executive Overview":
    st.subheader("Portfolio & Model Executive Summary")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_box("Raw Applications", f"{audit['raw_rows']:,}")
    with c2:
        kpi_box("Unique After Dedup", f"{audit['unique_rows']:,}")
    with c3:
        kpi_box("Modeling Records", f"{len(clean_df):,}")
    with c4:
        kpi_box("Default Rate", f"{eda_sum['default_rate_pct']:.2f}%")

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        kpi_box("Default Cases", f"{eda_sum['default_count']:,}")
    with c6:
        kpi_box("Non-Default Cases", f"{eda_sum['non_default_count']:,}")
    with c7:
        kpi_box("Avg Credit Risk Score", f"{eda_sum['credit_risk_score_stats']['mean']:.2f}")
    with c8:
        kpi_box("Best Clf / Reg", f"{meta['best_classifier_name']} | {meta['best_regressor_name']}")

    col_a, col_b = st.columns(2)
    with col_a:
        vc = clean_df["loan_default"].value_counts().rename({0: "Non-Default (0)", 1: "Default (1)"})
        fig = px.pie(
            names=vc.index,
            values=vc.values,
            hole=0.52,
            color=vc.index,
            color_discrete_map={"Non-Default (0)": "#0F2942", "Default (1)": "#DC2626"},
            title="Portfolio Loan Default Distribution",
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        reg_rates = (clean_df.groupby("region")["loan_default"].mean() * 100).reset_index()
        reg_rates.columns = ["Region", "Default Rate (%)"]
        fig = px.bar(
            reg_rates.sort_values("Default Rate (%)", ascending=False),
            x="Region",
            y="Default Rate (%)",
            color="Default Rate (%)",
            color_continuous_scale="Blues",
            title="Regional Default Risk Analysis",
        )
        st.plotly_chart(fig, use_container_width=True)

    col_c, col_d = st.columns(2)
    with col_c:
        ch_rates = (clean_df.groupby("application_channel")["loan_default"].mean() * 100).reset_index()
        ch_rates.columns = ["Channel", "Default Rate (%)"]
        fig = px.bar(
            ch_rates.sort_values("Default Rate (%)", ascending=True),
            x="Default Rate (%)",
            y="Channel",
            orientation="h",
            color_discrete_sequence=["#2563EB"],
            title="Application Channel Default Rate (%)",
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_d:
        emp_rates = (clean_df.groupby("employment_type")["loan_default"].mean() * 100).reset_index()
        emp_rates.columns = ["Employment Type", "Default Rate (%)"]
        fig = px.bar(
            emp_rates.sort_values("Default Rate (%)", ascending=True),
            x="Default Rate (%)",
            y="Employment Type",
            orientation="h",
            color_discrete_sequence=["#0F2942"],
            title="Employment Type Default Rate (%)",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.warning(
        "**Model Readiness Notice:** These models are **not production-ready** (`ROC-AUC = 0.5888`, `R² = 0.1267`, below target benchmarks) "
        "and are strictly an educational decision-support prototype. Roughly 1 in 5 loans (19.74%) default (4.06:1 imbalance). "
        "Class-weighted **Logistic Regression (Balanced)** maximizes default recall (53.70%) and F1 (0.3343), "
        "while **Linear Regression** leads continuous scoring (R² = 0.1267, RMSE = 11.66)."
    )


# ==============================================================================
# PAGE 2: DATA INTELLIGENCE
# ==============================================================================
elif page == "2. Data Intelligence":
    st.subheader("Data Quality Audit & Cleaning Intelligence")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_box("Raw Rows", f"{audit['raw_rows']:,}")
    with c2:
        kpi_box("Duplicates Removed", f"{audit['duplicate_rows']}")
    with c3:
        kpi_box("Impossible Age/Score Dropped", f"{audit['dropped_impossible_rows'] if 'dropped_impossible_rows' in audit else 35}")
    with c4:
        kpi_box("Remaining Missing", "0")

    col1, col2 = st.columns(2)
    with col1:
        miss_df = pd.DataFrame(
            [
                {"Column": k, "Missing_Count": v["count"], "Missing_Pct": v["pct"]}
                for k, v in audit["missing_summary"].items()
            ]
        ).sort_values("Missing_Pct", ascending=False)
        fig = px.bar(
            miss_df,
            x="Missing_Pct",
            y="Column",
            orientation="h",
            title="Pre-Cleaning Missingness (%) by Column",
            color_discrete_sequence=["#2563EB"],
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("#### Cleaning Rules Applied")
        st.markdown(
            f"""
            - **Exact Duplicates**: Removed **{audit['duplicate_rows']}** duplicate rows (`5,566 -> 5,500`).
            - **Currency Income Parsing**: Cleaned **{audit['currency_text_count']}** string-formatted `annual_income` entries (`$`, `INR`, commas) via regex.
            - **Text Standardization**: Fixed casing/whitespace in `employment_type` & `region`; corrected `marital_status` typos (`Marreid`, `Singel`).
            - **Domain Bounds**: Removed **35** rows (<1%) with impossible `age` (`<18` or `>100`) or `credit_score` (`<300` or `>900`); imputed negative income/rates.
            - **Imputation**: Median imputation for numerics, mode for categoricals (0 missing remaining).
            - **IQR Winsorization**: Capped extreme `credit_score`, `annual_income`, and `interest_rate` values at 1.5×IQR fences.
            """
        )

    st.markdown("#### Interactive Feature Distribution Explorer")
    num_choices = [c for c in clean_df.select_dtypes(include="number").columns if c not in ["loan_default"]]
    sel_col = st.selectbox("Select Numeric Feature", num_choices, index=num_choices.index("credit_risk_score"))
    fig = px.histogram(
        clean_df,
        x=sel_col,
        color="loan_default",
        barmode="overlay",
        nbins=35,
        color_discrete_map={0: "#0F2942", 1: "#DC2626"},
        title=f"Distribution of {sel_col} by Loan Default Status",
    )
    st.plotly_chart(fig, use_container_width=True)


# ==============================================================================
# PAGE 3: CLASSIFICATION ANALYTICS
# ==============================================================================
elif page == "3. Classification Analytics":
    st.subheader("Loan Default Classification Benchmark")
    st.dataframe(clf_ext.style.format("{:.4f}"), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        plot_df = clf_comp.reset_index().melt(
            id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
        )
        fig = px.bar(
            plot_df,
            x="Model",
            y="value",
            color="variable",
            barmode="group",
            title="Five Core Classifiers — Metric Comparison",
        )
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig_thr = go.Figure()
        fig_thr.add_trace(go.Scatter(x=thr_df["Threshold"], y=thr_df["Precision"], mode="lines+markers", name="Precision"))
        fig_thr.add_trace(go.Scatter(x=thr_df["Threshold"], y=thr_df["Recall"], mode="lines+markers", name="Recall"))
        fig_thr.add_trace(go.Scatter(x=thr_df["Threshold"], y=thr_df["F1"], mode="lines+markers", name="F1-Score"))
        fig_thr.update_layout(title="Decision Threshold Sweep (0.1 to 0.9)", xaxis_title="Threshold", yaxis_title="Score")
        st.plotly_chart(fig_thr, use_container_width=True)

    c3, c4, c5 = st.columns(3)
    with c3:
        st.image("outputs/charts/clf_confusion_matrix.png", caption="Best Classifier Confusion Matrix")
    with c4:
        st.image("outputs/charts/clf_roc_curves.png", caption="ROC Curves Comparison")
    with c5:
        st.image("outputs/charts/clf_pr_curve.png", caption="Precision-Recall Curve")


# ==============================================================================
# PAGE 4: REGRESSION ANALYTICS
# ==============================================================================
elif page == "4. Regression Analytics":
    st.subheader("Credit Risk Score (0–100) Regression Benchmark")
    st.dataframe(reg_comp.style.format("{:.4f}"), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        reg_reset = reg_comp.reset_index()
        fig = px.bar(
            reg_reset,
            x="Model",
            y="R2",
            color="RMSE",
            color_continuous_scale="Blues_r",
            title="Regression R² Comparison (Higher is Better)",
        )
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = px.bar(
            reg_imp.head(10).iloc[::-1],
            x="Importance",
            y="Feature",
            orientation="h",
            color_discrete_sequence=["#2563EB"],
            title="Top 10 Regression Feature Importances (Random Forest)",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.image("outputs/charts/reg_diagnostics.png", caption="Actual vs Predicted & Residual Diagnostics")


# ==============================================================================
# PAGE 5: APPLICANT RISK PREDICTION
# ==============================================================================
elif page == "5. Applicant Risk Prediction":
    st.subheader("Interactive Applicant Underwriting Simulator")
    st.caption(
        "Educational decision-support prototype only — not an approved automated lending decision system."
    )

    with st.form("applicant_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.number_input("Age", min_value=18, max_value=100, value=34)
            employment_type = st.selectbox("Employment Type", sorted(clean_df["employment_type"].unique()))
            years_employed = st.number_input("Years Employed", min_value=0.0, max_value=50.0, value=5.0, step=0.5)
            annual_income = st.number_input("Annual Income", min_value=1000.0, max_value=500000.0, value=52000.0, step=1000.0)
            credit_score = st.number_input("Credit Score (300-900)", min_value=300, max_value=900, value=660)
            existing_loans_count = st.number_input("Existing Loans Count", min_value=0, max_value=15, value=2)
            loan_amount_requested = st.number_input("Loan Amount Requested", min_value=1000.0, max_value=1500000.0, value=120000.0, step=5000.0)

        with col2:
            loan_term_months = st.selectbox("Loan Term (Months)", [12, 24, 36, 48, 60, 120, 180, 240], index=4)
            interest_rate = st.number_input("Interest Rate (%)", min_value=1.0, max_value=45.0, value=11.5, step=0.25)
            debt_to_income_ratio = st.slider("Debt-to-Income Ratio", 0.01, 0.95, 0.35, 0.01)
            num_credit_inquiries_last_6m = st.number_input("Credit Inquiries (Last 6m)", min_value=0, max_value=20, value=1)
            late_payments_last_12m = st.number_input("Late Payments (Last 12m)", min_value=0, max_value=20, value=0)
            collateral_value = st.number_input("Collateral Value", min_value=0.0, max_value=1500000.0, value=60000.0, step=5000.0)
            region = st.selectbox("Region", sorted(clean_df["region"].unique()))

        with col3:
            marital_status = st.selectbox("Marital Status", sorted(clean_df["marital_status"].unique()))
            num_dependents = st.number_input("Dependents", min_value=0, max_value=10, value=1)
            education_level = st.selectbox("Education Level", sorted(clean_df["education_level"].unique()))
            account_tenure_years = st.number_input("Account Tenure (Years)", min_value=0.0, max_value=40.0, value=4.5, step=0.5)
            previous_default_flag = st.selectbox("Previous Default History", [0, 1], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
            macroeconomic_index = st.number_input("Macroeconomic Index", min_value=50.0, max_value=160.0, value=100.0, step=1.0)
            application_channel = st.selectbox("Application Channel", sorted(clean_df["application_channel"].unique()))

        threshold = st.slider("Classification Decision Threshold", 0.10, 0.90, 0.50, 0.05)
        submitted = st.form_submit_button("Run Credit Risk Assessment", type="primary")

    if submitted:
        applicant = {
            "age": age,
            "employment_type": employment_type,
            "years_employed": years_employed,
            "annual_income": annual_income,
            "credit_score": credit_score,
            "existing_loans_count": existing_loans_count,
            "loan_amount_requested": loan_amount_requested,
            "loan_term_months": loan_term_months,
            "interest_rate": interest_rate,
            "debt_to_income_ratio": debt_to_income_ratio,
            "num_credit_inquiries_last_6m": num_credit_inquiries_last_6m,
            "late_payments_last_12m": late_payments_last_12m,
            "collateral_value": collateral_value,
            "region": region,
            "marital_status": marital_status,
            "num_dependents": num_dependents,
            "education_level": education_level,
            "account_tenure_years": account_tenure_years,
            "previous_default_flag": previous_default_flag,
            "macroeconomic_index": macroeconomic_index,
            "application_channel": application_channel,
            "days_since_reference": int(clean_df["days_since_reference"].median()),
        }
        result = predict_applicant(applicant, threshold=threshold, artifacts=artifacts)

        r1, r2, r3, r4 = st.columns(4)
        with r1:
            kpi_box("Default Probability", f"{result['default_probability']*100:.1f}%")
        with r2:
            kpi_box("Predicted Class", result["predicted_default_label"])
        with r3:
            kpi_box("Credit Risk Score", f"{result['predicted_credit_risk_score']:.2f} / 100")
        with r4:
            kpi_box("Risk Category", result["risk_category"])

        st.markdown("#### Key Underwriting Factors")
        for f in result["key_factors"]:
            st.markdown(f"- **{f['factor']}** ({f['impact']}): {f['detail']}")

        st.caption(
            f"Risk Band Thresholds: Low (<20%), Moderate (20–40%), High (40–65%), Very High (≥65%). "
            f"Active classification threshold: {threshold:.2f}."
        )


# ==============================================================================
# PAGE 6: MODEL EXPLAINABILITY
# ==============================================================================
elif page == "6. Model Explainability":
    st.subheader("Feature Importance & Model Interpretability")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(
            clf_imp.head(10).iloc[::-1],
            x="Importance",
            y="Feature",
            orientation="h",
            color_discrete_sequence=["#0F2942"],
            title="Top 10 Classification Features (Gini Importance)",
        )
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = px.bar(
            perm_imp.head(10).iloc[::-1],
            x="Importance_Mean",
            y="Feature",
            orientation="h",
            color_discrete_sequence=["#2563EB"],
            title="Top 10 Permutation Importance (Test F1)",
        )
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.image("outputs/charts/pdp_top_feature.png", caption=f"Partial Dependence Plot — {meta['top_pdp_feature']}")
    with c4:
        st.image("outputs/charts/clf_learning_curve.png", caption="5-Fold Learning Curve (F1)")

    st.info(
        "**Business Interpretation:** Prior default history (`previous_default_flag`), debt-to-income ratio (`debt_to_income_ratio`), "
        "bureau `credit_score`, and engineered affordability ratios (`income_per_dependent`, `loan_to_income_ratio`) are the primary policy levers."
    )


# ==============================================================================
# PAGE 7: REPORTS & DOWNLOADS
# ==============================================================================
elif page == "7. Reports & Downloads":
    st.subheader("Downloadable Artifacts & Audit Reports")
    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "Download Cleaned Dataset (CSV)",
            clean_df.to_csv(index=False).encode("utf-8"),
            file_name="finance_credit_risk_cleaned.csv",
            mime="text/csv",
        )
        st.download_button(
            "Download Classification Comparison (CSV)",
            clf_ext.to_csv().encode("utf-8"),
            file_name="classification_comparison.csv",
            mime="text/csv",
        )
        st.download_button(
            "Download Regression Comparison (CSV)",
            reg_comp.to_csv().encode("utf-8"),
            file_name="regression_comparison.csv",
            mime="text/csv",
        )
    with col2:
        dq_md = Path("reports/data_quality_report.md").read_text(encoding="utf-8")
        st.download_button(
            "Download Data Quality Report (MD)",
            dq_md.encode("utf-8"),
            file_name="data_quality_report.md",
            mime="text/markdown",
        )
        if Path("reports/model_comparison.md").exists():
            mc_md = Path("reports/model_comparison.md").read_text(encoding="utf-8")
            st.download_button(
                "Download Model Comparison Report (MD)",
                mc_md.encode("utf-8"),
                file_name="model_comparison.md",
                mime="text/markdown",
            )
        if Path("reports/business_recommendations.md").exists():
            br_md = Path("reports/business_recommendations.md").read_text(encoding="utf-8")
            st.download_button(
                "Download Business Recommendations (MD)",
                br_md.encode("utf-8"),
                file_name="business_recommendations.md",
                mime="text/markdown",
            )
