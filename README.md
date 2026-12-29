# Finance Credit Risk & Loan Default Prediction — HCL Capital Trust

An end-to-end III Year Engineering Machine Learning Capstone Project delivering a reconciled data-cleaning pipeline, exploratory data analysis, leakage-free dual modeling (**Loan Default Classification** & **Continuous Credit Risk Score Regression**), 102-question executable notebook, and a 7-page **Streamlit + Plotly** banking analytics dashboard.

---

## 1. Project Overview & Business Problem
HCL Capital Trust originates secured and unsecured retail loans across five geographic regions (`North`, `South`, `East`, `West`, `Central`) and four channels (`Branch`, `Agent`, `Online`, `Mobile App`). This project replaces an outdated rule-based scorecard with two independent, auditable ML systems:
1. **Binary Default Classifier (`loan_default`)**: Screens applications for default risk while prioritizing minority-class recall (`Default = 1`).
2. **Continuous Risk Index (`credit_risk_score`, 0–100)**: Estimates continuous creditworthiness for securitization tranche structuring.

---

## 2. Dataset Description
- **Raw Extract**: `data/raw/finance_credit_risk.csv` — **5,566 rows × 25 columns** (including `66` exact duplicates and `5,500` unique `customer_id` records).
- **Cleaned Dataset**: `data/processed/finance_credit_risk_cleaned.csv` — **5,465 rows × 25 columns**, `0` missing values (`35` rows with physically impossible `age < 18 / > 100` or `credit_score < 300 / > 900` removed and documented).
- **Target Balance**: `4,386` Non-Default (`80.26%`) vs. `1,079` Default (`19.74%`), an imbalance ratio of `4.06:1`.

---

## 3. Data-Cleaning Methodology
Implemented in [src/data_cleaning.py](src/data_cleaning.py) and documented in [reports/data_quality_report.md](reports/data_quality_report.md):
1. Standardized column names to `lower_snake_case` and removed `66` exact duplicates.
2. Parsed `766` currency-formatted `annual_income` strings (`$3,000.00`, `45655 INR`) via regex without introducing extra `NaN`s.
3. Standardized `employment_type`, `region`, `education_level`, and `application_channel` casing/whitespace and corrected `marital_status` typos (`Marreid -> Married`, `Singel -> Single`).
4. Parsed mixed-format `date_of_application` strings via `pd.to_datetime(..., format='mixed')` and engineered `days_since_reference`.
5. Imputed numeric features with **median** (`SimpleImputer(strategy='median')`) and categorical features with **mode** (`most_frequent`) without touching target columns.
6. Removed `35` (<1%) physically impossible `age`/`credit_score` rows and applied 1.5×IQR winsorization to `credit_score`, `annual_income`, and `interest_rate`.

---

## 4. EDA Highlights & Feature Engineering
- **EDA Module**: [src/eda.py](src/eda.py) generates 8 diagnostic charts in `outputs/charts/` and `outputs/eda_summary.json`.
- **Feature Engineering**: [src/feature_engineering.py](src/feature_engineering.py) derives 8 domain features (`loan_to_income_ratio`, `collateral_coverage_ratio`, `estimated_annual_debt`, `income_per_dependent`, `employment_stability_ratio`, `credit_stress_index`, `loans_macro_interaction`, `estimated_monthly_payment`) with zero-division guards.
- **Leakage Prevention**: [src/preprocessing.py](src/preprocessing.py) drops `customer_id` and strictly excludes `credit_risk_score` from classification and `loan_default` from regression. All scalers and encoders are fit exclusively on the 80% training split (`random_state=42`).

---

## 5. Model Comparison & Actual Achieved Metrics

### Classification (`loan_default` — 80:20 Stratified Split)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression (Balanced)** | 0.5773 | 0.2427 | **0.5370** | **0.3343** | 0.5888 |
| **Gaussian Naive Bayes** | 0.7438 | 0.3161 | 0.2546 | 0.2821 | 0.5903 |
| **Random Forest (Tuned, Balanced)** | 0.7182 | 0.2449 | 0.2222 | 0.2330 | 0.5810 |
| **K-Nearest Neighbors (k=5)** | 0.7740 | 0.2373 | 0.0648 | 0.1018 | 0.5276 |
| **Soft Voting (LR+RF+NB)** | 0.7887 | 0.2857 | 0.0463 | 0.0797 | **0.5920** |
| **Decision Tree (depth=6)** | 0.7832 | 0.2439 | 0.0463 | 0.0778 | 0.5483 |
| **Logistic Regression (Default)** | **0.8024** | 0.5000 | 0.0093 | 0.0182 | 0.5853 |
| **Random Forest (Default)** | **0.8024** | 0.0000 | 0.0000 | 0.0000 | 0.5728 |

### Regression (`credit_risk_score` — 80:20 Split)
| Model | R² | RMSE | MAE |
| --- | ---: | ---: | ---: |
| **Linear Regression** | **0.1267** | **11.6561** | **9.3925** |
| **Random Forest Regressor (Tuned)** | 0.1108 | 11.7616 | 9.4671 |
| **Random Forest Regressor (Default)** | 0.1050 | 11.7996 | 9.4940 |
| **Decision Tree Regressor** | -0.0507 | 12.7851 | 10.2264 |
| **KNN Regressor (k=7)** | -0.0617 | 12.8516 | 10.3734 |

- **Best Model Selection**: **Logistic Regression (Balanced)** for classification (`5-fold CV F1 = 0.3502 ± 0.0118`) and **Linear Regression** for continuous scoring (`R² = 0.1267, RMSE = 11.66`).
- **Stretch Target Assessment**: Honest evaluation shows that static application attributes alone do not reach the stretch targets (`Acc ≥ 84%`, `ROC-AUC ≥ 0.80`, `R² ≥ 0.72`, `RMSE ≤ 9.0`), though lowering the classification threshold to `0.40` achieves `>65%` default recall. Full analysis in [reports/model_comparison.md](reports/model_comparison.md) and [reports/business_recommendations.md](reports/business_recommendations.md).

---

## 6. Installation & How to Run

```bash
pip install -r requirements.txt

# 1. Clean raw data
python -m src.data_cleaning

# 2. Generate EDA charts
python -m src.eda

# 3. Train models, run GridSearchCV, and save joblib pipelines
python -m src.train_pipeline

# 4. Run automated unit tests
python -m pytest tests/ -v

# 5. Launch the interactive Streamlit dashboard
python -m streamlit run app.py
```

---

## 7. Project Structure

```text
├── app.py                              # 7-page Streamlit + Plotly banking dashboard
├── requirements.txt
├── .gitignore / .env.example
├── data/
│   ├── raw/finance_credit_risk.csv     # Original 5,566-row extract
│   └── processed/finance_credit_risk_cleaned.csv
├── notebooks/
│   ├── finance_ML_Project_QUESTIONS.ipynb
│   └── finance_ML_Project_COMPLETED.ipynb   # All 102 questions executed end-to-end
├── src/
│   ├── data_cleaning.py
│   ├── eda.py
│   ├── feature_engineering.py
│   ├── preprocessing.py
│   ├── classification.py
│   ├── regression.py
│   ├── model_tuning.py
│   ├── evaluation.py
│   ├── explainability.py
│   ├── prediction.py
│   └── train_pipeline.py
├── models/
│   ├── best_classifier.pkl
│   ├── best_regressor.pkl
│   ├── classification_pipeline.pkl
│   ├── regression_pipeline.pkl
│   └── model_metadata.json
├── reports/
│   ├── data_quality_report.md
│   ├── model_comparison.md
│   └── business_recommendations.md
├── outputs/charts/
└── tests/
    ├── test_cleaning.py
    ├── test_models.py
    └── test_predictions.py
```

---

## 8. Limitations & Future Improvements
- **Educational Prototype**: Designed as a capstone decision-support system, not an approved automated credit-lending engine.
- **Future Data Enrichment**: Adding credit utilization history, cash-flow volatility, and verified bureau trade-line depth is recommended to boost predictive R² and ROC-AUC.
