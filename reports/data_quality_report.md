# Data Quality Audit & Cleaning Report — HCL Capital Trust

## 1. Dataset Overview (Before vs. After)

| Metric | Raw Dataset | Cleaned Dataset |
| --- | ---: | ---: |
| Total Rows | 5,566 | 5,465 |
| Total Columns | 25 | 25 |
| Exact Duplicate Rows | 66 | 0 |
| Unique `customer_id`s | 5,500 | 5,465 |
| Remaining Missing Cells | 2,285 | 0 |
| Default Rate (`loan_default = 1`) | — | 19.74% |
| Mean `credit_risk_score` | — | 42.57 |

---

## 2. Anomalies Identified in Raw Extract

1. **Duplicate Records**: 66 fully duplicated rows (1.19% of raw extract) removed, yielding 5,500 unique records.
2. **Missing Values** (post-deduplication):
| Column | Missing Count | Missing % |
| --- | ---: | ---: |
| `employment_type` | 461 | 8.38% |
| `years_employed` | 211 | 3.84% |
| `annual_income` | 419 | 7.62% |
| `credit_score` | 320 | 5.82% |
| `debt_to_income_ratio` | 417 | 7.58% |
| `collateral_value` | 241 | 4.38% |
| `education_level` | 216 | 3.93% |
3. **Currency-Formatted Numeric Column (`annual_income`)**: 766 non-null rows stored as formatted strings (e.g. `$3,000.00`, `45655 INR`), plus 28 negative income entries after parsing.
4. **Casing & Whitespace Inconsistencies**: `employment_type` and `region` contained mixed-case variants and leading/trailing spaces (e.g. `SALARIED`, ` Salaried  `, `salaried`).
5. **Spelling Mistakes (`marital_status`)**: `Marreid` (200 rows), `Singel` (164 rows).
6. **Physically Impossible Domain Values**:
   - `age` outside `[18, 100]`: 27 rows.
   - `credit_score` outside `[300, 900]`: 8 rows.
   - Negative `interest_rate`: 16 rows.
   - Combined rows dropped for impossible `age`/`credit_score`: 35 rows (0.64% of unique records).
7. **Mixed Date Formats (`date_of_application`)**: Multiple string formats (`DD Mon YYYY`, `YYYY-MM-DD`, `YYYY/MM/DD`, `MM/DD/YYYY`, `DD-MM-YYYY`), parsed with `pd.to_datetime(..., format='mixed')` and converted to `days_since_reference`.

---

## 3. Cleaning & Imputation Decisions

- **Regex Income Parser**: Stripped currency symbols, commas, and unit suffixes (`INR`, `$`) via `re.sub(r'[^0-9.\-]', '', str(x))` without introducing any extra `NaN`s.
- **Categorical Standardization**: Applied `.str.strip().str.title()` to `employment_type`, `region`, `education_level`, and `application_channel`, and mapped `Marreid -> Married`, `Singel -> Single` in `marital_status`.
- **Missing Value Imputation**: Used `SimpleImputer(strategy='median')` for numerical features (robust to right-skewed income/rate distributions) and `SimpleImputer(strategy='most_frequent')` for categorical features. Targets (`loan_default`, `credit_risk_score`) were strictly excluded from imputation.
- **IQR Winsorization (1.5×IQR Fences)**:
| Column | Lower Bound | Upper Bound | Values Capped |
| --- | ---: | ---: | ---: |
| `credit_score` | 421.5 | 881.5 | 70 |
| `annual_income` | 0.0 | 128738.49 | 55 |
| `interest_rate` | 2.24 | 20.8 | 67 |

---

## 4. Target Leakage Verification

- `loan_default` and `credit_risk_score` were never imputed, transformed, or referenced during feature cleaning.
- Saved cleaned dataset to `data/processed/finance_credit_risk_cleaned.csv`.
