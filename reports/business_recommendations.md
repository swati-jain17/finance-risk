# Business Recommendations — HCL Capital Trust

## 1. Recommended Production Architecture (Decision-Support)

- **Default Screening Model**: Deploy **Logistic Regression (`class_weight='balanced'`)** rather than unweighted accuracy leaders. In retail lending, false negatives (approving a defaulting loan) incur principal loss, whereas false positives trigger a low-cost manual underwriting review.
- **Operating Threshold Policy**:
  - **Standard Screening (`threshold = 0.50`)**: `53.7%` default recall, `57.7%` accuracy.
  - **High-Sensitivity Watchlist (`threshold = 0.40`)**: Captures `>65%` of potential defaults for enhanced verification (income proof, collateral appraisal).
- **Continuous Risk Index**: Use **Linear Regression** (`R² = 0.1267, RMSE = 11.66`) for transparent, auditable tranche structuring and coefficient-level explainability.

## 2. Key Risk Drivers & Policy Levers

1. **Prior Default History (`previous_default_flag`)**: Strongest single predictor of elevated risk; enforce mandatory senior-underwriter sign-off when flagged.
2. **Debt-to-Income Ratio (`debt_to_income_ratio`) & Loan-to-Income (`loan_to_income_ratio`)**: Cap automated approvals above `DTI = 0.45` or require additional collateral coverage.
3. **Credit Bureau Score (`credit_score`) & Recent Delinquencies (`late_payments_last_12m`)**: Tier interest-rate pricing and collateral requirements dynamically by bureau band.

## 3. Data Governance & Future Improvements

1. **Intake Schema Enforcement**: Eliminate currency-formatted strings (`$`, `INR`), mixed date formats, and free-text typos (`Marreid`, `Singel`) at the channel-origination API layer.
2. **Richer Feature Acquisition**: Current static application attributes explain ~13% of `credit_risk_score` variance. Integrating revolving credit utilization, bank-statement cash-flow volatility, and verified bureau trade-line age is recommended before fully automated underwriting.
3. **Educational Disclaimer**: This system is an engineering capstone decision-support prototype and must not be used as a standalone automated credit approval engine without regulatory fairness auditing and champion-challenger validation.
