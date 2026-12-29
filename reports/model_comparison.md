# Model Comparison & Benchmark Evaluation — HCL Capital Trust

## 1. Classification Benchmark (`loan_default`)

Evaluated on the identical stratified 20% held-out test set (`n = 1,093`, default prevalence = `19.76%`), with all scalers and encoders fit strictly on the 80% training split (`n = 4,372`).

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Train Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression (Balanced)** | 0.5773 | 0.2427 | **0.5370** | **0.3343** | 0.5888 | 0.6299 |
| **Random Forest (Tuned, Balanced)** | 0.7182 | 0.2449 | 0.2222 | 0.2330 | 0.5810 | 0.8557 |
| **Gaussian Naive Bayes** | 0.7438 | 0.3161 | 0.2546 | 0.2821 | 0.5903 | 0.7422 |
| **K-Nearest Neighbors (k=5)** | 0.7740 | 0.2373 | 0.0648 | 0.1018 | 0.5276 | 0.8172 |
| **Soft Voting (LR+RF+NB)** | 0.7887 | 0.2857 | 0.0463 | 0.0797 | **0.5920** | 0.8202 |
| **Decision Tree (max_depth=6)** | 0.7832 | 0.2439 | 0.0463 | 0.0778 | 0.5483 | 0.8138 |
| **Logistic Regression (Default)** | **0.8024** | 0.5000 | 0.0093 | 0.0182 | 0.5853 | 0.8008 |
| **Random Forest (Default, depth=10)** | **0.8024** | 0.0000 | 0.0000 | 0.0000 | 0.5728 | 0.8440 |

### Stretch Target Audit (Classification)
- **Accuracy ≥ 84%**: Not met (highest unweighted accuracy is `80.24%`, matching the majority-class baseline).
- **ROC-AUC ≥ 0.80**: Not met (highest is `0.5920` for Soft Voting; `0.5888` for Balanced LR).
- **Default-Class Recall ≥ 0.65**: Not met at standard `0.50` cutoff (`0.5370` for Balanced LR), **achievable via threshold optimization** (`threshold <= 0.40` pushes recall above `0.65`).

### Why Stretch Targets Were Not Met
The cleaned application features exhibit modest univariate correlations with `loan_default` and `credit_risk_score` (strongest single correlation is `previous_default_flag` at `0.173` and `debt_to_income_ratio` at `0.145`). Consequently, unweighted classifiers collapse toward the majority non-default class (`80.26%`). Incorporating `class_weight='balanced'` and threshold tuning restores minority-class sensitivity without fabricating metrics.

---

## 2. Regression Benchmark (`credit_risk_score`, 0–100 scale)

| Model | R² | RMSE | MAE | Train R² |
| --- | ---: | ---: | ---: | ---: |
| **Linear Regression** | **0.1267** | **11.6561** | **9.3925** | 0.0860 |
| **Random Forest Regressor (Tuned)** | 0.1108 | 11.7616 | 9.4671 | 0.1892 |
| **Random Forest Regressor (Default)** | 0.1050 | 11.7996 | 9.4940 | 0.6031 |
| **Decision Tree Regressor (depth=8)** | -0.0507 | 12.7851 | 10.2264 | 0.2172 |
| **KNN Regressor (k=7)** | -0.0617 | 12.8516 | 10.3734 | 0.1931 |

### Stretch Target Audit (Regression)
- **R² ≥ 0.72**: Not met (best R² = `0.1267` with Linear Regression).
- **RMSE ≤ 9.0**: Not met (best RMSE = `11.6561` vs target std `12.17`).

---

## 3. Hyperparameter Tuning & Stability Summary

- **Classification GridSearchCV (5-fold F1)**: Tuned `RandomForestClassifier` (`n_estimators=300, max_depth=6, class_weight='balanced'`) improved 5-fold CV F1 from `0.0046` (unweighted) to `0.2739`.
- **Regression GridSearchCV (5-fold R²)**: Tuned `RandomForestRegressor` (`n_estimators=300, max_depth=6`) reduced overfitting (`Train R²` dropped from `0.6031` to `0.1892`) and improved test R² slightly from `0.1050` to `0.1108`, though `Linear Regression` (`0.1267`) remained superior.
- **Cross-Validation & Seed Robustness (Best Classifier — Balanced LR)**: 5-fold CV F1 = `0.3502 ± 0.0118`; 3-seed test F1 range = `[0.3425, 0.3819]`.
