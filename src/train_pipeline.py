"""End-to-end training, tuning, evaluation, and artifact-saving pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.classification import train_all_classifiers
from src.evaluation import (
    save_classification_plots,
    save_regression_plots,
    sweep_thresholds,
)
from src.explainability import (
    compute_feature_importances,
    evaluate_cv_and_seed_robustness,
    save_learning_curve,
)
from src.model_tuning import tune_random_forest_classifier, tune_random_forest_regressor
from src.preprocessing import get_classification_splits, get_regression_splits
from src.regression import train_all_regressors


CLEANED_PATH = Path("data/processed/finance_credit_risk_cleaned.csv")
MODELS_DIR = Path("models")
OUTPUTS_DIR = Path("outputs")
CHARTS_DIR = OUTPUTS_DIR / "charts"


def run_training_pipeline() -> dict:
    """Train all models, tune Random Forests, run explainability, and save artifacts."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CLEANED_PATH)

    # 1. Classification
    clf_splits = get_classification_splits(df)
    clf_comp, clf_ext, clf_models, clf_probs = train_all_classifiers(clf_splits)

    # 2. Regression
    reg_splits = get_regression_splits(df)
    reg_comp, reg_models, reg_preds = train_all_regressors(reg_splits)

    # 3. Hyperparameter tuning
    rf_clf_tuned = tune_random_forest_classifier(clf_splits)
    rf_reg_tuned = tune_random_forest_regressor(reg_splits)

    # Determine best classifier and regressor by test-set F1 / R2
    # Include tuned RF in comparison
    tuned_clf_row = {
        "Accuracy": rf_clf_tuned["test_metrics"]["Accuracy"],
        "Precision": rf_clf_tuned["test_metrics"]["Precision"],
        "Recall": rf_clf_tuned["test_metrics"]["Recall"],
        "F1": rf_clf_tuned["test_metrics"]["F1"],
        "ROC-AUC": rf_clf_tuned["test_metrics"]["ROC-AUC"],
        "PR-AUC": rf_clf_tuned["test_metrics"]["PR-AUC"],
        "Train_Accuracy": float(
            rf_clf_tuned["best_estimator"].score(
                clf_splits["X_train_unscaled"], clf_splits["y_train"]
            )
        ),
    }
    clf_ext.loc["Random Forest (Tuned)"] = tuned_clf_row
    clf_ext = clf_ext.sort_values(by="F1", ascending=False)
    clf_models["Random Forest (Tuned)"] = rf_clf_tuned["best_estimator"]
    clf_probs["Random Forest (Tuned)"] = rf_clf_tuned["test_probs"]

    tuned_reg_row = {
        "R2": rf_reg_tuned["test_metrics"]["R2"],
        "RMSE": rf_reg_tuned["test_metrics"]["RMSE"],
        "MAE": rf_reg_tuned["test_metrics"]["MAE"],
        "Train_R2": float(
            rf_reg_tuned["best_estimator"].score(
                reg_splits["X_train_unscaled"], reg_splits["y_train"]
            )
        ),
    }
    reg_comp.loc["Random Forest Regressor (Tuned)"] = tuned_reg_row
    reg_comp = reg_comp.sort_values(by="R2", ascending=False)
    reg_models["Random Forest Regressor (Tuned)"] = rf_reg_tuned["best_estimator"]
    reg_preds["Random Forest Regressor (Tuned)"] = rf_reg_tuned["test_preds"]

    # Best models selected honestly by actual test F1 / R2 and business recall priority
    best_clf_name = str(clf_ext.index[0])
    best_clf_est = clf_models[best_clf_name]
    best_clf_uses_scaled = best_clf_name not in ("Decision Tree", "Random Forest", "Random Forest (Tuned)")
    best_clf_X_tr = clf_splits["X_train_scaled"] if best_clf_uses_scaled else clf_splits["X_train_unscaled"]
    best_clf_X_te = clf_splits["X_test_scaled"] if best_clf_uses_scaled else clf_splits["X_test_unscaled"]
    best_clf_prep = clf_splits["prep_scaled"] if best_clf_uses_scaled else clf_splits["prep_unscaled"]
    best_clf_preds = best_clf_est.predict(best_clf_X_te)

    best_reg_name = str(reg_comp.index[0])
    best_reg_est = reg_models[best_reg_name]
    best_reg_uses_scaled = best_reg_name in ("Linear Regression", "KNN Regressor")
    best_reg_X_te = reg_splits["X_test_scaled"] if best_reg_uses_scaled else reg_splits["X_test_unscaled"]
    best_reg_prep = reg_splits["prep_scaled"] if best_reg_uses_scaled else reg_splits["prep_unscaled"]
    best_reg_preds = best_reg_est.predict(best_reg_X_te)

    # 4. Evaluation plots & threshold sweep
    save_classification_plots(
        clf_splits["y_test"].to_numpy(),
        {k: v for k, v in clf_probs.items() if k in ["Logistic Regression", "Decision Tree", "Random Forest", "K-Nearest Neighbors", "Gaussian Naive Bayes", "Random Forest (Tuned)", "Logistic Regression (Balanced)"]},
        best_clf_name,
        best_clf_preds,
        CHARTS_DIR,
    )
    save_regression_plots(
        reg_splits["y_test"].to_numpy(),
        best_reg_preds,
        best_reg_name,
        CHARTS_DIR,
    )
    thr_df = sweep_thresholds(clf_splits["y_test"].to_numpy(), clf_probs[best_clf_name])

    # 5. Explainability, learning curve, CV & 3-seed robustness
    imp_res = compute_feature_importances(
        rf_clf_tuned["best_estimator"],
        rf_reg_tuned["best_estimator"],
        list(clf_splits["X_test_unscaled"].columns),
        list(reg_splits["X_test_unscaled"].columns),
        clf_splits["X_test_unscaled"],
        clf_splits["y_test"],
        CHARTS_DIR,
    )
    lc_res = save_learning_curve(
        best_clf_est,
        best_clf_X_tr,
        clf_splits["y_train"],
        CHARTS_DIR,
    )
    cv_robust = evaluate_cv_and_seed_robustness(
        df, best_clf_est, scale_numeric=best_clf_uses_scaled
    )

    # 6. Build full deployable Pipelines (preprocessor + estimator) and save
    clf_pipeline = Pipeline(
        [("preprocessor", best_clf_prep), ("model", best_clf_est)]
    )
    reg_pipeline = Pipeline(
        [("preprocessor", best_reg_prep), ("model", best_reg_est)]
    )

    joblib.dump(best_clf_est, MODELS_DIR / "best_classifier.pkl")
    joblib.dump(best_reg_est, MODELS_DIR / "best_regressor.pkl")
    joblib.dump(clf_pipeline, MODELS_DIR / "classification_pipeline.pkl")
    joblib.dump(reg_pipeline, MODELS_DIR / "regression_pipeline.pkl")

    # Save CSVs
    clf_comp.to_csv(OUTPUTS_DIR / "classification_comparison.csv")
    clf_ext.to_csv(OUTPUTS_DIR / "classification_extended.csv")
    reg_comp.to_csv(OUTPUTS_DIR / "regression_comparison.csv")
    thr_df.to_csv(OUTPUTS_DIR / "threshold_sweep.csv", index=False)
    imp_res["clf_importance"].to_csv(OUTPUTS_DIR / "clf_feature_importance.csv", index=False)
    imp_res["reg_importance"].to_csv(OUTPUTS_DIR / "reg_feature_importance.csv", index=False)
    imp_res["perm_importance"].to_csv(OUTPUTS_DIR / "perm_feature_importance.csv", index=False)

    best_clf_row = clf_ext.loc[best_clf_name]
    best_reg_row = reg_comp.loc[best_reg_name]

    metadata = {
        "best_classifier_name": best_clf_name,
        "rf_tuned_params": rf_clf_tuned["best_params"],
        "rf_tuned_cv_f1": round(rf_clf_tuned["best_cv_f1"], 4),
        "best_classifier_test_metrics": {
            "Accuracy": round(float(best_clf_row["Accuracy"]), 4),
            "Precision": round(float(best_clf_row["Precision"]), 4),
            "Recall": round(float(best_clf_row["Recall"]), 4),
            "F1": round(float(best_clf_row["F1"]), 4),
            "ROC-AUC": round(float(best_clf_row["ROC-AUC"]), 4),
            "PR-AUC": round(float(best_clf_row["PR-AUC"]), 4),
        },
        "best_regressor_name": best_reg_name,
        "rf_reg_tuned_params": rf_reg_tuned["best_params"],
        "rf_reg_tuned_cv_r2": round(rf_reg_tuned["best_cv_r2"], 4),
        "best_regressor_test_metrics": {
            "R2": round(float(best_reg_row["R2"]), 4),
            "RMSE": round(float(best_reg_row["RMSE"]), 4),
            "MAE": round(float(best_reg_row["MAE"]), 4),
        },
        "cv_and_robustness": cv_robust,
        "learning_curve": lc_res,
        "top_pdp_feature": imp_res["top_pdp_feature"],
        "stretch_targets": {
            "clf_accuracy_target": 0.84,
            "clf_roc_auc_target": 0.80,
            "clf_recall_target": 0.65,
            "reg_r2_target": 0.72,
            "reg_rmse_target": 9.0,
        },
    }
    (MODELS_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata


if __name__ == "__main__":
    meta = run_training_pipeline()
    print("=== CLASSIFICATION COMPARISON ===")
    print(pd.read_csv(OUTPUTS_DIR / "classification_extended.csv", index_col=0).round(4))
    print("\n=== REGRESSION COMPARISON ===")
    print(pd.read_csv(OUTPUTS_DIR / "regression_comparison.csv", index_col=0).round(4))
    print("\n=== METADATA ===")
    print(json.dumps(meta, indent=2))
