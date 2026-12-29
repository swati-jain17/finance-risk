"""Model explainability, robustness, and advanced analysis utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.metrics import f1_score
from sklearn.model_selection import cross_val_score, learning_curve, train_test_split

from src.feature_engineering import engineer_features
from src.preprocessing import build_preprocessor, prepare_feature_matrix


def compute_feature_importances(
    clf_model: object,
    reg_model: object,
    clf_features: List[str],
    reg_features: List[str],
    X_test_clf: pd.DataFrame,
    y_test_clf: pd.Series,
    charts_dir: Path,
) -> Dict[str, pd.DataFrame]:
    """Compute Gini/tree importances and permutation importance, and save charts."""
    charts_dir.mkdir(parents=True, exist_ok=True)

    clf_imp = pd.DataFrame(
        {"Feature": clf_features, "Importance": clf_model.feature_importances_}
    ).sort_values("Importance", ascending=False)

    reg_imp = pd.DataFrame(
        {"Feature": reg_features, "Importance": reg_model.feature_importances_}
    ).sort_values("Importance", ascending=False)

    perm = permutation_importance(
        clf_model,
        X_test_clf,
        y_test_clf,
        n_repeats=10,
        random_state=42,
        scoring="f1",
        n_jobs=-1,
    )
    perm_df = pd.DataFrame(
        {
            "Feature": clf_features,
            "Importance_Mean": perm.importances_mean,
            "Importance_Std": perm.importances_std,
        }
    ).sort_values("Importance_Mean", ascending=False)

    # Plot top 15 classification + regression feature importances
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    top_c = clf_imp.head(15).iloc[::-1]
    axes[0].barh(top_c["Feature"], top_c["Importance"], color="#0F2942")
    axes[0].set_title("Top 15 Classification Features (Gini Importance)", fontweight="bold")
    axes[0].set_xlabel("Importance")

    top_r = reg_imp.head(15).iloc[::-1]
    axes[1].barh(top_r["Feature"], top_r["Importance"], color="#2563EB")
    axes[1].set_title("Top 15 Regression Features (Impurity Importance)", fontweight="bold")
    axes[1].set_xlabel("Importance")

    plt.tight_layout()
    plt.savefig(charts_dir / "feature_importances.png", dpi=150)
    plt.close()

    # Permutation importance chart
    top_p = perm_df.head(12).iloc[::-1]
    plt.figure(figsize=(8.5, 5.5))
    plt.barh(top_p["Feature"], top_p["Importance_Mean"], xerr=top_p["Importance_Std"], color="#1D4ED8")
    plt.title("Top 12 Permutation Importances (Test Set F1)", fontweight="bold")
    plt.xlabel("Mean Decrease in F1")
    plt.tight_layout()
    plt.savefig(charts_dir / "permutation_importance.png", dpi=150)
    plt.close()

    # Partial Dependence Plot for top numeric feature
    top_num_feat = str(perm_df.iloc[0]["Feature"])
    fig, ax = plt.subplots(figsize=(7.5, 5))
    PartialDependenceDisplay.from_estimator(
        clf_model, X_test_clf, [top_num_feat], ax=ax, line_kw={"color": "#DC2626", "lw": 2.2}
    )
    ax.set_title(f"Partial Dependence Plot — {top_num_feat}", fontweight="bold")
    plt.tight_layout()
    plt.savefig(charts_dir / "pdp_top_feature.png", dpi=150)
    plt.close()

    return {
        "clf_importance": clf_imp,
        "reg_importance": reg_imp,
        "perm_importance": perm_df,
        "top_pdp_feature": top_num_feat,
    }


def save_learning_curve(
    estimator: object, X: pd.DataFrame, y: pd.Series, charts_dir: Path
) -> Dict[str, object]:
    """Generate and save 5-fold learning curve (F1) for the best classifier."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    train_sizes, train_scores, val_scores = learning_curve(
        clone(estimator),
        X,
        y,
        cv=5,
        scoring="f1",
        train_sizes=np.linspace(0.2, 1.0, 5),
        n_jobs=-1,
        random_state=42,
    )
    tr_mean, tr_std = train_scores.mean(axis=1), train_scores.std(axis=1)
    va_mean, va_std = val_scores.mean(axis=1), val_scores.std(axis=1)

    plt.figure(figsize=(8, 5))
    plt.plot(train_sizes, tr_mean, "o-", color="#0F2942", label="Training F1")
    plt.fill_between(train_sizes, tr_mean - tr_std, tr_mean + tr_std, alpha=0.12, color="#0F2942")
    plt.plot(train_sizes, va_mean, "s-", color="#2563EB", label="Cross-Validation F1")
    plt.fill_between(train_sizes, va_mean - va_std, va_mean + va_std, alpha=0.12, color="#2563EB")
    plt.title("Learning Curve — Best Classifier (5-Fold F1)", fontweight="bold")
    plt.xlabel("Training Set Size")
    plt.ylabel("F1-Score")
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(charts_dir / "clf_learning_curve.png", dpi=150)
    plt.close()

    return {
        "train_sizes": [int(x) for x in train_sizes],
        "train_f1_mean": [round(float(x), 4) for x in tr_mean],
        "val_f1_mean": [round(float(x), 4) for x in va_mean],
    }


def evaluate_cv_and_seed_robustness(
    df: pd.DataFrame, clf_template: object, scale_numeric: bool = False
) -> Dict[str, object]:
    """Run 5-fold CV across the dataset and 3-seed split robustness test."""
    X, num_cols, cat_cols = prepare_feature_matrix(df)
    y = df["loan_default"].astype(int)

    from sklearn.pipeline import Pipeline

    pipe = Pipeline(
        [
            ("prep", build_preprocessor(num_cols, cat_cols, scale_numeric=scale_numeric)),
            ("clf", clone(clf_template)),
        ]
    )
    cv_scores = cross_val_score(pipe, X, y, cv=5, scoring="f1", n_jobs=-1)

    seed_f1s = {}
    for seed in [1, 2, 3]:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=seed
        )
        p = clone(pipe)
        p.fit(X_tr, y_tr)
        preds = p.predict(X_te)
        seed_f1s[f"seed_{seed}"] = round(float(f1_score(y_te, preds, zero_division=0)), 4)

    return {
        "cv_f1_scores": [round(float(s), 4) for s in cv_scores],
        "cv_f1_mean": round(float(cv_scores.mean()), 4),
        "cv_f1_std": round(float(cv_scores.std()), 4),
        "seed_robustness_f1": seed_f1s,
        "seed_f1_min": min(seed_f1s.values()),
        "seed_f1_max": max(seed_f1s.values()),
    }
