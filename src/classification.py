"""Classification modeling module for loan_default prediction."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from src.evaluation import compute_classification_metrics
from src.preprocessing import RANDOM_STATE


def train_all_classifiers(splits: Dict[str, object]) -> Tuple[pd.DataFrame, Dict[str, object], Dict[str, np.ndarray]]:
    """Train all 5 required classifiers plus balanced LR & Soft Voting ensemble."""
    X_tr_s = splits["X_train_scaled"]
    X_te_s = splits["X_test_scaled"]
    X_tr_u = splits["X_train_unscaled"]
    X_te_u = splits["X_test_unscaled"]
    y_train = splits["y_train"]
    y_test = splits["y_test"]

    configs = {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            X_tr_s,
            X_te_s,
        ),
        "Decision Tree": (
            DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE),
            X_tr_u,
            X_te_u,
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=300, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1
            ),
            X_tr_u,
            X_te_u,
        ),
        "K-Nearest Neighbors": (
            KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
            X_tr_s,
            X_te_s,
        ),
        "Gaussian Naive Bayes": (
            GaussianNB(),
            X_tr_s,
            X_te_s,
        ),
    }

    trained_models: Dict[str, object] = {}
    probs_dict: Dict[str, np.ndarray] = {}
    rows = []

    for name, (model, X_tr, X_te) in configs.items():
        model.fit(X_tr, y_train)
        preds = model.predict(X_te)
        probs = model.predict_proba(X_te)[:, 1]
        train_acc = float(model.score(X_tr, y_train))
        metrics = compute_classification_metrics(y_test, preds, probs)
        metrics["Train_Accuracy"] = train_acc
        metrics["Model"] = name
        rows.append(metrics)
        trained_models[name] = model
        probs_dict[name] = probs

    # Also train class-weighted Logistic Regression (imbalance mitigation)
    lr_bal = LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
    )
    lr_bal.fit(X_tr_s, y_train)
    lr_bal_preds = lr_bal.predict(X_te_s)
    lr_bal_probs = lr_bal.predict_proba(X_te_s)[:, 1]
    bal_metrics = compute_classification_metrics(y_test, lr_bal_preds, lr_bal_probs)
    bal_metrics["Train_Accuracy"] = float(lr_bal.score(X_tr_s, y_train))
    bal_metrics["Model"] = "Logistic Regression (Balanced)"
    trained_models["Logistic Regression (Balanced)"] = lr_bal
    probs_dict["Logistic Regression (Balanced)"] = lr_bal_probs

    # Soft Voting Ensemble (LR + RF + NB on scaled features for uniform schema)
    voting = VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=300, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1
                ),
            ),
            ("nb", GaussianNB()),
        ],
        voting="soft",
    )
    voting.fit(X_tr_s, y_train)
    v_preds = voting.predict(X_te_s)
    v_probs = voting.predict_proba(X_te_s)[:, 1]
    v_metrics = compute_classification_metrics(y_test, v_preds, v_probs)
    v_metrics["Train_Accuracy"] = float(voting.score(X_tr_s, y_train))
    v_metrics["Model"] = "Soft Voting (LR+RF+NB)"
    trained_models["Soft Voting (LR+RF+NB)"] = voting
    probs_dict["Soft Voting (LR+RF+NB)"] = v_probs

    comparison_df = (
        pd.DataFrame(rows)
        .set_index("Model")[
            ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "Train_Accuracy"]
        ]
        .sort_values(by="F1", ascending=False)
    )

    extended_df = (
        pd.DataFrame(rows + [bal_metrics, v_metrics])
        .set_index("Model")[
            ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "Train_Accuracy"]
        ]
        .sort_values(by="F1", ascending=False)
    )

    return comparison_df, extended_df, trained_models, probs_dict
