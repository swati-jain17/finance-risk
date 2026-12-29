"""Exploratory Data Analysis (EDA) module for HCL Capital Trust."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


CLEANED_DATA_PATH = Path("data/processed/finance_credit_risk_cleaned.csv")
CHARTS_DIR = Path("outputs/charts")
EDA_SUMMARY_PATH = Path("outputs/eda_summary.json")

sns.set_theme(style="whitegrid", palette="deep")
NAVY = "#0F2942"
BLUE = "#2563EB"
RED = "#DC2626"


def run_eda(
    data_path: Path = CLEANED_DATA_PATH,
    charts_dir: Path = CHARTS_DIR,
    summary_path: Path = EDA_SUMMARY_PATH,
) -> Dict[str, object]:
    """Generate all EDA charts and compute summary statistics."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(data_path)

    # 1. Target distributions
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    vc = df["loan_default"].value_counts().sort_index()
    sns.barplot(x=["Non-Default (0)", "Default (1)"], y=vc.values, ax=axes[0], palette=[NAVY, RED])
    axes[0].set_title("Classification Target: Loan Default Distribution", fontweight="bold")
    axes[0].set_ylabel("Applicant Count")
    for idx, val in enumerate(vc.values):
        axes[0].text(idx, val + 60, f"{val:,} ({val/len(df)*100:.1f}%)", ha="center", fontsize=10)

    sns.histplot(df["credit_risk_score"], kde=True, ax=axes[1], color=BLUE, bins=30)
    axes[1].set_title(
        f"Regression Target: Credit Risk Score (Skew = {df['credit_risk_score'].skew():.2f})",
        fontweight="bold",
    )
    axes[1].set_xlabel("Credit Risk Score (0-100)")
    axes[1].set_ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(charts_dir / "eda_targets.png", dpi=150)
    plt.close()

    # 2. Numerical feature histograms
    num_cols = ["age", "years_employed", "credit_score", "annual_income", "debt_to_income_ratio", "interest_rate"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, col in zip(axes.ravel(), num_cols):
        sns.histplot(df[col], kde=True, ax=ax, color=NAVY, bins=25)
        ax.set_title(f"{col} (Skew: {df[col].skew():.2f})", fontweight="bold")
        ax.set_xlabel(col)
    plt.tight_layout()
    plt.savefig(charts_dir / "eda_numeric_histograms.png", dpi=150)
    plt.close()

    # 3. Categorical feature distributions
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, col in zip(axes, ["employment_type", "region", "application_channel"]):
        order = df[col].value_counts().index
        sns.countplot(y=col, data=df, order=order, ax=ax, color=BLUE)
        ax.set_title(f"{col} Distribution", fontweight="bold")
        ax.set_xlabel("Count")
    plt.tight_layout()
    plt.savefig(charts_dir / "eda_categorical_counts.png", dpi=150)
    plt.close()

    # 4. Correlation heatmap
    corr = df.select_dtypes(include=[np.number]).corr()
    plt.figure(figsize=(13, 10))
    sns.heatmap(corr, cmap="RdBu_r", center=0, annot=False, linewidths=0.4)
    plt.title("Correlation Heatmap of Numeric Features & Targets", fontweight="bold")
    plt.tight_layout()
    plt.savefig(charts_dir / "eda_correlation_heatmap.png", dpi=150)
    plt.close()

    # 5. Boxplots by loan_default
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    for ax, col in zip(axes, ["years_employed", "credit_score", "debt_to_income_ratio", "interest_rate"]):
        sns.boxplot(x="loan_default", y=col, data=df, ax=ax, palette=[NAVY, RED])
        ax.set_title(f"{col} vs Default", fontweight="bold")
        ax.set_xlabel("Loan Default (0=No, 1=Yes)")
    plt.tight_layout()
    plt.savefig(charts_dir / "eda_boxplots_by_default.png", dpi=150)
    plt.close()

    # 6. Scatterplot: age vs credit_risk_score colored by loan_default
    plt.figure(figsize=(8.5, 5.2))
    sns.scatterplot(
        x="age", y="credit_risk_score", hue="loan_default",
        data=df, alpha=0.4, palette={0: NAVY, 1: RED}, s=24
    )
    plt.title("Age vs Credit Risk Score by Loan Default Status", fontweight="bold")
    plt.xlabel("Age (Years)")
    plt.ylabel("Credit Risk Score")
    plt.legend(title="Loan Default")
    plt.tight_layout()
    plt.savefig(charts_dir / "eda_age_vs_risk_scatter.png", dpi=150)
    plt.close()

    # 7. Default rates across Employment Type, Region, Application Channel
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    segment_rates = {}
    for ax, col in zip(axes, ["employment_type", "region", "application_channel"]):
        rates = (df.groupby(col)["loan_default"].mean() * 100).sort_values(ascending=False)
        segment_rates[col] = {k: round(float(v), 2) for k, v in rates.items()}
        sns.barplot(x=rates.values, y=rates.index, ax=ax, color=RED)
        ax.set_title(f"Default Rate (%) by {col}", fontweight="bold")
        ax.set_xlabel("Default Rate (%)")
        for i, v in enumerate(rates.values):
            ax.text(v + 0.4, i, f"{v:.1f}%", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(charts_dir / "eda_segment_default_rates.png", dpi=150)
    plt.close()

    # 8. Multivariate pairplot (sampled 1000 rows)
    sample_df = df.sample(n=min(1000, len(df)), random_state=42)
    pair_grid = sns.pairplot(
        sample_df[["age", "years_employed", "credit_score", "credit_risk_score", "loan_default"]],
        hue="loan_default",
        palette={0: NAVY, 1: RED},
        plot_kws={"alpha": 0.35, "s": 14},
    )
    pair_grid.figure.suptitle("Multivariate Pairplot (Sample n=1,000)", y=1.02, fontweight="bold")
    pair_grid.savefig(charts_dir / "eda_pairplot.png", dpi=130)
    plt.close()

    # Summary JSON
    top_corr_risk = (
        corr["credit_risk_score"]
        .drop(labels=["credit_risk_score", "loan_default"])
        .abs()
        .sort_values(ascending=False)
        .head(6)
    )
    skewness = df.select_dtypes(include=[np.number]).skew().round(3).to_dict()

    summary = {
        "total_cleaned_rows": int(len(df)),
        "default_count": int(vc.get(1, 0)),
        "non_default_count": int(vc.get(0, 0)),
        "default_rate_pct": round(float(df["loan_default"].mean() * 100), 2),
        "imbalance_ratio_neg_to_pos": round(float(vc.get(0, 0) / max(vc.get(1, 1), 1)), 2),
        "credit_risk_score_stats": {
            "mean": round(float(df["credit_risk_score"].mean()), 2),
            "std": round(float(df["credit_risk_score"].std()), 2),
            "min": round(float(df["credit_risk_score"].min()), 2),
            "max": round(float(df["credit_risk_score"].max()), 2),
            "skew": round(float(df["credit_risk_score"].skew()), 3),
        },
        "segment_default_rates_pct": segment_rates,
        "top_abs_corr_with_credit_risk_score": {
            k: round(float(corr.loc[k, "credit_risk_score"]), 3) for k in top_corr_risk.index
        },
        "skewness": {k: float(v) for k, v in skewness.items()},
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_eda()
    print("EDA complete. Default rate:", res["default_rate_pct"], "%")
    print("Imbalance ratio (0:1):", res["imbalance_ratio_neg_to_pos"])
    print("Top correlations with credit_risk_score:", res["top_abs_corr_with_credit_risk_score"])
