
import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import wasserstein_distance
from scipy.spatial.distance import jensenshannon


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ORIGINAL_PATH = PROJECT_ROOT / "data" / "healthcare_demo.csv"
SYNTHETIC_PATH = PROJECT_ROOT / "data" / "generated_healthcare.csv"

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

REPORT_PATH = RESULTS_DIR / "evaluation_report.json"

NUMERIC_COLUMNS = [
    "age",
    "bmi",
    "glucose",
    "blood_pressure",
    "cholesterol"
]

CATEGORICAL_COLUMNS = [
    "gender",
    "diagnosis"
]

REQUIRED_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS

GENDER_CATEGORIES = ["Male", "Female"]
DIAGNOSIS_CATEGORIES = ["Diabetes", "Healthy"]


# ==================================================
# 2. LOAD DATASETS
# ==================================================

def load_datasets():

    if not ORIGINAL_PATH.exists():
        raise FileNotFoundError(
            f"Original dataset not found: {ORIGINAL_PATH}"
        )

    if not SYNTHETIC_PATH.exists():
        raise FileNotFoundError(
            f"Synthetic dataset not found: {SYNTHETIC_PATH}"
        )

    original_df = pd.read_csv(ORIGINAL_PATH)
    synthetic_df = pd.read_csv(SYNTHETIC_PATH)

    for name, df in [
        ("Original", original_df),
        ("Synthetic", synthetic_df)
    ]:

        missing = set(REQUIRED_COLUMNS) - set(df.columns)

        if missing:
            raise ValueError(
                f"{name} dataset is missing columns: {missing}"
            )

        if df[REQUIRED_COLUMNS].isnull().any().any():
            raise ValueError(
                f"{name} dataset contains missing values."
            )

    return (
        original_df[REQUIRED_COLUMNS].copy(),
        synthetic_df[REQUIRED_COLUMNS].copy()
    )


# ==================================================
# 3. NUMERICAL STATISTICAL FIDELITY
# ==================================================

def evaluate_numerical_statistics(
    original_df,
    synthetic_df
):

    results = {}

    for column in NUMERIC_COLUMNS:

        original_mean = float(
            original_df[column].mean()
        )

        synthetic_mean = float(
            synthetic_df[column].mean()
        )

        original_std = float(
            original_df[column].std()
        )

        synthetic_std = float(
            synthetic_df[column].std()
        )

        mean_absolute_error = abs(
            original_mean - synthetic_mean
        )

        std_difference = abs(
            original_std - synthetic_std
        )

        results[column] = {
            "original_mean": original_mean,
            "synthetic_mean": synthetic_mean,
            "mean_absolute_error": mean_absolute_error,
            "original_std": original_std,
            "synthetic_std": synthetic_std,
            "std_difference": std_difference
        }

    return results


# ==================================================
# 4. DISTRIBUTION SIMILARITY
# ==================================================

def evaluate_distributions(
    original_df,
    synthetic_df
):

    results = {}

    for column in NUMERIC_COLUMNS:

        original_values = original_df[column].to_numpy()
        synthetic_values = synthetic_df[column].to_numpy()

        distance = wasserstein_distance(
            original_values,
            synthetic_values
        )

        results[column] = {
            "wasserstein_distance": float(distance)
        }

    return results


# ==================================================
# 5. CATEGORICAL FIDELITY
# ==================================================

def evaluate_categorical_fidelity(
    original_df,
    synthetic_df
):

    results = {}

    category_mapping = {
        "gender": GENDER_CATEGORIES,
        "diagnosis": DIAGNOSIS_CATEGORIES
    }

    for column, categories in category_mapping.items():

        original_proportions = (
            original_df[column]
            .value_counts(normalize=True)
            .reindex(categories, fill_value=0)
        )

        synthetic_proportions = (
            synthetic_df[column]
            .value_counts(normalize=True)
            .reindex(categories, fill_value=0)
        )

        js_distance = jensenshannon(
            original_proportions.to_numpy(),
            synthetic_proportions.to_numpy()
        )

        total_variation = 0.5 * np.abs(
            original_proportions.to_numpy()
            - synthetic_proportions.to_numpy()
        ).sum()

        results[column] = {
            "original_proportions": (
                original_proportions.to_dict()
            ),
            "synthetic_proportions": (
                synthetic_proportions.to_dict()
            ),
            "jensen_shannon_distance": float(js_distance),
            "total_variation_distance": float(total_variation)
        }

    return results


# ==================================================
# 6. CORRELATION PRESERVATION
# ==================================================

def evaluate_correlations(
    original_df,
    synthetic_df
):

    original_corr = original_df[
        NUMERIC_COLUMNS
    ].corr()

    synthetic_corr = synthetic_df[
        NUMERIC_COLUMNS
    ].corr()

    difference = (
        original_corr - synthetic_corr
    ).abs()

    mean_difference = float(
        difference.to_numpy()[
            np.triu_indices_from(difference, k=1)
        ].mean()
    )

    return {
        "original_correlation": original_corr.to_dict(),
        "synthetic_correlation": synthetic_corr.to_dict(),
        "absolute_difference": difference.to_dict(),
        "mean_absolute_correlation_difference": mean_difference
    }


# ==================================================
# 7. FAIRNESS ANALYSIS
# ==================================================

def evaluate_fairness(
    original_df,
    synthetic_df
):

    results = {}

    # Gender representation
    original_gender = (
        original_df["gender"]
        .value_counts(normalize=True)
        .reindex(GENDER_CATEGORIES, fill_value=0)
    )

    synthetic_gender = (
        synthetic_df["gender"]
        .value_counts(normalize=True)
        .reindex(GENDER_CATEGORIES, fill_value=0)
    )

    results["gender_representation"] = {
        "original": original_gender.to_dict(),
        "synthetic": synthetic_gender.to_dict(),
        "absolute_difference": (
            (original_gender - synthetic_gender)
            .abs()
            .to_dict()
        )
    }

    # Diagnosis rate by gender
    original_rates = (
        original_df.assign(
            positive=(
                original_df["diagnosis"] == "Diabetes"
            ).astype(int)
        )
        .groupby("gender")["positive"]
        .mean()
    )

    synthetic_rates = (
        synthetic_df.assign(
            positive=(
                synthetic_df["diagnosis"] == "Diabetes"
            ).astype(int)
        )
        .groupby("gender")["positive"]
        .mean()
    )

    original_rates = original_rates.reindex(
        GENDER_CATEGORIES
    )

    synthetic_rates = synthetic_rates.reindex(
        GENDER_CATEGORIES
    )

    results["diagnosis_rate_by_gender"] = {
        "original": original_rates.to_dict(),
        "synthetic": synthetic_rates.to_dict(),
        "absolute_difference": (
            (original_rates - synthetic_rates)
            .abs()
            .to_dict()
        )
    }

    # Demographic parity difference:
    # Difference between group-level positive diagnosis rates.
    original_dpd = abs(
        original_rates["Male"] - original_rates["Female"]
    )

    synthetic_dpd = abs(
        synthetic_rates["Male"] - synthetic_rates["Female"]
    )

    results["demographic_parity_difference"] = {
        "original": float(original_dpd),
        "synthetic": float(synthetic_dpd),
        "absolute_difference": float(
            abs(original_dpd - synthetic_dpd)
        )
    }

    return results


# ==================================================
# 8. VISUALIZATION
# ==================================================

def generate_visualizations(
    original_df,
    synthetic_df
):

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Numerical distributions
    for column in NUMERIC_COLUMNS:

        plt.figure(figsize=(9, 5))

        sns.histplot(
            original_df[column],
            label="Original",
            color="royalblue",
            stat="density",
            kde=True,
            alpha=0.35
        )

        sns.histplot(
            synthetic_df[column],
            label="Synthetic",
            color="darkorange",
            stat="density",
            kde=True,
            alpha=0.35
        )

        plt.title(
            f"{column.capitalize()} Distribution Comparison"
        )

        plt.xlabel(column)
        plt.ylabel("Density")
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            FIGURES_DIR / f"{column}_distribution.png",
            dpi=150
        )

        plt.close()

    # Correlation heatmaps
    for name, df in [
        ("original", original_df),
        ("synthetic", synthetic_df)
    ]:

        plt.figure(figsize=(9, 7))

        sns.heatmap(
            df[NUMERIC_COLUMNS].corr(),
            annot=True,
            cmap="coolwarm",
            fmt=".2f",
            center=0
        )

        plt.title(
            f"{name.capitalize()} Correlation Matrix"
        )

        plt.tight_layout()

        plt.savefig(
            FIGURES_DIR / f"{name}_correlation.png",
            dpi=150
        )

        plt.close()

    # Gender distribution
    comparison = pd.DataFrame({
        "Original": (
            original_df["gender"]
            .value_counts(normalize=True)
        ),
        "Synthetic": (
            synthetic_df["gender"]
            .value_counts(normalize=True)
        )
    }).reindex(GENDER_CATEGORIES, fill_value=0)

    comparison.plot(
        kind="bar",
        figsize=(8, 5)
    )

    plt.title("Gender Distribution Comparison")
    plt.ylabel("Proportion")
    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "gender_comparison.png",
        dpi=150
    )

    plt.close()


# ==================================================
# 9. SAVE EVALUATION REPORT
# ==================================================

def save_report(report):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    print(f"\nEvaluation report saved: {REPORT_PATH}")


# ==================================================
# 10. COMPLETE EVALUATION PIPELINE
# ==================================================

def run_evaluation():

    print("=" * 60)
    print("SYNTHCARE-AI: SYNTHETIC DATA EVALUATION")
    print("=" * 60)

    # Load datasets
    print("\n[1/6] Loading datasets...")

    original_df, synthetic_df = load_datasets()

    print(f"Original dataset: {original_df.shape}")
    print(f"Synthetic dataset: {synthetic_df.shape}")

    # Numerical statistics
    print("\n[2/6] Evaluating numerical statistics...")

    numerical_results = evaluate_numerical_statistics(
        original_df,
        synthetic_df
    )

    # Distribution similarity
    print("\n[3/6] Evaluating distributions...")

    distribution_results = evaluate_distributions(
        original_df,
        synthetic_df
    )

    # Categorical fidelity
    print("\n[4/6] Evaluating categorical fidelity...")

    categorical_results = evaluate_categorical_fidelity(
        original_df,
        synthetic_df
    )

    # Correlations and fairness
    print("\n[5/6] Evaluating correlations and fairness...")

    correlation_results = evaluate_correlations(
        original_df,
        synthetic_df
    )

    fairness_results = evaluate_fairness(
        original_df,
        synthetic_df
    )

    # Build report
    report = {
        "dataset_information": {
            "original_records": len(original_df),
            "synthetic_records": len(synthetic_df),
            "features": REQUIRED_COLUMNS
        },
        "numerical_statistics": numerical_results,
        "distribution_similarity": distribution_results,
        "categorical_fidelity": categorical_results,
        "correlation_preservation": correlation_results,
        "fairness": fairness_results
    }

    # Visualizations
    print("\n[6/6] Generating visualizations...")

    generate_visualizations(
        original_df,
        synthetic_df
    )

    save_report(report)

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print("\nMean absolute correlation difference:")

    print(
        correlation_results[
            "mean_absolute_correlation_difference"
        ]
    )

    print("\nDemographic parity difference:")

    print(
        fairness_results[
            "demographic_parity_difference"
        ]
    )

    print("\nNumerical fidelity:")

    for column, metrics in numerical_results.items():

        print(
            f"{column}: "
            f"MAE = {metrics['mean_absolute_error']:.3f}"
        )

    print(f"\nFigures saved in: {FIGURES_DIR}")

    return report


# ==================================================
# 11. MAIN
# ==================================================

if __name__ == "__main__":

    run_evaluation()
