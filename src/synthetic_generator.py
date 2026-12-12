
import json
from pathlib import Path

import pandas as pd

from src.privacy_engine import DifferentialPrivacyEngine
from src.foundation_model import FoundationModelClient


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "healthcare_demo.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "generated_healthcare.csv"
REPORT_PATH = PROJECT_ROOT / "results" / "privacy_report.json"

# Differential Privacy configuration
TOTAL_EPSILON = 3.0
EPSILON_PER_QUERY = 0.4

# Gemini generation configuration
DEFAULT_N_RECORDS = 1000
DEFAULT_BATCH_SIZE = 100
MAX_BATCH_SIZE = 500

# Numerical feature bounds
NUMERIC_BOUNDS = {
    "age": (18, 85),
    "bmi": (16, 45),
    "glucose": (65, 220),
    "blood_pressure": (80, 190),
    "cholesterol": (100, 320)
}

# Categorical feature values
CATEGORICAL_VALUES = {
    "gender": ["Male", "Female"],
    "diagnosis": ["Diabetes", "Healthy"]
}

# Expected dataset structure
REQUIRED_COLUMNS = [
    "age",
    "gender",
    "bmi",
    "glucose",
    "blood_pressure",
    "cholesterol",
    "diagnosis"
]


# ==================================================
# 2. LOAD HEALTHCARE DATA
# ==================================================

def load_healthcare_data() -> pd.DataFrame:
    """
    Load and validate the artificial healthcare dataset.
    """

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. "
            "Run python -m src.data_generator first."
        )

    df = pd.read_csv(DATA_PATH)

    missing_columns = set(REQUIRED_COLUMNS) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("Dataset is empty.")

    df = df[REQUIRED_COLUMNS].copy()

    if df.isnull().any().any():
        raise ValueError(
            "Dataset contains missing values."
        )

    # Validate numerical columns
    for column, (lower, upper) in NUMERIC_BOUNDS.items():

        df[column] = pd.to_numeric(
            df[column],
            errors="raise"
        )

        if not df[column].between(lower, upper).all():
            raise ValueError(
                f"Invalid values detected in column: {column}"
            )

    # Validate categorical columns
    for column, categories in CATEGORICAL_VALUES.items():

        invalid_values = set(df[column].unique()) - set(categories)

        if invalid_values:
            raise ValueError(
                f"Invalid categories in {column}: {invalid_values}"
            )

    print(f"Dataset loaded successfully: {df.shape}")

    return df


# ==================================================
# 3. GENERATE DP-PROTECTED STATISTICS
# ==================================================

def generate_private_statistics(
    df: pd.DataFrame,
    engine: DifferentialPrivacyEngine
) -> dict:
    """
    Generate differentially private aggregate statistics.

    Five numerical means and two categorical distributions
    are released using the Laplace mechanism.
    """

    protected_statistics = {}

    # ----------------------------------------------
    # Numerical statistics: private means
    # ----------------------------------------------

    print("\nGenerating private numerical statistics...")

    for column, bounds in NUMERIC_BOUNDS.items():

        lower_bound, upper_bound = bounds

        private_value = engine.private_mean(
            values=df[column].to_numpy(),
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            epsilon=EPSILON_PER_QUERY
        )

        # Post-processing: keep mean within public bounds
        private_value = min(
            max(private_value, lower_bound),
            upper_bound
        )

        protected_statistics[f"{column}_mean"] = round(
            float(private_value),
            2
        )

        print(f"  {column}_mean: {private_value:.2f}")

    # ----------------------------------------------
    # Categorical statistics: private histograms
    # ----------------------------------------------

    print("\nGenerating private categorical distributions...")

    for column, categories in CATEGORICAL_VALUES.items():

        private_distribution = engine.private_histogram(
            values=df[column].to_numpy(),
            categories=categories,
            epsilon=EPSILON_PER_QUERY
        )

        protected_statistics[
            f"{column}_proportions"
        ] = private_distribution

        print(f"  {column}: {private_distribution}")

    return protected_statistics


# ==================================================
# 4. GENERATE SYNTHETIC RECORDS WITH GEMINI
# ==================================================

def generate_records(
    protected_statistics: dict,
    n_records: int = DEFAULT_N_RECORDS,
    batch_size: int = DEFAULT_BATCH_SIZE
) -> pd.DataFrame:
    """
    Generate synthetic records through multiple Gemini calls.

    Each API call generates at most 500 records.
    Only DP-protected statistics are sent to Gemini.
    """

    if n_records < 1:
        raise ValueError("n_records must be positive.")

    if batch_size < 1 or batch_size > MAX_BATCH_SIZE:
        raise ValueError(
            f"batch_size must be between 1 and {MAX_BATCH_SIZE}."
        )

    foundation_model = FoundationModelClient()

    all_records = []

    total_batches = (
        n_records + batch_size - 1
    ) // batch_size

    print(
        f"\nGenerating {n_records} records "
        f"in {total_batches} batches..."
    )

    for batch_number in range(total_batches):

        remaining_records = n_records - len(all_records)

        current_batch_size = min(
            batch_size,
            remaining_records
        )

        print(
            f"\nBatch {batch_number + 1}/{total_batches}: "
            f"{current_batch_size} records"
        )

        records = foundation_model.generate_synthetic_records(
            protected_statistics=protected_statistics,
            n_records=current_batch_size
        )

        if len(records) != current_batch_size:
            raise RuntimeError(
                f"Batch {batch_number + 1} returned "
                f"{len(records)} records instead of "
                f"{current_batch_size}."
            )

        batch_df = pd.DataFrame(records)

        # Validate generated columns
        if set(batch_df.columns) != set(REQUIRED_COLUMNS):
            raise ValueError(
                f"Unexpected columns in batch {batch_number + 1}."
            )

        all_records.extend(records)

        print(
            f"Batch completed: "
            f"{len(all_records)}/{n_records} records."
        )

    synthetic_df = pd.DataFrame(all_records)

    return synthetic_df[REQUIRED_COLUMNS]


# ==================================================
# 5. VALIDATE SYNTHETIC DATASET
# ==================================================

def validate_synthetic_data(
    synthetic_df: pd.DataFrame,
    expected_records: int
) -> None:
    """
    Validate the generated synthetic dataset.
    """

    if len(synthetic_df) != expected_records:
        raise ValueError(
            f"Expected {expected_records} records, "
            f"received {len(synthetic_df)}."
        )

    if list(synthetic_df.columns) != REQUIRED_COLUMNS:
        raise ValueError("Unexpected dataset structure.")

    if synthetic_df.isnull().any().any():
        raise ValueError(
            "Generated dataset contains missing values."
        )

    # Numerical validation
    for column, (lower, upper) in NUMERIC_BOUNDS.items():

        synthetic_df[column] = pd.to_numeric(
            synthetic_df[column],
            errors="raise"
        )

        if not synthetic_df[column].between(lower, upper).all():
            raise ValueError(
                f"Generated values outside bounds: {column}"
            )

    # Categorical validation
    for column, categories in CATEGORICAL_VALUES.items():

        invalid_values = (
            set(synthetic_df[column].unique()) - set(categories)
        )

        if invalid_values:
            raise ValueError(
                f"Invalid generated categories in {column}: "
                f"{invalid_values}"
            )

    # Age must be an integer
    if not (synthetic_df["age"] % 1 == 0).all():
        raise ValueError("Age values must be integers.")

    print("\nSynthetic dataset validation passed.")


# ==================================================
# 6. SAVE RESULTS
# ==================================================

def save_results(
    synthetic_df: pd.DataFrame,
    privacy_report: dict
) -> None:
    """
    Save synthetic records and privacy accounting report.
    """

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    synthetic_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            privacy_report,
            file,
            indent=4
        )

    print(f"\nSynthetic dataset saved: {OUTPUT_PATH}")
    print(f"Privacy report saved: {REPORT_PATH}")


# ==================================================
# 7. COMPLETE PIPELINE
# ==================================================

def run_pipeline(
    n_records: int = DEFAULT_N_RECORDS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    random_state: int = 42
) -> pd.DataFrame:

    print("=" * 60)
    print("SYNTHCARE-AI")
    print("PRIVACY-PRESERVING SYNTHETIC HEALTHCARE DATA GENERATION")
    print("=" * 60)

    # STEP 1: Load artificial data
    print("\n[1/5] Loading healthcare dataset...")

    df = load_healthcare_data()

    # STEP 2: Initialize DP engine
    print("\n[2/5] Initializing Differential Privacy Engine...")

    engine = DifferentialPrivacyEngine(
        total_epsilon=TOTAL_EPSILON,
        random_state=random_state
    )

    # STEP 3: Generate protected statistics
    print("\n[3/5] Generating DP-protected statistics...")

    protected_statistics = generate_private_statistics(
        df=df,
        engine=engine
    )

    # STEP 4: Generate synthetic records
    print("\n[4/5] Generating synthetic records with Gemini...")

    synthetic_df = generate_records(
        protected_statistics=protected_statistics,
        n_records=n_records,
        batch_size=batch_size
    )

    # Validate before saving
    validate_synthetic_data(
        synthetic_df=synthetic_df,
        expected_records=n_records
    )

    # STEP 5: Save output and privacy report
    print("\n[5/5] Saving results...")

    privacy_report = engine.get_privacy_report()

    save_results(
        synthetic_df=synthetic_df,
        privacy_report=privacy_report
    )

    # Final summary
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print(f"\nOriginal dataset size: {len(df)}")
    print(f"Generated records: {len(synthetic_df)}")
    print(f"Total epsilon: {privacy_report['total_epsilon']}")
    print(f"Spent epsilon: {privacy_report['spent_epsilon']}")
    print(f"Remaining epsilon: {privacy_report['remaining_epsilon']}")

    print("\nGenerated dataset preview:")
    print(synthetic_df.head())

    return synthetic_df


# ==================================================
# 8. MAIN
# ==================================================

if __name__ == "__main__":

    run_pipeline(
        n_records=1000,
        batch_size=20
    )
