
import numpy as np
import pandas as pd
from pathlib import Path


def generate_healthcare_data(
    n_samples: int = 1000,
    random_state: int = 42
) -> pd.DataFrame:

    rng = np.random.default_rng(random_state)

    # Demographic features
    age = rng.integers(18, 85, n_samples)

    gender = rng.choice(
        ["Male", "Female"],
        size=n_samples
    )

    # Medical measurements
    bmi = np.clip(
        rng.normal(27, 5, n_samples),
        16,
        45
    ).round(1)

    glucose = np.clip(
        rng.normal(105, 25, n_samples),
        65,
        220
    ).round(1)

    blood_pressure = np.clip(
        rng.normal(120, 15, n_samples),
        80,
        190
    ).round(1)

    cholesterol = np.clip(
        rng.normal(190, 35, n_samples),
        100,
        320
    ).round(1)

    # Artificial diagnosis generation
    risk_score = (
        0.035 * (age - 40)
        + 0.08 * (bmi - 25)
        + 0.035 * (glucose - 100)
    )

    probability = 1 / (1 + np.exp(-risk_score))

    diagnosis = np.where(
        rng.random(n_samples) < probability,
        "Diabetes",
        "Healthy"
    )

    df = pd.DataFrame({
        "age": age,
        "gender": gender,
        "bmi": bmi,
        "glucose": glucose,
        "blood_pressure": blood_pressure,
        "cholesterol": cholesterol,
        "diagnosis": diagnosis
    })

    return df


if __name__ == "__main__":

    df = generate_healthcare_data()

    output_path = Path("data/healthcare_demo.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False)

    print("=" * 50)
    print("SYNTHCARE-AI DATASET GENERATED")
    print("=" * 50)

    print(f"Number of patients: {len(df)}")
    print(f"Dataset shape: {df.shape}")

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDiagnosis distribution:")
    print(df["diagnosis"].value_counts(normalize=True))

    print("\nDataset preview:")
    print(df.head())

    print(f"\nDataset saved to: {output_path}")
