import sys
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.foundation_model import FoundationModelClient


def main():
    client = FoundationModelClient()

    protected_statistics = {
        "age_mean": 45.0,
        "bmi_mean": 27.0,
        "glucose_mean": 110.0,
        "gender_proportions": {
            "Male": 0.48,
            "Female": 0.52
        }
    }

    records = client.generate_synthetic_records(
        protected_statistics,
        n_records=5
    )

    print("\nGenerated synthetic records:")
    for record in records:
        print(record)


if __name__ == "__main__":
    main()