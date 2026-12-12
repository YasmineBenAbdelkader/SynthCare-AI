
import pytest

from src.privacy_engine import (
    DifferentialPrivacyEngine,
    PrivacyAccountant
)


def test_private_mean():
    engine = DifferentialPrivacyEngine(
        total_epsilon=1.0,
        random_state=42
    )

    values = [90, 100, 110, 120, 130]

    result = engine.private_mean(
        values=values,
        lower_bound=0,
        upper_bound=200,
        epsilon=0.5
    )

    assert isinstance(result, float)

    report = engine.get_privacy_report()
    assert report["spent_epsilon"] == pytest.approx(0.5)


def test_private_histogram():
    engine = DifferentialPrivacyEngine(
        total_epsilon=1.0,
        random_state=42
    )

    result = engine.private_histogram(
        values=["Male", "Female", "Male", "Female"],
        categories=["Male", "Female"],
        epsilon=0.5
    )

    assert set(result.keys()) == {"Male", "Female"}
    assert sum(result.values()) == pytest.approx(1.0)
    assert all(value >= 0 for value in result.values())


def test_privacy_budget_exceeded():
    accountant = PrivacyAccountant(total_epsilon=1.0)

    accountant.consume(0.6)

    with pytest.raises(ValueError):
        accountant.consume(0.5)


def test_invalid_mean_bounds():
    engine = DifferentialPrivacyEngine(total_epsilon=1.0)

    with pytest.raises(ValueError):
        engine.private_mean(
            values=[10, 20],
            lower_bound=30,
            upper_bound=10,
            epsilon=0.5
        )
