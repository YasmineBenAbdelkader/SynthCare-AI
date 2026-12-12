
import numpy as np
import pandas as pd


class PrivacyAccountant:
    """Track the total epsilon spent across DP queries."""

    def __init__(self, total_epsilon: float):
        if total_epsilon <= 0:
            raise ValueError("Epsilon must be positive.")

        self.total_epsilon = total_epsilon
        self.spent_epsilon = 0.0

    @property
    def remaining_epsilon(self) -> float:
        return self.total_epsilon - self.spent_epsilon

    def consume(self, epsilon: float) -> None:
        if epsilon <= 0:
            raise ValueError("Query epsilon must be positive.")

        if epsilon > self.remaining_epsilon + 1e-12:
            raise ValueError("Privacy budget exceeded.")

        self.spent_epsilon += epsilon

    def report(self) -> dict:
        return {
            "total_epsilon": self.total_epsilon,
            "spent_epsilon": self.spent_epsilon,
            "remaining_epsilon": self.remaining_epsilon
        }


class DifferentialPrivacyEngine:
    """Basic Laplace mechanism for bounded statistics."""

    def __init__(
        self,
        total_epsilon: float = 1.0,
        random_state: int = 42
    ):
        self.accountant = PrivacyAccountant(total_epsilon)
        self.rng = np.random.default_rng(random_state)

    def private_mean(
        self,
        values,
        lower_bound: float,
        upper_bound: float,
        epsilon: float
    ) -> float:
        """Release a differentially private bounded mean."""

        if lower_bound >= upper_bound:
            raise ValueError("Invalid bounds.")

        values = np.asarray(values, dtype=float)

        if values.size == 0:
            raise ValueError("Cannot calculate mean of empty data.")

        if not np.all(np.isfinite(values)):
            raise ValueError("Values must be finite.")

        if np.any(values < lower_bound) or np.any(values > upper_bound):
            raise ValueError("Values must respect declared bounds.")

        n = len(values)

        sensitivity = (upper_bound - lower_bound) / n
        scale = sensitivity / epsilon

        true_mean = np.mean(values)
        noise = self.rng.laplace(0, scale)

        self.accountant.consume(epsilon)

        return float(true_mean + noise)

    def private_histogram(
        self,
        values,
        categories: list,
        epsilon: float
    ) -> dict:
        """Release DP category proportions using the Laplace mechanism."""

        values = np.asarray(values)

        if len(values) == 0:
            raise ValueError("Cannot calculate histogram of empty data.")

        if not categories:
            raise ValueError("Categories cannot be empty.")

        if len(set(categories)) != len(categories):
            raise ValueError("Categories must be unique.")

        if not set(values).issubset(set(categories)):
            raise ValueError("Values contain undeclared categories.")

        n = len(values)

        counts = np.array([
            np.sum(values == category)
            for category in categories
        ], dtype=float)

        # Replace-one adjacency: L1 sensitivity of the count vector is 2.
        sensitivity = 2.0
        scale = sensitivity / epsilon

        noisy_counts = counts + self.rng.laplace(
            0,
            scale,
            size=len(categories)
        )

        # Projection to valid non-negative proportions.
        noisy_counts = np.maximum(noisy_counts, 0)

        if noisy_counts.sum() == 0:
            proportions = np.ones(len(categories)) / len(categories)
        else:
            proportions = noisy_counts / noisy_counts.sum()

        self.accountant.consume(epsilon)

        return {
            category: float(proportion)
            for category, proportion in zip(categories, proportions)
        }

    def get_privacy_report(self) -> dict:
        return self.accountant.report()
