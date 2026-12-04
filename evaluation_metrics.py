"""Accuracy-only reporting shared by the standalone training scripts."""

from typing import Sequence, Tuple

import numpy as np
from sklearn.metrics import accuracy_score


def report_accuracy(
    model_name: str,
    labels: np.ndarray,
    predictions: np.ndarray,
) -> float:
    """Print and return validation accuracy."""
    accuracy = float(accuracy_score(labels, predictions))
    print(f"{model_name} | validation accuracy: {accuracy:.4f}")
    return accuracy


def print_accuracy_summary(
    results: Sequence[Tuple[str, int, int, float]],
) -> None:
    """Print a compact accuracy-only comparison across training datasets."""
    header = f"{'Training data':<34}{'Train':>9}{'Validation':>13}{'Accuracy':>11}"
    print("\nValidation accuracy comparison")
    print(header)
    print("-" * len(header))
    for name, train_count, validation_count, accuracy in results:
        print(
            f"{name:<34}{train_count:>9d}{validation_count:>13d}{accuracy:>11.4f}"
        )
