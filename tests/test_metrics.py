"""Tests for the metric primitives (``toxmod.eval.metrics``)."""

from __future__ import annotations

from toxmod.eval.metrics import LABEL_NAMES, classification_metrics


def test_perfect_predictions_score_one() -> None:
    y = [0, 1, 2, 3, 0, 1]
    metrics = classification_metrics(y, y)
    assert metrics["macro_f1"] == 1.0
    assert metrics["accuracy"] == 1.0


def test_collapse_to_majority_is_penalised() -> None:
    """Predicting only 'O' gives perfect O-recall but zero F1 on other classes."""
    y_true = [0, 0, 1, 2, 3]
    y_pred = [0, 0, 0, 0, 0]  # everything -> O
    metrics = classification_metrics(y_true, y_pred)

    assert metrics["per_class"]["O"]["recall"] == 1.0
    assert metrics["per_class"]["E"]["f1"] == 0.0
    assert metrics["per_class"]["I"]["f1"] == 0.0
    # Macro-F1 (unlike accuracy) exposes the collapse.
    assert metrics["macro_f1"] < 0.3


def test_labels_and_confusion_matrix_shape() -> None:
    metrics = classification_metrics([0, 1], [0, 1])
    assert metrics["labels"] == LABEL_NAMES  # fixed O, E, I, A order
    assert len(metrics["confusion_matrix"]) == len(LABEL_NAMES)
    assert all(len(row) == len(LABEL_NAMES) for row in metrics["confusion_matrix"])
