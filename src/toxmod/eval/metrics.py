"""Metric primitives for toxicity classification.

Per-class precision/recall/F1, macro-F1, and the confusion matrix. Accuracy is
reported but is not the headline metric: ~74% of utterances are ``O``, so
macro-F1 and the per-class breakdown are what matter.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from toxmod.data.loader import LABEL_IDS, LABEL_NAMES


def classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    label_ids: Sequence[int] = LABEL_IDS,
    label_names: Sequence[str] = LABEL_NAMES,
) -> dict:
    """Compute per-class and macro metrics plus the confusion matrix.

    Args:
        y_true: Gold label ids.
        y_pred: Predicted label ids.
        label_ids: Label ids to report, in a fixed order.
        label_names: Human-readable names parallel to ``label_ids``.

    Returns:
        A JSON-serialisable dict with ``macro_f1``, ``accuracy``, ``per_class``
        (precision/recall/f1/support per label), ``confusion_matrix``, and the
        ``labels`` order the matrix rows/columns follow.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=label_ids, zero_division=0
    )
    per_class = {
        name: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, name in enumerate(label_names)
    }
    macro_f1 = f1_score(
        y_true, y_pred, labels=label_ids, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=label_ids)

    return {
        "macro_f1": float(macro_f1),
        "accuracy": float((y_true == y_pred).mean()),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "labels": list(label_names),
    }


def build_compute_metrics(
    label_ids: Sequence[int] = LABEL_IDS, label_names: Sequence[str] = LABEL_NAMES
):
    """Return a ``compute_metrics`` callable for the HF ``Trainer``.

    The returned function takes an ``EvalPrediction`` (logits + labels) and
    returns the metric dict, exposing ``macro_f1`` for ``load_best_model_at_end``.
    """

    def compute_metrics(eval_pred) -> dict:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        metrics = classification_metrics(labels, preds, label_ids, label_names)
        # Flatten to the scalars the Trainer logs and selects on.
        return {
            "macro_f1": metrics["macro_f1"],
            "accuracy": metrics["accuracy"],
            **{f"f1_{name}": metrics["per_class"][name]["f1"] for name in label_names},
        }

    return compute_metrics
