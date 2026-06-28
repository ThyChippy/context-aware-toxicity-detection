"""Full evaluation on the held-out test set.

Loads a trained artifact, classifies the windowed test split in batches, and
writes per-class precision/recall/F1, macro-F1, and the confusion matrix. Also
saves the per-utterance predictions so :mod:`toxmod.eval.compare` can pair the
N=0 and N>0 configurations over the identical test targets. The predictions
carry ``match_id``/``seq``/``label`` for inspection only; pairing is
positional, since ``(match_id, seq)`` is not unique in CONDA.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from toxmod.config import Config
from toxmod.eval.metrics import classification_metrics
from toxmod.model.predict import ToxicityClassifier


def _predict_in_batches(
    classifier: ToxicityClassifier, texts: list[str], batch_size: int
) -> np.ndarray:
    """Run :meth:`ToxicityClassifier.predict_proba` over ``texts`` in batches."""
    probs = [
        classifier.predict_proba(texts[i : i + batch_size])
        for i in range(0, len(texts), batch_size)
    ]
    return np.concatenate(probs, axis=0)


def evaluate_run(config: Config) -> dict:
    """Evaluate the trained model for the configured N on its test split.

    Args:
        config: Run configuration (selects N, paths, model max_length, batch size).

    Returns:
        The metrics dict (also written to ``outputs/metrics/n{N}/metrics.json``).

    Raises:
        FileNotFoundError: if the test split or artifact is missing.
    """
    n = config.window.n
    test_path = config.paths.processed_for_n(n) / "test.csv"
    if not test_path.exists():
        raise FileNotFoundError(f"Test split not found: {test_path}")
    artifact_dir = config.paths.artifacts_for_n(n)
    if not artifact_dir.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {artifact_dir}. Run run_training.py first."
        )

    test_df = pd.read_csv(test_path)
    texts = test_df["text"].astype(str).tolist()
    y_true = test_df["label_id"].astype(int).tolist()

    classifier = ToxicityClassifier(artifact_dir, max_length=config.model.max_length)
    probs = _predict_in_batches(classifier, texts, config.training.batch_size)
    y_pred = probs.argmax(axis=1).tolist()

    metrics = classification_metrics(y_true, y_pred)

    out_dir = config.paths.metrics_for_n(n)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Per-utterance predictions for the paired comparison / McNemar analysis.
    predictions = test_df[["match_id", "seq", "label", "label_id"]].copy()
    predictions["pred_id"] = y_pred
    predictions.to_csv(out_dir / "predictions.csv", index=False)

    return metrics
