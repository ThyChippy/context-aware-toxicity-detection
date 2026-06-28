"""Single-window prediction.

Loads a saved model artifact and classifies an already-formatted context
window string. This is the one inference path shared by offline evaluation
(batched) and serving (one window at a time); the window string must come from
the shared :class:`~toxmod.data.windowing.ContextFormatter` so the format
matches training.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


@dataclass(frozen=True)
class Verdict:
    """A classification result for one window."""

    label: str
    label_id: int
    scores: dict[str, float]


class ToxicityClassifier:
    """Loads a fine-tuned artifact and classifies formatted context windows."""

    def __init__(self, artifact_dir: str | Path, max_length: int = 128) -> None:
        """Load the model + tokenizer from ``artifact_dir``.

        Args:
            artifact_dir: Directory written by ``train.py`` (model + tokenizer).
            max_length: Max sequence length (must match training to stay aligned).
        """
        artifact_dir = Path(artifact_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(str(artifact_dir))
        # Match the train-time truncation behaviour: keep the target.
        self.tokenizer.truncation_side = "left"
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(artifact_dir)
        )
        self.model.eval()
        self.max_length = max_length
        self.id2label = self.model.config.id2label

    def predict_proba(self, windows: list[str]) -> np.ndarray:
        """Return class probabilities for a batch of formatted windows.

        Args:
            windows: Formatted window strings.

        Returns:
            Array of shape ``(len(windows), num_labels)`` of softmax probabilities.
        """
        encoded = self.tokenizer(
            windows,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = self.model(**encoded).logits
        return torch.softmax(logits, dim=-1).cpu().numpy()

    def predict(self, window: str) -> Verdict:
        """Classify a single formatted window into a :class:`Verdict`."""
        probs = self.predict_proba([window])[0]
        label_id = int(np.argmax(probs))
        scores = {self.id2label[i]: float(probs[i]) for i in range(len(probs))}
        return Verdict(label=self.id2label[label_id], label_id=label_id, scores=scores)
