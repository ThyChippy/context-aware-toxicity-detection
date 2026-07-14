"""Fine-tuning entry point.

Fine-tunes ``AutoModelForSequenceClassification`` via the Hugging Face
``Trainer`` with class-weighted cross-entropy: ~74% of utterances are ``O``,
and unweighted training collapses to predicting it everywhere. Weights are
computed from the training labels only, and ``load_best_model_at_end`` selects
the epoch with the best validation macro-F1. The same code trains both
configurations; only ``window.n`` differs between the N=0 and N>0 runs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from transformers import (
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)

from toxmod.config import Config
from toxmod.data.loader import ID2LABEL, LABEL2ID
from toxmod.eval.metrics import build_compute_metrics
from toxmod.model.artifact import save_run_metadata
from toxmod.model.dataset import (
    build_tokenizer,
    load_windowed_splits,
    tokenize_splits,
)


def compute_class_weights(label_ids: list[int], num_labels: int) -> torch.Tensor:
    """Balanced class weights (``n_samples / (n_classes * count[c])``) so rare
    classes are up-weighted in the loss.

    Args:
        label_ids: The training-set integer labels.
        num_labels: Total number of classes (so absent classes still get a weight).

    Returns:
        A float tensor of shape ``(num_labels,)`` indexed by label id.
    """
    classes = np.arange(num_labels)
    weights = compute_class_weight(
        class_weight="balanced", classes=classes, y=np.asarray(label_ids)
    )
    return torch.tensor(weights, dtype=torch.float)


class WeightedTrainer(Trainer):
    """``Trainer`` using class-weighted cross-entropy instead of the default loss."""

    def __init__(self, class_weights: torch.Tensor, **kwargs) -> None:
        super().__init__(**kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss_fct = nn.CrossEntropyLoss(
            weight=self.class_weights.to(outputs.logits.device)
        )
        loss = loss_fct(
            outputs.logits.view(-1, model.config.num_labels), labels.view(-1)
        )
        return (loss, outputs) if return_outputs else loss


def train(config: Config) -> Path:
    """Fine-tune one configuration and save the best model to ``artifacts/n{N}``.

    Args:
        config: Run configuration (model, training hyperparameters, paths, N).

    Returns:
        The directory the model + tokenizer artifact was saved to.
    """
    tokenizer = build_tokenizer(config)
    splits = load_windowed_splits(config.paths.processed_for_n(config.window.n))
    tokenized = tokenize_splits(splits, tokenizer, config.model.max_length)

    model = AutoModelForSequenceClassification.from_pretrained(
        config.model.name,
        num_labels=config.model.num_labels,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    class_weights = compute_class_weights(
        tokenized["train"]["labels"], config.model.num_labels
    )

    artifact_dir = config.paths.artifacts_for_n(config.window.n)
    args = TrainingArguments(
        output_dir=str(artifact_dir / "checkpoints"),
        learning_rate=config.training.learning_rate,
        per_device_train_batch_size=config.training.batch_size,
        per_device_eval_batch_size=config.training.batch_size,
        num_train_epochs=config.training.epochs,
        weight_decay=config.training.weight_decay,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        seed=config.training.seed,
        logging_steps=50,
        report_to="none",
    )

    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=model,
        args=args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        compute_metrics=build_compute_metrics(),
    )
    trainer.train()

    artifact_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(artifact_dir))
    tokenizer.save_pretrained(str(artifact_dir))
    # Stamp the serving-relevant config so serving can verify it matches.
    save_run_metadata(config, artifact_dir)
    return artifact_dir
