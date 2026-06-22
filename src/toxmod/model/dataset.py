"""Hugging Face dataset wrapping and tokenisation.

Loads the windowed splits produced by ``prepare_data.py`` and tokenises them
for the ``Trainer``.
"""

from __future__ import annotations

from pathlib import Path

from datasets import DatasetDict, load_dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from toxmod.config import Config

# Integer-label column in the processed CSVs, and the name the Trainer expects.
_LABEL_COLUMN = "label_id"
_TARGET_COLUMN = "labels"


def build_tokenizer(config: Config) -> PreTrainedTokenizerBase:
    """Load the tokenizer for the configured model.

    Args:
        config: Run configuration (uses ``model.name``).

    Returns:
        The loaded tokenizer.
    """
    tokenizer = AutoTokenizer.from_pretrained(config.model.name)
    return tokenizer


def load_windowed_splits(processed_dir: str | Path) -> DatasetDict:
    """Load the train/val/test windowed CSVs into a :class:`DatasetDict`.

    Args:
        processed_dir: Directory holding ``train.csv``/``val.csv``/``test.csv``
            (e.g. ``data/processed/n0``).

    Returns:
        A ``DatasetDict`` with ``train``/``validation``/``test`` splits.

    Raises:
        FileNotFoundError: if a split CSV is missing.
    """
    processed_dir = Path(processed_dir)
    files = {
        "train": processed_dir / "train.csv",
        "validation": processed_dir / "val.csv",
        "test": processed_dir / "test.csv",
    }
    for path in files.values():
        if not path.exists():
            raise FileNotFoundError(
                f"Windowed split not found: {path}. Run prepare_data.py first."
            )
    # na_filter=False: chat messages that look like NA sentinels ("nan", "null",
    # ...) must stay strings, or the tokenizer rejects them as floats.
    return load_dataset(
        "csv", data_files={k: str(v) for k, v in files.items()}, na_filter=False
    )


def tokenize_splits(
    splits: DatasetDict, tokenizer: PreTrainedTokenizerBase, max_length: int
) -> DatasetDict:
    """Tokenise every split into ``input_ids``/``attention_mask``/``labels``.

    Args:
        splits: The raw windowed splits (must contain ``text`` and ``label_id``).
        tokenizer: A tokenizer from :func:`build_tokenizer`.
        max_length: Maximum sequence length (padded/truncated to this).

    Returns:
        A tokenised ``DatasetDict`` ready for the ``Trainer``.
    """

    def _tokenize(batch: dict[str, list]) -> dict[str, list]:
        for i, text in enumerate(batch["text"]):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"Non-string or blank 'text' value at batch index {i}: "
                    f"{text!r} (type {type(text).__name__}). The CSV loader may "
                    "have coerced a message into a non-string; check "
                    "load_windowed_splits (na_filter) and prepare_data.py."
                )
        encoded = tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )
        encoded[_TARGET_COLUMN] = batch[_LABEL_COLUMN]
        return encoded

    # Drop the original CSV columns; _tokenize emits input_ids/attention_mask/labels.
    return splits.map(
        _tokenize, batched=True, remove_columns=splits["train"].column_names
    )
