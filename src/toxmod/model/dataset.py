"""Hugging Face dataset wrapping and tokenisation.

Loads the windowed splits produced by ``prepare_data.py`` and tokenises them.
Two invariants are enforced here:

1. The target must survive truncation. The window places context first and the
   target last, and the default right-side truncation would chop the target off
   long windows, so the tokenizer is set to ``truncation_side = "left"`` —
   over-long windows lose their oldest context, never the target.

2. The window separator must be the tokenizer's real separator token.
   :func:`validate_separator` asserts the configured separator maps to a single
   ``sep_token`` id, so switching backbones (e.g. RoBERTa, whose separator is
   ``</s>``) without updating ``window.separator`` fails instead of silently
   feeding the model literal bracket tokens.
"""

from __future__ import annotations

from pathlib import Path

from datasets import DatasetDict, load_dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from toxmod.config import Config

# Integer-label column in the processed CSVs, and the name the Trainer expects.
_LABEL_COLUMN = "label_id"
_TARGET_COLUMN = "labels"


def validate_separator(tokenizer: PreTrainedTokenizerBase, separator: str) -> None:
    """Assert the config separator maps to the tokenizer's single sep token.

    Args:
        tokenizer: The loaded tokenizer.
        separator: The ``window.separator`` string from config (e.g. ``" [SEP] "``).

    Raises:
        ValueError: if the separator does not contain the tokenizer's
            ``sep_token`` or that token does not encode to exactly one id.
    """
    sep_token = tokenizer.sep_token
    if sep_token is None or sep_token not in separator:
        raise ValueError(
            f"window.separator {separator!r} must contain the tokenizer's "
            f"separator token {sep_token!r}. Update config to match the backbone."
        )
    encoded = tokenizer.encode(sep_token, add_special_tokens=False)
    if encoded != [tokenizer.sep_token_id]:
        raise ValueError(
            f"Separator token {sep_token!r} did not encode to a single special "
            f"token id (got {encoded}); the formatter/tokenizer are mismatched."
        )


def build_tokenizer(config: Config) -> PreTrainedTokenizerBase:
    """Load the tokenizer, configured to keep the target message on truncation.

    Args:
        config: Run configuration (uses ``model.name`` and ``window.separator``).

    Returns:
        The tokenizer with ``truncation_side = "left"`` and a validated separator.
    """
    tokenizer = AutoTokenizer.from_pretrained(config.model.name)
    # Keep the target (end of the window); drop oldest context first.
    tokenizer.truncation_side = "left"
    validate_separator(tokenizer, config.window.separator)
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
