"""Tests for tokenisation (``toxmod.model.dataset``).

Locks in two invariants: the window separator ``[SEP]`` maps to the
tokenizer's single special token, and truncation keeps the target (end of the
window) by dropping oldest context. Downloads the DistilBERT tokenizer (no
model weights); skipped offline.
"""

from __future__ import annotations

import pytest

from toxmod.config import load_config
from toxmod.model.dataset import build_tokenizer, validate_separator

# Building the tokenizer needs a one-time download; skip the whole module if the
# environment has no network / hub access rather than failing hard.
try:
    _CONFIG = load_config()
    _TOKENIZER = build_tokenizer(_CONFIG)
except Exception as exc:  # pragma: no cover - environment dependent
    pytest.skip(f"tokenizer unavailable: {exc}", allow_module_level=True)


def test_truncation_side_is_left() -> None:
    """build_tokenizer must set left truncation so the target survives."""
    assert _TOKENIZER.truncation_side == "left"


def test_separator_encodes_to_single_sep_token() -> None:
    """The literal '[SEP]' must map to exactly the tokenizer's sep token id."""
    ids = _TOKENIZER.encode("[SEP]", add_special_tokens=False)
    assert ids == [_TOKENIZER.sep_token_id]


def test_validate_separator_accepts_config_separator() -> None:
    """The configured ' [SEP] ' separator passes validation."""
    validate_separator(_TOKENIZER, _CONFIG.window.separator)


def test_validate_separator_rejects_missing_sep() -> None:
    """A separator without the tokenizer's sep token fails loudly."""
    with pytest.raises(ValueError):
        validate_separator(_TOKENIZER, " || ")


def test_left_truncation_keeps_target() -> None:
    """On an over-long window the target (last segment) is retained, not cut."""
    sep = _CONFIG.window.separator
    # Many context messages, then a unique target word at the very end.
    context = sep.join(f"[p{i}]: context filler message number {i}" for i in range(60))
    window = context + sep + "uniquetargetword"

    ids = _TOKENIZER(window, truncation=True, max_length=16)["input_ids"]
    decoded = _TOKENIZER.decode(ids)

    # The target survives; the earliest context ("number 0") is dropped.
    assert "uniquetargetword" in decoded
    assert "number 0" not in decoded
