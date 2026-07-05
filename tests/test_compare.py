"""Tests for the paired N=0 vs N>0 comparison (``toxmod.eval.compare``)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from toxmod.config import (
    Config,
    ModelConfig,
    PathsConfig,
    SplitConfig,
    TrainingConfig,
    WindowConfig,
)
from toxmod.eval.compare import (
    align_predictions,
    compare_configurations,
    load_predictions,
)


def _config(tmp_path: Path, context_n: int = 5) -> Config:
    """A minimal Config with all data/output paths under ``tmp_path``."""
    return Config(
        window=WindowConfig(n=context_n, separator=" [SEP] ", speaker_format="{text}"),
        split=SplitConfig(test_size=0.15, val_size=0.15, seed=42),
        paths=PathsConfig(
            raw_dir=tmp_path / "raw",
            processed_dir=tmp_path / "processed",
            artifacts_dir=tmp_path / "artifacts",
            metrics_dir=tmp_path / "metrics",
        ),
        model=ModelConfig(name="distilbert-base-uncased", num_labels=4, max_length=128),
        training=TrainingConfig(
            learning_rate=2e-5, batch_size=16, epochs=1, weight_decay=0.01, seed=42
        ),
    )


def _write_predictions(
    config: Config, n: int, rows: list[dict], *, with_pred: bool = True
) -> None:
    out = config.paths.metrics_for_n(n)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if not with_pred:
        df = df.drop(columns=["pred_id"])
    df.to_csv(out / "predictions.csv", index=False)


# Two utterances that share (match_id, seq) — the collision that makes positional
# pairing (not key-based) necessary.
_TARGETS = [
    {"match_id": 1, "seq": 10, "label": "O", "label_id": 0},
    {"match_id": 1, "seq": 10, "label": "I", "label_id": 2},  # same key as above
    {"match_id": 1, "seq": 20, "label": "E", "label_id": 1},
    {"match_id": 2, "seq": 5, "label": "I", "label_id": 2},
]


def test_load_predictions_missing_file_raises(tmp_path: Path) -> None:
    config = _config(tmp_path)
    with pytest.raises(FileNotFoundError):
        load_predictions(config, 0)


def test_align_rejects_misaligned_rows(tmp_path: Path) -> None:
    base = pd.DataFrame([{**t, "pred_id": 0} for t in _TARGETS])
    # Swap two rows in the context frame so the target triples no longer line up.
    ctx_rows = [_TARGETS[1], _TARGETS[0], _TARGETS[2], _TARGETS[3]]
    ctx = pd.DataFrame([{**t, "pred_id": 0} for t in ctx_rows])
    with pytest.raises(ValueError, match="not aligned row-for-row"):
        align_predictions(base, ctx)


def test_align_rejects_length_mismatch(tmp_path: Path) -> None:
    base = pd.DataFrame([{**t, "pred_id": 0} for t in _TARGETS])
    ctx = pd.DataFrame([{**t, "pred_id": 0} for t in _TARGETS[:3]])
    with pytest.raises(ValueError, match="different lengths"):
        align_predictions(base, ctx)


def test_compare_rejects_equal_n(tmp_path: Path) -> None:
    config = _config(tmp_path)
    with pytest.raises(ValueError, match="must differ"):
        compare_configurations(config, baseline_n=5, context_n=5)


def test_compare_surfaces_implicit_improvement(tmp_path: Path) -> None:
    """Context fixes both implicit targets the baseline misclassified as O."""
    config = _config(tmp_path, context_n=5)

    # Baseline: gets the two O/E right, but misses BOTH implicit targets (-> O).
    base_rows = [
        {**_TARGETS[0], "pred_id": 0},  # O  correct
        {**_TARGETS[1], "pred_id": 0},  # I  predicted O  (wrong)
        {**_TARGETS[2], "pred_id": 1},  # E  correct
        {**_TARGETS[3], "pred_id": 0},  # I  predicted O  (wrong)
    ]
    # Context: same except it now gets BOTH implicit targets right.
    ctx_rows = [
        {**_TARGETS[0], "pred_id": 0},
        {**_TARGETS[1], "pred_id": 2},  # I correct
        {**_TARGETS[2], "pred_id": 1},
        {**_TARGETS[3], "pred_id": 2},  # I correct
    ]
    _write_predictions(config, 0, base_rows)
    _write_predictions(config, 5, ctx_rows)

    result = compare_configurations(config, baseline_n=0, context_n=5)

    assert result["n_test"] == 4
    assert result["baseline"]["per_class"]["I"]["recall"] == 0.0
    assert result["context"]["per_class"]["I"]["recall"] == 1.0
    assert result["implicit_breakdown"]["f1_delta"] > 0
    # Two implicit targets fixed, none broken.
    assert result["mcnemar_overall"]["n01"] == 2
    assert result["mcnemar_overall"]["n10"] == 0
    # Implicit-gold McNemar sees exactly the two implicit targets.
    assert result["mcnemar_implicit"]["n_discordant"] == 2
    # Qualitative dump lists both fixes; no processed split here, so window is None.
    fixed = result["qualitative_errors"]["fixed_by_context"]
    assert len(fixed) == 2
    assert all(item["window"] is None for item in fixed)


def test_compare_uses_window_n_by_default(tmp_path: Path) -> None:
    config = _config(tmp_path, context_n=5)
    _write_predictions(config, 0, [{**t, "pred_id": t["label_id"]} for t in _TARGETS])
    _write_predictions(config, 5, [{**t, "pred_id": t["label_id"]} for t in _TARGETS])
    result = compare_configurations(config, baseline_n=0)  # context_n defaults to 5
    assert result["context_n"] == 5
