"""Tests for artifact run-metadata (``toxmod.model.artifact``).

Proves the stamp/verify round-trip and that formatting drift is caught — the guard
against silently serving an artifact trained with a different input format.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from toxmod.config import (
    Config,
    ModelConfig,
    PathsConfig,
    SplitConfig,
    TrainingConfig,
    WindowConfig,
)
from toxmod.model.artifact import (
    assert_artifact_matches_config,
    save_run_metadata,
)


def _config(tmp_path: Path, n: int = 5, normalize: bool = False) -> Config:
    return Config(
        window=WindowConfig(
            n=n,
            separator=" [SEP] ",
            speaker_format="[{speaker}]: {text}",
            normalize_speaker=normalize,
        ),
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


def test_stamp_then_assert_passes(tmp_path: Path) -> None:
    config = _config(tmp_path)
    save_run_metadata(config, tmp_path)
    assert_artifact_matches_config(config, tmp_path)  # no raise


def test_missing_metadata_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        assert_artifact_matches_config(_config(tmp_path), tmp_path)


def test_speaker_format_drift_is_caught(tmp_path: Path) -> None:
    config = _config(tmp_path)
    save_run_metadata(config, tmp_path)
    drifted = replace(config, window=replace(config.window, normalize_speaker=True))
    with pytest.raises(ValueError, match="normalize_speaker"):
        assert_artifact_matches_config(drifted, tmp_path)


def test_window_size_drift_is_caught(tmp_path: Path) -> None:
    config = _config(tmp_path, n=5)
    save_run_metadata(config, tmp_path)
    drifted = replace(config, window=replace(config.window, n=0))
    with pytest.raises(ValueError, match="window.n"):
        assert_artifact_matches_config(drifted, tmp_path)


def test_max_length_drift_is_caught(tmp_path: Path) -> None:
    config = _config(tmp_path)
    save_run_metadata(config, tmp_path)
    drifted = replace(config, model=replace(config.model, max_length=64))
    with pytest.raises(ValueError, match="max_length"):
        assert_artifact_matches_config(drifted, tmp_path)
