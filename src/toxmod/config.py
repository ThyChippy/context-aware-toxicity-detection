"""Typed configuration loader.

Loads ``config/config.yaml`` into frozen dataclasses mirroring the YAML
structure, so no hyperparameter or path is hard-coded. Every run (N=0 baseline
vs N>0 context, choice of backbone) is selected by editing the YAML.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_CONFIG_PATH = Path("config/config.yaml")


@dataclass(frozen=True)
class WindowConfig:
    """Context-window / formatter settings."""

    n: int
    separator: str
    speaker_format: str
    normalize_speaker: bool = False


@dataclass(frozen=True)
class SplitConfig:
    """Match-grouped split fractions and seed."""

    test_size: float
    val_size: float
    seed: int


@dataclass(frozen=True)
class PathsConfig:
    """Filesystem locations for data and outputs."""

    raw_dir: Path
    processed_dir: Path
    artifacts_dir: Path
    metrics_dir: Path

    def processed_for_n(self, n: int) -> Path:
        """Return the windowed-output dir for a given N (namespaced as ``n{N}``
        so the N=0 and N>0 splits never clobber each other)."""
        return self.processed_dir / f"n{n}"

    def artifacts_for_n(self, n: int) -> Path:
        """Return the saved-model dir for a given N (namespaced as ``n{N}``)."""
        return self.artifacts_dir / f"n{n}"

    def metrics_for_n(self, n: int) -> Path:
        """Return the metrics-output dir for a given N (namespaced as ``n{N}``)."""
        return self.metrics_dir / f"n{n}"


@dataclass(frozen=True)
class ModelConfig:
    """Base model settings."""

    name: str
    num_labels: int
    max_length: int


@dataclass(frozen=True)
class TrainingConfig:
    """Fine-tuning hyperparameters."""

    learning_rate: float
    batch_size: int
    epochs: int
    weight_decay: float
    seed: int


@dataclass(frozen=True)
class Config:
    """Top-level run configuration."""

    window: WindowConfig
    split: SplitConfig
    paths: PathsConfig
    model: ModelConfig
    training: TrainingConfig


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> Config:
    """Load and validate the YAML config into a typed :class:`Config`.

    Args:
        path: Path to the YAML config file.

    Returns:
        A frozen :class:`Config` instance.

    Raises:
        FileNotFoundError: if ``path`` does not exist.
        KeyError: if a required section or field is missing.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    return Config(
        window=WindowConfig(
            n=int(raw["window"]["n"]),
            separator=str(raw["window"]["separator"]),
            speaker_format=str(raw["window"]["speaker_format"]),
            normalize_speaker=bool(raw["window"].get("normalize_speaker", False)),
        ),
        split=SplitConfig(
            test_size=float(raw["split"]["test_size"]),
            val_size=float(raw["split"]["val_size"]),
            seed=int(raw["split"]["seed"]),
        ),
        paths=PathsConfig(
            raw_dir=Path(raw["paths"]["raw_dir"]),
            processed_dir=Path(raw["paths"]["processed_dir"]),
            artifacts_dir=Path(raw["paths"]["artifacts_dir"]),
            metrics_dir=Path(raw["paths"]["metrics_dir"]),
        ),
        model=ModelConfig(
            name=str(raw["model"]["name"]),
            num_labels=int(raw["model"]["num_labels"]),
            max_length=int(raw["model"]["max_length"]),
        ),
        training=TrainingConfig(
            learning_rate=float(raw["training"]["learning_rate"]),
            batch_size=int(raw["training"]["batch_size"]),
            epochs=int(raw["training"]["epochs"]),
            weight_decay=float(raw["training"]["weight_decay"]),
            seed=int(raw["training"]["seed"]),
        ),
    )
