"""Stamp the run config into a saved model artifact and verify it at load time.

A model's ``config.json`` records only its architecture, not how its inputs
were formatted (window size, separator, speaker format, max_length). Those
must be identical at serve time, or the model receives a string format it
never saw and verdicts silently degrade. Training stamps the serving-relevant
settings into the artifact as ``toxmod_run.json``; serving asserts the current
config matches before loading.
"""

from __future__ import annotations

import json
from pathlib import Path

from toxmod.config import Config
from toxmod.data.loader import LABEL2ID

RUN_METADATA_FILENAME = "toxmod_run.json"


def _serving_relevant(config: Config) -> dict:
    """The config fields that must match between training and serving."""
    return {
        "window": {
            "n": config.window.n,
            "separator": config.window.separator,
            "speaker_format": config.window.speaker_format,
            "normalize_speaker": config.window.normalize_speaker,
        },
        "model": {
            "name": config.model.name,
            "max_length": config.model.max_length,
        },
        "label2id": dict(LABEL2ID),
    }


def save_run_metadata(config: Config, artifact_dir: str | Path) -> None:
    """Stamp the serving-relevant config into ``artifact_dir/toxmod_run.json``."""
    path = Path(artifact_dir) / RUN_METADATA_FILENAME
    path.write_text(json.dumps(_serving_relevant(config), indent=2))


def _flatten(nested: dict, prefix: str = "") -> dict:
    """Flatten a nested dict to dotted keys for a field-by-field comparison."""
    flat: dict = {}
    for key, value in nested.items():
        full = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten(value, full + "."))
        else:
            flat[full] = value
    return flat


def assert_artifact_matches_config(config: Config, artifact_dir: str | Path) -> None:
    """Raise if the artifact was trained with different formatting settings.

    Args:
        config: The current run configuration (what serving will use).
        artifact_dir: The saved model directory to verify.

    Raises:
        FileNotFoundError: if the artifact has no run metadata (e.g. trained before
            this check existed) — consistency cannot be verified.
        ValueError: if any serving-relevant setting differs from ``config``.
    """
    path = Path(artifact_dir) / RUN_METADATA_FILENAME
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found: cannot verify the artifact matches the config. "
            "Retrain (training now stamps this), or call save_run_metadata if you "
            "are certain the current config reflects how the artifact was trained."
        )

    saved = _flatten(json.loads(path.read_text()))
    current = _flatten(_serving_relevant(config))
    mismatches = [
        f"  {key}: artifact={saved.get(key)!r} != config={current.get(key)!r}"
        for key in sorted(set(saved) | set(current))
        if saved.get(key) != current.get(key)
    ]
    if mismatches:
        raise ValueError(
            "Served artifact was trained with different settings than config.yaml; "
            "serving it would silently degrade verdicts:\n" + "\n".join(mismatches)
        )
