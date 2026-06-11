"""Read and normalise the CONDA CSVs to a canonical schema.

==============  ================  =========================================
Canonical       CONDA column      Note
==============  ================  =========================================
``match_id``    ``matchId``       split grouping key
``seq``         ``chatTime``      ordering field (seconds; may be negative)
``speaker``     ``playerId``      player display name
``text``        ``utterance``     the chat message
``label``       ``intentClass``   utterance-level class E/I/A/O
==============  ================  =========================================

The official CONDA test split is unlabelled (it powers the CodaLab
leaderboard), so only the annotated train+valid CSVs are used; they are
concatenated and re-split match-grouped in :mod:`toxmod.data.splitter`.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# Canonical label space. Order is fixed and must not change once a model is
# trained.
LABEL2ID: dict[str, int] = {"O": 0, "E": 1, "I": 2, "A": 3}
ID2LABEL: dict[int, str] = {v: k for k, v in LABEL2ID.items()}
LABEL_IDS: list[int] = list(LABEL2ID.values())
LABEL_NAMES: list[str] = list(LABEL2ID.keys())
# The two toxic classes, named for the explicit/implicit breakdown.
EXPLICIT_LABEL = "E"
IMPLICIT_LABEL = "I"

# CONDA column -> canonical column.
_COLUMN_MAP: dict[str, str] = {
    "matchId": "match_id",
    "chatTime": "seq",
    "playerId": "speaker",
    "utterance": "text",
    "intentClass": "label",
}

CANONICAL_COLUMNS: list[str] = ["match_id", "seq", "speaker", "text", "label"]

# The annotated CONDA files; the unlabelled CONDA_test.csv is deliberately excluded.
ANNOTATED_FILES: tuple[str, ...] = ("CONDA_train.csv", "CONDA_valid.csv")


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Rename CONDA columns to canonical names and validate the label set.

    Args:
        df: A raw CONDA dataframe (must contain the annotated columns).

    Returns:
        A dataframe with exactly the :data:`CANONICAL_COLUMNS`, with correct
        dtypes and a ``label_id`` column added.

    Raises:
        KeyError: if an expected CONDA column is missing.
        ValueError: if an unknown label string is encountered.
    """
    missing = [c for c in _COLUMN_MAP if c not in df.columns]
    if missing:
        raise KeyError(f"CONDA file missing expected columns: {missing}")

    out = df.rename(columns=_COLUMN_MAP)[CANONICAL_COLUMNS].copy()

    out["match_id"] = out["match_id"].astype(int)
    out["seq"] = out["seq"].astype(int)
    out["speaker"] = out["speaker"].astype(str)
    out["text"] = out["text"].astype(str)
    out["label"] = out["label"].astype(str)

    unknown = sorted(set(out["label"]) - set(LABEL2ID))
    if unknown:
        raise ValueError(
            f"Unknown intent labels {unknown}; expected one of {sorted(LABEL2ID)}"
        )
    out["label_id"] = out["label"].map(LABEL2ID).astype(int)

    return out.reset_index(drop=True)


def load_conda(raw_dir: str | Path) -> pd.DataFrame:
    """Load the annotated CONDA CSVs, normalised and concatenated.

    Args:
        raw_dir: Directory containing the raw CONDA CSVs (e.g. ``data/raw``).

    Returns:
        A dataframe with columns ``match_id | seq | speaker | text | label |
        label_id``.

    Raises:
        FileNotFoundError: if an expected CONDA file is missing from ``raw_dir``.
    """
    raw_dir = Path(raw_dir)
    frames: list[pd.DataFrame] = []
    for name in ANNOTATED_FILES:
        path = raw_dir / name
        if not path.exists():
            raise FileNotFoundError(
                f"Expected CONDA file not found: {path}. "
                f"Run scripts/download_conda.sh to populate {raw_dir}."
            )
        frames.append(_normalise(pd.read_csv(path)))

    return pd.concat(frames, ignore_index=True)
