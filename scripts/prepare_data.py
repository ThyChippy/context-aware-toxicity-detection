"""Raw CONDA CSVs -> processed windowed splits.

Loads and normalises the annotated CONDA CSVs, produces the match-grouped
train/val/test split, builds each utterance's context window with the shared
formatter, and writes the splits to ``data/processed/n{N}/``. ``N`` and all
paths come from the config. Run::

    python scripts/prepare_data.py            # uses config/config.yaml
    python scripts/prepare_data.py --config other.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from toxmod.config import Config, load_config
from toxmod.data.loader import load_conda
from toxmod.data.splitter import split_by_match
from toxmod.data.windowing import ContextFormatter, Message

# Columns written to each processed split.
OUTPUT_COLUMNS = ["match_id", "seq", "speaker", "text", "label", "label_id"]


def build_windows(df: pd.DataFrame, formatter: ContextFormatter) -> pd.DataFrame:
    """Build one windowed example per utterance in ``df``.

    Groups by ``match_id`` and orders by ``seq`` so context is gathered only
    within a match and only from strictly-prior messages. The output ``text``
    column is the formatted window; label columns pass through unchanged.

    Args:
        df: Normalised utterances (canonical schema + ``label_id``).
        formatter: The shared context formatter (carries ``N``).

    Returns:
        A dataframe with :data:`OUTPUT_COLUMNS`, one row per input utterance.
    """
    rows: list[dict[str, object]] = []
    for _, match_df in df.groupby("match_id", sort=False):
        ordered = match_df.sort_values("seq", kind="stable").reset_index(drop=True)
        messages = [
            Message(int(r.match_id), int(r.seq), str(r.speaker), str(r.text))
            for r in ordered.itertuples(index=False)
        ]
        for i, (msg, label, label_id) in enumerate(
            zip(messages, ordered["label"], ordered["label_id"], strict=True)
        ):
            rows.append(
                {
                    "match_id": msg.match_id,
                    "seq": msg.seq,
                    "speaker": msg.speaker,
                    "text": formatter.build(messages, i),
                    "label": str(label),
                    "label_id": int(label_id),
                }
            )
    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


def prepare(config: Config) -> Path:
    """Run the full prepare-data pipeline and write windowed splits to disk.

    Returns:
        The output directory the splits were written to.
    """
    df = load_conda(config.paths.raw_dir)
    train, val, test = split_by_match(
        df,
        test_size=config.split.test_size,
        val_size=config.split.val_size,
        seed=config.split.seed,
    )

    formatter = ContextFormatter(
        n=config.window.n,
        separator=config.window.separator,
        speaker_format=config.window.speaker_format,
        normalize_speaker=config.window.normalize_speaker,
    )

    out_dir = config.paths.processed_for_n(config.window.n)
    out_dir.mkdir(parents=True, exist_ok=True)

    total_matches = df["match_id"].nunique()
    print(f"Loaded {len(df)} annotated utterances across {total_matches} matches.")
    print(f"Window size N={config.window.n}; writing to {out_dir}/")
    for name, split_df in (("train", train), ("val", val), ("test", test)):
        windowed = build_windows(split_df, formatter)
        path = out_dir / f"{name}.csv"
        windowed.to_csv(path, index=False)
        split_matches = split_df["match_id"].nunique()
        print(f"  {name}: {len(windowed)} rows, {split_matches} matches -> {path}")

    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to the YAML config (default: config/config.yaml).",
    )
    args = parser.parse_args()
    prepare(load_config(args.config))


if __name__ == "__main__":
    main()
