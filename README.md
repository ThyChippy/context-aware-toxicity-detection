# Context-Aware Toxicity Detection in Multiplayer Game Chat

Chat moderation for multiplayer games that classifies each message together with
the messages that came before it, rather than on its own.

## Overview

Most toxicity detectors look at one message at a time. In game chat that throws
away useful information: a line like "nice job" can be friendly or sarcastic
depending on what came before it. This project detects toxic behaviour in Dota 2
lobby chat (the CONDA dataset) by classifying each message together with its
preceding messages, and measures whether that context actually improves
detection, particularly of implicit toxicity.

It is one system with two configurations, selected by the context window size `N`:

| Configuration | What the model sees | Role |
|---|---|---|
| Context-aware (`N > 0`) | the message plus the preceding `N` messages in its lobby | the system under test |
| Context-blind (`N = 0`) | the message only | the baseline |

Because the baseline is the same model run with `N = 0`, any difference in
results can be put down to the context alone.

All run settings live in `config/config.yaml`, so switching configuration is a
config edit, not a code change.

## Getting started

### Prerequisites

- Python 3.11
- git (used to fetch the dataset)

### Installation

```bash
git clone https://github.com/ThyChippy/context-aware-toxicity-detection.git
cd context-aware-toxicity-detection

python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

scripts/download_conda.sh
```

`download_conda.sh` clones the upstream CONDA repository, copies the dataset
CSVs into `data/raw/` (which is gitignored) and cleans up after itself. Running
it twice is harmless.

## Usage

Every step reads `config/config.yaml`, so set `window.n` and any other options
there first (see [Configuration](#configuration)). With the package installed
in editable mode the scripts run directly; otherwise prefix them with
`PYTHONPATH=src`.

### Quick start

```bash
# 1. Build the context windows for the configured N  -> data/processed/n{N}/
python scripts/prepare_data.py

# 2. Train DistilBERT (GPU recommended)              -> artifacts/n{N}/
python scripts/run_training.py

# 3. Evaluate on the held-out test set               -> outputs/metrics/n{N}/
python scripts/run_eval.py
```

If training on Colab, install everything except torch (Colab already ships a
CUDA build) and copy `artifacts/n{N}/` off the machine before the session ends.

### Other tasks

```bash
# Compare baseline vs context-aware. Run prepare/train/eval for both N=0
# and N=5 first.
python scripts/run_compare.py --baseline 0 --context 5

# Retrain over several seeds to see how much results move with seed alone.
python scripts/run_seeds.py --seeds 42,43,44,45,46
```

### Configuration

Everything lives in `config/config.yaml`:

| Key | Meaning |
|---|---|
| `window.n` | context size; `0` is the baseline, `>0` context-aware |
| `window.separator` | string placed between messages (maps to the tokenizer's `[SEP]`) |
| `window.speaker_format` | how a context message is rendered; `"{text}"` drops the speaker |
| `window.normalize_speaker` | replace player handles with `SELF`/`OTHER` |
| `split.{test_size,val_size,seed}` | match-grouped split fractions and seed |
| `model.{name,num_labels,max_length}` | backbone, number of classes, tokenisation length |
| `training.{learning_rate,batch_size,epochs,weight_decay,seed}` | fine-tuning hyperparameters |
| `paths.*` | data, artifact and metrics locations |

A serving artifact and the config must match: `artifacts/n{N}/` is a matched
pair with `window.*` and `model.*`, so train and serve with the same settings.

## Dataset

CONDA (Dota 2) has around 45K utterances across roughly 1.9K matches, labelled
at the utterance level with four classes: explicit toxic (E), implicit toxic
(I), action (A) and other (O). The official test split is unlabelled because it
powers a competition leaderboard, so the annotated train and validation data
are combined and re-split here into a new match-grouped train/val/test.

The classes are imbalanced (O 74%, E 13%, A 6%, I 6%), which is why training
uses a class-weighted loss and evaluation reports per-class metrics rather than
raw accuracy. The rare implicit class is the main target of the context
comparison. Messages are ordered within a match by `chatTime` (seconds, and
sometimes negative for pre-game chat); the windowing only ever gathers
strictly-prior messages as context.

## Development

```bash
pytest              # all tests
ruff check .        # lint
black --check .     # formatting
```

The windowing and splitter tests guard against data leakage (future messages or
cross-match contamination), and the formatter test checks that the live input
is identical to what training produces.

## License

Code is MIT licensed (declared in `pyproject.toml`). The CONDA dataset is
provided by the University of Sydney NLP Group for research use (Weld et al.,
ACL-IJCNLP 2021); it ships without an explicit license file, so cite the paper
when reporting results. The dataset is not redistributed in this repository;
`scripts/download_conda.sh` fetches it from upstream.
