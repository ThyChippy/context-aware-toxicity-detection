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

The main parts:

- a fine-tuned DistilBERT classifier over four classes: explicit toxic (E),
  implicit toxic (I), action (A) and other (O);
- a match-grouped train/val/test split, so no match appears in more than one
  split;
- one shared formatter used by both training and serving, so the live model
  sees exactly the input format it was trained on;
- a FastAPI service that keeps an independent rolling context per lobby;
- evaluation tooling: per-class metrics, an explicit/implicit breakdown,
  McNemar's test and a multi-seed variance sweep.

All run settings live in `config/config.yaml`, so switching configuration is a
config edit, not a code change.

## Example

The live endpoint classifies each message in its lobby's running context:

```text
POST /moderate   (lobby "match-42", N=5 context)

[alice]  gg wp all                          -> O
[bob]    nice ward placement                -> O
[carol]  you are actual garbage uninstall   -> E
[alice]  report carol                       -> A
```

There is also a small Streamlit UI (`ui/app.py`) that wraps this: type messages
into a mock lobby and watch them get flagged. Run it with `docker compose up`
(API and UI together) or `streamlit run ui/app.py` against a running API (see
[Demo UI](#demo-ui)).

## Getting started

### Prerequisites

- Python 3.11
- git (used to fetch the dataset)
- Around 2 GB of free disk for a local install, or about 3 GB to build the
  Docker image (see [Storage footprint](#storage-footprint))
- A GPU for training; a free Google Colab T4 is what I used. The API itself
  runs fine on CPU (roughly 30-70 ms per message).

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

### Storage footprint

| Component | Size | Notes |
|---|---|---|
| Installed dependencies (`.venv`) | ~1.2 GB | torch, transformers and the scientific stack |
| Trained model (`artifacts/n{N}/`) | ~256 MB | portable `.safetensors` weights |
| Dataset (`data/`) | ~15 MB | fetched from upstream |
| Hugging Face cache (training only) | ~260 MB | the base DistilBERT, downloaded on first train |
| Local install total | ~1.5-2 GB | dependencies + model + data (+ HF cache if training) |
| Docker image | ~2.65 GB | dependencies + model baked in |

The model artifact is the same ~256 MB on any machine; only the dependency
stack varies a little between operating systems.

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

# 4. Serve the trained model
uvicorn toxmod.service.api:get_app --factory --port 8000
```

If training on Colab, install everything except torch (Colab already ships a
CUDA build) and copy `artifacts/n{N}/` off the machine before the session ends.

### Calling the API

A request is a message plus its lobby and sender; the response is the predicted
label, the per-class scores and the server-side latency:

```bash
curl -X POST localhost:8000/moderate -H 'Content-Type: application/json' \
  -d '{"lobby_id": "match-42", "speaker": "alice", "message": "you are trash"}'
# -> {"label": "E", "label_id": 1, "scores": {"O": .01, "E": .96, "I": .02, "A": .01}, "latency_ms": 41.2}
```

The server keeps an independent rolling buffer of the last `N` messages per
lobby. It rebuilds the context window with the shared formatter, classifies the
message, then appends it so it becomes context for the next call. Interactive
docs are at `http://localhost:8000/docs`.

### Other tasks

```bash
# Compare baseline vs context-aware. Run prepare/train/eval for both N=0
# and N=5 first.
python scripts/run_compare.py --baseline 0 --context 5

# Retrain over several seeds to see how much results move with seed alone.
python scripts/run_seeds.py --seeds 42,43,44,45,46
```

### Run with Docker

The Dockerfile packages the API and the trained model into one CPU-only image,
so no GPU or Python setup is needed to serve. A trained artifact must exist at
`artifacts/n{N}/` first (see Quick start); it is copied into the image.

```bash
docker build -t toxmod .
docker run -p 8000:8000 toxmod
```

The container serves straight away, with no training or dataset download. At
startup the API checks that the baked-in artifact matches the baked-in config
and refuses to start otherwise.

### Demo UI

The Streamlit UI (`ui/app.py`) is a mock lobby: type messages and watch each
one get flagged in its running context. It does no detection itself; it only
calls the API. Two ways to run it:

```bash
# API and UI together: UI on :8501, API on :8000
docker compose up

# Or against an API that is already running
TOXMOD_API_URL=http://localhost:8000 streamlit run ui/app.py
```

The sidebar's "Run scripted context demo" button plays a short conversation
whose final line is harmless on its own but toxic given the build-up, which is
the easiest way to see context change a verdict.

### WebSocket streaming

Besides `POST /moderate`, the API exposes `WS /ws/{lobby_id}`: send
`{"speaker": ..., "message": ...}` frames and receive one verdict per message.
It shares the same per-lobby context and formatter as the REST endpoint.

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

### Repository layout

```text
config/config.yaml      all run settings
data/{raw,processed}/   CONDA CSVs / windowed splits (gitignored)
src/toxmod/
  data/    loader, splitter, windowing (the shared formatter)
  model/   dataset (tokenisation), train, predict
  eval/    metrics, evaluate, compare, mcnemar, seeds
  service/ api (FastAPI), buffers (per-lobby state), schemas
scripts/   download_conda.sh, prepare_data, run_training, run_eval, run_compare, run_seeds
tests/     unit tests (leakage guards, formatting, metrics, API)
artifacts/, outputs/    saved models / metrics (gitignored)
```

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

## Status

The data pipeline, training, evaluation (significance testing and seed
variance), the serving API (REST and WebSocket), Docker packaging and the
Streamlit demo are implemented and tested. Still to come:

- results from a full multi-seed training run (per-class P/R/F1, macro-F1,
  explicit vs implicit, McNemar, latency);
- possible extensions: a RoBERTa backbone, and generalisation to the
  Conversations Gone Awry corpus.

## License

Code is MIT licensed (declared in `pyproject.toml`). The CONDA dataset is
provided by the University of Sydney NLP Group for research use (Weld et al.,
ACL-IJCNLP 2021); it ships without an explicit license file, so cite the paper
when reporting results. The dataset is not redistributed in this repository;
`scripts/download_conda.sh` fetches it from upstream.
