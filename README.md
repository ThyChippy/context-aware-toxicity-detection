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

## License

Code is MIT licensed (declared in `pyproject.toml`). The CONDA dataset is
provided by the University of Sydney NLP Group for research use (Weld et al.,
ACL-IJCNLP 2021); it ships without an explicit license file, so cite the paper
when reporting results. The dataset is not redistributed in this repository;
`scripts/download_conda.sh` fetches it from upstream.
