#!/usr/bin/env bash
#
# Populate data/raw/ with the CONDA (Dota 2) dataset CSVs from upstream
# (https://github.com/usydnlp/CONDA); data/raw/ is gitignored and not
# redistributed here. Idempotent; run from anywhere.
#
set -euo pipefail

cd "$(dirname "$0")/.."  # repo root

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

git clone --depth 1 https://github.com/usydnlp/CONDA.git "$tmp/CONDA"
cp "$tmp/CONDA/data/"CONDA_*.csv data/raw/

ls -1 data/raw/*.csv
