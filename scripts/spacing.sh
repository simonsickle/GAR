#!/bin/bash
# Repeat only the question strings that changed with whitespace cleanup.
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON:-.venv/bin/python}"
root="${1:-.cache/runs}"
"$python_bin" -m scripts.spacing
"$python_bin" -u -m scripts.benchmark --data data/spacing --out "$root/spacing" \
    --limit 193 --methods rag gar blind
