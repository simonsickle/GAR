#!/bin/bash
# Two budgets on the same fresh HotpotQA slice. Start both local servers first.
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON:-.venv/bin/python}"
root="${1:-.cache/runs}"
for k in 5 10; do
    "$python_bin" -u -m scripts.benchmark --data data/hotpot --out "$root/hybrid$k" \
        --start 1500 --limit 750 --methods rag gar -k "$k" \
        --embed-url "${EMBED_URL:-http://127.0.0.1:8081/v1}" --vectors .cache/vectors
done
