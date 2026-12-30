#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON:-.venv/bin/python}"
root="${1:-.cache/runs}"
for dataset in hotpot squad; do
    count=1500
    if [[ "$dataset" == squad ]]; then count=500; fi
    "$python_bin" -u -m scripts.benchmark --data "data/$dataset" --out "$root/$dataset" \
        --limit "$count" --methods rag gar iterative blind wide
done
