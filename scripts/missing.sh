#!/bin/bash
# Run the full pipeline on the shared corpus with the selected paragraphs removed.
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON:-.venv/bin/python}"
root="${1:-.cache/runs}"
"$python_bin" -m scripts.withheld
"$python_bin" -u -m scripts.benchmark --data data/withheld --out "$root/withheld" \
    --limit 229 --methods rag gar iterative blind wide
"$python_bin" -m scripts.withheld --compare "$root"
