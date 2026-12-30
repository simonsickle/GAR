#!/bin/bash
# Same fresh 750 questions, same k. No embedding server needed.
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON:-.venv/bin/python}"
root="${1:-.cache/runs}"
"$python_bin" -u -m scripts.intervention --out "$root/intervention"
for name in repeat links; do
    if [[ "$name" == links ]]; then
        "$python_bin" -u -m scripts.benchmark --data data/hotpot --out "$root/links" \
            --start 1500 --limit 750 --methods rag gar -k 5 --links
    else
        "$python_bin" -u -m scripts.benchmark --data data/hotpot --out "$root/repeat" \
            --start 1500 --limit 750 --methods rag gar -k 5
    fi
done
