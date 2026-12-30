#!/bin/bash
# Same questions as the 750-question replication and primary 500-question SQuAD run.
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON:-.venv/bin/python}"
root="${1:-.cache/runs}"
"$python_bin" - <<'PY'
from gar.model import LocalModel
from scripts.ask import SMALL
import os

if LocalModel(os.environ.get("GAR_URL", "http://127.0.0.1:8080/v1")).model != SMALL:
    raise SystemExit("Start scripts/small.sh serve for this comparison.")
PY
"$python_bin" -u -m scripts.benchmark --data data/hotpot --out "$root/small" \
    --start 1500 --limit 750 --methods rag gar iterative blind wide
"$python_bin" -u -m scripts.benchmark --data data/squad --out "$root/small_squad" \
    --limit 500 --methods rag gar iterative blind wide
