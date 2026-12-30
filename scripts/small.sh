#!/bin/bash
# Compact 3.03 GB option for Apple Silicon. Can be installed on its own.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/llama.sh
repo=https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF/resolve/8d43d974efc48399cb58957ad49c8b26bf5a109c
stem=Qwen3.5-4B-Q4_K_M
model=".cache/models/${stem}.gguf"
hash=217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14
case "${1:-serve}" in
    setup)
        mkdir -p .cache/llama .cache/models
        setup_llama
        fetch_verified "$model" "$hash" "$repo/${stem}.gguf"
        ;;
    serve)
        if [[ ! -x .cache/llama/llama-server || ! -f "$model" ]]; then
            echo "First run scripts/small.sh setup (3 GB download)." >&2
            exit 1
        fi
        serve_llama "$model" "$stem"
        ;;
    *) echo 'Usage: scripts/small.sh [setup|serve]' >&2; exit 1 ;;
esac
