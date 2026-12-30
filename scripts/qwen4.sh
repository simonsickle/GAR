#!/bin/bash
# Pinned standalone build for Apple Silicon. Never opens the API to the LAN.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .cache/llama .cache/models
repo=https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/3491e7cd686ae33d406931faf76db98fc6cb9c06
stem=Qwen4-35B-A3B-Q4_K_M
model=".cache/models/${stem}-00001-of-00003.gguf"

source scripts/llama.sh

case "${1:-serve}" in
    setup)
        setup_llama
        fetch_verified "$model" 3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c "$repo/${stem}-00001-of-00003.gguf"
        fetch_verified ".cache/models/${stem}-00002-of-00003.gguf" 5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634 "$repo/${stem}-00002-of-00003.gguf"
        fetch_verified ".cache/models/${stem}-00003-of-00003.gguf" 70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7 "$repo/${stem}-00003-of-00003.gguf"
        ;;
    serve)
        if [[ ! -x .cache/llama/llama-server || ! -f "$model" ]]; then
            echo "First run scripts/qwen4.sh setup (33 GB download)." >&2
            exit 1
        fi
        serve_llama "$model" "$stem"
        ;;
    *) echo 'Usage: scripts/qwen4.sh [setup|serve]' >&2; exit 1 ;;
esac
