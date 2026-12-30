#!/bin/bash
# Optional local embedding server for the separate hybrid comparison.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/llama.sh
name=Qwen3-Embedding-0.6B-Q8_0.gguf
url=https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF/resolve/370f27d7550e0def9b39c1f16d3fbaa13aa67728
file=".cache/models/$name"
hash=06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439
case "${1:-serve}" in
    setup)
        mkdir -p .cache/llama .cache/models
        setup_llama
        fetch_verified "$file" "$hash" "$url/$name"
        ;;
    serve)
        exec .cache/llama/llama-server --model "$file" --alias Qwen3-Embedding-0.6B-Q8_0 \
            --host 127.0.0.1 --port "${EMBED_PORT:-8081}" --embedding --pooling last \
            --batch-size 8192 --ubatch-size 8192 --ctx-size 8192 --parallel 1 \
            --no-ui --cors-origins localhost --offline
        ;;
    *) echo 'Usage: scripts/embedding.sh [setup|serve]' >&2; exit 1 ;;
esac
