# Shared by the local, pinned Mac launchers. Source from the project root.
fetch_verified() {
    local dest="$1" hash="$2" url="$3"
    if [[ ! -f "$dest" ]]; then
        curl -fL --retry 4 -C - "$url" -o "$dest.part"
        printf '%s  %s\n' "$hash" "$dest.part" | shasum -a 256 -c -
        mv "$dest.part" "$dest"
    else
        printf '%s  %s\n' "$hash" "$dest" | shasum -a 256 -c -
    fi
}

setup_llama() {
    if [[ "$(uname -sm)" != "Darwin arm64" ]]; then
        echo "This installer is for Apple Silicon. See README for other platforms." >&2
        exit 1
    fi
    fetch_verified .cache/llama.tar.gz cd053a6d0989273f9527c96f09f9de423dabf3940d7a9f6f1572f6f0f812c192 \
        https://github.com/ggml-org/llama.cpp/releases/download/b13810/llama-b13810-bin-macos-arm64.tar.gz
    # Don't overwrite the mapped binary when adding a second model.
    if [[ ! -x .cache/llama/llama-server ]] || ! .cache/llama/llama-server --version 2>&1 | grep -q 'build 13810, commit 2bbde6cd1'; then
        tar -xzf .cache/llama.tar.gz -C .cache/llama --strip-components=1
    fi
}

serve_llama() {
    exec .cache/llama/llama-server --model "$1" --alias "$2" \
        --host 127.0.0.1 --port "${GAR_PORT:-8080}" --ctx-size 16384 --parallel 1 \
        --reasoning off --no-cache-prompt --no-ui --cors-origins localhost --offline
}
