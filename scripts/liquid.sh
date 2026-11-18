#!/usr/bin/env bash
# Set up and serve Liquid AI LFM2.5 models locally for kyo-lambda-rlm.
#
#   scripts/liquid.sh setup            download a pinned llama.cpp build (macOS arm64) if no llama-server is on PATH
#   scripts/liquid.sh serve [MODEL]    serve MODEL (default lfm2.5-1.2b) on $LIQUID_PORT (default 8080), OpenAI-compatible at /v1
#   scripts/liquid.sh status           show what the running server has loaded
#
# MODEL is lfm2.5-1.2b (LFM2.5-1.2B-Instruct) | lfm2.5-8b-a1b, or any Hugging Face "repo[:quant]" spec.
# Known limitation: λ-RLM's structured (tool-call) leaves do not complete on these models via llama-server; see Liquid.scala.
# Weights are fetched by llama-server from Hugging Face on first serve and cached in ~/Library/Caches/llama.cpp.
#
# Then run the demo against it:   RLM_PROVIDER=liquid sbt -java-home <JDK 25> "runMain rlmdemo.Demo"
set -euo pipefail

LLAMA_BUILD="b12084"
LLAMA_ASSET="llama-${LLAMA_BUILD}-bin-macos-arm64.tar.gz"
LLAMA_SHA256="a612717aeb41b41c2e231ec8d5715262cadfede5df67db2653e2df64032427a8"
LLAMA_URL="https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_BUILD}/${LLAMA_ASSET}"
LLAMA_HOME="${LLAMA_HOME:-$HOME/.cache/kyo-lambda-rlm/llama.cpp/${LLAMA_BUILD}}"

PORT="${LIQUID_PORT:-8080}"
CTX="${LIQUID_CTX:-32768}"

die() { echo "liquid.sh: $*" >&2; exit 1; }

llama_server() {
    if command -v llama-server >/dev/null 2>&1; then command -v llama-server; return; fi
    local bin
    bin="$(find "$LLAMA_HOME" -name llama-server -type f -perm -u+x 2>/dev/null | head -1)"
    [ -n "$bin" ] && echo "$bin"
}

hf_spec() {
    case "$1" in
        lfm2.5-1.2b)   echo "LiquidAI/LFM2.5-1.2B-Instruct-GGUF:Q4_K_M" ;;
        lfm2.5-8b-a1b) echo "LiquidAI/LFM2.5-8B-A1B-GGUF:Q4_K_M" ;;
        */*)           echo "$1" ;;
        *)           die "unknown model '$1' (expected lfm2.5-1.2b, lfm2.5-8b-a1b or a Hugging Face repo[:quant])" ;;
    esac
}

setup() {
    local existing
    existing="$(llama_server || true)"
    if [ -n "$existing" ]; then echo "llama-server: $existing"; return; fi
    [ "$(uname -s)/$(uname -m)" = "Darwin/arm64" ] ||
        die "the pinned build is macOS arm64 only; install llama.cpp yourself (https://github.com/ggml-org/llama.cpp) so llama-server is on PATH"
    mkdir -p "$LLAMA_HOME"
    local tarball="$LLAMA_HOME/$LLAMA_ASSET"
    echo "downloading llama.cpp $LLAMA_BUILD ..."
    curl -fL --progress-bar -o "$tarball" "$LLAMA_URL"
    echo "$LLAMA_SHA256  $tarball" | shasum -a 256 -c - >/dev/null || { rm -f "$tarball"; die "checksum mismatch for $LLAMA_ASSET"; }
    tar -xzf "$tarball" -C "$LLAMA_HOME"
    rm -f "$tarball"
    existing="$(llama_server || true)"
    [ -n "$existing" ] || die "llama-server not found after unpacking into $LLAMA_HOME"
    echo "llama-server: $existing"
}

serve() {
    local server spec
    server="$(llama_server || true)"
    [ -n "$server" ] || die "no llama-server; run: scripts/liquid.sh setup"
    spec="$(hf_spec "${1:-lfm2.5-1.2b}")"
    echo "serving $spec on http://127.0.0.1:$PORT/v1 (ctx $CTX)"
    # --jinja: use the model's own chat template. kyo-ai's structured output is a forced tool call, and LFM2.5's embedded template is
    # the one llama.cpp's LFM2.5 tool parser recognises (the original LFM2 GGUFs embed a bare ChatML template with no tools).
    exec "$server" -hf "$spec" --jinja -c "$CTX" --host 127.0.0.1 --port "$PORT"
}

status() {
    curl -fsS "http://127.0.0.1:$PORT/v1/models" || die "no server on port $PORT"
    echo
}

case "${1:-}" in
    setup)  setup ;;
    serve)  shift; serve "${1:-}" ;;
    status) status ;;
    *)      sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
