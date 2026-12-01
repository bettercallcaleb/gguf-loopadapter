#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
T="${PASSES:-2}"
exec "${LLAMA_SERVER:-$PWD/vendor/llama.cpp/build/bin/llama-server}" -m "out/loop-t$T.gguf" --lora "out/loop-t$T-lora.gguf" --host 127.0.0.1 --port "${PORT:-8080}" -c "${CONTEXT:-69632}" -np 1 -ngl 999 -t 8 --seed 17 --jinja --reasoning on --reasoning-format deepseek --reasoning-budget "${BUDGET:-65536}" --no-webui "$@"
