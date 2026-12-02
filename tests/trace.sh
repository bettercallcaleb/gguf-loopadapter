#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
T="${1:-2}"
SRC="${LLAMA_SOURCE:-$PWD/vendor/llama.cpp}"
mkdir -p out
c++ -std=c++17 -O2 -Wno-deprecated-declarations -I"$SRC/include" -I"$SRC/ggml/include" tests/trace.cpp -L"$SRC/build/bin" -Wl,-rpath,"$SRC/build/bin" -lllama -lggml -lggml-base -o out/trace
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" out/trace "out/loop-t$T.gguf" "out/loop-t$T-lora.gguf" "out/trace-t$T"
