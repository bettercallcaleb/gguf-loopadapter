#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
REV=5f4d222898ddb12cf581edf1b7e841d80e0b2e17
SRC="${LLAMA_SOURCE:-$PWD/vendor/llama.cpp}"
if [[ ! -d "$SRC/.git" ]]; then
  mkdir -p "$SRC"
  git -C "$SRC" init
  git -C "$SRC" remote add origin https://github.com/ggml-org/llama.cpp.git
  git -C "$SRC" fetch --depth 1 origin "$REV"
  git -C "$SRC" checkout --detach FETCH_HEAD
fi
[[ "$(git -C "$SRC" rev-parse HEAD)" == "$REV" ]] || { echo "Unexpected llama.cpp revision" >&2; exit 1; }
PATCH="$PWD/patches/looped-qwen35.patch"
if git -C "$SRC" apply --check "$PATCH"; then
  git -C "$SRC" apply "$PATCH"
else
  git -C "$SRC" apply --reverse --check "$PATCH" || exit 1
fi
cmake -S "$SRC" -B "$SRC/build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=ON ${CUDA_ARCH:+-DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH"}
cmake --build "$SRC/build" --target llama-server -j "${JOBS:-$(nproc)}"
echo "$SRC/build/bin/llama-server"
