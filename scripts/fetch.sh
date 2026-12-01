#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models adapter
hf download bartowski/Qwen3.8-27B-GGUF Qwen3.8-27B-Q2_K.gguf --revision 87410e7b9a5c21e6ca70c0c9cc5237de909fe621 --local-dir models
hf download sliderforthewin/Looped-Qwen3.8-27B v3.1/ckpt_200.safetensors v3.1/ckpt_200.json --revision 121768407da1c98dc883dc5b2390cfaa06d234a3 --local-dir adapter
sha256sum -c <<'SUMS'
e497fba78fcff90617cc98d19d951ac07ea6a5a08c17177fb92018206848d6ec  models/Qwen3.8-27B-Q2_K.gguf
01e3d0977358d94aa873de978c932cde40e03293b8e870198fc62dff068d61fb  adapter/v3.1/ckpt_200.json
f2f8e31f596384ce7ce04aba43aac76d0215a3db48dd9e9393b0cf42fd1ec1f6  adapter/v3.1/ckpt_200.safetensors
SUMS
