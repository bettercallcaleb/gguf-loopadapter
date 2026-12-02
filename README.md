# GGUF LoopAdapter

**Run LoopedQwen recurrent depth on your existing Qwen3.8-27B GGUF with llama.cpp.**

The original [LoopedQwen](https://github.com/jasontitus/loopedqwen) adapter adds computation at inference time instead of requiring a new base model. This project brings its v3.1 adapter to a patched CUDA llama.cpp runtime, retaining the original quantized weights and sharing them between recurrent passes.

## What works

Tested on a single RTX 4090 with Qwen3.8-27B Q2_K and LoopedQwen v3.1 (T=2, 3 and 4). The default is T=2. The full CUDA build and the actual recurrent-mixer reference checks pass.

| | Duplicated core | Shared core |
|---|---:|---:|
| CUDA model-weight buffer | 11,703.12 MiB | 9,649.36 MiB |
| Total GPU allocation at 69,632 context | 18,102 MiB | 16,048 MiB |
| Decode speed, one example | 52.50 tok/s | 52.48 tok/s |
| Generated tokens | 934 | 934 |
| Answer | if09 | if09 |

In the initial sharing equivalence test, the generated messages were identical. For the first eight generated tokens, token IDs and log probabilities also matched exactly, both with the LoRA enabled and with its scale set to zero. The shared implementation aliases 212 tensors rather than copying them.

On the included IPv4 longest-prefix-match example, the original Q2_K answered `if06` with a 65,536-token reasoning budget, while the looped model answered the correct `if09`. This is one selected example, not an accuracy benchmark.

## Does it help?

Eight fixed questions: four previous Q2 failures and four matched previous successes, all at a 2,048-token reasoning budget and 4,096 context.

| Core passes | Correct | Recovered misses | Retained hits | Median decode tok/s |
|---|---:|---:|---:|---:|
| T=1 | 4/8 | 0/4 | 4/4 | 68.74 |
| T=2 | 7/8 | 3/4 | 4/4 | 51.94 |
| T=3 | 6/8 | 2/4 | 4/4 | 42.89 |
| T=4 | 6/8 | 2/4 | 4/4 | 36.26 |

T=2 recovered three of the four misses without losing any original successes. More passes were not better on this panel. This is a small, selected regression panel, not a general accuracy claim. [Prompts](examples/panel.json) and [all results](examples/results.json) are included.

The converter verified all 851 retained base tensors byte-for-byte at each depth. Across T=2/3/4, 192 actual CUDA prefill/decode mixer outputs were checked against the original PyTorch adapter math; maximum relative RMS error was 4.2e-8.

## Download the ready-to-run model

[Looped-Qwen3.8-27B-Q2_K-GGUF on Hugging Face](https://huggingface.co/ramgpt/Looped-Qwen3.8-27B-Q2_K-GGUF) provides the validated T=2 model and adapter, integrity checks, and a shorter setup path without PyTorch or local conversion. The patched runtime is still required.

## Quick start

Requirements: Linux, NVIDIA GPU with sufficient VRAM (24 GB tested), CUDA toolkit, CMake, C++ compiler, Git and Python 3.10–3.13. Allow roughly 25 GB for the downloaded and converted model files, plus build dependencies. The adapter conversion runs on CPU.

```bash
git clone https://github.com/bettercallcaleb/gguf-loopadapter.git
cd gguf-loopadapter
python3 -m venv .venv
source .venv/bin/activate
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
CUDA_ARCH=89 ./scripts/build.sh
pip install ./vendor/llama.cpp/gguf-py
./scripts/fetch.sh
python pack.py --base models/Qwen3.8-27B-Q2_K.gguf --adapter adapter/v3.1/ckpt_200.safetensors --out out --passes 2
CUDA_VISIBLE_DEVICES=0 ./scripts/serve.sh
```

Use the CUDA architecture appropriate to your GPU (89 is Ada/RTX 4090). The server binds to localhost on port 8080.

In another terminal:

```bash
python scripts/check.py
```

Expected: `"answer": "if09"`, `"correct": true`. The script prints token count, elapsed time and decode rate. For less VRAM, use `CONTEXT=16384 BUDGET=8192 ./scripts/serve.sh` and `python scripts/check.py --budget 8192`; the reference result above uses the default large budget.

Already have the exact base GGUF and adapter? Skip `fetch.sh` and pass their paths to `pack.py`. Keep the matching checkpoint JSON next to the safetensors file (or pass `--adapter-config`). Downloading model weights is not part of the build.

For the full paired regression and adapter verification, see [Validation](docs/validation.md).

## How it works

```text
Layers 0–23  →  Core 24–39  →  Workspace entry
                                  ↓
                     Core 24–39 again
                  shared quantized weights
                  independent KV/GDN state
                  cross-pass mixers + LoRA
                                  ↓
                        Coda 40–63 + LoRA
```

The converter creates an expanded **logical** layer layout, adds the learned workspace/mixer tensors, folds the adapter's pass-dependent LoRA coefficients, and applies the Gated DeltaNet head permutation required by GGUF. The runtime creates named tensor views for the repeated core so the underlying quantized storage is shared. Each logical layer keeps its own attention/recurrent state and adapter lookup.

No base-weight dequantization or requantization is required. The converted GGUF contains one copy of the base tensors. It requires the patched runtime and is not compatible with stock llama.cpp.

## Reproducibility and scope

- Base: [bartowski/Qwen3.8-27B-GGUF](https://huggingface.co/bartowski/Qwen3.8-27B-GGUF), revision `87410e7b9a5c21e6ca70c0c9cc5237de909fe621`.
- Adapter: [sliderforthewin/Looped-Qwen3.8-27B](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B), v3.1 checkpoint 200, revision `121768407da1c98dc883dc5b2390cfaa06d234a3`.
- Runtime: [llama.cpp](https://github.com/ggml-org/llama.cpp/commit/5f4d222898ddb12cf581edf1b7e841d80e0b2e17), pinned commit plus the patch in this repository.
- Reference: `pack.py --duplicate-weights` makes the non-sharing variant for comparison; choose a separate output directory.
- T=2/3/4 on single-GPU CUDA with the pinned Q2_K checkpoint are validated. T=2 is recommended. LoopCD, MTP, split/Hadamard-folded models, multi-GPU, and CPU-only execution are not validated or supported by this release. Full numerical parity with the original LoopedQwen runtime has not been established. A clean CUDA build of the pinned source with the published build script completed successfully.

## Credits

Recurrent adapter architecture and checkpoint: [Jason Titus / LoopedQwen](https://github.com/jasontitus/loopedqwen). GGUF and inference engine: [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp). Base quantization: bartowski. This is an independent integration, not an official llama.cpp feature or a claim to have invented recurrent depth.

MIT; upstream license notices are included. The GitHub repository contains code only; the separate Hugging Face distribution includes the model and adapter under their respective licenses.
