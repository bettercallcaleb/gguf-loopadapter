# Validation

The default release target is the pinned Qwen3.8-27B Q2_K checkpoint and the LoopedQwen v3.1 adapter. All tests use the original quantized base weights. LoopCD is disabled and MTP is removed.

## Reproduce the eight-question comparison

Build and fetch the pinned dependencies using the README. Then pack all depths:

```bash
for t in 2 3 4; do
  python pack.py --base models/Qwen3.8-27B-Q2_K.gguf \
    --adapter adapter/v3.1/ckpt_200.safetensors --out out --passes "$t"
done

python scripts/bench.py \
  --server vendor/llama.cpp/build/bin/llama-server \
  --base models/Qwen3.8-27B-Q2_K.gguf \
  --out out/regression
```

The eight prompts and exact expected values are in [examples/panel.json](../examples/panel.json). Four are previous Q2 failures that Q4 answered correctly; four are matched previous successes. This deliberately enriched panel tests error recovery and retention, not representative model accuracy. All arms use temperature zero, seed 17, a 2,048-token reasoning cap, and 4,096-token context. The completion limit includes 64 additional tokens for the answer. A timeout is an execution error, not evidence of a wrong answer. Compare individual answers in `results.jsonl`.

## Verify the conversion

```bash
git clone https://github.com/jasontitus/loopedqwen.git vendor/loopedqwen
git -C vendor/loopedqwen checkout 0cdb44dda2d229f41aeefcb2dd4335dcb603070b

python scripts/validate.py \
  --base models/Qwen3.8-27B-Q2_K.gguf \
  --adapter adapter/v3.1/ckpt_200.safetensors \
  --reference-source vendor/loopedqwen
```

This verifies the type, shape, and SHA-256 of every retained base tensor, the logical layer layout, workspace and mixer tensors, pass-dependent LoRA folding and GDN head reordering. It also compares the converted adapter parameters with the original PyTorch implementation. The LoRA tensors are rounded to BF16 and stored in FP16 for llama.cpp; this is not a claim of end-to-end bitwise parity with the upstream model runtime.

## Compare actual recurrent mixing

After stopping any server that uses the GPU:

```bash
for t in 2 3 4; do
  ./tests/trace.sh "$t"
  python scripts/trace_check.py --passes "$t" \
    --trace "out/trace-t$t" \
    --adapter adapter/v3.1/ckpt_200.safetensors \
    --reference-source vendor/loopedqwen
done
```

The trace uses the newly built llama.cpp library and captures hidden states for a three-token prefill followed by a single-token decode. Each recurrent mixer is compared with the corresponding original PyTorch component using the same actual incoming hidden state. This isolates workspace and mixer math from the base-model quantization and other backend implementation differences. Relative RMS and scaled maximum absolute error must both be below 0.001.
