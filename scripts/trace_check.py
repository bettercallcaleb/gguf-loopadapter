import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

p = argparse.ArgumentParser(
    description="Compare actual GGML hidden-state mixing against the original PyTorch reference"
)
p.add_argument("--reference-source", type=Path, required=True)
p.add_argument("--adapter", type=Path, required=True)
p.add_argument("--trace", type=Path, required=True)
p.add_argument("--passes", type=int, choices=(2, 3, 4), required=True)
a = p.parse_args()
torch.set_num_threads(2)
path = a.reference_source / "vllm_looped_qwen38/vllm_looped_qwen38"
pkg = types.ModuleType("_looped_reference")
pkg.__path__ = [str(path)]
sys.modules[pkg.__name__] = pkg
for module in ("loop_guards", "layers"):
    name = f"{pkg.__name__}.{module}"
    spec = importlib.util.spec_from_file_location(name, path / f"{module}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
ref = mod
ckpt = load_file(str(a.adapter))
errors = []
for step in (0, 1):

    def read(name):
        return torch.from_numpy(
            np.fromfile(a.trace / f"{step}-{name}.bin", dtype=np.float32).reshape(
                -1, 5120
            )
        )

    anchor = read("l_out-23")
    for pi in range(a.passes - 1):
        ri = a.passes - 2 - pi
        start = 40 + pi * 16
        prev = read(f"l_out-{start - 1}")
        entry = ref.PreFoldedWorkspaceEntry(5120, 128)
        entry.load_from_ckpt(ckpt, p_idx=pi, rem_idx=ri, per_pass=True, max_slot=2)
        x = entry(anchor, prev)
        for j in range(16):
            mixer = ref.PreFoldedCrossPassMixer(5120, 128)
            mixer.load_from_ckpt(
                ckpt, step_idx=j, p_idx=pi, rem_idx=ri, per_pass=True, max_slot=2
            )
            expected = mixer(x, prev)
            actual = read(f"loop_mixed-{start + j}")
            diff = actual - expected
            scale = expected.square().mean().sqrt().clamp_min(1e-9)
            rel = float(diff.square().mean().sqrt() / scale)
            peak = float(diff.abs().max() / expected.abs().max().clamp_min(1e-9))
            if not (rel < 1e-3 and peak < 1e-3):
                raise AssertionError(
                    f"step {step}, layer {start + j}: relative RMS {rel}, peak {peak}"
                )
            errors.append((rel, peak))
            x = read(f"l_out-{start + j}")
print(
    json.dumps(
        {
            "passes": a.passes,
            "prefill_and_decode_mixer_checks": len(errors),
            "max_relative_rms": max(x[0] for x in errors),
            "max_scaled_absolute": max(x[1] for x in errors),
        },
        indent=2,
    )
)
