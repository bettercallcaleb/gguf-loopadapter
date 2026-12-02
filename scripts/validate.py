import argparse
import hashlib
import importlib.util
import json
import re
import sys
import types
from pathlib import Path

import numpy as np
import torch
from gguf import GGUFReader
from safetensors.torch import load_file

p = argparse.ArgumentParser(
    description="Verify raw GGUF weights and adapter conversion"
)
p.add_argument("--base", type=Path, required=True)
p.add_argument("--adapter", type=Path, required=True)
p.add_argument("--models", type=Path, default=Path("out"))
p.add_argument("--passes", type=int, nargs="+", default=[2, 3, 4])
p.add_argument(
    "--reference-source",
    type=Path,
    help="Optional pinned LoopedQwen checkout for direct reference adapter comparison",
)
a = p.parse_args()
torch.set_num_threads(2)
base = GGUFReader(str(a.base))
ckpt = load_file(str(a.adapter))
ref = None
if a.reference_source:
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


def field(r, k):
    return r.fields[k].contents()


def digest(t):
    return hashlib.sha256(memoryview(np.ascontiguousarray(t.data)).cast("B")).digest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


original = {t.name: t for t in base.tensors}
base_hashes = {k: digest(t) for k, t in original.items() if not k.startswith("blk.64.")}
mapping = {
    "linear_attn.in_proj_a": "ssm_alpha",
    "linear_attn.in_proj_b": "ssm_beta",
    "linear_attn.in_proj_qkv": "attn_qkv",
    "linear_attn.out_proj": "ssm_out",
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
}


def perm(d):
    return torch.tensor(
        [g * 3 * d + v * d + c for v in range(3) for g in range(16) for c in range(d)]
    )


def stored(t):
    return torch.from_numpy(np.array(t.data, copy=True)).float()


def check_eq(t, x, label):
    require(torch.equal(stored(t), x.float()), label)


for T in a.passes:
    r = GGUFReader(str(a.models / f"loop-t{T}.gguf"))
    l = GGUFReader(str(a.models / f"loop-t{T}-lora.gguf"))
    tensors = {t.name: t for t in r.tensors}
    loras = {t.name: t for t in l.tensors}
    offset = 16 * (T - 1)
    require(field(r, "qwen35.block_count") == 64 + offset, "logical layer count")
    require(field(r, "qwen35.nextn_predict_layers") == 0, "MTP not removed")
    require(field(r, "ramgpt.loop.shared") is True, "expected shared layout")
    require(field(r, "ramgpt.loop.passes") == T, "pass metadata")
    for name, h in base_hashes.items():
        m = re.match(r"blk\.(\d+)\.(.+)", name)
        dest = f"blk.{int(m[1]) + offset}.{m[2]}" if m and int(m[1]) >= 40 else name
        require(dest in tensors, f"missing {dest}")
        orig = original[name]
        out = tensors[dest]
        require(
            orig.tensor_type == out.tensor_type
            and np.array_equal(orig.shape, out.shape)
            and digest(out) == h,
            f"changed raw weight: {name}",
        )
    for name in tensors:
        m = re.match(r"blk\.(\d+)\.(.+)", name)
        if m and 40 <= int(m[1]) < 40 + offset:
            require(".loop_" in name, f"duplicated core weight: {name}")
    checked = set()

    def verify_loras(prefix, layer, pass_index=None, remaining=None):
        for key in ckpt:
            if not key.startswith(prefix + ".") or not key.endswith(".lora_a"):
                continue
            stem = key[:-7]
            target = stem[len(prefix) + 1 :]
            A = ckpt[key].float()
            B = ckpt[stem + ".lora_b"].float()
            gain = torch.ones(16)
            if pass_index is not None:
                gain = (
                    1
                    + ckpt[stem + ".pass_delta"][pass_index].float()
                    + ckpt[stem + ".rem_delta"][remaining].float()
                )
            B = B * (2 * gain)[None, :]
            if ref:
                aa, bb = ref.fold_lora_pair(
                    ckpt,
                    stem,
                    lora_alpha=32.0,
                    p_idx=pass_index,
                    rem_idx=remaining,
                    per_pass=pass_index is not None,
                    dtype=torch.bfloat16,
                    max_slot=2,
                )
                require(
                    torch.equal(A.bfloat16(), aa.T) and torch.equal(B.bfloat16(), bb.T),
                    f"reference folding mismatch: {stem}",
                )
            if target == "linear_attn.in_proj_qkv":
                B = torch.cat([B[:4096], B[4096:][perm(128)]])
            elif target in ("linear_attn.in_proj_a", "linear_attn.in_proj_b"):
                B = B[perm(1)]
            elif target == "linear_attn.out_proj":
                A = A[:, perm(128)]
            name = f"blk.{layer}.{mapping[target]}.weight"
            for suffix, value in [(".lora_a", A), (".lora_b", B)]:
                key = name + suffix
                check_eq(loras[key], value.bfloat16().half(), key)
                checked.add(key)

    for pass_index in range(T - 1):
        remaining = T - 2 - pass_index
        start = 40 + pass_index * 16
        pre = "workspace_entry."

        def val(k):
            return ckpt[pre + k].float()

        def get(i, k, mat=False):
            return tensors[
                f"blk.{i}.ffn_norm" + ("_ada_down" if mat else "") + ".loop_" + k
            ]

        for k in ("norm_a", "norm_s"):
            check_eq(get(start, k), val(k + ".weight"), k)
        for k in ("entry_a", "entry_b"):
            check_eq(get(start, k, True), val(k), k)
        check_eq(
            get(start, "gs"),
            torch.tanh(
                val("g_state_base")
                + val("g_state_pass")[pass_index]
                + val("g_state_rem")[remaining]
            ),
            "entry state gate",
        )
        check_eq(
            get(start, "gm"),
            val("g_mix_base")
            + val("g_mix_pass")[pass_index]
            + val("g_mix_rem")[remaining],
            "entry mix gate",
        )
        if ref:
            entry = ref.PreFoldedWorkspaceEntry(5120, 128)
            stage = entry.stage_from_ckpt(
                ckpt, p_idx=pass_index, rem_idx=remaining, per_pass=True, max_slot=2
            )
            for k, raw, mat, transpose in [
                ("norm_s.weight", "norm_s", False, False),
                ("norm_a.weight", "norm_a", False, False),
                ("entry_a_t", "entry_a", True, True),
                ("entry_b_t", "entry_b", True, True),
                ("gs_eff", "gs", False, False),
                ("gm_eff", "gm", False, False),
            ]:
                check_eq(
                    get(start, raw, mat),
                    stage[k].T if transpose else stage[k],
                    f"reference entry {k}",
                )
        for j in range(16):
            pre = f"core_steps.{j}.mixer."
            i = start + j
            check_eq(get(i, "norm"), val("norm.weight"), "mixer norm")
            check_eq(get(i, "ma", True), val("mix_a"), "mixer A")
            check_eq(get(i, "mb", True), val("mix_b"), "mixer B")
            check_eq(
                get(i, "gamma"),
                val("gamma")
                + val("gamma_pass")[pass_index]
                + val("gamma_rem")[remaining],
                "mixer gamma",
            )
            check_eq(
                get(i, "dk"),
                val("delta_kappa")
                + val("dkappa_pass")[pass_index]
                + val("dkappa_rem")[remaining],
                "mixer delta",
            )
            if ref:
                mixer = ref.PreFoldedCrossPassMixer(5120, 128)
                stage = mixer.stage_from_ckpt(
                    ckpt,
                    step_idx=j,
                    p_idx=pass_index,
                    rem_idx=remaining,
                    per_pass=True,
                    max_slot=2,
                )
                for k, raw, mat, transpose in [
                    ("norm.weight", "norm", False, False),
                    ("mix_a_t", "ma", True, True),
                    ("mix_b_t", "mb", True, True),
                    ("g_eff", "gamma", False, False),
                    ("dk_eff", "dk", False, False),
                ]:
                    check_eq(
                        get(i, raw, mat),
                        stage[k].T if transpose else stage[k],
                        f"reference mixer {k}",
                    )
            verify_loras(f"core_steps.{j}.layer", i, pass_index, remaining)
    for j in range(12):
        verify_loras(f"coda.{j}", 40 + offset + j)
    require(checked == set(loras), "unverified LoRA tensor")
    print(
        json.dumps(
            {
                "passes": T,
                "base_tensors_byte_identical": len(base_hashes),
                "adapter_tensors_verified": len(checked),
                "shared": True,
                "upstream_reference_checked": ref is not None,
            }
        ),
        flush=True,
    )
