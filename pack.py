import os,re,sys,json
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file
from gguf import GGUFReader,GGUFWriter
import argparse

parser=argparse.ArgumentParser(description="Pack a Qwen3.8-27B GGUF and the LoopedQwen v3.1 checkpoint")
parser.add_argument("--base",type=Path,required=True)
parser.add_argument("--adapter",type=Path,required=True)
parser.add_argument("--out",type=Path,required=True)
parser.add_argument("--passes",type=int,choices=(2,3,4),default=2)
parser.add_argument("--duplicate-weights",action="store_true",help="reference implementation; copy repeated core weights")
args=parser.parse_args()
root=args.out.resolve()
root.mkdir(parents=True,exist_ok=True)
r=GGUFReader(str(args.base))
def field(k):return r.fields[k].contents()
if field("general.architecture")!="qwen35" or field("qwen35.embedding_length")!=5120 or field("qwen35.block_count")-field("qwen35.nextn_predict_layers")!=64:
    parser.error("Expected the dense 64-layer Qwen3.8-27B GGUF")
if (field("qwen35.ssm.group_count"),field("qwen35.ssm.time_step_rank"),field("qwen35.ssm.state_size"))!=(16,48,128):
    parser.error("Unsupported Gated DeltaNet dimensions")
t=load_file(str(args.adapter))
T=args.passes
seq=list(range(40))+list(range(24,40))*(T-1)+list(range(40,64))
n=len(seq)
w=GGUFWriter(root/f'loop-t{T}.gguf','qwen35')
for k,f in r.fields.items():
    if k.startswith('GGUF.') or k=='general.architecture':continue
    if k in ('split.no','split.count','split.tensors.count') or k.startswith('prism.hadamard'):parser.error('Split and Hadamard-folded GGUFs are not supported')
    v=f.contents()
    if k=='qwen35.block_count':v=n
    if k=='qwen35.nextn_predict_layers':v=0
    if k=='qwen35.attention.recurrent_layers':v=[v[i] for i in seq]
    w.add_key_value(k,v,f.types[0],f.types[1] if len(f.types)>1 else None)
w.add_uint32('ramgpt.loop.passes',T)
w.add_bool('ramgpt.loop.shared',not args.duplicate_weights)
original={x.name:x for x in r.tensors}
by_layer={i:[] for i in range(64)}
for x in r.tensors:
    m=re.match(r'blk\.(\d+)\.(.*)',x.name)
    if m:
        i=int(m[1])
        if i<64:by_layer[i].append((m[2],x))
    else:w.add_tensor(x.name,x.data,raw_dtype=x.tensor_type)
for i,old in enumerate(seq):
    if not args.duplicate_weights and 40<=i<n-24:continue
    for suffix,x in by_layer[old]:
        w.add_tensor(f'blk.{i}.{suffix}',x.data,raw_dtype=x.tensor_type)
def arr(k):return t[k].float()
def gate(base,p,rem,pk,rk):
    return arr(base)+arr(pk)[p]+arr(rk)[rem]
def put(i,k,v,mat=False):
    name=f'blk.{i}.ffn_norm'+('_ada_down' if mat else '')+'.loop_'+k
    w.add_tensor(name,v.contiguous().numpy())
for p in range(1,T):
    pi,ri=p-1,T-1-p
    start=40+(p-1)*16
    pre='workspace_entry.'
    for k in ('norm_a.weight','norm_s.weight','entry_a','entry_b'):
        put(start,k.split('.')[0],arr(pre+k),k.startswith('entry'))
    put(start,'gs',torch.tanh(gate(pre+'g_state_base',pi,ri,pre+'g_state_pass',pre+'g_state_rem')))
    put(start,'gm',gate(pre+'g_mix_base',pi,ri,pre+'g_mix_pass',pre+'g_mix_rem'))
    for j in range(16):
        pre=f'core_steps.{j}.mixer.'
        i=start+j
        put(i,'norm',arr(pre+'norm.weight'))
        put(i,'ma',arr(pre+'mix_a'),True)
        put(i,'mb',arr(pre+'mix_b'),True)
        put(i,'gamma',gate(pre+'gamma',pi,ri,pre+'gamma_pass',pre+'gamma_rem'))
        put(i,'dk',gate(pre+'delta_kappa',pi,ri,pre+'dkappa_pass',pre+'dkappa_rem'))
def finish(w):
    w.write_header_to_file();w.write_kv_data_to_file();w.write_tensors_to_file(progress=False);w.close()
finish(w)
l=GGUFWriter(root/f'loop-t{T}-lora.gguf','qwen35')
l.add_type('adapter');l.add_string('adapter.type','lora');l.add_float32('adapter.lora.alpha',16.)
mapping={'linear_attn.in_proj_a':'ssm_alpha','linear_attn.in_proj_b':'ssm_beta','linear_attn.in_proj_qkv':'attn_qkv','linear_attn.out_proj':'ssm_out','self_attn.q_proj':'attn_q','self_attn.k_proj':'attn_k','self_attn.v_proj':'attn_v','self_attn.o_proj':'attn_output','mlp.up_proj':'ffn_up','mlp.down_proj':'ffn_down'}
count=0
def loras(prefix,i,pi=None,ri=None):
    global count
    for k in t:
        if not k.startswith(prefix+'.') or not k.endswith('.lora_a'):continue
        key=k[len(prefix)+1:-7]; assert key in mapping,key
        stem=k[:-7]
        a=arr(k);b=arr(stem+'.lora_b')
        g=torch.ones(a.shape[0])
        if pi is not None:g+=arr(stem+'.pass_delta')[pi]+arr(stem+'.rem_delta')[ri]
        b=b*(2*g).unsqueeze(0)
        def perm(dim):return torch.arange(48*dim).reshape(16,3,dim).permute(1,0,2).reshape(-1)
        if key=='linear_attn.in_proj_qkv':b=torch.cat((b[:4096],b[4096:][perm(128)]),dim=0)
        elif key in ('linear_attn.in_proj_a','linear_attn.in_proj_b'):b=b[perm(1)]
        elif key=='linear_attn.out_proj':a=a[:,perm(128)]
        name=f'blk.{i}.{mapping[key]}.weight'
        assert tuple(original[f'blk.{seq[i]}.{mapping[key]}.weight'].shape)==(a.shape[1],b.shape[0]),name
        l.add_tensor(name+'.lora_a',a.to(torch.bfloat16).float().half().numpy())
        l.add_tensor(name+'.lora_b',b.to(torch.bfloat16).float().half().numpy())
        count+=1
for p in range(1,T):
    for j in range(16):loras(f'core_steps.{j}.layer',40+(p-1)*16+j,p-1,T-1-p)
for j in range(12):loras(f'coda.{j}',40+(T-1)*16+j)
finish(l)
print('PACK OK',n,'layers',count,'LoRA pairs',flush=True)
