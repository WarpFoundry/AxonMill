"""Test a fused FP8 QKV projection, causal convolution, Q/K normalization and cache export."""

import argparse
import json
from pathlib import Path

import torch
import triton
import triton.language as tl

from axonmill.package import package_hashes
from axonmill.source import digest
from .exact_bank import load_worker
from .prefill_products import milliseconds


@triton.jit
def _product(A, W, Conv, Out, Cache, Scale, T: tl.constexpr, In: tl.constexpr,
             C: tl.constexpr, B: tl.constexpr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    # The three halo rows allow every CTA to finish its causal convolution locally.
    lane = tl.program_id(2)
    idx = tl.arange(0, M)
    start = tl.program_id(0) * (M - 3)
    time = start + idx - 3
    cols = tl.program_id(1) * N + tl.arange(0, N)
    acc = tl.full((M, N), 0, tl.float32)
    for block in range(In // K):
        inner = block * K + tl.arange(0, K)
        a = tl.load(A + ((lane*T + time[:, None]) * In + inner[None, :]),
                    (time[:, None] >= 0) & (time[:, None] < T), 0).to(tl.float8e4nv, bitcast=True)
        w = tl.load(W + cols[:, None] * In + inner[None, :]).to(tl.float8e4nv, bitcast=True)
        sx = tl.full((M, K//32), 127, tl.uint8)
        sw = tl.full((N, K//32), 127, tl.uint8)
        acc = tl.dot_scaled(a, sx, "e4m3", tl.trans(w), sw, "e4m3", acc)
    raw = (acc * Scale).to(tl.bfloat16)
    valid = (time >= T-4) & (time < T) & (idx >= 3)
    tl.store(Cache + (lane*3*C+cols[None,:])*4 + time[:,None]-(T-4),raw,valid[:,None])
    total = tl.full((M, N), 0, tl.float32)
    for tap in tl.static_range(4):
        source = tl.broadcast_to(tl.minimum(idx+tap,M-1)[:,None], (M,N))
        x = tl.gather(raw, source, axis=0).to(tl.float32)
        gain = tl.load(Conv + 4*cols+tap).to(tl.float32)
        total = tl.fma(x, gain[None,:], total)
    z = total.to(tl.bfloat16).to(tl.float32)
    z = (z * tl.sigmoid(z)).to(tl.bfloat16).to(tl.float32)
    plane = tl.program_id(1) // (C // N)
    if plane < 2:
        z = z * tl.rsqrt(tl.sum(z*z,1)+1e-6)[:,None]
    dest = start + idx
    within = cols % C
    tl.store(Out + (((plane*B+lane)*T+dest[:,None])*C+within[None,:]),z,
             ((idx<M-3) & (dest<T))[:,None])


@torch.inference_mode()
def study(package,panel_root):
    worker = load_worker(package,"qkv_conv")
    body = worker.model.model.language_model
    block = next(l for l in body.layers if hasattr(l,"linear_attn") and not hasattr(l.linear_attn,"svd_input_pair"))
    layer = block.linear_attn
    op = layer.in_proj_qkv
    width = op.out_features//3
    if layer.head_k_dim != 128 or layer.conv_kernel_size != 4 or width % 128:
        raise ValueError("this fused kernel uses 128-channel heads and four taps")
    results = {}
    for context in ("short","long"):
        p = panel_root / f"search-{context}.jsonl"
        records = list(map(json.loads,p.read_text().splitlines()))[:4]
        for batch in (1,4):
            seqs = [r["input_ids"] for r in records[:batch]]
            t = max(map(len,seqs))
            state = worker.open("rsi-generate",dict(input_ids=seqs,output_tokens=1))
            x = block.input_layernorm(body.embed_tokens(state.ids))
            phys = triton.cdiv(batch*t,16)*16
            a = x.new_zeros((phys,op.in_features),dtype=op.w.dtype)
            a[:batch*t].copy_((x.view(-1,op.in_features).float()*4).clamp(-448,448))
            mixed = x.new_empty((phys,3*width))
            plane = x.new_empty((3,batch,t,width))
            cache = x.new_empty((batch,3*width,4))
            scale = (op.s*op.x_scale).item()
            def stock():
                if not op.native_into(a,mixed):
                    mixed.copy_(op.project_encoded(a,phys,(phys,),x.dtype))
                real = mixed[:batch*t].view(batch,t,-1)
                layer.normalized_qkv_prefill(real.transpose(1,2),layer.conv1d.weight,plane)
                cache.copy_(real[:,-4:].transpose(1,2))
            stock()
            refs = [plane.float(),cache.float()]
            def timed(fn):
                fn()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    fn()
                return milliseconds(g.replay)
            ref_ms = timed(stock)
            trials = []
            for m,k,warps in ((32,64,4),(64,64,4),(64,128,4),(128,128,8)):
                def fused():
                    return _product[(triton.cdiv(t,m-3),3*width//128,batch)](
                        a.view(torch.uint8),op.w.view(torch.uint8),layer.conv1d.weight,plane,cache,
                        scale,t,op.in_features,width,batch,m,128,k,num_warps=warps)
                kernel = fused()
                differences = [((v.float()-ref).norm()/ref.norm()).item() for v,ref in zip((plane,cache),refs)]
                trials.append(dict(tile=[m,128,k],warps=warps,ms=timed(fused),relative_l2=differences,
                                   native="block_scale" in kernel.asm["ptx"],spills=kernel.n_spills))
            results[f"{context}/b{batch}"] = dict(width=t,ids=[r["id"] for r in records[:batch]],panel_sha256=digest(p),
                                                  stock_ms=ref_ms,trials=trials)
            print(context,batch,ref_ms,min(trials,key=lambda v:v["ms"]),flush=True)
    return dict(package=package_hashes(package),device=torch.cuda.get_device_name(),cases=results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("package","panel","output"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    args.output.write_text(json.dumps(study(args.package,args.panel),indent=2,allow_nan=False)+"\n")
