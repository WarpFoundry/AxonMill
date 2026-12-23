"""Compare the first mixer on recorded native inputs and on its projected branches."""
import argparse
import json
from pathlib import Path
import struct

import torch

from axonmill.compilers.hybrid_export import load_source
from axonmill.compilers.node_error import read_tensor
from axonmill.compilers.source_panel import verify_manifest


def measure(native, reference):
    if native.dtype != reference.dtype or native.numel() != reference.numel():
        raise ValueError("different tensor type or size")
    delta = native.float() - reference.reshape_as(native).float()
    return [int(delta.count_nonzero()), delta.numel(), float(delta.square().sum()),
            float(native.float().square().sum())]


def replay(stream, ids, embedding, layer):
    n = len(ids)
    if not 16 <= n <= 512 or struct.unpack("<QQQ", stream.read(24)) != (0, n, 1):
        raise ValueError("expected one fresh prompt with paired controls")
    if stream.read(n*4) != struct.pack(f"<{n}I", *ids):
        raise ValueError("different prompt")
    mixer = layer.linear_attn
    h, v = embedding.weight.shape[1], mixer.value_dim
    shapes = [(1, h), (2, h), (3, 2*mixer.key_dim+v), (4, 2*mixer.num_v_heads),
              (6, v), (15, v), (7, v), (9, h)]
    x, y, qkv, controls, z, core, gated, out = [
        read_tensor(stream, role, n, width).cuda() for role, width in shapes
    ]
    if not torch.equal(x, embedding(torch.tensor(ids, device="cuda"))):
        raise ValueError("different embedding")
    a, b = controls.chunk(2, dim=1)
    rows = []
    hook = mixer.norm.register_forward_pre_hook(lambda module, args: rows.append(args[0]))
    try:
        output = mixer(y[None])
    finally:
        hook.remove()
    head = mixer.head_v_dim
    return [n, dict(unit=measure(y, layer.input_layernorm(x)),
                    qkv=measure(qkv, mixer.in_proj_qkv(y)),
                    a=measure(a, mixer.in_proj_a(y)), b=measure(b, mixer.in_proj_b(y)),
                    z=measure(z, mixer.in_proj_z(y)), core=measure(core, rows[0]),
                    gate_local=measure(gated, mixer.norm(core.view(-1, head), z.view(-1, head))),
                    out_local=measure(out, mixer.out_proj(gated)), out=measure(out, output))]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "manifest", "prompts", "trace"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    verify_manifest(args.checkpoint, args.manifest.read_bytes())
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = not args.full
    model = load_source(args.checkpoint).model
    layer = model.layers[0].cuda()
    embedding = model.embed_tokens.cuda()
    with args.trace.open("rb") as stream:
        reports = [replay(stream, q["tokens"], embedding, layer)
                   for q in json.loads(args.prompts.read_bytes())["rows"]]
        if not reports or stream.read(1):
            raise ValueError("unexpected trace length")
    print(json.dumps(reports, allow_nan=False))


if __name__ == "__main__":
    main()
