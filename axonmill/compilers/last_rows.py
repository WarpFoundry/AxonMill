"""Compare terminal positions from independent native prompts with eager BF16."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import struct

import torch

from .node_error import read_tensor
from .source_panel import verify_manifest

ROLES = (1, 2, 9, 10, 12)
STAGES = ("input", "normalized", "mixer", "post_norm", "ffn")


def read_prompt(stream, ids, depth, width):
    """Bind every grant to the input before accepting terminal activations."""
    pos = 0
    if not ids or depth <= 0 or width <= 0:
        raise ValueError("empty prompt or decoder")
    while pos < len(ids):
        header = stream.read(24)
        if len(header) != 24:
            raise ValueError("short prompt header")
        start, size, terminal = struct.unpack("<QQQ", header)
        end = pos + size
        if start != pos or size == 0 or end > len(ids) or terminal != int(end == len(ids)):
            raise ValueError("inconsistent grant")
        if stream.read(4*size) != struct.pack(f"<{size}I", *ids[pos:end]):
            raise ValueError("input IDs differ")
        pos = end
    roles = ROLES * depth + (13,)
    return torch.cat([read_tensor(stream, role, 1, width) for role in roles])


@contextmanager
def observe(body):
    """Keep one row per boundary without retaining any previous sequence."""
    rows, handles = [], []

    def record(module, inputs, output):
        if isinstance(output, tuple):
            output = output[0]
        rows.append(output[0, -1].clone())

    def residual(module, inputs):
        rows.append(inputs[0][0, -1].clone())

    try:
        for layer in body.layers:
            handles.append(layer.input_layernorm.register_forward_pre_hook(residual))
            mixer = layer.linear_attn if hasattr(layer, "linear_attn") else layer.self_attn
            for stage in (layer.input_layernorm, mixer, layer.post_attention_layernorm, layer.mlp):
                handles.append(stage.register_forward_hook(record))
        handles.append(body.norm.register_forward_hook(record))
        yield rows
    finally:
        for handle in handles:
            handle.remove()


def profile(native, source):
    if (native.shape != source.shape or native.dtype != torch.bfloat16 or
            source.dtype != native.dtype or native.ndim != 2 or
            len(native) < 6 or (len(native)-1) % len(ROLES)):
        raise ValueError("incompatible terminal rows")
    # The input to the next block must include both native residual adds.
    blocks = native[:-1].view(-1, len(ROLES), native.size(-1))
    after = (blocks[:, 0]+blocks[:, 2])+blocks[:, 4]
    if not torch.equal(after[:-1], blocks[1:, 0]) or not torch.equal(native[0], source[0]):
        raise ValueError("inconsistent residual chain or embedding")
    delta = native.float() - source.float()
    if not delta.isfinite().all():
        raise ValueError("nonfinite activation")
    return torch.stack((delta.square().sum(1), source.float().square().sum(1)), dim=1)


def audit(model, stream, prompts, device):
    depth, width = len(model.model.layers), model.config.hidden_size
    errors, choices, first = [], [], []
    with torch.inference_mode(), observe(model.model) as observed:
        for q in prompts:
            ids = q["tokens"]
            native = read_prompt(stream, ids, depth, width).to(device)
            observed.clear()
            inputs = torch.tensor([ids], device=device)
            logits = model(inputs, use_cache=False, logits_to_keep=1).logits[0, -1]
            projected = model.lm_head(native[-1:].view(1, 1, -1))[0, -1]
            if not torch.isfinite(torch.stack((logits, projected))).all():
                raise ValueError("nonfinite classifier output")
            choices.append([q["id"], int(logits.argmax()), int(projected.argmax())])
            error = profile(native, torch.stack(observed))
            nz = error[:, 0].nonzero()
            first.append(int(nz[0, 0]) if len(nz) else None)
            errors.append(error.cpu())
    if stream.read(1) or not errors:
        raise ValueError("unexpected trace length")
    sums = torch.stack(errors).double().sum(0)
    labels = [f"{i}.{s}" for i in range(depth) for s in STAGES] + ["classifier_input"]
    return dict(choices=choices, first=first, boundaries=labels, squared_sums=sums.tolist())


def main():
    from .hybrid_export import load_source
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "manifest", "trace"):
        parser.add_argument(key, type=Path)
    parser.add_argument("panels", type=Path, nargs="+")
    args = parser.parse_args()
    digest = verify_manifest(args.checkpoint, args.manifest.read_bytes())
    tokenizer = hashlib.sha256((args.checkpoint/"tokenizer.json").read_bytes()).hexdigest()
    raw = [p.read_bytes() for p in args.panels]
    panels = [json.loads(x) for x in raw]
    prompts = [row for p in panels for row in p["rows"]]
    if any(p["tokenizer"] != tokenizer for p in panels) or len({q["id"] for q in prompts}) != len(prompts):
        raise ValueError("different tokenizer or repeated question")
    model = load_source(args.checkpoint).cuda()
    with args.trace.open("rb") as stream:
        result = audit(model, stream, prompts, "cuda")
    result.update(checkpoint_sha256=digest, panels=[hashlib.sha256(x).hexdigest() for x in raw])
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
