"""Replay fused BF16 append captures with original and native-input Torch operators."""
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import struct

import torch

from .node_error import accumulation, evaluate, read_tensor


def blocks(stream, nodes, length, step):
    """Reassemble each activation along the token axis, retaining just the final logits."""
    pos, sizes = 0, []
    chunks = defaultdict(list)
    prompt = length-step
    if not 0 < prompt <= length or not nodes[0]["physical"] or not nodes[-1]["physical"]:
        raise ValueError("invalid append endpoints")
    while pos < length:
        for i, spec in enumerate(nodes):
            if not spec["physical"]:
                continue
            if stream.read(8) != struct.pack("<Q", pos):
                raise ValueError(f"wrong position for node {i}")
            if i == 0:
                header = stream.read(24)
                if len(header) != 24:
                    raise ValueError("missing embedding block")
                stream.seek(-24, 1)
                rows = struct.unpack("<QQQ", header)[1]
                if not rows or (pos < prompt and pos+rows > prompt) or (pos >= prompt and rows != 1):
                    raise ValueError("invalid prompt or decode block")
                sizes.append(rows)
            terminal = i == len(nodes)-1
            tensor = read_tensor(stream, i, 1 if terminal else rows, spec["width"])
            if not terminal or pos+rows == length:
                chunks[i].append(tensor)
        pos += rows
    return sizes, chunks


def shape_control(node, observed, actual, prompt):
    # Keep the operand bits fixed. Compare the same prompt rows with and
    # without the masked suffix, or a smaller RMS reduction launch.
    args = torch.fx.map_arg(node.args, observed.__getitem__)
    if str(node.target) == "muxrt.causal_gqa.default" and prompt < len(actual):
        q, k, v, width = args
        return node.target(q[:prompt], k[:prompt], v[:prompt], width)
    if str(node.target) == "muxrt.rms.default":
        return controlled(node, observed, len(actual))
    return None


def padded_attention(node, inputs):
    q, k, v, width = torch.fx.map_arg(node.args, inputs.__getitem__)
    # Causal masking makes the appended future positions invisible.
    extra = (1 << (len(q)-1).bit_length())-len(q)
    padded = [torch.nn.functional.pad(x, (0, 0, 0, extra)) for x in (q, k, v)]
    return node.target(*padded, width)[:len(q)]


def controlled(node, inputs, length, mode="both"):
    if mode in ("linear_fp32", "linear_cuda"):
        if str(node.target) == "aten.linear.default":
            args = torch.fx.map_arg(node.args, inputs.__getitem__)
            if mode == "linear_cuda":
                return node.target(*(x.cuda() if x is not None else None for x in args)).cpu()
            return node.target(*(x.float() if x is not None else None for x in args)).to(args[0].dtype)
        return evaluate(node, inputs, length)
    if mode != "rms" and str(node.target) == "muxrt.causal_gqa.default":
        return padded_attention(node, inputs)
    if mode != "attention" and str(node.target) == "muxrt.rms.default":
        x, weight, eps = torch.fx.map_arg(node.args, inputs.__getitem__)
        return torch.cat([node.target(rows, weight, eps) for rows in x.split(8)])
    return evaluate(node, inputs, length)


def compare(program, params, case, specs, stream, device="cuda", cuda_linear=False):
    ids = torch.tensor(case["tokens"], device=device)
    sizes, chunks = blocks(stream, specs, len(ids), case["step"])
    expected, observed = params.copy(), params.copy()
    variants = {mode: params.copy() for mode in ("rms", "attention", "both")}
    if device == "cpu":
        # Keep every other operator and every stored activation at its original dtype.
        variants["linear_fp32"] = params.copy()
        if cuda_linear:
            variants["linear_cuda"] = params.copy()
    differences = dict.fromkeys(variants, 0)
    local, last_row, affected = Counter(), Counter(), Counter()
    first, first_last, first_local, index = None, None, None, 0
    controls = defaultdict(Counter)
    for node in program.graph.nodes:
        if node.op == "placeholder":
            if node not in params:
                expected[node] = observed[node] = ids
                for inputs in variants.values():
                    inputs[node] = ids
            continue
        if node.op == "output":
            last, = torch.utils._pytree.tree_leaves(node.args)
            break
        i = index
        index += 1
        spec = specs[i]
        if node.op != "call_function" or node.name != spec["source"]:
            raise ValueError(f"source mismatch at node {i}")
        reference = expected[node] = evaluate(node, expected, len(ids))
        replay = evaluate(node, observed, len(ids))
        for mode, inputs in variants.items():
            inputs[node] = controlled(node, inputs, len(ids), mode)
        op = spec["physical"]
        if not op:
            # Interior of a fusion, whose intermediate value was never materialized.
            observed[node] = replay
            continue
        actual = observed[node] = torch.cat(chunks.pop(i)).to(device)
        if index == len(specs):
            reference, replay = reference[-1:], replay[-1:]
        if reference.shape != actual.shape or reference.dtype != actual.dtype:
            raise ValueError(f"bad node shape or dtype at {i}")
        for mode, inputs in variants.items():
            differences[mode] += int(inputs[node][-len(actual):].ne(actual).sum())
        diff = (reference.float()-actual.float()).abs()
        residual = (replay.float()-actual.float()).abs()
        if not torch.isfinite(diff).all() or not torch.isfinite(residual).all():
            raise ValueError("nonfinite activation")
        if first is None and diff.any():
            first = dict(index=i, op=op, source=node.name, elements=int(diff.count_nonzero()),
                         max_error=float(diff.max()))
        if first_last is None and diff[-1].any():
            first_last = dict(index=i, op=op, source=node.name, elements=int(diff[-1].count_nonzero()),
                              max_error=float(diff[-1].max()))
        if residual.any():
            if first_local is None:
                first_local = dict(index=i, op=op, source=node.name,
                                   elements=int(residual.count_nonzero()),
                                   max_error=float(residual.max()))
            local[op] += int(residual.count_nonzero())
            last_row[op] += int(residual[-1].count_nonzero())
            affected[op] += 1
            probe = shape_control(node, observed, actual, len(ids)-case["step"])
            if probe is not None:
                n = len(probe)
                controls[op].update(nodes=1, full=int(residual[:n].count_nonzero()),
                                    reshaped=int(probe.ne(actual[:n]).sum()),
                                    changed=int(probe.ne(replay[:n]).sum()))
    if index != len(specs) or chunks or node.op != "output" or last.name != specs[-1]["source"]:
        raise ValueError("incomplete source traversal")
    a, b = expected[last][-1], observed[last][-1]
    if int(b.argmax()) != case["native_id"]:
        raise ValueError("captured logits disagree with generation")
    candidates = [case["native_id"], case["baseline_id"]]
    if any(type(i) is not int or not 0 <= i < a.numel() for i in candidates):
        raise ValueError("invalid candidate ID")
    scores = [dict(token_id=i, torch=float(a[i]), native=float(b[i])) for i in candidates]
    return dict(first_local=first_local, candidate_scores=scores,
                reproduces_baseline=int(a.argmax()) == case["baseline_id"],
                case=case["prompt_index"], step=case["step"], blocks=sizes, first=first,
                first_last_row=first_last, native_id=case["native_id"], baseline_id=case["baseline_id"],
                controls={mode: dict(winner=int(inputs[last][-1].argmax()), differing=differences[mode])
                          for mode, inputs in variants.items()},
                torch_id=int(a.argmax()), max_logit_error=float((a.float()-b.float()).abs().max()),
                local_elements=local, local_last_row=last_row, local_nodes=affected, shape_controls=controls)


@torch.no_grad()
def audit(source, folder, reference="cuda", cuda_linear=False):
    if reference not in ("cpu", "cuda", "cuda-default"):
        raise ValueError("unknown reference")
    device = "cpu" if reference == "cpu" else "cuda"
    if cuda_linear and device != "cpu":
        raise ValueError("CUDA linear control requires a CPU reference")
    index = json.loads((folder/"index.json").read_bytes())
    if index["version"] != 2 or not index["observations"]:
        raise ValueError("expected nonempty append capture")
    for path, key in ((source, "source_sha256"), (folder/"values.bin", "values_sha256")):
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != index[key]:
                raise ValueError("capture checksum failed")
    program = torch.export.load(source)
    specs = {s.arg.name: s for s in program.graph_signature.input_specs}
    params = {n: program.state_dict[specs[n.name].target].to(device) for n in program.graph.nodes
              if n.op == "placeholder" and specs[n.name].kind.name in ("BUFFER", "PARAMETER")}
    if len(specs)-len(params) != 1:
        raise ValueError("expected one token input")
    policy = (nullcontext(dict(threads=torch.get_num_threads())) if device == "cpu"
              else accumulation(None if reference == "cuda-default" else ("cublaslt", False, False)))
    with policy as settings, (folder/"values.bin").open("rb") as f:
        if cuda_linear:
            with accumulation(None) as current:
                settings["linear_cuda"] = current
        results = [compare(program, params, case, index["nodes"], f, device, cuda_linear) for case in index["observations"]]
        if f.read(1):
            raise ValueError("trailing capture data")
    identity = {k: v for k, v in index.items() if k.endswith("_sha256")}
    return dict(**identity, settings=settings, torch=str(torch.__version__), reference=reference,
                gpu=torch.cuda.get_device_name() if device == "cuda" or cuda_linear else None,
                physical_nodes=sum(bool(n["physical"]) for n in index["nodes"]), cases=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--reference", choices=("cpu", "cuda", "cuda-default"), default="cuda",
                        help="replay captured operators on CPU, controlled cuBLASLt or default CUDA")
    parser.add_argument("--cuda-linear", action="store_true",
                        help="also run just the CPU reference's BF16 projections on CUDA")
    args = parser.parse_args()
    print(json.dumps(audit(args.program, args.capture, args.reference, args.cuda_linear), indent=2))
