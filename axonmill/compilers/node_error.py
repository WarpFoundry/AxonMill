"""Replay a BF16 decoder capture with native operands to isolate local rounding."""
import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import struct
from types import SimpleNamespace

import torch

from .decoder_graph import logical_graph, rms
from .decoder_attention import causal_gqa, causal_sdpa, rotary
from .upgrade_torch import load_capture


def load_replay(source, device):
    program, _ = load_capture(source)
    graph = logical_graph(program.graph)
    specs = {s.arg.name: s for s in program.graph_signature.input_specs}
    params = {n: program.state_dict[specs[n.name].target].to(device) for n in graph.nodes
              if n.op == "placeholder" and specs[n.name].kind.name in ("BUFFER", "PARAMETER")}
    if len(specs)-len(params) != 1:
        raise ValueError("expected one token input")
    return SimpleNamespace(graph=graph), params


def read_tensor(stream, index, rows, columns):
    header = stream.read(24)
    if len(header) != 24 or struct.unpack("<QQQ", header) != (index, rows, columns):
        raise ValueError(f"bad BF16 record for node {index}")
    data = bytearray(rows*columns*2)
    if stream.readinto(data) != len(data):
        raise ValueError(f"short BF16 record for node {index}")
    return torch.frombuffer(data, dtype=torch.bfloat16).view(rows, columns)


def evaluate(node, inputs, length):
    args = torch.fx.map_arg(node.args, inputs.__getitem__)
    if node.target is rotary:
        x, cos, sin, *width = args
        args = x, cos[:length], sin[:length], *width
    if node.kwargs:
        raise ValueError(f"unsupported options for {node.name}")
    return node.target(*args)


def rms_sensitivity(node, observed, actual, difference):
    # Hold the input bits fixed while changing only the surrounding row count.
    x, scale, eps = torch.fx.map_arg(node.args, observed.__getitem__)
    rows = difference.ne(0).any(dim=1).nonzero().flatten().tolist()
    probes = []
    for row in rows[:4]:
        counts = {}
        for size in (1, 7, 8, 15, 16, 32):
            repeated = x[row].repeat(size, 1)
            output = node.target(repeated, scale, eps)[0]
            counts[size] = int(output.ne(actual[row]).sum())
        probes.append(dict(row=row, differing_by_rows=counts))
    return probes


def node_detail(index, node, observed, actual, diff, isolated, compare_eager):
    """Separate propagated error from changes with identical operand bits."""
    row = dict(index=index, source=node.name, differing=int(isolated.count_nonzero()),
               max_absolute_error=float(isolated.max()), propagated_elements=int(diff.count_nonzero()),
               propagated_max=float(diff.max()))
    if compare_eager and node.target is causal_sdpa:
        q, k, v, width, _ = torch.fx.map_arg(node.args, observed.__getitem__)
        eager = causal_gqa(q, k, v, width)
        if not torch.isfinite(eager).all():
            raise ValueError(f"nonfinite eager comparison at {index}")
        row["eager_bf16_differing"] = int(eager.ne(actual).count_nonzero())
    return row


def compare(program, params, case, nodes, stream, original, details, compare_eager=False):
    ids = torch.tensor(case["tokens"], device="cuda")
    expected, observed = params.copy(), params.copy()
    local_counts, affected = Counter(), Counter()
    first, changes, comparisons = None, [], []
    by_shape = Counter()
    index = 0
    for node in program.graph.nodes:
        if node.op == "placeholder":
            if node not in params:
                expected[node] = observed[node] = ids
            continue
        if node.op == "output":
            last, = torch.utils._pytree.tree_leaves(node.args)
            break
        spec = nodes[index]
        if node.op != "call_function" or node.name != spec["source"]:
            raise ValueError(f"source mismatch at {index}")
        reference = evaluate(node, expected, len(ids))
        local = evaluate(node, observed, len(ids))
        actual = read_tensor(stream, index, len(ids), spec["width"]).cuda()
        if reference.shape != actual.shape or reference.dtype != actual.dtype:
            raise ValueError(f"bad node shape or type at {index}")
        expected[node], observed[node] = reference, actual
        diff = (reference.float()-actual.float()).abs()
        isolated = (local.float()-actual.float()).abs()
        if not torch.isfinite(diff).all() or not torch.isfinite(isolated).all():
            raise ValueError(f"nonfinite output at {index}")
        if first is None and diff.any():
            first = dict(index=index, source=node.name, differing=int(diff.count_nonzero()),
                         max_absolute_error=float(diff.max()))
        if details:
            comparisons.append(node_detail(index, node, observed, actual, diff, isolated, compare_eager))
        count = int(isolated.count_nonzero())
        if count:
            local_counts[spec["op"]] += count
            affected[spec["op"]] += 1
            if spec["op"] == "linear":
                matrix = observed[node.args[0]]
                by_shape[f"{matrix.shape[1]}x{actual.shape[1]}"] += count
            if details:
                change = dict(index=index, source=node.name, differing=count,
                              max_absolute_error=float(isolated.max()))
                if node.target is rms:
                    change["row_probes"] = rms_sensitivity(node, observed, actual, isolated)
                changes.append(change)
        index += 1
    if index != len(nodes):
        raise ValueError("incomplete source traversal")
    a, b = expected[last][-1], observed[last][-1]
    if (original and int(a.argmax()) != case["reference_id"]) or int(b.argmax()) != case["native_id"]:
        raise ValueError("capture does not reproduce predictions")
    return dict(prompt_index=case["prompt_index"], step=case["step"], length=len(ids),
                reference_id=int(a.argmax()), native_id=int(b.argmax()), first=first,
                max_logit_error=float((a.float()-b.float()).abs().max()),
                local_elements=local_counts, local_nodes=affected, projection_elements=by_shape,
                **(dict(differences=changes, comparisons=comparisons) if details else {}))


@contextmanager
def accumulation(mode):
    cuda = torch.backends.cuda
    backend = cuda.preferred_blas_library()
    matmul = cuda.matmul
    policy = (matmul.allow_bf16_reduced_precision_reduction,
              getattr(matmul, "allow_bf16_reduced_precision_reduction_split_k", None))
    if mode and policy[1] is None:
        raise RuntimeError("Torch lacks separate split-K control")
    try:
        if mode:
            cuda.preferred_blas_library(mode[0])
            matmul.allow_bf16_reduced_precision_reduction = mode[1:]
        yield dict(blas=str(cuda.preferred_blas_library()),
                   reduced_precision=matmul.allow_bf16_reduced_precision_reduction,
                   split_k=getattr(matmul, "allow_bf16_reduced_precision_reduction_split_k", None))
    finally:
        if mode:
            cuda.preferred_blas_library(backend)
            matmul.allow_bf16_reduced_precision_reduction = policy


@torch.no_grad()
def audit(source, folder, controls=False, details=False, *, compare_eager=False):
    details = details or compare_eager
    index = json.loads((folder/"index.json").read_text())
    if index["version"] != 1 or hashlib.sha256(source.read_bytes()).hexdigest() != index["source_sha256"]:
        raise ValueError("wrong capture version or source digest")
    with (folder/"values.bin").open("rb") as trace:
        if hashlib.file_digest(trace, "sha256").hexdigest() != index["values_sha256"]:
            raise ValueError("capture checksum failed")
    replay, params = load_replay(source, "cuda")
    if not index["observations"]:
        raise ValueError("expected nonempty capture")
    original = index["reference_arithmetic"]
    if original["mode"] == "default":
        base = None
    elif original["mode"] == "fp32-serial":
        base = ("cublaslt", False, False)
    else:
        raise ValueError("unknown reference arithmetic")
    modes = [base]
    if controls:
        for alternate in (None, ("cublas", False, True), ("cublaslt", True, True),
                          ("cublaslt", False, True), ("cublaslt", False, False)):
            if alternate != base:
                modes.append(alternate)
    runs = []
    for mode in modes:
        with accumulation(mode) as settings, (folder/"values.bin").open("rb") as stream:
            if mode == base and (original.get("preferred_blas", settings["blas"]) != settings["blas"] or
                                 any(original.get(k, settings[k]) != settings[k]
                                     for k in ("split_k", "reduced_precision"))):
                raise ValueError("reference precision changed")
            results = [compare(replay, params, case, index["nodes"], stream, mode == base, details, compare_eager)
                       for case in index["observations"]]
            if stream.read(1):
                raise ValueError("unexpected trailing data")
            runs.append(dict(**settings, cases=results))
    return dict(graph_sha256=index["graph_sha256"], weights_sha256=index["weights_sha256"],
                worker_sha256=index["worker_sha256"], nodes=len(index["nodes"]), runs=runs,
                torch=torch.__version__, gpu=torch.cuda.get_device_name())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--accumulation-controls", action="store_true")
    parser.add_argument("--details", action="store_true")
    parser.add_argument("--compare-eager", action="store_true",
                        help="also replay SDPA with explicit BF16 intermediates (quadratic storage)")
    args = parser.parse_args()
    print(json.dumps(audit(args.program, args.capture, args.accumulation_controls, args.details,
                           compare_eager=args.compare_eager), indent=2))
