"""Prove append-only dependencies for rank-two prefix execution."""
import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import warnings
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
from dataclasses import dataclass
from struct import iter_unpack


@dataclass(frozen=True)
class Prefix:
    axes: list[str]
    history: set[str]
    fallback: str | None
    windows: dict[str, int]
    scores: dict[str, int]


def causal_bias(graph, weight):
    """Return the required span including the current query, or zero if unsafe."""
    rows, cols = graph.shapes[weight]
    if rows != cols:
        return 0
    span = 0
    blocked = memoryview(b"\x80\xff"*cols)
    for i in range(rows):
        row = graph.weights.read(cols*2)
        if len(row) != cols*2:
            raise ValueError("short mask row")
        graph.digest.update(row)
        stop = 2*(i+1)
        if not row.endswith(blocked[stop:]):
            return 0
        # Most sliding masks keep the current span. Skip the old prefix
        # only when every skipped BF16 value is exactly negative infinity.
        start = max(0, i+1-span)
        if not row.startswith(blocked[:2*start]):
            start = 0
        visible = False
        for j, (bits,) in enumerate(iter_unpack("<H", memoryview(row)[2*start:stop]), start):
            if bits == 0xff80:
                continue
            if bits & 0x7f80 == 0x7f80:
                return 0
            if not visible:
                span = max(span, i+1-j)
            visible = True
        if not visible:
            return 0
    return span


def read_masks(graph, masks):
    """Hash all bytes in file order, inspecting each requested mask once."""
    def advance(end):
        remaining = end - graph.weights.tell()
        if remaining < 0:
            raise ValueError("overlapping weight extents")
        while remaining:
            chunk = graph.weights.read(min(remaining, 1 << 20))
            if not chunk:
                raise ValueError("short weight extent")
            graph.digest.update(chunk)
            remaining -= len(chunk)

    spans = {}
    for key in sorted(set(masks), key=lambda k: graph.constants[k]["offset"]):
        advance(graph.constants[key]["offset"])
        spans[key] = causal_bias(graph, key)
        # An invalid mask can stop early. The next advance still hashes
        # its unread suffix, including bytes not needed for the proof.
    advance(graph.extent)
    return spans


def analyze(graph, force_replay=False):
    # Axes describe a prefix of length L in a capacity T allocation.
    # rows: [L,D], keys: [D,L], scores/bias/probability: [L,L].
    kinds = {w: "weight" for w in graph.constants}
    axes, history = [], set()
    masks, readers = {}, []
    producers = {}
    unrestricted = set()
    required = {}
    for i, node in enumerate(graph.nodes):
        name = f"n{i}"
        args = node["args"]
        signature = (node["op"], *(kinds[arg] for arg in args))
        match signature:
            case ("embedding", "weight") | ("input",) | ("relu", "rows") | ("softmax", "rows"):
                kind = "rows"
            case ("linear" | "rms", "rows", "weight") | ("rotary" | "partial_rotary", "rows", "weight", "weight") | ("silu", "rows"):
                kind = "rows"
            case ("gated_delta", "rows", "rows", "rows", "rows", "rows"):
                kind = "rows"
            case ("causal_filter", "rows", "weight"):
                kind = "rows"
                x, taps = args
                length, channels = graph.shapes[taps]
                if channels != node["shape"][1]:
                    raise ValueError(f"{name}: invalid causal filter channels")
                history.add(x)
                required[x] = max(required.get(x, 0), length)
            case ("causal_gqa" | "causal_sdpa", "rows", "rows", "rows"):
                kind = "rows"
                history.update(args[1:])
                unrestricted.update(args[1:])
            case ("matmul", "rows", "weight"):
                kind = "rows"
            case ("add" | "mul", "rows", "rows" | "weight") | ("add" | "mul", "weight", "rows"):
                kind = "rows"
            case ("transpose", "rows"):
                kind = "keys"
                producers[name] = args[0]
                history.add(name)
            case ("matmul", "rows", "keys"):
                kind = "scores"
                producers[name] = producers[args[1]]
            case ("add", "scores", "weight") | ("add", "weight", "scores"):
                kind = "bias"
                mask = next(arg for arg in args if arg in graph.constants)
                masks[name] = mask
                score = next(arg for arg in args if arg not in graph.constants)
                readers.append((score, mask))
                readers.append((producers[score], mask))
            case ("softmax", "scores" | "bias"):
                kind = "probability"
                masks[name] = masks.get(args[0])
            case ("matmul", "probability", "rows"):
                kind = "rows"
                history.add(args[1])
                readers.append((args[1], masks[args[0]]))
            case _:
                raise ValueError(f"{name}: no prefix rule for {signature}, use full forward")
        axes.append(kind)
        kinds[name] = kind

    if axes[-1] != "rows":
        raise ValueError("prefix output must have a fixed feature width")
    # Every query-local temporary is disposable. Only materialize state at
    # history consumers and the final output which returns the entire prefix.
    history.add(name)
    spans = read_masks(graph, (mask for mask in masks.values() if mask is not None))
    # Preserve diagnostic order even when constants have been relocated.
    reason = "forced replay" if force_replay else None
    for node, mask in masks.items():
        if mask is None:
            reason = reason or f"{node}: unmasked cross-row reduction"
        elif not spans[mask]:
            reason = reason or f"{node}: expected a nonempty finite causal support in each mask row"
    if reason:
        return Prefix(axes, set(), reason, {}, {})
    for producer, mask in readers:
        required[producer] = max(required.get(producer, 0), spans[mask])
    # A shared K can have an unrestricted reader while a particular
    # score matrix still has only bounded consumers.
    windows, scores = {}, {}
    for key, span in required.items():
        if key not in unrestricted and 0 < span < graph.nodes[0]["shape"][0]:
            target = scores if kinds[key] == "scores" else windows
            target[key] = span
    return Prefix(axes, history, None, windows, scores)


def parallel_linears(graph, proof, plan, packed):
    """Pair private row projections feeding head normalization or rotation."""
    if proof.fallback is not None:
        return {}
    uses = Counter(arg for node in graph.nodes for arg in node["args"])
    readers = {n["args"][0] for n in graph.nodes if n["op"] in ("rms", "rotary", "partial_rotary")}
    excluded = set(proof.history).union(plan.get("last_rows", ()))
    waiting, pairs = {}, {}
    for i, node in enumerate(graph.nodes):
        name = f"n{i}"
        if (node["op"] != "linear" or name in excluded or name not in readers or uses[name] != 1
                or proof.axes[i] != "rows" or node["shape"][1] % 32):
            continue
        source, weight = node["args"]
        if source in graph.constants or weight not in packed:
            continue
        width = graph.shapes[weight][1]
        if width < 512 or (width % 192 and width % 256):
            continue
        if source in waiting:
            pairs[waiting.pop(source)] = name
        else:
            waiting[source] = name
    return pairs


def find_residual_rms(graph, proof, plan):
    """An adjacent sum may also feed later additions through a second output."""
    if proof.fallback is not None:
        return {}
    excluded = set(proof.history).union(plan.get("last_rows", ()), plan.get("rms_rotary", {}).values())
    uses = Counter(arg for node in graph.nodes for arg in node["args"])
    adds = Counter(arg for node in graph.nodes if node["op"] == "add" for arg in node["args"])
    pairs = {}
    for i in range(1, len(graph.nodes)-1):
        add, norm = graph.nodes[i-1:i+1]
        src, dst = f"n{i-1}", f"n{i}"
        if (add["op"] == "add" and norm["op"] == "rms" and "width" not in norm
                and norm["args"][0] == src and norm["args"][1] in graph.constants
                and all(arg not in graph.constants for arg in add["args"])
                and adds[src] and uses[src] == adds[src]+1
                and src not in excluded and dst not in excluded
                and proof.axes[i-1] == proof.axes[i] == "rows"
                and add["shape"] == norm["shape"] and norm["shape"][1] <= 1024
                and norm["shape"][1] % 4 == 0):
            pairs[dst] = src
    return pairs


def find_rms_rotary(graph, proof):
    """Only fold a private normalization over exactly one rotary head."""
    if proof.fallback is not None:
        return {}
    uses = Counter(arg for node in graph.nodes for arg in node["args"])
    candidates, rotations = {}, {}
    for i, node in enumerate(graph.nodes):
        name = f"n{i}"
        args = node["args"]
        if node["op"] == "rms" and uses[name] == 1 and name not in proof.history:
            width = node.get("width", node["shape"][1])
            if width in (64, 128) and graph.shapes[args[1]] == [1, width]:
                candidates[name] = width
        if node["op"] == "rotary" and args[0] in candidates:
            table = [node["shape"][0], candidates[args[0]]]
            if all(graph.shapes[t] == table for t in args[1:]):
                rotations[name] = args[0]
    return rotations


def find_gates(nodes, proof):
    """Match single-use SiLU outputs structurally, independent of source names."""
    uses = Counter(arg for node in nodes for arg in node["args"])
    candidates = {}
    gates = {}
    for i, node in enumerate(nodes):
        name = f"n{i}"
        if node["op"] == "silu" and uses[name] == 1 and name not in proof.history:
            candidates[name] = node["args"][0]
        if node["op"] == "mul":
            for gate, other in (node["args"], node["args"][::-1]):
                if gate in candidates and other.startswith("n") and candidates[gate] != other:
                    gates[name] = gate
                    break
    return gates


def graph_digest(graph):
    return hashlib.sha256(json.dumps(graph, sort_keys=True, allow_nan=False).encode()).hexdigest()


def verify_mapping(mapping, graph_sha256, weights_sha256, *, base=False):
    if not isinstance(mapping, dict):
        raise ValueError("invalid graph mapping")
    if mapping.get("graph_sha256") != graph_sha256 or mapping.get("weights_sha256") != weights_sha256:
        if base:
            raise ValueError("mapping digests do not match the base")
        raise ValueError("inspection does not match prefix deployment")


def pairing_weights(mapping, constants):
    """Use the checked capability snapshot without reopening the package."""
    offer = mapping.get("projection_layouts")
    if offer is None:
        warnings.warn("base lacks projection capabilities, skipping projection pairing. Rebuild it to enable pairing.")
        return set()
    if (not isinstance(offer, dict) or type(offer.get("version")) is not int or offer["version"] != 1
            or not isinstance(offer.get("weights"), dict)):
        raise ValueError("expected projection_layouts v1")
    allowed = set()
    for key, item in offer["weights"].items():
        if key not in constants or not isinstance(item, dict) or type(item.get("paired_gate")) is not bool:
            raise ValueError("invalid projection capability")
        if item["paired_gate"]:
            allowed.add(key)
    return allowed


def paired_gates(graph, proof, gates, allowed):
    """Prove private results and shared input for projections offered by the worker."""
    nodes = {f"n{i}": n for i, n in enumerate(graph.nodes)}
    uses = Counter(arg for node in graph.nodes for arg in node["args"])

    def eligible(value):
        linear = nodes[value]
        return (linear["op"] == "linear" and uses[value] == 1 and value not in proof.history
                and linear["args"][1] in allowed)

    selected = []
    for product, gate in gates.items():
        left, = nodes[gate]["args"]
        a, b = nodes[product]["args"]
        right = b if a == gate else a
        if (eligible(left) and eligible(right) and nodes[left]["args"][0] == nodes[right]["args"][0]
                and nodes[left]["shape"] == nodes[right]["shape"]):
            selected.append(product)
    return selected


def prompt_tail(nodes, history):
    """Keep every state writer and external call, plus their topological predecessors."""
    start = 1  # Input validation must run even for a graph without history.
    for i, node in enumerate(nodes):
        if f"n{i}" in history or node["op"] in ("native", "gated_delta"):
            start = i + 1
    return start if start < len(nodes) - 1 else None


def terminal_rows(graph, proof, projections=False, *, terminal_query=False, query_dag=False):
    """Walk backwards over a contiguous suffix whose consumers need only the final row."""
    allowed = {"add", "rms"}
    if projections:
        allowed.update(("linear", "mul", "silu", "relu"))
    demanded = set(graph.nodes[-1]["args"])
    selected = []
    for i in reversed(range(len(graph.nodes)-1)):
        node = graph.nodes[i]
        name = f"n{i}"
        if terminal_query and node["op"] in ("causal_gqa", "causal_sdpa"):
            # Only the query result can shrink. The full K/V append must
            # remain outside the suffix, even when the query is also a key.
            if (name in demanded and name not in proof.history and proof.axes[i] == "rows"
                    and len(node["args"]) == 3 and all(k in proof.history for k in node["args"][1:])):
                selected.append(name)
                if query_dag:
                    # Only Q inherits last-row demand. Never follow K or V
                    # into the append-only history, even at a branch join.
                    demanded.add(node["args"][0])
                    continue
            break
        if (node["op"] not in allowed or proof.axes[i] != "rows"
                or name in proof.history or name not in demanded
                or (node["op"] in ("add", "mul") and any(a in graph.constants for a in node["args"]))):
            break
        selected.append(name)
        if not projections:
            demanded.clear()
        demanded.update(node["args"])
    return selected[::-1]


def ring_pages(capacity, block, windows):
    """Count payload slots at a page boundary while the last turn is pinned."""
    width = 16
    full = (capacity+width-1)//width
    run = (block+width-1)//width
    result = {}
    for name, window in windows.items():
        prior = (block+window-1+width-1)//width
        # New writes remain contiguous even when the tail of the ring
        # cannot fit the whole block. At most run-1 slots are skipped.
        slots = prior+run+(run-1)
        if slots < full:
            result[name] = slots
    return result


LINEAR_PROVIDERS = {
    "cublas": "cublas",
    "cublas-prefill": {"prefill": "cublas", "decode": "native"},
    "cublas-prefill-packed": {"prefill": "cublas", "decode": "native", "decode_layout": "packed"},
    "cublas-prefill-shared": {"prefill": "cublas", "decode": "native", "decode_layout": "packed",
                              "prefill_storage": "shared"},
    "cublas-decode": {"prefill": "native", "decode": "cublas"},
}


def valid_binding(binding, limit):
    if not isinstance(binding, dict) or "min_rows" not in binding:
        return binding in LINEAR_PROVIDERS.values()
    minimum = binding["min_rows"]
    return (type(minimum) is int and type(limit) is int and 2 <= minimum <= limit
            and binding == dict(LINEAR_PROVIDERS["cublas-prefill-shared"], min_rows=minimum))


def provider_bindings(weights, mode, *, min_rows=None, limit=None):
    binding = LINEAR_PROVIDERS[mode]
    if min_rows is not None:
        if mode != "cublas-prefill-shared" or not valid_binding(dict(binding, min_rows=min_rows), limit):
            raise ValueError("expected shared prefill threshold between 2 and prefill_rows")
        binding = dict(binding, min_rows=min_rows)
    return {w: binding.copy() if isinstance(binding, dict) else binding for w in sorted(weights)}


def linear_weights(nodes, plan):
    """Group linear users by physical weight, preserving private fused layouts."""
    table = {f"n{i}": node for i, node in enumerate(nodes)}
    parallel = plan.get("parallel_linear", {})
    fused = set(parallel) | set(parallel.values())
    for product in plan.get("paired_gates", ()):
        gate = plan["silu_mul"][product]
        fused.update(table[gate]["args"])
        fused.update(arg for arg in table[product]["args"] if arg != gate)
    reserved = {table[name]["args"][1] for name in fused}
    groups = {}
    for name, node in table.items():
        if node["op"] == "linear" and node["args"][1] not in reserved:
            groups.setdefault(node["args"][1], set()).add(name)
    return groups


def packed_prefill_weights(groups, plan, mapping, constants):
    """Reserve a second layout only for packable weights with a multi-row reader."""
    tail = set(plan.get("last_rows", ())) | {plan.get("last_logits")}
    allowed = pairing_weights(mapping, constants)
    return {weight for weight, readers in groups.items() if weight in allowed and readers - tail}


def read_logical_graph(folder):
    """Only accept inert graph data. Never infer target capabilities from it."""
    record = json.loads((folder/"graph.json").read_bytes())
    if (not isinstance(record, dict) or record.get("schema") != "bf16-graph-v1"
            or set(record) != {"schema", "graph", "sources", "graph_sha256", "weights_sha256"}
            or not isinstance(record["sources"], dict) or (folder/"package").exists()
            or (folder/"mapping.json").exists()):
        raise ValueError("invalid logical graph envelope")
    ir = record["graph"]
    if (not isinstance(ir, dict) or set(ir) != {"version", "dtype", "constants", "nodes"}
            or not isinstance(ir["nodes"], list) or any(n["op"] == "native" for n in ir["nodes"])
            or graph_digest(ir) != record["graph_sha256"]):
        raise ValueError("invalid logical graph or digest")
    return ir, {k: record[k] for k in ("graph_sha256", "weights_sha256")}


def target_report(folder, identity, worker=None):
    """Read target hints separately from logical graph data."""
    record = json.loads((folder/"target.json").read_bytes())
    if (not isinstance(record, dict) or record.get("schema") != "graph-target-v1"
            or set(record) != {"schema", "worker_sha256", "capabilities"}):
        raise ValueError("invalid graph target report")
    worker_id = record["worker_sha256"]
    if not isinstance(worker_id, str) or len(worker_id) != 64 or len(bytes.fromhex(worker_id)) != 32:
        raise ValueError("invalid target worker digest")
    target = record["capabilities"]
    verify_mapping(target, identity["graph_sha256"], identity["weights_sha256"])
    if worker is not None:
        from .artifacts import sha
        if sha(worker) != record["worker_sha256"]:
            raise ValueError("target worker changed")
    return target


def planning_graph(folder):
    if (folder/"graph.json").exists():
        return read_logical_graph(folder)[0]
    return json.loads((folder/"package/muxrt_model.json").read_bytes())["targets"]["cuda"]["worker_options"]["graph"]


def planning_mapping(folder):
    if (folder/"graph.json").exists():
        _, identity = read_logical_graph(folder)
        return target_report(folder, identity) if (folder/"target.json").exists() else identity
    return json.loads((folder/"mapping.json").read_bytes())


def graph_command(host):
    """Use the offline importer paired with this native runtime."""
    runtime = Path(host).resolve()
    return [str(runtime.with_name("axonmill-graph")), "--muxrt", str(runtime)]


def prepare_base(host, source, folder, **kwargs):
    """Use data-only preparation when advertised by the installed adapter."""
    adapter = Path(host).resolve().parent.parent/"libexec/muxrt-graph"
    marker = adapter/"target-ir-v1"
    flags = []
    if marker.is_file():
        if marker.read_text().strip() != "graph-target-v1":
            raise ValueError("unknown graph target protocol")
        flags.append("--prepare-ir")
    subprocess.run([*graph_command(host), source, folder, *flags], check=True, **kwargs)
    if flags:
        _, identity = read_logical_graph(Path(folder))
        target_report(Path(folder), identity, adapter/"worker")


def plan_ir(args):
    if not (args.source/"graph.json").is_file():
        raise ValueError("expected a bf16-graph-v1 directory")
    plan = compile_plan(args.source, greedy=args.greedy, prefill_rows=args.prefill_rows,
                        fuse=not args.no_fusion)
    with args.output.open("x") as out:
        out.write(json.dumps(plan, sort_keys=True, allow_nan=False)+"\n")


def compile_plan(folder, force_replay=False, *, greedy=False, prefill_rows=128, fuse=True,
                 all_logits=False, pair_projections=False, diagnostic_logits_bytes=None, fuse_rms_rotary=False,
                 terminal_projections=False, skip_prompt_logits=False, fuse_residual_rms=False,
                 window_history=False, ring_history=False, compact_scores=False, parallel_linear=False, linear_provider=None,
                 linear_min_rows=None,
                 coalesce_rows=None):
    """Read data only. Never load a worker, model code or a Python runtime binding."""
    folder = Path(folder)
    if (folder/"graph.json").exists():
        package = folder
        ir, mapping = read_logical_graph(folder)
        if (pair_projections or parallel_linear or linear_provider) and (folder/"target.json").exists():
            mapping = target_report(folder, mapping)
    else:
        package = folder/"package"
        manifest = json.loads((package/"muxrt_model.json").read_text())
        if manifest["abi"] != 1:
            raise ValueError("expected an unoptimized BF16 graph v1")
        ir = manifest["targets"]["cuda"]["worker_options"]["graph"]
        path = folder/"mapping.json"
        mapping = None
        if path.exists():
            mapping = json.loads(path.read_bytes())
            if not isinstance(mapping, dict):
                raise ValueError("invalid graph mapping")
    if ir["version"] != 1 or ir["dtype"] != "bf16" or "prefix" in ir or not ir["nodes"]:
        raise ValueError("expected an unoptimized BF16 graph v1")
    constants = ir["constants"]
    shapes = {}
    offset = 0
    for i in range(len(constants)):
        name = f"w{i}"
        value = constants[name]
        rows, cols = value["shape"]
        if (type(value["offset"]) is not int or value["offset"] != offset or
                any(type(n) is not int or not 0 < n <= 262144 for n in (rows, cols))):
            raise ValueError(f"invalid weight {name}")
        offset += rows*cols*2
        shapes[name] = [rows, cols]
    # Only causal masks need value inspection. Hash the complete artifact in
    # bounded chunks using the same open file as the row-wise proof.
    with (package / "weights.bin").open("rb") as weights:
        before = os.fstat(weights.fileno())
        if offset != before.st_size:
            raise ValueError("wrong BF16 weight extent")
        digest = hashlib.sha256()
        graph = SimpleNamespace(nodes=ir["nodes"], constants=constants, shapes=shapes,
                                weights=weights, digest=digest, extent=offset)
        proof = analyze(graph, force_replay)
        after = os.fstat(weights.fileno())
        if (after.st_size, after.st_mtime_ns, after.st_ctime_ns) != (
                offset, before.st_mtime_ns, before.st_ctime_ns):
            raise ValueError("weights changed during prefix analysis")
    if type(prefill_rows) is not int or not 1 <= prefill_rows <= 512:
        raise ValueError("prefill_rows must be in 1..512")
    if greedy:
        first, last = graph.nodes[0], graph.nodes[-1]
        if first["op"] != "embedding" or first["shape"][0] != last["shape"][0]:
            raise ValueError("generation needs token embedding and per-position logits")
        vocab = shapes[first["args"][0]][0]
        if last["shape"][1] != vocab:
            raise ValueError("logits must cover the input vocabulary")
        # Only the current logits row is consumed. Sampled IDs, not all
        # vocabulary scores, flow back to the embedding on the next turn.
        proof.history.discard(f"n{len(graph.nodes)-1}")
    # Keep K in its producer's [token, feature] layout. The attention
    # consumer can address that directory as a transpose. Never merge
    # different K and V producers merely because their extents agree.
    views = {}
    if proof.fallback is None:
        for i, axis in enumerate(proof.axes):
            if axis == "keys":
                key = f"n{i}"
                source, = graph.nodes[i]["args"]
                views[key] = source
                proof.history.remove(key)
                proof.history.add(source)
    plan = dict(version=1, graph_sha256=graph_digest(ir),
                weights_sha256=digest.hexdigest(), axes=proof.axes,
                history=sorted(proof.history), fallback=proof.fallback)
    if mapping is None:
        mapping = {}  # Standalone analysis has no device offers.
    else:
        verify_mapping(mapping, plan["graph_sha256"], plan["weights_sha256"], base=True)
    if fuse and fuse_rms_rotary and (rotations := find_rms_rotary(graph, proof)):
        plan["rms_rotary"] = rotations
    if fuse and (gates := find_gates(graph.nodes, proof)):
        plan["silu_mul"] = gates
        if pair_projections and proof.fallback is None:
            allowed = pairing_weights(mapping, constants)
            if paired := paired_gates(graph, proof, gates, allowed):
                plan["paired_gates"] = paired
    if views:
        plan["key_views"] = views
    if compact_scores and proof.scores:
        plan["score_windows"] = proof.scores
    if (window_history or ring_history) and proof.windows:
        plan["history_windows"] = proof.windows
        if ring_history:
            capacity = graph.nodes[0]["shape"][0]
            pages = ring_pages(capacity, min(capacity, prefill_rows) if greedy else 1, proof.windows)
            if pages:
                plan["history_pages"] = pages
    if greedy:
        plan["generation"] = "greedy"
        # Only proven stable prompt rows are independent of future inputs.
        # Decode depends on a sampled ID and always advances one position.
        if proof.fallback is None:
            plan["prefill_rows"] = min(prefill_rows, first["shape"][0])
            # Intermediate prompt predictions have no consumer. Request
            # narrowing only for a terminal, row-independent projection.
            if not all_logits and last["op"] == "linear" and plan["prefill_rows"] > 1:
                plan["last_logits"] = f"n{len(graph.nodes)-1}"
                if suffix := terminal_rows(graph, proof, terminal_projections):
                    plan["last_rows"] = suffix
    if coalesce_rows is not None:
        if (type(coalesce_rows) is not int or not 2 <= coalesce_rows <= plan.get("prefill_rows", 0)
                or "history_windows" in plan):
            raise ValueError("coalescing requires full incremental history and 2..prefill_rows")
        plan.update(contiguous_history=True, coalesce_rows=coalesce_rows)
    if parallel_linear:
        if not greedy or not fuse or force_replay:
            raise ValueError("parallel linear requires greedy fusion without forced replay")
        if pairs := parallel_linears(graph, proof, plan, pairing_weights(mapping, constants)):
            plan["parallel_linear"] = pairs
    if fuse_residual_rms:
        if not greedy or not fuse or force_replay:
            raise ValueError("residual RMS requires greedy fusion without forced replay")
        if residuals := find_residual_rms(graph, proof, plan):
            plan["residual_rms"] = residuals
    if skip_prompt_logits:
        if "last_logits" not in plan:
            raise ValueError("skipping prompt logits requires terminal narrowing")
        plan["skip_prompt_logits"] = True
        if start := prompt_tail(graph.nodes, proof.history):
            plan["prompt_tail"] = start
    if diagnostic_logits_bytes is not None:
        if "last_logits" not in plan:
            raise ValueError("diagnostic logits budget requires terminal narrowing")
        # Budget only the BF16 projection payload. Allocator overhead and
        # other live tensors remain in the execution engine's inspection.
        row_bytes = last["shape"][1] * 2
        if type(diagnostic_logits_bytes) is not int or diagnostic_logits_bytes < row_bytes:
            raise ValueError("diagnostic logits budget must fit one row")
        plan["diagnostic_rows"] = min(plan["prefill_rows"], diagnostic_logits_bytes // row_bytes)
    if linear_min_rows is not None and linear_provider != "cublas-prefill-shared":
        raise ValueError("linear minimum requires shared prefill")
    if linear_provider is not None:
        if linear_provider not in LINEAR_PROVIDERS or not greedy or proof.fallback is not None:
            raise ValueError("linear provider requires incremental greedy execution and a supported backend")
        weights = linear_weights(graph.nodes, plan)
        if linear_provider in ("cublas-prefill-packed", "cublas-prefill-shared"):
            weights = packed_prefill_weights(weights, plan, mapping, constants)
        if not weights:
            raise ValueError("no independent linear weights")
        plan["linear_providers"] = provider_bindings(
            weights, linear_provider, min_rows=linear_min_rows, limit=plan.get("prefill_rows"))
    return plan


def verify_import(folder, proposal, batch_size, max_session_mib=None, *, max_sessions=None, weight_hash=None):
    """Check what the installed consumer actually retained before publishing."""
    manifest = json.loads((folder / "package/muxrt_model.json").read_text())
    target = manifest["targets"]["cuda"]
    verify_target(target, proposal, batch_size, max_session_mib, max_sessions=max_sessions)
    mapping = json.loads((folder / "mapping.json").read_bytes())
    verify_mapping(mapping, graph_digest(target["worker_options"]["graph"]), proposal["weights_sha256"])
    verify_weights(folder, proposal, weight_hash=weight_hash)


def verify_weights(folder, proposal, *, weight_hash=None):
    path = folder / "package/weights.bin"
    if weight_hash is None:
        with path.open("rb") as weights:
            digest = hashlib.file_digest(weights, "sha256").hexdigest()
    else:
        digest = weight_hash(path)
    if digest != proposal["weights_sha256"]:
        raise ValueError("importer changed weights")


def verify_history(target, graph, proposal):
    """Check direct row extents and paged payloads against the selected history policy."""
    states = target["execution_plan"]["states"]
    groups = target.get("state_spec", {}).get("groups", [])
    history = set(proposal["history"])
    matrices = {f"matrix{i}": node for i, node in enumerate(graph["nodes"])
                if node.get("op") == "gated_delta" and proposal.get("fallback") is None}
    history.update(matrices)
    if proposal.get("generation"):
        history.add("sample")
    if set(states) != history or len(groups) != len(history):
        raise ValueError("importer changed state ownership")
    rings = proposal.get("history_pages", {})
    if rings:
        windows = proposal.get("history_windows", {})
        capacity = graph["nodes"][0]["shape"][0]
        allowed = ring_pages(capacity, proposal.get("prefill_rows", 1), windows)
        if any(k not in proposal["history"] or slots != allowed.get(k) for k, slots in rings.items()):
            raise ValueError("invalid ring reservation")
    # Older workers described direct leases as fully padded paged groups.
    # Accept that complete legacy layout, never a mixture for full histories.
    direct_format = None
    seen = set()
    for name, state in states.items():
        index = state["group"]
        if type(index) is not int or not 0 <= index < len(groups) or index in seen:
            raise ValueError("invalid page group")
        seen.add(index)
        group = groups[index]
        if name in matrices:
            node = matrices[name]
            length = proposal.get("prefill_rows", 1)
            expected_bytes = 4*(node["width"]+length)*node["shape"][1]
            if (group != dict(kind="recurrent", layers=1, dtype="f32", bytes_per_token=0,
                              bytes_per_seq=expected_bytes, format="delta-v1-"+name)
                    or state.get("recovery") != "replay"):
                raise ValueError("invalid recurrent matrix reservation")
            continue
        direct = group["format"] == f"direct-rows-v1-16-{name}"
        if proposal.get("contiguous_history") and name not in proposal.get("history_windows", {}):
            if direct_format is not None and direct_format != direct:
                raise ValueError("inconsistent direct history layout")
            direct_format = direct
        elif direct:
            raise ValueError("unexpected direct history layout")
        if (not direct and group["format"] != f"paged-rows-v1-16-{name}" or
                group["dtype"] != ("i32" if name == "sample" else "bf16") or
                group.get("kind") != "recurrent" or type(group.get("layers")) is not int or
                group["layers"] != 1 or type(group.get("bytes_per_token")) is not int or
                group["bytes_per_token"] != 0):
            raise ValueError("invalid page layout")
        # Only paged groups have a directory. Arena alignment is charged separately.
        if name == "sample":
            rows, row_bytes = graph["nodes"][0]["shape"][0], 4
        else:
            if not name.startswith("n") or not name[1:].isascii() or not name[1:].isdigit():
                raise ValueError("invalid history producer")
            node = int(name[1:])
            if name != f"n{node}" or node >= len(graph["nodes"]):
                raise ValueError("invalid history producer")
            rows, features = graph["nodes"][node]["shape"]
            if proposal["axes"][node] == "keys":
                rows, features = features, rows
            row_bytes = 2*features
        pages = (rows+15)//16
        slots = rings.get(name, pages)
        if (type(slots) is not int or not 1 <= slots <= pages or
                type(group.get("bytes_per_seq")) is not int or
                group["bytes_per_seq"] != (rows*row_bytes if direct else row_bytes*16*slots + 8*pages) or
                state.get("recovery") != "replay"):
            kind = "ring" if name in rings else "page"
            raise ValueError(f"importer changed {kind} reservation or recovery")


def verify_target(target, proposal, batch_size, max_session_mib=None, *, max_sessions=None):
    """Validate either an inspection or the published manifest without mutating it."""
    graph = target["worker_options"]["graph"].copy()
    proof = graph.pop("prefix")
    generation = graph.pop("generation", None)
    expected = {k: v for k, v in proposal.items()
                if k not in ("version", "graph_sha256", "weights_sha256", "generation", "history")}
    if proposal["fallback"] is None or "generation" in proposal:
        expected["page_rows"] = 16
    if (generation != proposal.get("generation") or json.dumps(proof, sort_keys=True) !=
            json.dumps(expected, sort_keys=True) or
            graph_digest(graph) != proposal["graph_sha256"]):
        raise ValueError("importer changed graph or prefix policy")
    if providers := proposal.get("linear_providers"):
        if batch_size != 1 or any(not valid_binding(v, proposal.get("prefill_rows")) for v in providers.values()):
            raise ValueError("invalid linear provider plan")
        if proposal.get("decode_graph") and any(
                not isinstance(v, dict) or v.get("decode_layout") != "packed"
                or v.get("decode") != "native" or v.get("prefill") != "cublas" for v in providers.values()):
            raise ValueError("decode graph requires packed native decode")
        groups = linear_weights(graph["nodes"], proposal)
        if not providers.keys() <= groups.keys():
            raise ValueError("unavailable linear provider weight")
        phases = target["execution_plan"]["tasks"]["forward"]["phases"]
        for phase in ("prefill", "decode"):
            ops = {n["id"]: n["op"] for n in phases[phase]["nodes"]}
            vendor = set()
            for weight, binding in providers.items():
                backend = binding if isinstance(binding, str) else binding[phase]
                for name in groups[weight]:
                    expected_op = "linear." + name[1:]
                    if backend == "cublas":
                        expected_op = "cublas_" + expected_op
                        vendor.add(name)
                    if ops.get(name) != expected_op:
                        raise ValueError("importer changed linear provider bindings")
            if vendor != {name for name, op in ops.items() if op.startswith("cublas_linear.")}:
                raise ValueError("unexpected linear provider bindings")
    for kind in ("parallel_linear", "residual_rms"):
        if not (pairs := proposal.get(kind)):
            continue
        phases = target["execution_plan"]["tasks"]["forward"]["phases"]
        if not {"prefill", "decode"} <= phases.keys():
            raise ValueError(f"invalid {kind} execution phases")
        for phase in phases.values():
            ops = {n["id"]: n["op"] for n in phase["nodes"]}
            if any(ops.get(dst) != f"{kind}.{dst[1:]}" or peer in ops for dst, peer in pairs.items()):
                raise ValueError(f"importer changed {kind} bindings")
    verify_history(target, graph, proposal)
    sessions = session_count(batch_size, max_sessions)
    memory = target["session_mib"]["$device"]
    if (type(memory) is not int or memory < 1 or type(target["max_sessions"]) is not int or
            target["max_sessions"] != sessions):
        raise ValueError("invalid session reservation")
    if max_sessions is not None or generation:
        expected_batch = {"forward": batch_size} if batch_size > 1 else {}
        if (json.dumps(target.get("step_batch", {})) != json.dumps(expected_batch)
                or target.get("open_batch", []) != list(expected_batch)):
            raise ValueError("importer changed decoder batch policy")
    if max_session_mib is not None and memory * sessions > max_session_mib:
        raise ValueError(f"session reservation {memory * sessions} MiB exceeds budget {max_session_mib} MiB")


def history_candidates(plan):
    """Remove only optional physical bounds, retaining the same logical proof."""
    baseline = {k: v for k, v in plan.items()
                if k not in ("history_windows", "history_pages", "score_windows")}
    yield "full", baseline
    if baseline != plan:
        yield "bounded", plan


def history_strategy(request):
    return history_candidates(request.plan)


def strategies():
    if not __package__:
        import sys
        root = str(Path(__file__).resolve().parents[2])
        if root not in sys.path:
            sys.path.insert(0, root)
    from axonmill.compilers import strategies as api
    return api


def session_count(batch_size, max_sessions):
    sessions = batch_size if max_sessions is None else max_sessions
    if (type(batch_size) is not int or not 1 <= batch_size <= 8
            or type(sessions) is not int or not batch_size <= sessions <= 64):
        raise ValueError("invalid batch width or session capacity")
    return sessions


def session_args(max_sessions):
    return [] if max_sessions is None else ["--max-sessions", str(max_sessions)]


def inspected_cost(report, plan, batch_size, *, max_sessions=None):
    if type(report.get("version")) is not int or report["version"] != 1:
        raise ValueError("expected graph inspection v1")
    target = report["manifest"]["targets"]["cuda"]
    mapping = report["mapping"]
    verify_target(target, plan, batch_size, max_sessions=max_sessions)
    verify_mapping(mapping, graph_digest(target["worker_options"]["graph"]), plan["weights_sha256"])
    size = mapping["workspace_bytes"]
    if (type(size) is not int or size < 1
            or (size + (1 << 20) - 1) // (1 << 20) != target["session_mib"]["$device"]):
        raise ValueError("inconsistent workspace reservation")
    return size


def inspect_candidates(host, base, plans, root, batch_size=1, *, max_sessions=None, **run_options):
    """Submit one ordered round of independent plans to the installed builder."""
    if not plans:
        raise ValueError("expected at least one plan")
    grouped = len(plans) > 1
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        source, result = Path(tmp)/"plans.json", Path(tmp)/"reports.json"
        source.write_text(json.dumps(plans if grouped else plans[0], allow_nan=False))
        subprocess.run([*graph_command(host), str(base), str(result), "--plan", str(source),
                        "--batch-size", str(batch_size), *session_args(max_sessions),
                        "--inspect-plans" if grouped else "--inspect-plan"],
                       check=True, **run_options)
        data = json.loads(result.read_bytes())
    reports = data if grouped else [data]
    if (not isinstance(reports, list) or len(reports) != len(plans)
            or not all(isinstance(r, dict) for r in reports)):
        raise ValueError("incomplete prefix inspections")
    return reports


def stream_profile(turns, placement):
    if (type(turns) is not int or not 1 <= turns <= 16
            or placement not in ("inherit", "compact", "pair")):
        raise ValueError("invalid direct stream profile")
    return dict(turns=turns, cpu_placement=placement)


def bind_stream(folder, profile):
    """Bind an explicit direct SDK policy before the package becomes visible."""
    if profile is None:
        return
    path = folder/"deploy.json"
    actual = json.loads(path.read_bytes())
    expected = dict(models=[dict(path="package", device="gpu", prewarm=False)])
    if graph_digest(actual) != graph_digest(expected):
        raise ValueError("expected an unprofiled local graph deployment")
    path.write_text(json.dumps(dict(expected, direct_stream=profile))+"\n")


def prepare_memory(plans, inspect, batch_size, *, pack_scratch=False, compact_diagnostics=False,
                   max_sessions=None):
    """Pack the live ranges of each rewritten graph before final budget admission."""
    if not (pack_scratch or compact_diagnostics):
        return plans
    if not __package__:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from axonmill.compilers.prefix_memory import compile_inspection
    return [compile_inspection(report, plan, batch_size, compact_diagnostics, max_sessions=max_sessions)
            for report, plan in zip(inspect(plans), plans, strict=True)]


def prefill_candidates(seed, capacity, ring_history):
    """Reuse one dependency proof. Recompute every width-dependent bound before packing."""
    maximum = seed["prefill_rows"]
    minimum = seed.get("coalesce_rows", 1)
    widths = {maximum, minimum, 512, 384, 256, 192, 128, 96, 64, 48, 32, 16, 8, 4, 2}
    for width in sorted(widths, reverse=True):
        if not minimum <= width <= maximum:
            continue
        plan = dict(seed, prefill_rows=width)
        if "diagnostic_rows" in seed:
            plan["diagnostic_rows"] = min(width, seed["diagnostic_rows"])
        if ring_history:
            plan.pop("history_pages", None)
            if pages := ring_pages(capacity, width, seed.get("history_windows", {})):
                plan["history_pages"] = pages
        yield plan


def seed_plan(base, options, inspect, prepare, budget, batch_size=1, max_sessions=None):
    """Select a seed block by inspected workspace, independently of timed plan selection."""
    if options.get("prefill_rows") != "auto":
        return compile_plan(base, **options), None
    if type(budget) is not int or budget < 1 or not options.get("greedy") or options.get("force_replay"):
        raise ValueError("automatic prefill requires greedy append and --max-session-mib")
    sessions = session_count(batch_size, max_sessions)
    seed = compile_plan(base, **dict(options, prefill_rows=512))
    if "prefill_rows" not in seed:
        raise ValueError("automatic prefill requires an incremental graph")
    capacity = planning_graph(base)["nodes"][0]["shape"][0]
    proposals = list(prefill_candidates(seed, capacity, options.get("ring_history")))
    plans = prepare(proposals) if prepare else proposals
    trials = []
    selected = None
    for proposal, plan, report in zip(proposals, plans, inspect(plans), strict=True):
        size = inspected_cost(report, plan, batch_size, max_sessions=max_sessions)
        total = ((size + (1 << 20) - 1) >> 20) * sessions
        trials.append(dict(rows=plan["prefill_rows"], workspace_bytes=size, total_mib=total))
        if total <= budget and selected is None:
            selected = proposal
    if selected is None:
        raise ValueError("no prefill block fits the total session budget")
    return selected, dict(schema="decoder-prefill-budget-v1", seed_rows=selected["prefill_rows"],
                          max_session_mib=budget, sessions=sessions, trials=trials)


def build_deployment(muxrt, source, output, batch_size=1, max_session_mib=None, *,
                     max_sessions=None, pack_scratch=False, compact_diagnostics=False, fit_history=False,
                     direct_stream=None,
                     providers=(), searches=(), selector=None, **options):
    """Normalize once and let the installed importer verify the plan against the same base."""
    if max_session_mib is not None and (type(max_session_mib) is not int or max_session_mib < 1):
        raise ValueError("expected a positive total session budget")
    sessions = session_count(batch_size, max_sessions)
    if direct_stream is not None:
        if not options.get("greedy"):
            raise ValueError("direct stream profile requires a greedy decoder")
        direct_stream = stream_profile(direct_stream["turns"], direct_stream["cpu_placement"])
    providers = ((history_strategy,) if fit_history else ()) + tuple(providers)
    searches = tuple(searches)
    planning = bool(providers or searches)
    if selector is not None and not planning:
        raise ValueError("selection requires at least one proposal strategy")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    command = graph_command(muxrt)
    source = source.resolve(strict=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        base, final, plan = (Path(tmp) / name for name in ("base", "final", "plan.json"))
        if source.is_dir():
            base = source
        else:
            prepare_base(muxrt, str(source), str(base))
        if fit_history:
            if any(options.get(k) for k in ("window_history", "ring_history", "compact_scores")):
                raise ValueError("automatic history selection conflicts with explicit bounds")
            options.update(ring_history=True, compact_scores=True)

        def encode(proposal):
            return (json.dumps(proposal, indent=2) + "\n").encode()

        def apply(proposal, destination):
            plan.write_bytes(encode(proposal))
            subprocess.run([*command, str(base.resolve()), str(destination), "--plan", str(plan),
                            "--batch-size", str(batch_size), *session_args(max_sessions)], check=True)

        def inspect(plans):
            return inspect_candidates(muxrt, base, plans, tmp, batch_size, max_sessions=max_sessions)

        def prepare(plans):
            return prepare_memory(plans, inspect, batch_size, pack_scratch=pack_scratch,
                                  compact_diagnostics=compact_diagnostics, max_sessions=max_sessions)

        proposal, sizing = seed_plan(base, options, inspect, prepare, max_session_mib, batch_size, max_sessions)
        if planning:
            api = strategies()
            request = api.Request(base, proposal, batch_size, max_session_mib, max_sessions)
            costs = {}
            choices = {}

            def measure(items):
                plans = prepare([candidate for _, candidate in items])
                rows = []
                for (name, _), candidate, report in zip(items, plans, inspect(plans), strict=True):
                    size = inspected_cost(report, candidate, batch_size, max_sessions=max_sessions)
                    choices[name] = candidate
                    costs[name] = size
                    rows.append(api.Candidate(name, ((size + (1 << 20) - 1) >> 20) * sessions, size))
                return rows

            selected, _ = api.evaluate_groups(request, providers, searches, measure, selector)
            proposal = choices[selected]
        else:
            proposal, = prepare([proposal])
        apply(proposal, final)
        if not (final / "deploy.json").is_file():
            raise ValueError("importer did not produce deploy.json")
        verify_import(final, proposal, batch_size, max_session_mib, max_sessions=max_sessions)
        if planning or sizing:
            expected = costs[selected] if planning else next(
                trial["workspace_bytes"] for trial in sizing["trials"] if trial["rows"] == sizing["seed_rows"])
            report = dict(version=1, manifest=json.loads((final/"package/muxrt_model.json").read_bytes()),
                          mapping=json.loads((final/"mapping.json").read_bytes()))
            if inspected_cost(report, proposal, batch_size, max_sessions=max_sessions) != expected:
                raise ValueError("workspace changed after inspection")
        if planning:
            decision = dict(version=1, workspace_bytes=costs, selected=selected,
                            fallback=proposal["fallback"], graph_sha256=proposal["graph_sha256"],
                            weights_sha256=proposal["weights_sha256"])
            decision["trial_sha256"] = {k: hashlib.sha256(encode(v)).hexdigest() for k, v in choices.items()}
            receipt = "history-choice.json" if not searches and providers == (history_strategy,) else "plan-choice.json"
            (final/receipt).write_text(json.dumps(decision, indent=2)+"\n")
        if sizing:
            (final/"prefill-budget.json").write_text(json.dumps(sizing, indent=2)+"\n")
        if plan.read_bytes() != encode(proposal):
            raise ValueError("importer changed selected prefix plan")
        plan.rename(final / "prefix-plan.json")
        bind_stream(final, direct_stream)
        final.rename(output)


def plan_arguments(parser):
    """Shared decoder options for the standalone tool and the source CLI."""
    parser.add_argument("--fit-history", action="store_true",
                        help="compare full and proven bounded history by inspected workspace bytes")
    parser.add_argument("--pack-scratch", action="store_true",
                        help="plan scratch slots from a metadata-only inspection before publishing")
    parser.add_argument("--compact-diagnostics", action="store_true",
                        help="pack scratch and fit full-logit traces into the existing slot space")
    fusion = parser.add_mutually_exclusive_group()
    fusion.add_argument("--no-fusion", action="store_true", help="keep original operator boundaries")
    fusion.add_argument("--pair-projections", action="store_true",
                        help="offer a candidate with shared-input gated linear projections")
    parser.add_argument("--linear-provider", choices=tuple(LINEAR_PROVIDERS),
                        help="use cuBLAS 13 for independent linear weights in one or both phases")
    parser.add_argument("--linear-min-rows", type=int,
                        help="use native packed execution below this shared cuBLAS prefill block size")
    parser.add_argument("--parallel-linear", action="store_true",
                        help="offer independent projections of one activation as a single plan node")
    parser.add_argument("--fuse-residual-rms", action="store_true",
                        help="offer dual-output residual addition and RMS normalization")
    parser.add_argument("--fuse-rms-rotary", action="store_true",
                        help="offer private, equal-width RMS and split-half rotary pairs")
    parser.add_argument("--ring-history", action="store_true",
                        help="reserve a fixed circular payload for bounded histories when smaller")
    parser.add_argument("--compact-scores", action="store_true",
                        help="bound score, bias and probability temporaries by their shared mask support")
    parser.add_argument("--window-history", action="store_true",
                        help="bound paged key/value history across proven static mask consumers")
    parser.add_argument("--terminal-projections", action="store_true",
                        help="offer last-row projection and pointwise branches for numerical evaluation")
    parser.add_argument("--skip-prompt-logits", action="store_true",
                        help="omit the stateless output branch on nonfinal prompt blocks")
    parser.add_argument("--all-logits", action="store_true", help="retain terminal projections for all prompt rows")
    parser.add_argument("--diagnostic-logits-bytes", type=int,
                        help="bound BF16 full-trace logits per turn without shrinking production prefill")
    parser.add_argument("--coalesce-rows", type=int,
                        help="use contiguous history and join short prompt continuations up to this length")
    parser.add_argument("--prefill-rows", type=lambda s: s if s == "auto" else int(s), default=128,
                        help="prompt block limit (1..512), or auto with --max-session-mib")


def plan_options(args):
    if args.fuse_rms_rotary and args.no_fusion:
        raise ValueError("--fuse-rms-rotary conflicts with --no-fusion")
    if args.linear_provider and (args.batch_size or 1) != 1:
        raise ValueError("linear provider requires batch size one")
    extra = {"linear_provider": args.linear_provider} if args.linear_provider else {}
    if args.linear_min_rows is not None:
        if args.linear_provider != "cublas-prefill-shared" or args.linear_min_rows < 2:
            raise ValueError("--linear-min-rows requires shared prefill and at least two rows")
        extra["linear_min_rows"] = args.linear_min_rows
    if args.coalesce_rows is not None:
        extra["coalesce_rows"] = args.coalesce_rows
    return dict(**extra, compact_scores=args.compact_scores, window_history=args.window_history, ring_history=args.ring_history,
                fuse_residual_rms=args.fuse_residual_rms, parallel_linear=args.parallel_linear,
                fuse_rms_rotary=args.fuse_rms_rotary, prefill_rows=args.prefill_rows, fuse=not args.no_fusion,
                terminal_projections=args.terminal_projections, skip_prompt_logits=args.skip_prompt_logits,
                all_logits=args.all_logits, pair_projections=args.pair_projections,
                diagnostic_logits_bytes=args.diagnostic_logits_bytes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="base package, or source graph with --muxrt")
    parser.add_argument("--muxrt", type=Path, help="installed muxrt binary for end-to-end packaging")
    parser.add_argument("--max-session-mib", type=int, help="total device session budget across all slots")
    strategies().arguments(parser)
    parser.add_argument("--max-sessions", type=int)
    parser.add_argument("--batch-size", type=int, choices=range(1, 9))
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--greedy", action="store_true", help="feed greedy token IDs into the next step")
    plan_arguments(parser)
    args = parser.parse_args()
    try:
        options = dict(plan_options(args), greedy=args.greedy)
    except ValueError as exc:
        parser.error(str(exc))
    if (args.pack_scratch or args.compact_diagnostics) and not (args.muxrt and args.greedy and not args.replay):
        parser.error("scratch planning requires --muxrt and greedy append")
    if (args.proposer or args.pipeline or args.search or args.selector) and not args.muxrt:
        parser.error("strategy selection requires --muxrt")
    if args.prefill_rows == "auto" and not args.muxrt:
        parser.error("automatic prefill requires --muxrt")
    if args.fit_history and not args.muxrt:
        parser.error("--fit-history requires --muxrt")
    if args.muxrt:
        return build_deployment(args.muxrt, args.base, args.output, args.batch_size or 1,
                                max_session_mib=args.max_session_mib, max_sessions=args.max_sessions,
                                force_replay=args.replay,
                                **strategies().callbacks(args),
                                fit_history=args.fit_history, pack_scratch=args.pack_scratch,
                                compact_diagnostics=args.compact_diagnostics, **options)
    if args.max_session_mib is not None:
        parser.error("--max-session-mib requires --muxrt")
    if args.max_sessions is not None:
        parser.error("--max-sessions requires --muxrt")
    if args.batch_size is not None:
        parser.error("--batch-size requires --muxrt")
    plan = compile_plan(args.base, args.replay, **options)
    with args.output.open("x") as stream:
        json.dump(plan, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
