"""Shared lowering for dense rank-two BF16 graphs. No framework imports."""
import errno
import hashlib
import json
import math
import os
import struct
from pathlib import Path
import shutil
import subprocess
import tempfile

from .libraries import filenames, hashes


# Matrix operands only. Source-specific scalar attributes are decoded by each frontend.
OPERANDS = {
    "input": 0, "embedding": 1, "transpose": 1, "relu": 1, "softmax": 1, "silu": 1,
    "causal_filter": 2,
    "gated_delta": 5,
    "add": 2, "mul": 2, "matmul": 2, "linear": 2, "rms": 2, "rotary": 3, "partial_rotary": 3, "causal_gqa": 3, "causal_sdpa": 3,
}


def validate_row_range(row_range):
    if row_range is not None and (len(row_range) != 2 or any(type(n) is not int for n in row_range)
                                  or not 1 <= row_range[0] < row_range[1] <= 262144):
        raise ValueError("expected 1 <= MIN < MAX <= 262144")


class _Topology:
    def __init__(self):
        self.shapes = {}
        self.constants = {}
        self.nodes = []
        self.sources = {}
        self.vectors = set()

    def define(self, name, shape, source):
        if (len(shape) != 2 or any(type(d) is not int or not 0 < d <= 262144 for d in shape)
                or math.prod(shape) > 1 << 30):
            raise ValueError(f"{source}: expected a static matrix, got {shape}")
        self.shapes[name] = list(shape)
        self.sources[name] = source
        return name

    def _declare(self, source, shape):
        vector = len(shape) == 1
        if vector:
            shape = [1, *shape]
        name = self.define(f"w{len(self.constants)}", shape, source)
        if vector:
            self.vectors.add(name)
        return name

    def input(self, source, shape):
        if self.nodes:
            raise ValueError("expected one graph input")
        return self.emit(source, "input", [], shape)

    def embedding(self, source, weight, length):
        if self.nodes or weight not in self.constants:
            raise ValueError("expected an immutable embedding at graph entry")
        return self.emit(source, "embedding", [weight], [length, self.shapes[weight][1]])

    def emit(self, source, op, args, shape=None, **attrs):
        if op == "native":
            if not 1 <= len(args) <= 16 or not attrs.get("operation"):
                raise ValueError("invalid native matrix operands")
        elif op not in OPERANDS:
            raise ValueError(f"{source}: unsupported op {op}")
        elif len(args) != OPERANDS[op]:
            raise ValueError(f"{source}: {op} requires {OPERANDS[op]} matrix operands")
        name = f"n{len(self.nodes)}"
        if any(x in self.vectors and (op != "rms" or i != 1) for i, x in enumerate(args)):
            raise ValueError(f"{source}: vectors are only supported as RMS scales")
        if op not in ("input", "embedding"):
            a = self.shapes[args[0]]
            if op == "linear":
                b = self.shapes[args[1]]
                if args[1] not in self.constants or a[1] != b[1] or a[0] > 65535:
                    raise ValueError(f"{source}: expected [out,in] projection")
                shape = [a[0], b[0]]
            elif op == "rms":
                if type(attrs.get("eps")) not in (float, int):
                    raise ValueError(f"{source}: expected numeric epsilon")
                eps = struct.unpack("f", struct.pack("f", attrs["eps"]))[0]
                width = attrs.get("width", a[1])
                if (type(width) is not int or width <= 0 or a[1] % width
                        or not math.isfinite(eps) or eps <= 0 or args[1] not in self.constants
                        or self.shapes[args[1]] != [1, width]):
                    raise ValueError(f"{source}: invalid RMS normalization")
                attrs["eps"] = eps
                shape = a
            elif op == "gated_delta":
                width = attrs.get("width")
                q, k, v, decay, gain = (self.shapes[x] for x in args)
                if (type(width) is not int or not 1 <= width <= 128 or any(x in self.constants for x in args)
                        or q != k or decay != gain or v[0] != q[0] or decay[0] != q[0]
                        or q[1] % width or decay[1] % (q[1]//width) or v[1] % decay[1]):
                    raise ValueError(f"{source}: incompatible matrix recurrence heads")
                shape = v
            elif op == "causal_filter":
                if args[0] in self.constants or args[1] not in self.constants or self.shapes[args[1]][1] != a[1]:
                    raise ValueError(f"{source}: invalid causal filter channels")
                shape = a
            elif op in ("rotary", "partial_rotary"):
                table = self.shapes[args[1]]
                width = attrs.get("width") if op == "partial_rotary" else table[1]
                if (type(width) is not int or width <= 0 or a[1] % width or
                        (op == "partial_rotary" and table[1] >= width) or
                        table[0] != a[0] or table[1] % 2 or
                        any(x not in self.constants or self.shapes[x] != table for x in args[1:])):
                    raise ValueError(f"{source}: invalid rotary tables")
                shape = a
            elif op in ("causal_gqa", "causal_sdpa"):
                width = attrs["width"]
                kv = self.shapes[args[1]]
                if (type(width) is not int or not 1 <= width <= 256 or kv[1] % width or
                        a[1] % kv[1] or a[0] != kv[0] or kv != self.shapes[args[2]] or
                        a[0] > 8192 or any(x in self.constants for x in args)):
                    raise ValueError(f"{source}: incompatible causal attention")
                shape = a
            elif op == "matmul":
                b = self.shapes[args[1]]
                if a[1] != b[0]:
                    raise ValueError(f"{source}: incompatible matrix product")
                shape = [a[0], b[1]]
            elif op == "transpose":
                shape = a[::-1]
            elif op in ("add", "mul", "relu", "softmax", "silu", "native"):
                if any(self.shapes[x] != a for x in args):
                    raise ValueError(f"{source}: broadcasting unsupported")
                shape = a
        self.define(name, shape, source)
        self.nodes.append(dict(op=op, args=args, shape=list(shape), **attrs))
        return name


class SourceGraph(_Topology):
    """Hold framework references until the output fixes native weight order."""

    def __init__(self):
        super().__init__()
        self._transposed = {}
        self._materialized = {}

    def _matrix(self, name):
        if name not in self._transposed:
            return name
        if name not in self._materialized:
            self._materialized[name] = super().emit(self.sources[name], "transpose", [self._transposed[name]])
        return self._materialized[name]

    def emit(self, source, op, args, shape=None, **attrs):
        # A weight view may precede even the token Gather. Defer it until
        # the consumer decides whether it needs an actual matrix.
        if op == "transpose" and len(args) == 1 and args[0] in self.constants and args[0] not in self.vectors:
            view = self.define(f"t{len(self._transposed)}", self.shapes[args[0]][::-1], source)
            self._transposed[view] = args[0]
            return view
        if (op == "matmul" and len(args) == 2 and args[1] in self._transposed and self.shapes[args[0]][0] <= 65535
                and args[0] not in self.constants and args[0] not in self._transposed):
            return super().emit(source, "linear", [args[0], self._transposed[args[1]]])
        return super().emit(source, op, [self._matrix(x) for x in args], shape, **attrs)

    def bind(self, source, shape, read):
        return self.bind_chunks(source, shape, lambda: (read(),))

    def bind_chunks(self, source, shape, chunks):
        name = self._declare(source, shape)
        self.constants[name] = chunks
        return name

    def _weight_order(self, nodes):
        # Keep first-use order unless an earlier odd-sized tensor would
        # misalign a projection. Moving whole 16-byte multiples to the
        # front cannot disturb the alignment of any other constant.
        order = dict.fromkeys(x for node in nodes for x in node["args"] if x in self.constants)
        projections = {node["args"][1] for node in nodes if node["op"] == "linear"}
        front, rest = [], []
        offset = 0
        for x in order:
            size = 2*math.prod(self.shapes[x])
            if x in projections and offset % 16 and not size % 16:
                front.append(x)
            else:
                rest.append(x)
            offset += size
        return front + rest

    def finish(self, result, *, row_range=None):
        # Slice back from the actual output before assigning weight IDs.
        result = self._matrix(result)
        live = {result}
        for i in reversed(range(len(self.nodes))):
            if f"n{i}" in live:
                live.update(self.nodes[i]["args"])
        if "n0" not in live or self.nodes[0]["op"] not in ("input", "embedding"):
            raise ValueError("output must depend on the graph input")
        out, refs = Graph(), {}
        nodes = {f"n{i}": node for i, node in enumerate(self.nodes) if f"n{i}" in live}
        for x in self._weight_order(nodes.values()):
            refs[x] = out.bind_chunks(self.sources[x], self.shapes[x], self.constants[x])
        for old, node in nodes.items():
            args = [refs[x] for x in node["args"]]
            attrs = {k: node[k] for k in ("eps", "width", "operation", "library") if k in node}
            refs[old] = out.emit(self.sources[old], node["op"], args, node["shape"], **attrs)
        if row_range is not None:
            out.row_range = list(row_range)
        return out


class Graph(_Topology):
    """Retain only live readers in native order. Hash and package the same stream."""

    def __init__(self):
        super().__init__()
        self._readers = []
        self.size = 0

    def bind_chunks(self, source, shape, chunks):
        name = self._declare(source, shape)
        shape = self.shapes[name]
        size = 2*math.prod(shape)
        self.constants[name] = dict(offset=self.size, shape=shape.copy())
        self._readers.append((source, size, chunks))
        self.size += size
        return name

    def weight(self, source, shape, data):
        data = bytes(data)
        if len(data) != 2*math.prod(shape):
            raise ValueError(f"{source}: wrong BF16 extent")
        return self.bind_chunks(source, shape, lambda: (data,))

    def _chunks(self):
        for reader in self._readers:
            yield from self._checked(*reader)

    def identity(self):
        return dict(graph_sha256=_digest(self.logical_graph()),
                    weights_sha256=_consume_weights(self._chunks())[1])

    @staticmethod
    def _checked(source, remaining, chunks):
        for data in chunks():
            remaining -= memoryview(data).nbytes
            if remaining < 0:
                raise ValueError(f"{source}: wrong BF16 extent")
            yield data
            del data
        if remaining:
            raise ValueError(f"{source}: wrong BF16 extent")

    def logical_graph(self):
        graph = dict(version=1, dtype="bf16", constants=self.constants, nodes=self.nodes)
        if hasattr(self, "row_range"):
            graph["row_range"] = self.row_range
        return graph

    def export_ir(self, destination, *, inspect_worker=None):
        """Publish graph data with an optional, separate target capability report."""
        destination = Path(destination)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        ir = self.logical_graph()
        if "row_range" in ir or any(n["op"] == "native" for n in self.nodes):
            raise ValueError("expected a fixed-shape graph without native bindings")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            root = Path(tmp)
            _, digest = _stage_weights(self._chunks(), root/"weights.bin")
            record = dict(schema="bf16-graph-v1", graph=ir, sources=self.sources,
                          graph_sha256=_digest(ir), weights_sha256=digest)
            (root/"graph.json").write_text(json.dumps(record, sort_keys=True, allow_nan=False)+"\n")
            if inspect_worker is not None:
                worker = Path(inspect_worker).resolve(strict=True)
                _, identity = _consume_weights(_file_chunks(worker))
                declared = _prepare(ir, None, 1)
                request = _request(ir, 1)
                info, = _inspect(root, worker, [request])
                _validate_inspection(request, info, None, declared)
                mapping = _capabilities(request["options"], info, record["graph_sha256"], digest)
                if _consume_weights(_file_chunks(worker))[1] != identity:
                    raise ValueError("target worker changed during inspection")
                target = dict(schema="graph-target-v1", worker_sha256=identity,
                              capabilities=dict(mapping, stage_exports=True))
                (root/"target.json").write_text(json.dumps(target, sort_keys=True, allow_nan=False)+"\n")
            root.rename(destination)

    def package(self, destination, worker, *, plan=None, batch_size=1, max_sessions=None, max_iterations=None, native=None):
        graph = self.logical_graph()
        if max_iterations is not None:
            graph["max_iterations"] = max_iterations
        _package(graph, self.sources, self._chunks(), destination, worker, plan, batch_size, native=native, max_sessions=max_sessions)


def _digest(ir):
    return hashlib.sha256(json.dumps(ir, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _read_base(base, plan):
    """Rebuild from inert logical data only. Ignore all previous executable and runtime settings."""
    base = Path(base)
    if (base/"graph.json").exists():
        record = json.loads((base/"graph.json").read_bytes())
        if (not isinstance(record, dict) or record.get("schema") != "bf16-graph-v1"
                or set(record) != {"schema", "graph", "sources", "graph_sha256", "weights_sha256"}
                or not isinstance(record["sources"], dict) or (base/"package").exists()
                or (base/"mapping.json").exists()):
            raise ValueError("invalid logical graph envelope")
        ir = record["graph"]
        if (not isinstance(ir, dict) or set(ir) != {"version", "dtype", "constants", "nodes"}
                or ir["version"] != 1 or ir["dtype"] != "bf16" or not isinstance(ir["nodes"], list)
                or not ir["nodes"] or any(n["op"] == "native" for n in ir["nodes"])
                or record["graph_sha256"] != _digest(ir)):
            raise ValueError("invalid logical BF16 graph")
        if not isinstance(plan, dict) or any(record[k] != plan.get(k) for k in ("graph_sha256", "weights_sha256")):
            raise ValueError("logical graph does not match plan")
        return base, ir, record["sources"]
    package = base/"package"
    manifest = json.loads((package/"muxrt_model.json").read_bytes())
    mapping = json.loads((base/"mapping.json").read_bytes())
    try:
        ir = manifest["targets"]["cuda"]["worker_options"]["graph"]
        sources = mapping["sources"]
        if (manifest["abi"] != 1 or manifest["model"] != "graph" or not isinstance(sources, dict)
                or set(ir) - {"row_range", "max_iterations"} != {"version", "dtype", "constants", "nodes"}
                or ir["version"] != 1 or ir["dtype"] != "bf16" or not isinstance(ir["nodes"], list)):
            raise ValueError("expected an unplanned BF16 graph v1")
    except (KeyError, TypeError) as error:
        raise ValueError("invalid base graph package") from error
    if not isinstance(plan, dict):
        raise ValueError("base graph requires a plan")
    for key in ("graph_sha256", "weights_sha256"):
        if key not in mapping or mapping[key] != plan.get(key):
            raise ValueError(f"base mapping mismatch: {key}")
    return package, ir, sources


def apply_plan(base, destination, worker, *, plan, batch_size=1, max_sessions=None):
    package, ir, sources = _read_base(base, plan)
    _package(ir, sources, _file_chunks(package/"weights.bin"), destination, worker, plan, batch_size, max_sessions=max_sessions)


def inspect_plan(base, worker, *, plan, batch_size=1, max_sessions=None):
    """Inspect a candidate against inert base weights without staging another deployment."""
    return inspect_plans(base, worker, plans=[plan], batch_size=batch_size, max_sessions=max_sessions)[0]


def inspect_plans(base, worker, *, plans, batch_size=1, max_sessions=None):
    """Check a group of plans against one open weight revision, without staging them."""
    return _inspect_plans(base, worker, plans, batch_size, max_sessions)


def _inspect_plans(base, worker, plans, batch_size, max_sessions, *, stage=None, widths=None):
    if not isinstance(plans, list) or not plans or not all(isinstance(p, dict) for p in plans):
        raise ValueError("expected a nonempty list of prefix plans")
    exported = isinstance(base, Graph)
    if exported:
        if stage is None:
            raise ValueError("export trials require private staging")
        package, ir, sources = stage.parent, base.logical_graph(), base.sources
    else:
        package, ir, sources = _read_base(base, plans[0])
    path = package/"weights.bin"
    worker = Path(worker).resolve(strict=True)
    prepared = []
    sizes = [batch_size]*len(plans) if widths is None else widths
    for plan, width in zip(plans, sizes, strict=True):
        if any(plan.get(key) != plans[0].get(key) for key in ("graph_sha256", "weights_sha256")):
            raise ValueError("mixed graph or weights_sha256 in plan group")
        # _prepare adds only top-level generation and prefix fields.
        graph = ir.copy()
        declared = _prepare(graph, plan, width)
        prepared.append((_request(graph, width, max_sessions=max_sessions), declared))

    def revision(stat):
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    reports = []
    if exported:
        # The export reader supplies the private trial bytes exactly once.
        size, digest = _stage_weights(base._chunks(), stage)
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        if exported:
            if size != before.st_size:
                raise ValueError("weights changed during staging")
        elif stage is None:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        else:
            # One open revision supplies both the inspection digest and all
            # private trials. No second pass through the caller's weights.
            size, digest = _stage_weights(iter(lambda: stream.read(1 << 20), b""), stage)
            if size != before.st_size:
                raise ValueError("weights changed during staging")
        if plans[0].get("weights_sha256") != digest:
            raise ValueError("prefix plan mismatch: weights_sha256")
        requests = [request for request, _ in prepared]
        if widths is None:
            results = _inspect(package, worker, requests, base=ir)
        else:
            # prefix_variants_v1 shares a single worker batch policy. A
            # distinct width must receive its own native resource inspection.
            results = [_inspect(package, worker, [request])[0] for request in requests]
        if revision(before) != revision(path.stat()) or revision(before) != revision(os.fstat(stream.fileno())):
            raise ValueError("weights changed during inspection")
        for plan, (request, declared), info in zip(plans, prepared, results, strict=True):
            manifest, mapping = _describe(request, info, sources, plan, declared, before.st_size, digest)
            reports.append(dict(version=1, manifest=manifest, mapping=mapping))
    return reports


def _file_chunks(path):
    with path.open("rb") as src:
        while chunk := src.read(1 << 20):
            yield chunk


def _consume_weights(chunks, dest=None):
    digest = hashlib.sha256()
    size = 0
    for chunk in chunks:
        if dest is not None:
            dest.write(chunk)
        digest.update(chunk)
        size += memoryview(chunk).nbytes
        del chunk
    return size, digest.hexdigest()


def _stage_weights(chunks, path):
    with path.open("xb") as dest:
        return _consume_weights(chunks, dest)


_PLAN_ENVELOPE = {"version", "graph_sha256", "weights_sha256", "generation", "history"}
_PREFIX_FIELDS = {
    "linear_providers", "linear_dispatch",
    "axes", "fallback", "decode_graph", "reserved_session", "contiguous_history", "coalesce_rows", "scratch_slots", "key_views", "history_windows", "history_pages",
    "score_windows", "parallel_linear", "rms_rotary", "residual_rms", "silu_mul", "paired_gates",
    "prefill_rows", "last_logits", "skip_prompt_logits", "prompt_tail", "last_rows", "diagnostic_rows",
}


def _prepare(ir, plan, batch_size):
    if type(batch_size) is not int or not 1 <= batch_size <= 8:
        raise ValueError("expected batch size 1..8")
    if "row_range" in ir and plan is not None:
        raise ValueError("bounded row graphs require forward execution")
    declared = set()
    if "max_iterations" in ir:
        bound = ir["max_iterations"]
        nodes = ir["nodes"]
        if (plan is not None or type(bound) is not int or not 2 <= bound < 2**32
                or len(nodes) < 2 or nodes[0]["op"] != "input" or nodes[0]["shape"] != nodes[-1]["shape"]):
            raise ValueError("iteration requires matching input and output matrices and a bounded step count")
        declared.add("carry")
    if plan is not None:
        if not isinstance(plan, dict) or type(plan.get("version")) is not int or plan["version"] != 1:
            raise ValueError("unsupported prefix plan version")
        if plan.get("graph_sha256") != _digest(ir):
            raise ValueError("prefix plan mismatch: graph_sha256")
        axes, history, fallback = (plan.get(k) for k in ("axes", "history", "fallback"))
        if (not isinstance(axes, list) or len(axes) != len(ir["nodes"])
                or not all(isinstance(x, str) for x in axes)
                or not isinstance(history, list) or not all(isinstance(x, str) for x in history)
                or len(set(history)) != len(history) or "fallback" not in plan
                or (fallback is not None and (not isinstance(fallback, str) or not fallback or history))):
            raise ValueError("invalid prefix plan layout")
        if "sample" in history:
            raise ValueError("sample state is owned by the generation plan")
        declared.update(history)
        if fallback is None:
            declared.update(f"matrix{i}" for i, node in enumerate(ir["nodes"]) if node.get("op") == "gated_delta")
        # Consume the envelope once. Reject unrecognized optimizer requests
        # rather than publishing a deployment with a silently reduced policy.
        proof = {k: v for k, v in plan.items() if k not in _PLAN_ENVELOPE}
        unknown = proof.keys() - _PREFIX_FIELDS
        if unknown:
            raise ValueError(f"unsupported prefix plan fields: {sorted(map(str, unknown))}")
        if "reserved_session" in proof and (proof["reserved_session"] is not True
                or proof.get("decode_graph") is not True):
            raise ValueError("reserved session requires decode graph replay")
        if "decode_graph" in proof and (proof["decode_graph"] is not True or batch_size != 1
                or proof.get("contiguous_history") is not True or not proof.get("prefill_rows")
                or "history_windows" in proof
                or any(node["op"] == "native" for node in ir["nodes"])):
            raise ValueError("invalid decode graph plan")
        if "coalesce_rows" in proof and (proof.get("contiguous_history") is not True
                or "history_windows" in proof or type(proof["coalesce_rows"]) is not int
                or type(proof.get("prefill_rows")) is not int
                or not 2 <= proof["coalesce_rows"] <= proof["prefill_rows"]):
            raise ValueError("invalid prompt coalescing limit")
        if "contiguous_history" in proof and (proof["contiguous_history"] is not True
                or plan.get("generation") != "greedy" or fallback is not None):
            raise ValueError("invalid contiguous history plan")
        if "linear_dispatch" in proof:
            dispatch = proof["linear_dispatch"]
            if (not isinstance(dispatch, dict) or set(dispatch) != {"version", "multiprocessors", "choices"}
                    or type(dispatch["version"]) is not int or dispatch["version"] != 1
                    or type(dispatch["multiprocessors"]) is not int or not 1 <= dispatch["multiprocessors"] <= 65535
                    or not isinstance(dispatch["choices"], dict) or not dispatch["choices"]
                    or any(type(i) is not int or i not in (1, 2) for i in dispatch["choices"].values())
                    or batch_size != 1 or fallback is not None or plan.get("generation") != "greedy"
                    or not proof.get("prefill_rows")):
                raise ValueError("invalid linear dispatch")
        if "linear_providers" in proof:
            providers = proof["linear_providers"]
            choices = ("cublas", dict(prefill="cublas", decode="native"), dict(prefill="native", decode="cublas"),
                       dict(prefill="cublas", decode="native", decode_layout="packed"),
                       dict(prefill="cublas", decode="native", decode_layout="packed", prefill_storage="shared"))
            if "decode_graph" in proof and (not isinstance(providers, dict) or any(
                    not isinstance(b, dict) or b.get("decode_layout") != "packed"
                    or b.get("prefill") != "cublas" or b.get("decode") != "native"
                    for b in providers.values())):
                raise ValueError("decode graph requires packed native decode")
            if "linear_dispatch" in proof:
                for key in dispatch["choices"]:
                    shape = json.loads(key)
                    if not isinstance(shape, list) or len(shape) != 5 or shape[1] != 1:
                        raise ValueError("combined linear dispatch requires single-row choices")

            def valid_provider(binding):
                if "linear_dispatch" in proof and (not isinstance(binding, dict) or binding.get("decode_layout") != "packed"):
                    return False
                if not isinstance(binding, dict) or "min_rows" not in binding:
                    return binding in choices
                minimum = binding["min_rows"]
                return (type(minimum) is int and type(proof.get("prefill_rows")) is int
                        and 2 <= minimum <= proof["prefill_rows"]
                        and binding == dict(choices[-1], min_rows=minimum))

            if (not isinstance(providers, dict) or not providers or batch_size != 1 or fallback is not None
                    or plan.get("generation") != "greedy" or not proof.get("prefill_rows")
                    or any(k not in ir["constants"] or not valid_provider(v) for k, v in providers.items())):
                raise ValueError("invalid linear provider plan")
        if "parallel_linear" in proof:
            pairs = proof["parallel_linear"]
            if (fallback is not None or not isinstance(pairs, dict) or not pairs
                    or any(not isinstance(peer, str) for peer in pairs.values())
                    or len(set(pairs).union(pairs.values())) != 2 * len(pairs)
                    or not set(pairs).union(pairs.values()) <= {f"n{i}" for i in range(len(axes))}):
                raise ValueError("invalid parallel linear pairs")
        if "scratch_slots" in plan:
            assignments = plan["scratch_slots"]
            if (not isinstance(assignments, list) or len(assignments) > len(axes)
                    or any(type(i) is not int or i < 0 or i >= len(assignments) for i in assignments)):
                raise ValueError("invalid prefix scratch slots")
        if fallback is None or "generation" in plan:
            proof["page_rows"] = 16
        if "generation" in plan:
            ir["generation"] = plan["generation"]
            declared.add("sample")
        ir["prefix"] = proof
    return declared


def _request(ir, batch_size, native=False, *, max_sessions=None):
    options = dict(graph=ir)
    if native:
        options["operator_abi"] = 2 if len(filenames(ir)) > 1 else 1
    sessions = batch_size if max_sessions is None else max_sessions
    if type(sessions) is not int or not batch_size <= sessions <= 64:
        raise ValueError("expected max sessions between batch size and 64")
    if sessions != batch_size and (ir.get("generation") != "greedy"
                                   or ir["prefix"].get("fallback") is not None
                                   or not ir["prefix"].get("prefill_rows")):
        raise ValueError("independent session capacity requires incremental greedy generation")
    if sessions != 1 and ir.get("prefix", {}).get("decode_graph"):
        raise ValueError("decode graph requires one session")
    policy = dict(max_sessions=sessions)
    if batch_size > 1:
        policy.update(step_batch={"forward": batch_size}, open_batch=["forward"])
    return dict(options=options, **policy)


def _inspect(folder, worker, requests, *, base=None):
    # Only the explicitly supplied trusted worker may inspect the inert base.
    request = requests[0]
    grouped = len(requests) > 1
    mode = "--inspect-plans" if grouped else "--inspect-graph"
    if grouped:
        variants = [{k: v for k, v in row["options"]["graph"].items() if k in ("prefix", "generation")}
                    for row in requests]
        request = dict(request, options=dict(graph=base), prefix_variants_v1=variants)
    result = subprocess.run([worker, mode, folder], input=json.dumps(request), text=True,
                            capture_output=True, timeout=120*len(requests))
    if result.returncode:
        raise ValueError(f"graph inspection failed: {result.stderr.strip()}")
    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise ValueError(f"rebuild the worker with {mode} support") from error
    rows = data if grouped else [data]
    if not isinstance(rows, list) or len(rows) != len(requests) or not all(isinstance(r, dict) for r in rows):
        raise ValueError("incomplete graph inspection")
    return rows


def resident_device_mib(weight_bytes):
    """One CUDA worker overhead plus all simultaneously resident weight storage."""
    return 448 + (weight_bytes + (1 << 20) - 1) // (1 << 20)


def prefill_weight_bytes(graph):
    """Private copies coexist. Serial prefill readers reuse one temporary matrix."""
    owned = shared = 0
    for name, binding in graph.get("prefix", {}).get("linear_providers", {}).items():
        if not isinstance(binding, dict) or binding.get("decode_layout") != "packed":
            continue
        size = 2 * math.prod(graph["constants"][name]["shape"])
        if binding.get("prefill_storage") == "shared":
            shared = max(shared, size)
        else:
            owned += size
    return owned + shared


def _validate_inspection(request, info, plan, declared):
    """Validate the worker response without creating a deployment."""
    ir = request["options"]["graph"]
    batch_size = request.get("step_batch", {}).get("forward", 1)
    if "max_iterations" in ir and info.get("max_iterations") != ir["max_iterations"]:
        raise ValueError("worker did not confirm iteration limit")
    if "row_range" in ir and info.get("row_range") != ir["row_range"]:
        raise ValueError("worker did not confirm graph row range")
    if info.get("version") != 1 or set(info["execution_plan"]["states"]) != declared:
        raise ValueError("graph inspection disagrees with declared history")
    if "row_range" in ir and batch_size > 1 and info.get("row_batch") != batch_size:
        raise ValueError("worker did not confirm row batch width")
    if plan is not None and "linear_dispatch" in plan and info.get("linear_dispatch") != plan["linear_dispatch"]:
        raise ValueError("worker did not confirm linear dispatch")
    if "linear_providers" in ir.get("prefix", {}) and info.get("linear_providers") != ir["prefix"]["linear_providers"]:
        raise ValueError("worker did not confirm linear provider")
    if (plan is not None and "decode_graph" in plan and "linear_providers" in plan
            and info.get("graph_prefill") is not True):
        raise ValueError("worker did not confirm graph prefill")
    if (plan is not None and "decode_graph" in plan and "parallel_linear" not in plan
            and info.get("unpaired_decode_graph") is not True):
        raise ValueError("worker did not confirm unpaired decode graph")
    if plan is not None and "coalesce_rows" in plan and info.get("coalesce_rows") != plan["coalesce_rows"]:
        raise ValueError("worker did not confirm prompt coalescing limit")
    if plan is not None and "prompt_tail" in plan and info.get("prompt_tail") != plan["prompt_tail"]:
        raise ValueError("worker did not confirm prompt tail")
    for flag in ("skip_prompt_logits", "contiguous_history", "decode_graph", "reserved_session"):
        if plan is not None and flag in plan and info.get(flag) is not True:
            raise ValueError(f"worker did not confirm {flag}")
    if plan is not None and "last_rows" in plan and (
            "last_rows" not in info or info["last_rows"] != plan["last_rows"]):
        raise ValueError("worker did not confirm terminal suffix")
    for field in ("history_windows", "history_pages", "score_windows"):
        if plan is not None and field in plan and (
                not isinstance(plan[field], dict) or not plan[field]
                or any(type(n) is not int or n <= 0 for n in plan[field].values())
                or info.get(field) != plan[field]):
            raise ValueError("worker did not confirm "+field.replace("_", " "))
    if plan is not None and "scratch_slots" in plan and info.get("scratch_assignments") != plan["scratch_slots"]:
        raise ValueError("worker did not bind requested scratch slots")
    for kind, label in (("parallel_linear", "parallel linear"), ("rms_rotary", "RMS rotary"), ("residual_rms", "residual RMS")):
        if kind not in ir.get("prefix", {}):
            continue
        pairs = ir["prefix"][kind]
        if not isinstance(pairs, dict) or not pairs:
            raise ValueError(f"invalid {label} fusion")
        phases = info["execution_plan"]["tasks"]["forward"]["phases"]
        for phase in phases.values():
            ops = {node["id"]: node["op"] for node in phase["nodes"]}
            if any(ops.get(dst) != f"{kind}.{dst[1:]}" or src in ops
                   for dst, src in pairs.items()):
                raise ValueError(f"worker did not implement requested {label} fusion")
    extra = prefill_weight_bytes(ir)
    if info.get("prefill_weight_bytes", 0) != extra:
        raise ValueError("worker did not confirm additional prefill weights")
    if type(info.get("workspace_bytes")) is not int or info["workspace_bytes"] < 0:
        raise ValueError("invalid workspace reservation")
    return extra


def _capabilities(options, info, graph_digest, weights_digest):
    """Keep deployment resources and executable settings out of graph-target-v1."""
    mapping = dict(graph_sha256=graph_digest, weights_sha256=weights_digest)
    if info.get("decode_graph") is True and "operator_abi" not in options:
        mapping["decode_graph"] = True
        if info.get("reserved_session") is True:
            mapping["reserved_session"] = True
        if info.get("unpaired_decode_graph") is True:
            mapping["unpaired_decode_graph"] = True
        if info.get("graph_prefill") is True:
            mapping["graph_prefill"] = True
    if info.get("terminal_query") is True:
        mapping["terminal_query"] = True
        if info.get("terminal_query_dag") is True:
            mapping["terminal_query_dag"] = True
    if "projection_layouts" in info:
        mapping["projection_layouts"] = info["projection_layouts"]
    return mapping


def _describe(request, info, sources, plan, declared, size, digest):
    policy = request.copy()
    options = policy.pop("options")
    ir = options["graph"]
    extra = _validate_inspection(request, info, plan, declared)
    mib = 1 << 20
    target = dict(native_worker="worker", **policy,
                  resident_mib={"$device": resident_device_mib(size + extra), "cpu:0": 256},
                  session_mib={"$device": (info["workspace_bytes"]+mib-1)//mib},
                  work_mib={"$device": 16}, worker_options=options,
                  execution_plan=info["execution_plan"])
    if info["state_spec"] is not None:
        target["state_spec"] = info["state_spec"]
    manifest = dict(abi=1, model="graph", tasks=["forward"], targets=dict(cuda=target),
                    files=["weights.bin", "worker"])

    if "operator_abi" in options:
        manifest["files"].extend(filenames(ir))
    mapping = dict(_capabilities(options, info, _digest(ir), digest), sources=sources,
                   workspace_bytes=info["workspace_bytes"], scratch_slots=info["scratch_slots"])
    if "scratch_bounds" in info:
        mapping["scratch_bounds"] = info["scratch_bounds"]
    if plan is not None and plan.get("generation") == "greedy":
        # Use the same physical identity as on-device selection. The source
        # graph digest alone cannot identify the deployed execution plan.
        from .batch import plan_digest
        mapping["physical_plan_sha256"] = plan_digest(manifest)
    return manifest, mapping


def _package(ir, sources, weights, destination, worker, plan, batch_size, *, native=None, max_sessions=None):
    declared = _prepare(ir, plan, batch_size)
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp)/"deployment"
        folder = root/"package"
        folder.mkdir(parents=True)
        shutil.copy2(worker, folder/"worker")
        size, digest = _stage_weights(weights, folder/"weights.bin")
        if native:
            library, offer = native
            if offer.get("schema") in ("matrix-bindings-v1", "matrix-bindings-v2"):
                offer = dict(offer, weights_sha256=digest)
            if digest != offer["weights_sha256"]:
                raise ValueError("native region weight identity mismatch")
            paths = library if isinstance(library, list) else [library]
            names = filenames(ir)
            expected = hashes(offer)
            if not names or len(paths) != len(names) or len(expected) != len(names):
                raise ValueError("native region library identity mismatch")
            for src, name, wanted in zip(paths, names, expected, strict=True):
                _, identity = _stage_weights(_file_chunks(src), folder/name)
                if identity != wanted:
                    raise ValueError("native region library identity mismatch")
        if plan is not None and plan.get("weights_sha256") != digest:
            raise ValueError("prefix plan mismatch: weights_sha256")
        request = _request(ir, batch_size, native, max_sessions=max_sessions)
        info, = _inspect(folder, folder/"worker", [request])
        manifest, mapping = _describe(request, info, sources, plan, declared, size, digest)
        if plan is None and not native:
            mapping["stage_exports"] = True
        if native:
            mapping["native_plan"] = offer

        _write_deployment(root, manifest, mapping)
        root.rename(destination)


def _write_deployment(root, manifest, mapping):
    def write(path, value):
        path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":"))+"\n")

    write(root/"package/muxrt_model.json", manifest)
    write(root/"deploy.json", dict(models=[dict(path="package", device="gpu", prewarm=False)]))
    write(root/"mapping.json", mapping)


def stage_widths(base, destination, worker, *, plan, widths, max_sessions):
    """Inspect one plan at several widths with identical session capacity."""
    if (type(max_sessions) is not int or not 1 <= max_sessions <= 64 or not widths
            or any(type(w) is not int or not 1 <= w <= min(max_sessions, 8) for w in widths)
            or len(set(widths)) != len(widths)):
        raise ValueError("expected distinct widths 1..8 within a fixed session capacity")
    _stage_group(base, destination, worker, [plan]*len(widths), None, max_sessions, widths)


def stage_plans(base, destination, worker, *, plans, batch_size=1, max_sessions=None):
    _stage_group(base, destination, worker, plans, batch_size, max_sessions)


def _stage_group(base, destination, worker, plans, batch_size, max_sessions, widths=None):
    """Stage a private, immutable trial group. Never link a caller's input files."""
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        group = Path(tmp)/"trials"
        group.mkdir()
        first = group/"0/package"
        first.mkdir(parents=True)
        shutil.copy2(worker, first/"worker")
        reports = _inspect_plans(base, first/"worker", plans, batch_size, max_sessions,
                                 stage=first/"weights.bin", widths=widths)
        for index, report in enumerate(reports):
            root = group/str(index)
            if index:
                package = root/"package"
                package.mkdir(parents=True)
                shutil.copy2(first/"worker", package/"worker")
                try:
                    os.link(first/"weights.bin", package/"weights.bin")
                except OSError as error:
                    if error.errno not in (errno.EXDEV, errno.EMLINK, errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS):
                        raise
                    shutil.copyfile(first/"weights.bin", package/"weights.bin")
            _write_deployment(root, report["manifest"], report["mapping"])
        group.rename(destination)
