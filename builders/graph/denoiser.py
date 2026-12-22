"""Lower a normalized spatial graph to the DDPM CUDA worker contract."""
import hashlib
import json

import numpy as np

if __package__:
    from .spatial import SpatialGraph, Ref, check, import_spatial
else:
    from spatial import SpatialGraph, Ref, check, import_spatial


class Denoiser(SpatialGraph):
    shapes = {"sample": (1, 3, 32, 32), "code": (1, 128)}
    dtype = np.float32
    output_shape = (1, 3, 32, 32)
    attention_width = 256

    weights = "diffusion_pytorch_model.safetensors"
    prefixes = ("",)

    def finish(self, output):
        # Match only operations implemented by the worker. Preserve shared
        # producers when a consumer needs the unmodified result as well.
        result, ids, visited = [], {0: 0, 1: 1}, set()

        def visit(index):
            if index in ids:
                return ids[index]
            node = self.nodes[index].copy()
            visited.add(index)
            if node["op"] == "silu":
                src, = node["inputs"]
                visited.add(src)
                node = self.nodes[src].copy()
                check(node["op"] in ("norm", "project"), "unsupported activation")
                node["activate"] = True
            if node["op"] == "add":
                skip, src = node["inputs"]
                visited.add(src)
                node = self.nodes[src].copy()
                check(node["op"] == "project", "expected projected residual")
                node["inputs"] += (skip,)
            if node["op"] == "norm":
                src, = node["inputs"]
                if self.nodes[src]["op"] == "bias":
                    visited.add(src)
                    node["inputs"] = self.nodes[src]["inputs"]
            check(node["op"] in ("norm", "project", "attention", "concat", "nearest"), "unsupported node")
            node["inputs"] = [visit(i) for i in node["inputs"]]
            result.append(node)
            ids[index] = len(result)+1
            return ids[index]

        check(isinstance(output, Ref) and output.rank == 4, "expected noise output")
        visit(output.index)
        check(len(visited) == len(self.nodes)-2 and result and self.used == self.params,
              "unreachable nodes or missing weights")
        return result


def apply_plan(graph, checkpoint, plan):
    scratch = isinstance(plan, dict) and plan.get("schema") == "denoiser-scratch-v1"
    fields = {"schema", "graph_sha256", "weights_sha256", "choices"}
    if scratch:
        fields.add("scratch_slots")
    check(isinstance(plan, dict) and set(plan) == fields
          and (scratch or plan["schema"] == "denoiser-implementations-v1"), "invalid implementation plan")
    canonical = json.dumps(graph, sort_keys=True, separators=(",", ":")).encode()
    check(hashlib.sha256(canonical).hexdigest() == plan["graph_sha256"], "denoiser graph mismatch")
    if scratch:
        slots = plan["scratch_slots"]
        check(isinstance(slots, list) and 0 < len(slots) <= 2 + 2 * len(graph["nodes"]),
              "invalid scratch assignment count")
        count = 0
        for slot in slots:
            check(type(slot) is int and 0 <= slot <= count, "invalid scratch slot")
            count += slot == count
    choices = plan["choices"]
    check(isinstance(choices, list) and (scratch or choices), "missing implementation choices")
    selected = {}
    for item in choices:
        check(isinstance(item, dict) and set(item) == {"node", "implementation"},
              "expected a node and implementation")
        index = item["node"]
        check(type(index) is int and 2 <= index < len(graph["nodes"])+2, "invalid denoiser node")
        node = graph["nodes"][index-2]
        check(index not in selected and "implementation" not in node and isinstance(item["implementation"], str),
              "duplicate or invalid implementation")
        selected[index] = item["implementation"]
    # Validate every choice before hashing the checkpoint or mutating the graph.
    with (checkpoint/Denoiser.weights).open("rb") as stream:
        check(hashlib.file_digest(stream, "sha256").hexdigest() == plan["weights_sha256"],
              "denoiser weights mismatch")
    if scratch:
        graph["scratch_slots"] = slots.copy()
    for index, implementation in selected.items():
        graph["nodes"][index-2]["implementation"] = implementation


def build(source, checkpoint, template, plan=None):
    # Keep the installed matcher, ABI and task contract outside the exported graph.
    original = template.read_text()
    descriptor = json.loads(original)
    check("denoiser" in descriptor, "expected a denoiser plugin")
    graph = dict(version=1, nodes=import_spatial(source, checkpoint, Denoiser))
    if plan is not None:
        apply_plan(graph, checkpoint, plan)
    if descriptor["denoiser"] == graph:
        return original
    descriptor["denoiser"] = graph
    return json.dumps(descriptor, sort_keys=True, separators=(",", ":"))+"\n"
