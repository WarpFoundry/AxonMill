"""Offline native-region discovery on normalized graphs, independent of export format."""
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from typing import Callable


def discover(graph, providers):
    """Providers yield prioritized offers. The deployment builder rechecks all edges."""
    # Existing calls are opaque boundaries. Providers may consume their
    # outputs, but cannot absorb the calls into a replacement.
    claimed = {f"n{i}" for i, node in enumerate(graph["nodes"]) if node["op"] == "native"}
    result = []
    for provider in providers:
        for region in provider(deepcopy(graph)):
            if claimed.isdisjoint(region["nodes"]):
                result.append(deepcopy(region))
                claimed.update(region["nodes"])
    if not result:
        raise ValueError("no compatible native regions")
    return result


@dataclass(frozen=True)
class Pattern:
    """Single-output DAG. Each step names its output, opcode, inputs and exact attrs."""
    operation: str
    inputs: tuple[str, ...]
    steps: tuple[tuple[str, str, tuple[str, ...], dict], ...]
    accepts: Callable[[dict, dict], bool] | None = None

    def __post_init__(self):
        known = set(self.inputs)
        if not self.steps or len(known) != len(self.inputs) or not 1 <= len(known) <= 16:
            raise ValueError("invalid pattern boundary")
        for name, op, args, attrs in self.steps:
            if (name in known or not args or not known.issuperset(args)
                    or op in ("input", "native") or not isinstance(attrs, dict)
                    or {"op", "args", "shape"}.intersection(attrs)):
                raise ValueError("invalid pattern step")
            known.add(name)
        needed = {self.steps[-1][0]}
        for name, _, args, _ in reversed(self.steps):
            if name not in needed:
                raise ValueError("disconnected pattern")
            needed.update(args)
        if known != needed:
            raise ValueError("unused pattern input")

    def __call__(self, graph):
        nodes = {f"n{i}": node for i, node in enumerate(graph["nodes"])}
        readers = defaultdict(set)
        for key, node in nodes.items():
            for arg in node["args"]:
                readers[arg].add(key)
        for root, node in nodes.items():
            if node["op"] != self.steps[-1][1]:
                continue
            bound = self._match(nodes, root)
            if bound is None:
                continue
            members = {bound[name] for name, *_ in self.steps}
            if any(readers[key] - members for key in members - {root}):
                continue
            if self.accepts is not None and not self.accepts(graph, bound):
                continue
            yield dict(operation=self.operation, inputs=[bound[x] for x in self.inputs],
                       nodes=sorted(members, key=lambda key: int(key[1:])))

    def _match(self, nodes, root):
        bound = {self.steps[-1][0]: root}
        for name, op, args, attrs in reversed(self.steps):
            node = nodes.get(bound[name])
            if node is None or node["op"] != op or len(node["args"]) != len(args):
                return None
            extra = {k: v for k, v in node.items() if k not in ("op", "args", "shape")}
            if extra != attrs:
                return None
            for label, actual in zip(args, node["args"]):
                if bound.setdefault(label, actual) != actual:
                    return None
        # Reuse a label for repeated operands. Distinct labels must stay distinct.
        return bound if len(set(bound.values())) == len(bound) else None
