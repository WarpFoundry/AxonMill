"""Ordered, opt-in region proposals before lowering a captured forward."""
from dataclasses import dataclass
from typing import Callable

from torch import fx


@dataclass(frozen=True)
class RegionRule:
    """A trusted matcher proves semantics and returns (nodes, inputs) or None.

    The replacement consumes positional FX inputs and returns the last node's
    value. Rules must not mutate the capture or its parameters. The caller is
    responsible for qualifying the returned candidate on independent inputs.
    """
    name: str
    start: Callable
    match: Callable
    replacement: Callable


@dataclass(frozen=True)
class Selection:
    rule: str
    first: str
    last: str
    count: int


def _validate(at, nodes, inputs, position):
    if not nodes or nodes[0] is not at or not nodes[-1].users:
        raise ValueError("expected a used single-output region at the matched node")
    if any(n.op != "call_function" or position.get(n) != position[at] + i
           for i, n in enumerate(nodes)):
        raise ValueError("expected contiguous operations from this capture")
    members = set(nodes)
    if any(not members.issuperset(n.users) for n in nodes[:-1]):
        raise ValueError("intermediate escapes proposed region")
    external = {arg for n in nodes for arg in n.all_input_nodes} - members
    if set(inputs) != external or any(position[arg] >= position[at] for arg in inputs):
        raise ValueError("region arguments do not cover the input boundary")


def propose(program, rules):
    """Visit in graph order, breaking ties at the same start by rule order."""
    rules = tuple(rules)
    if any(not r.name for r in rules) or len({r.name for r in rules}) != len(rules):
        raise ValueError("region rules need unique nonempty names")
    module = program.module()
    graph = module.graph
    position = {n: i for i, n in enumerate(graph.nodes)}
    matches = []
    skip = 0
    for node, index in position.items():
        if index < skip or node.op != "call_function":
            continue
        for rule in rules:
            if rule.start != node.target:
                continue
            match = rule.match(node)
            if match is None:
                continue
            nodes, inputs = map(tuple, match)
            _validate(node, nodes, inputs, position)
            matches.append((rule, nodes, inputs))
            skip = index + len(nodes)
            break

    # Rewrite consumers first. Replacing an earlier producer subsequently
    # redirects both original consumers and newly emitted calls.
    for rule, nodes, inputs in reversed(matches):
        with graph.inserting_before(nodes[0]):
            output = graph.call_function(rule.replacement, inputs)
            output.meta = nodes[-1].meta.copy()
        nodes[-1].replace_all_uses_with(output)
        for node in reversed(nodes):
            graph.erase_node(node)
    graph.lint()
    module.recompile()
    return module, [Selection(rule.name, nodes[0].name, nodes[-1].name, len(nodes))
                    for rule, nodes, _ in matches]
