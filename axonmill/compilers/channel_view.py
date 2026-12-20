"""Identify CHW views only when every reader supports the address mapping."""


def _readers(graph):
    nodes = graph["nodes"]
    if graph["version"] != 1 or not isinstance(nodes, list) or not nodes:
        raise ValueError("expected a denoiser v1 graph")
    readers = [[] for _ in range(len(nodes)+2)]
    for index, node in enumerate(nodes, 2):
        for slot, arg in enumerate(node["inputs"]):
            if type(arg) is not int or not 0 <= arg < index:
                raise ValueError("invalid graph dependency")
            readers[arg].append((node, slot))

    return readers


def candidates(graph):
    nodes = graph["nodes"]
    readers = _readers(graph)

    def supported(node, slot):
        return slot == 0 and (node["op"] == "norm" or (
            node["op"] == "project" and type(node.get("kernel")) is int
            and node["kernel"] == 1 and "implementation" not in node))

    selected = []
    for index, node in enumerate(nodes, 2):
        if node["op"] != "concat" or "implementation" in node:
            continue
        args = node["inputs"]
        if (len(args) == 2 and args[0] != args[1] and readers[index]
                and all(supported(*use) for use in readers[index])):
            selected.append(index)
    if not selected:
        raise ValueError("no eligible channel join")
    return selected


def nearest_views(graph):
    """Fold 2x nearest sampling into stride-one explicit or implicit 3x3 reads."""
    readers = _readers(graph)

    def supported(node, slot):
        return (slot == 0 and node["op"] == "project"
                and type(node.get("stride")) is int and node["stride"] == 1
                and type(node.get("kernel")) is int and node["kernel"] == 3
                and "implementation" not in node)

    selected = [i for i, node in enumerate(graph["nodes"], 2)
                if node["op"] == "nearest" and len(node["inputs"]) == 1
                and "implementation" not in node and readers[i]
                and all(supported(*use) for use in readers[i])]
    if not selected:
        raise ValueError("no eligible nearest upsampling")
    return selected
