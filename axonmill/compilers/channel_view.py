"""Identify CHW views only when every reader supports the address mapping."""


def _supports(view, node, slot):
    if slot != 0 or "implementation" in node:
        return False
    if node["op"] == "norm":
        return view == "channel_view"
    if node["op"] != "project" or type(node.get("kernel")) is not int:
        return False
    if view == "channel_view":
        return node["kernel"] == 1
    return node["kernel"] == 3 and type(node.get("stride")) is int and node["stride"] == 1


def spatial_views(graph, *, channels, nearest):
    """Check both view kinds in topological order without storing reader lists."""
    nodes = graph["nodes"]
    if type(graph["version"]) is not int or graph["version"] != 1 or not isinstance(nodes, list) or not nodes:
        raise ValueError("expected a denoiser v1 graph")
    possible = {}
    used = set()
    for index, node in enumerate(nodes, 2):
        args = node["inputs"]
        for slot, arg in enumerate(args):
            if type(arg) is not int or not 0 <= arg < index:
                raise ValueError("invalid graph dependency")
            if arg in possible:
                if _supports(possible[arg], node, slot):
                    used.add(arg)
                else:
                    # Later compatible readers cannot undo an incompatible use.
                    del possible[arg]
        if "implementation" in node:
            continue
        if channels and node["op"] == "concat" and len(args) == 2 and args[0] != args[1]:
            possible[index] = "channel_view"
        if nearest and node["op"] == "nearest" and len(args) == 1:
            possible[index] = "nearest_view"
    selected = {i: view for i, view in possible.items() if i in used}
    if channels and "channel_view" not in selected.values():
        raise ValueError("no eligible channel join")
    if nearest and "nearest_view" not in selected.values():
        raise ValueError("no eligible nearest upsampling")
    return selected
