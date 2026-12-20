"""Standard ATen capture and logical replay of BF16 pre-scale rounding."""
import copy
import math
import torch


def rms(x, weight, eps):
    # Passing weight to rms_norm changes the rounding point on BF16.
    return weight * torch.nn.functional.rms_norm(x, [weight.numel()], None, eps)


def group_rms(x, weight, eps):
    return rms(x.reshape(-1, weight.numel()), weight, eps).reshape_as(x)


def _consumer(node, target):
    if len(node.users) == 1:
        user, = node.users
        if user.target == target and not user.kwargs:
            return user
    raise ValueError(f"{node.name}: expected a private edge to {target}")


def logical_graph(graph):
    """Collapse only the exact exported sequence, retaining its output name."""
    aten = torch.ops.aten
    if not any(n.target == aten.rms_norm.default for n in graph.nodes):
        return graph
    graph = copy.deepcopy(graph)
    for norm in list(graph.nodes):
        if norm.target != aten.rms_norm.default:
            continue
        if norm.kwargs or len(norm.args) != 4:
            raise ValueError("expected RMSNorm with explicit epsilon")
        data, dims, scale, eps = norm.args
        mul = _consumer(norm, aten.mul.Tensor)
        if (scale is not None or len(mul.args) != 2 or mul.args[1] is not norm or
                type(eps) is not float or not math.isfinite(eps) or eps <= 0):
            raise ValueError("expected scale after unweighted RMSNorm")
        weight = mul.args[0]
        if not isinstance(weight, torch.fx.Node) or weight.op != "placeholder":
            raise ValueError("expected a fixed RMS scale")
        value = weight.meta["val"]
        if (value.ndim != 1 or value.dtype != torch.bfloat16 or list(dims) != list(value.shape)
                or data.meta["val"].dtype != torch.bfloat16):
            raise ValueError("expected matching BF16 RMS width")
        if data.target == aten.reshape.default:
            restore = _consumer(mul, aten.reshape_as.default)
            x = data.args[0]
            if (data.kwargs or len(data.users) != 1 or data.args[1] != [-1, value.numel()]
                    or restore.args != (mul, x) or x.meta["val"].ndim != 2
                    or x.meta["val"].shape[1] % value.numel()):
                raise ValueError("invalid grouped RMS reshape")
            restore.target, restore.args = group_rms, (x, weight, eps)
            graph.erase_node(mul)
            graph.erase_node(norm)
            graph.erase_node(data)
        else:
            if data.meta["val"].ndim != 2 or data.meta["val"].shape[1] != value.numel():
                raise ValueError("invalid RMS width")
            mul.target, mul.args = rms, (data, weight, eps)
            graph.erase_node(norm)
    graph.lint()
    return graph
