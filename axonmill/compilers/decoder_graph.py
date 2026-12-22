"""Logical decoder graph shared by the ONNX writer and diagnostic replay."""
import copy
import math

import torch

if __package__:
    from .decoder_attention import fold_attention, fold_sdpa
else:
    from decoder_attention import fold_attention, fold_sdpa


def rms(x, weight, eps):
    # Preserve the captured reduction and rounding order on CUDA as well as CPU.
    cast = torch.ops.aten._to_copy.default
    data = cast(x, dtype=torch.float32)
    unit = data * torch.rsqrt(data.pow(2).mean(-1, keepdim=True) + eps)
    return weight * cast(unit, dtype=torch.bfloat16)


def group_rms(x, weight, eps):
    return rms(x.reshape(-1, weight.numel()), weight, eps).reshape_as(x)


def _consumer(node, target):
    if len(node.users) == 1:
        user, = node.users
        if user.target == target and not user.kwargs:
            return user
    raise ValueError(f"{node.name}: expected a private edge to {target}")


def _fold_reduction(square):
    """Recognize our exact private FP32 chain on the logical graph copy."""
    aten = torch.ops.aten
    data, exponent = square.args
    mean = _consumer(square, aten.mean.dim)
    add = _consumer(mean, aten.add.Tensor)
    inv = _consumer(add, aten.rsqrt.default)
    unit = _consumer(inv, aten.mul.Tensor)
    if len(unit.users) != 1:
        raise ValueError("expected private RMS output")
    cast, = unit.users
    if (data.target != aten._to_copy.default or data.kwargs != {"dtype": torch.float32}
            or len(data.args) != 1 or set(data.users) != {square, unit}
            or square.kwargs or exponent != 2 or mean.args != (square, [-1], True)
            or len(add.args) != 2 or add.args[0] is not mean or inv.args != (add,)
            or unit.args != (data, inv) or cast.target != aten._to_copy.default
            or cast.args != (unit,) or cast.kwargs != {"dtype": torch.bfloat16}):
        raise ValueError("unexpected RMS reduction")
    source, = data.args
    cast.target = aten.rms_norm.default
    cast.kwargs = {}
    cast.args = (source, [source.meta["val"].shape[-1]], None, add.args[1])
    for node in (unit, inv, add, mean, square, data):
        cast.graph.erase_node(node)


def logical_graph(graph):
    """Collapse only the exact exported sequence, retaining its output name."""
    aten = torch.ops.aten

    def attention(n):
        return (n.target == aten.view.default and len(n.args) == 2 and len(n.args[1]) == 3
                and n.args[1][1] == -1 and n.next.target in (aten.chunk.default, aten.slice.Tensor, aten.transpose.int))

    def sdpa(n):
        return (n.target == aten.scaled_dot_product_attention.default
                and n.args[0].meta["val"].ndim == 3)

    if not any(n.target in (aten.rms_norm.default, aten.pow.Tensor_Scalar) or attention(n) or sdpa(n) for n in graph.nodes):
        return graph
    graph = copy.deepcopy(graph)
    for square in list(graph.nodes):
        if square.target == aten.pow.Tensor_Scalar and square.args[0].target == aten._to_copy.default:
            _fold_reduction(square)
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
    for node in list(graph.nodes):
        if sdpa(node):
            fold_sdpa(graph, node)
    node = next(iter(graph.nodes))
    while node.op != "output":
        if attention(node):
            node = fold_attention(graph, node)
        node = node.next
    graph.lint()
    return graph
