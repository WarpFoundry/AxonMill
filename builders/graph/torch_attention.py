"""Validate contiguous ATen split-half rotation and causal grouped attention."""
import operator
from typing import NamedTuple


class CausalAttention(NamedTuple):
    args: list[str]
    width: int


def lower(start, graph, refs, pending):
    import torch
    aten = torch.ops.aten
    cursor = start
    matched = set()

    def take(op, *args, **kwargs):
        nonlocal cursor
        node = cursor
        if node.op != "call_function" or node.target != op or node.args != args or node.kwargs != kwargs:
            raise ValueError(f"{start.name}: expected {op} at {node.name}")
        matched.add(node)
        cursor = node.next
        return node

    def operand():
        if not cursor.args or cursor.args[0] not in refs:
            raise ValueError(f"{start.name}: missing attention operand")
        return cursor.args[0]

    def shape(x):
        return graph.shapes[refs[x]]

    x = operand()
    rows, columns = shape(x)
    if len(start.args) != 2 or not isinstance(start.args[1], (list, tuple)) or len(start.args[1]) != 3:
        raise ValueError(f"{start.name}: expected rank-three head view")
    width = start.args[1][2]
    if type(width) is not int or width <= 0 or columns % width:
        raise ValueError(f"{start.name}: invalid head width")
    layout = [rows, -1, width]
    heads = take(aten.view.default, x, layout)
    if cursor.target in (aten.chunk.default, aten.slice.Tensor):
        span = width
        if cursor.target == aten.slice.Tensor:
            span = cursor.args[2] if len(cursor.args) == 4 else None
            if type(span) is not int or not 0 < span < width:
                raise ValueError("invalid partial rotary span")
            tail = take(aten.slice.Tensor, heads, 2, span, 2**63-1)
            heads = take(aten.slice.Tensor, heads, 2, 0, span)
        halves = take(aten.chunk.default, heads, 2, -1)
        a = take(operator.getitem, halves, 0)
        b = take(operator.getitem, halves, 1)
        cos = operand()
        direct = take(aten.mul.Tensor, heads, take(aten.unsqueeze.default, cos, 1))
        neg = take(aten.neg.default, b)
        rotated = take(aten.cat.default, [neg, a], -1)
        sin = operand()
        cross = take(aten.mul.Tensor, rotated, take(aten.unsqueeze.default, sin, 1))
        result = take(aten.add.Tensor, direct, cross)
        if span < width:
            result = take(aten.cat.default, [result, tail], -1)
        result = take(aten.reshape_as.default, result, x)
        if shape(cos) != [rows, span] or refs[cos] in graph.vectors or refs[sin] in graph.vectors:
            raise ValueError(f"{start.name}: invalid rotary width or table rank")
        op, inputs, attrs = "rotary", (x, cos, sin), {}
        if span < width:
            op, attrs = "partial_rotary", dict(width=width)
    else:
        keys = take(aten.transpose.int, heads, 0, 1)
        repeat = cursor.args[1] if len(cursor.args) == 3 else None
        if type(repeat) is not int or repeat <= 0:
            raise ValueError(f"{start.name}: invalid KV repetition")
        keys = take(aten.repeat_interleave.self_int, keys, repeat, 0)
        v = operand()
        values = take(aten.transpose.int, take(aten.view.default, v, layout), 0, 1)
        values = take(aten.repeat_interleave.self_int, values, repeat, 0)
        q = operand()
        if shape(q) != [rows, columns * repeat]:
            raise ValueError(f"{start.name}: inconsistent query head count")
        query = take(aten.transpose.int, take(aten.view.default, q, layout), 0, 1)
        dot = take(aten.matmul.default, query, take(aten.transpose.int, keys, 1, 2))
        scores = take(aten.mul.Tensor, dot, width**-0.5)
        mask = take(aten.triu.default, take(aten.full_like.default, scores, -torch.inf), 1)
        masked = take(aten.add.Tensor, scores, mask)
        logits = take(aten._to_copy.default, masked, dtype=torch.float32)
        probs = take(aten.softmax.int, logits, -1)
        bf16 = take(aten._to_copy.default, probs, dtype=torch.bfloat16)
        output = take(aten.transpose.int, take(aten.matmul.default, bf16, values), 0, 1)
        result = take(aten.reshape_as.default, output, q)
        op, inputs, attrs = "causal_gqa", (q, x, v), {"width": width}

    if any(user not in matched for n in matched if n is not result for user in n.users):
        raise ValueError(f"{start.name}: shared attention intermediate")
    refs[result] = graph.emit(result.name, op, [refs[n] for n in inputs], **attrs)
    pending.update(dict.fromkeys(matched - {start}))


def collect_heads(view, graph, refs, pending, heads):
    """A head transpose may feed several read-only SDPA calls."""
    import torch
    aten = torch.ops.aten
    if len(view.users) != 1:
        return False
    transposed, = view.users
    if transposed.target != aten.transpose.int:
        return False
    readers = transposed.users
    if not any(user.target == aten.scaled_dot_product_attention.default for user in readers):
        return False
    if any(user.target != aten.scaled_dot_product_attention.default for user in readers):
        raise ValueError(f"{view.name}: non-SDPA reader of shared heads")
    if (view.kwargs or len(view.args) != 2 or view.args[0] not in refs or
            transposed.args != (view, 0, 1) or transposed.kwargs):
        raise ValueError(f"{view.name}: expected SDPA head transpose")
    x, dims = view.args
    rows, columns = graph.shapes[refs[x]]
    if (len(dims) != 3 or any(type(d) is not int for d in dims) or dims[0] != rows
            or dims[2] <= 0 or columns % dims[2] or dims[1] not in (-1, columns//dims[2])):
        raise ValueError(f"{view.name}: invalid SDPA head layout")
    heads[transposed] = x, dims[2]
    pending[transposed] = None
    return True


def lower_sdpa(node, graph, refs, pending, heads):
    import torch
    aten = torch.ops.aten
    if (node.args[3:] != (None, 0., True) or set(node.kwargs) - {"enable_gqa"}
            or type(node.kwargs.get("enable_gqa", False)) is not bool
            or any(arg not in heads for arg in node.args[:3])):
        raise ValueError(f"{node.name}: expected causal SDPA with default scale and no dropout")
    (q, width), (k, kw), (v, vw) = (heads[x] for x in node.args[:3])
    # Keep the original matrix references for later consumers of the same heads.
    args = [refs[x] for x in (q, k, v)]
    if not width == kw == vw or (not node.kwargs.get("enable_gqa") and
                                  graph.shapes[args[0]] != graph.shapes[args[1]]):
        raise ValueError(f"{node.name}: inconsistent SDPA head counts")
    if len(node.users) != 1:
        raise ValueError(f"{node.name}: shared SDPA output")
    out, = node.users
    if (out.target != aten.transpose.int or out.args != (node, 0, 1)
            or out.kwargs or len(out.users) != 1):
        raise ValueError(f"{node.name}: expected private SDPA output transpose")
    result, = out.users
    if result.target != aten.reshape_as.default or result.args != (out, q) or result.kwargs:
        raise ValueError(f"{node.name}: expected SDPA query layout")
    # Emit at the matrix result, preserving topological order when unrelated
    # operations appear between SDPA and its output reshape.
    pending[out] = None
    pending[result] = CausalAttention(args, width)
