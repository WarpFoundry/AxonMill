"""Recognize a blocked triangular solve and propose a recurrent scan offline.

The solve and scan have different FP32 reduction orders. Callers must
qualify the candidate independently before choosing a deployment.
"""
import torch

aten = torch.ops.aten


def _blocked(call, inputs, rows, heads, keys, values, block, device):
    """Emit or match every edge, including all writes through temporary views."""
    def mul(a, b):
        return call(aten.mul.Tensor, a, b)

    def mm(a, b):
        return call(aten.matmul.default, a, b)

    def transpose(a):
        return call(aten.transpose.int, a, -1, -2)

    def expand(x):
        return call(aten.unsqueeze.default, x, -1)

    def prefix(x, dim, stop):
        return call(aten.slice.Tensor, x, dim, 0, stop)

    def chunk(x, i):
        return call(aten.select.int, x, 2, i)

    def matrix(x, width):
        return call(aten.reshape.default, x, [1, heads, -1, block, width])

    def constant(op, size, dtype=torch.float32):
        return call(op, size, dtype=dtype, device=device, pin_memory=False)

    extra = (-rows) % block
    q, k, v, gain, log_decay = [call(aten.pad.default, x, [0, 0, 0, extra] if i < 3 else [0, extra])
                                for i, x in enumerate(inputs)]
    bv = mul(v, expand(gain))
    bk = mul(k, expand(gain))
    q, k, bk, bv = matrix(q, keys), matrix(k, keys), matrix(bk, keys), matrix(bv, values)
    decay = call(aten.reshape.default, log_decay, [1, heads, -1, block])
    mask = call(aten.triu.default, constant(aten.ones.default, [block, block], torch.bool), 1)
    total = call(aten.cumsum.default, decay, 3)
    diff = call(aten.sub.Tensor, call(aten.unsqueeze.default, total, 4),
                call(aten.unsqueeze.default, total, 3))
    causal = call(aten.exp.default, call(aten.masked_fill.Scalar, diff, mask, -float("inf")))
    gram = mul(mm(bk, transpose(k)), causal)
    scores = mul(mm(q, transpose(k)), causal)
    history = mul(bk, expand(call(aten.exp.default, total)))

    # Verify forward substitution in execution order. A dependency walk
    # back from the readout would miss writes into the shared inverse.
    inverse = call(aten.neg.default, call(aten.tril.default, gram, -1))
    for i in range(1, block):
        def row(index):
            return prefix(call(aten.select.int, inverse, 3, index), 3, index)
        coeff = call(aten.clone.default, row(i))
        minor = call(aten.clone.default, prefix(prefix(inverse, 3, i), 4, i))
        product = call(aten.sum.dim_IntList, mul(expand(coeff), minor), [-2])
        solved = call(aten.add.Tensor, coeff, product)
        call(aten.copy_.default, row(i), solved)
    transform = call(aten.add.Tensor, inverse, constant(aten.eye.default, block))
    targets = mm(transform, bv)
    prediction = mm(transform, history)
    state = constant(aten.zeros.default, [1, heads, keys, values])
    output = call(aten.zeros_like.default, targets, pin_memory=False)
    read = mul(q, expand(call(aten.exp.default, total)))
    last = call(aten.slice.Tensor, total, 3, -1, 2**63-1)
    write = mul(k, expand(call(aten.exp.default, call(aten.sub.Tensor, last, total))))
    scale = call(aten.exp.default, call(aten.select.int, total, 3, -1))
    scale = call(aten.unsqueeze.default, call(aten.unsqueeze.default, scale, 3), 4)
    for i in range((rows+extra)//block):
        delta = call(aten.sub.Tensor, chunk(targets, i), mm(chunk(prediction, i), state))
        result = call(aten.add.Tensor, mm(chunk(read, i), state), mm(chunk(scores, i), delta))
        call(aten.copy_.default, chunk(output, i), result)
        state = call(aten.add.Tensor, mul(state, chunk(scale, i)), mm(transpose(chunk(write, i)), delta))
    flat = call(aten.reshape.default, output, [1, heads, -1, values])
    return prefix(flat, 2, rows) if extra else flat


def recurrent_rows(q, k, v, gain, log_decay):
    """Keep the original FP32 inputs, including all normalization and query scaling."""
    from torch._higher_order_ops.scan import scan

    def step(state, row):
        query, key, value, beta, g = row
        prior = state * g.exp()[..., None, None]
        error = value - (prior * key[..., None]).sum(-2)
        updated = prior + key[..., None] * (error * beta[..., None])[..., None, :]
        return updated, (updated * query[..., None]).sum(-2)

    initial = q.new_zeros(1, q.shape[1], q.shape[3], v.shape[3])
    sequence = tuple(x.movedim(2, 0) for x in (q, k, v, gain, log_decay))
    _, outputs = scan(step, initial, sequence)
    return outputs.movedim(0, 2).contiguous()


class Mismatch(ValueError):
    pass


def match(start):
    pads = [start]
    for _ in range(4):
        pads.append(pads[-1].next)
    if any(n.target != aten.pad.default or len(n.args) != 2 for n in pads):
        raise Mismatch("expected five padded inputs")
    inputs = [node.args[0] for node in pads]
    data = [getattr(x, "meta", {}).get("val") for x in inputs]
    if any(not isinstance(x, torch.Tensor) or x.dtype != torch.float32 for x in data):
        raise Mismatch("expected prepared FP32 streams")
    q, k, v, gain, decay = data
    if q.ndim != 4 or v.ndim != 4 or q.shape[0] != 1 or q.shape != k.shape or q.shape[:3] != v.shape[:3]:
        raise Mismatch("expected aligned single-sequence heads")
    _, heads, rows, keys = q.shape
    values = v.shape[-1]
    if gain.shape != q.shape[:3] or decay.shape != gain.shape:
        raise Mismatch("invalid gate layout")
    # Four operations prepare the weighted K and V before the first block view.
    first = pads[-1]
    for _ in range(5):
        first = first.next
    if first.target != aten.reshape.default or len(first.args) != 2 or not isinstance(first.args[1], (list, tuple)) or len(first.args[1]) != 5:
        raise Mismatch("missing block shape")
    block = first.args[1][-2]
    if not all(type(n) is int and n > 0 for n in (heads, rows, keys, values, block)):
        raise Mismatch("expected positive static extents")
    region = []
    cursor = start

    def take(op, *args, **kwargs):
        nonlocal cursor
        n = cursor
        if n.op != "call_function" or n.target != op or n.args != args or n.kwargs != kwargs:
            raise Mismatch(f"expected {op} at {n.name}")
        region.append(n)
        cursor = n.next
        return n

    result = _blocked(take, inputs, rows, heads, keys, values, block, q.device)
    members = set(region)
    if any(not members.issuperset(n.users) for n in region[:-1]):
        raise Mismatch("intermediate escapes blocked scan")
    if not result.users:
        raise Mismatch("unused readout")
    return region, inputs


def candidate(program):
    """Produce a separate callable and keep the source program for A/B checks."""
    module = program.module()
    graph = module.graph
    replacements = []
    for node in list(graph.nodes):
        if node.target != aten.pad.default:
            continue
        try:
            region, inputs = match(node)
        except Mismatch:
            continue
        replacements.append((region, inputs))
    for region, inputs in replacements:
        with graph.inserting_before(region[0]):
            output = graph.call_function(recurrent_rows, tuple(inputs))
            output.meta = region[-1].meta.copy()
        region[-1].replace_all_uses_with(output)
        for node in reversed(region):
            graph.erase_node(node)
    graph.lint()
    module.recompile()
    return module, [len(region) for region, _ in replacements]
