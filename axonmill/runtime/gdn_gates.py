"""Evaluate two DeltaNet gates using one Triton launch and frozen decay scales."""

from types import MethodType
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _gates(
    A,
    B,
    Decay,
    Bias,
    Beta,
    G,
    total,
    time,
    heads: tl.constexpr,
    a0,
    a1,
    a2,
    b0,
    b1,
    b2,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < total
    head = i % heads
    row = i // heads
    t = row % time
    batch = row // time
    av = tl.load(A + batch * a0 + t * a1 + head * a2, valid, 0).to(tl.float32)
    bv = tl.load(B + batch * b0 + t * b1 + head * b2, valid, 0).to(tl.float32)
    x = av + tl.load(Bias + head)
    softplus = tl.where(x > 20.0, x, libdevice.log1p(libdevice.exp(x)))
    tl.store(G + i, tl.load(Decay + head) * softplus, valid)
    tl.store(Beta + i, libdevice.div_rn(1.0, 1.0 + libdevice.exp(-bv)), valid)


def gates(a, b, decay, bias):
    beta = torch.empty(b.shape, device=b.device, dtype=b.dtype)
    g = torch.empty(a.shape, device=a.device, dtype=torch.float32)
    gates_into(a, b, decay, bias, beta, g)
    return beta, g


def gates_into(a, b, decay, bias, beta, g):
    """Write both gates into contiguous caller-owned destinations on the input device."""
    _gates[(triton.cdiv(a.numel(), 256),)](
        a,
        b,
        decay,
        bias,
        beta,
        g,
        a.numel(),
        a.shape[1],
        a.shape[2],
        *a.stride(),
        *b.stride(),
        256,
        enable_fp_fusion=False,
    )


def bind(model, root, stage):
    definitions = {}
    count = 0
    for layer in model.modules():
        cls = type(layer)
        if cls.__name__ not in stage["classes"]:
            continue
        if cls not in definitions:
            path = root / f"gates_{cls.__name__}.py"
            scope = dict(cls.forward.__globals__, _axonmill_gates=gates)
            exec(compile(path.read_text(), str(path), "exec"), scope)
            definitions[cls] = scope["forward"]
        layer.register_buffer(
            "_axonmill_decay", -layer.A_log.detach().float().exp(), persistent=False
        )
        layer.register_buffer(
            "_axonmill_bias",
            layer.dt_bias.detach().float().contiguous(),
            persistent=False,
        )
        layer.forward = MethodType(definitions[cls], layer)
        count += 1
    if not count:
        raise ValueError(
            "the loaded model does not contain the compiled DeltaNet gates"
        )
    return dict(operator="triton-deltanet-gates", bound_layers=count)
