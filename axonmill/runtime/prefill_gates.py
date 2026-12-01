"""Project the two BF16 DeltaNet gates and apply their nonlinearities in one prefill kernel."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize=["M"])
def _project(X, W, D, Bias, Beta, G, M, K: tl.constexpr, N: tl.constexpr,
             BM: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    k = tl.arange(0, BK)
    cols = tl.arange(0, 2 * N)
    total = tl.full((BM, 2 * N), 0, tl.float32)
    for tile in range(K // BK):
        group = tile * BK + k
        h = tl.load(X + rows[:, None] * K + group[None, :], rows[:, None] < M, 0)
        w = tl.load(W + cols[:, None] * K + group[None, :])
        total = tl.dot(h, tl.trans(w), total)
    # The interleaved weights put both projections for one head next to each other.
    av, bv = tl.split(total.to(tl.bfloat16).to(tl.float32).reshape(BM, N, 2))
    heads = tl.arange(0, N)
    v = av + tl.load(Bias + heads)[None, :]
    softplus = tl.where(v > 20, v, libdevice.log1p(libdevice.exp(v)))
    beta = libdevice.div_rn(1., 1. + libdevice.exp(-bv)).to(tl.bfloat16).to(tl.float32)
    pos = rows[:, None] * N + heads[None, :]
    tl.store(Beta + pos, beta, rows[:, None] < M)
    tl.store(G + pos, softplus * tl.load(D + heads)[None, :], rows[:, None] < M)


def prepare(layer, warm):
    first, second = layer.in_proj_a, layer.in_proj_b
    heads, width = first.weight.shape
    if (heads != 16 or width % 128 or second.weight.shape != first.weight.shape
            or first.weight.dtype != torch.bfloat16 or second.weight.dtype != torch.bfloat16
            or first.bias is not None or second.bias is not None):
        raise ValueError("unsupported dense BF16 DeltaNet gate projections")
    weights = torch.stack((first.weight.detach(), second.weight.detach()), 1).reshape(2 * heads, width)
    decay = -layer.A_log.detach().float().exp()
    bias = layer.dt_bias.detach().float().contiguous()

    def launch(x, beta, g, tile):
        m = x.numel() // width
        _project[(triton.cdiv(m, tile),)](x, weights, decay, bias, beta, g, m, width, heads,
                                          tile, 64, num_warps=4, enable_fp_fusion=False)

    def project(x, beta=None, g=None):
        m = x.numel() // width
        if beta is None:
            beta = x.new_empty((*x.shape[:-1], heads), dtype=torch.float32)
            g = torch.empty_like(beta)
        tile = 16 if m <= 512 else 32 if m < 2048 else 64
        launch(x.contiguous(), beta, g, tile)
        return beta, g

    if warm:
        x = weights.new_zeros((1, width))
        beta = x.new_empty((1, heads), dtype=torch.float32)
        g = torch.empty_like(beta)
        for tile in (16, 32, 64):
            launch(x, beta, g, tile)
    return project
