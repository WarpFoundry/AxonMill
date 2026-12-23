"""Replay the FLA single-token update directly against the current request state."""

from importlib.metadata import version

import torch
import triton
import triton.language as tl
from fla.ops.gated_delta_rule.fused_recurrent import fused_recurrent_gated_delta_rule_fwd_kernel

# FLA's outer heuristics normally infer these flags from optional host arguments.
# Inside the graph the contract is fixed, and the state address is device data.
_update = fused_recurrent_gated_delta_rule_fwd_kernel.fn


@triton.jit
def _step(Q, K, V, G, Beta, Out, Slot, Heads: tl.constexpr, Keys: tl.constexpr,
          Values: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr, StateType: tl.constexpr):
    state = tl.load(Slot).to(tl.pointer_type(StateType))
    _update(q=Q, k=K, v=V, g=G, gk=None, gv=None, beta=Beta, A_log=None, dt_bias=None,
            o=Out, h0=state, ht=state, cu_seqlens=None, scale=Keys ** -0.5, T=1, H=Heads,
            HV=Heads, K=Keys, V=Values, BK=BK, BV=BV, USE_G=True, USE_GK=False,
            USE_GV=False, USE_QK_L2NORM_IN_KERNEL=True, IS_BETA_HEADWISE=True,
            USE_INITIAL_STATE=True, STORE_FINAL_STATE=True, STATE_V_FIRST=False,
            IS_VARLEN=False, USE_GATE_IN_KERNEL=False, HAS_DT_BIAS=False,
            APPLY_BETA_SIGMOID=False, ALLOW_NEG_EIGVAL=False)


def _launch_grid(abi, tiles, lanes):
    # The inlined FLA function reads Triton's program IDs directly.
    # A 2D launch on the flat ABI repeatedly updates only the first lane.
    if abi == "0.5.2":
        return tiles, lanes
    if abi == "0.6.2":
        return (tiles * lanes,)
    raise ValueError(f"unverified recurrent launch ABI for fla-core {abi}")


class RequestMemory:
    def __init__(self, example):
        # Warmup and capture can mutate only this disposable snapshot.
        self.scratch = torch.empty_strided(example.shape, example.stride(), dtype=example.dtype, device=example.device)
        self.scratch.copy_(example)
        self.slot = torch.empty(1, device=example.device, dtype=torch.int64)
        self.address = None
        self.dtype = tl.bfloat16 if example.dtype == torch.bfloat16 else tl.float32
        self.abi = version("fla-core")
        self.select(self.scratch)

    def select(self, tensor):
        address = tensor.data_ptr()
        if address != self.address:
            self.slot.fill_(address)
            self.address = address
        # The graph consumes the tensor through its raw address on the replay stream.
        tensor.record_stream(torch.cuda.current_stream(tensor.device))

    def __call__(self, q, k, v, g, beta, out):
        batch, _, heads, keys = q.shape
        values = v.size(-1)
        tile = min(8, triton.next_power_of_2(values))
        _step[_launch_grid(self.abi, triton.cdiv(values, tile), batch * heads)](
            q, k, v, g, beta, out, self.slot, heads, keys, values,
            triton.next_power_of_2(keys), tile, self.dtype, num_warps=1, num_stages=3,
        )
