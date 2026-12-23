"""Short-block verification for dense Qwen3.5 packages with a Transformers dynamic cache.

A speculative round stages convolution history and recurrent states for each possible
prefix. Only the chosen prefix is committed. Ordinary forwards use the model's own
implementation, including prefill and requests that do not select speculation.
"""

from types import MethodType

import torch
from torch.nn import functional as F
import triton
import triton.language as tl


@triton.jit
def _verify(Packed, G, Beta, Initial, States, Output,
            B: tl.constexpr, T: tl.constexpr, KH: tl.constexpr, VH: tl.constexpr,
            K: tl.constexpr, V: tl.constexpr, TILE: tl.constexpr):
    batch = tl.program_id(0)
    head = tl.program_id(1)
    k = tl.arange(0, K)
    v = tl.program_id(2) * TILE + tl.arange(0, TILE)
    matrix = ((batch * VH + head) * K + k[:, None]) * V + v[None, :]
    state = tl.load(Initial + matrix).to(tl.float32)
    key_offset = (head // (VH // KH)) * K + k
    value_offset = 2 * KH * K + head * V + v
    for step in range(T):
        token = batch * T + step
        packed = Packed + token * (2 * KH * K + VH * V)
        query = tl.load(packed + key_offset).to(tl.float32)
        key = tl.load(packed + KH * K + key_offset).to(tl.float32)
        query *= tl.rsqrt(tl.sum(query * query, 0) + 1e-6) * (K ** -0.5)
        key *= tl.rsqrt(tl.sum(key * key, 0) + 1e-6)
        value = tl.load(packed + value_offset).to(tl.float32)
        state *= tl.exp(tl.load(G + token * VH + head))
        delta = (value - tl.sum(key[:, None] * state, 0)) * tl.load(Beta + token * VH + head)
        state += key[:, None] * delta[None, :]
        tl.store(States + step * B * VH * K * V + matrix, state)
        tl.store(Output + (token * VH + head) * V + v, tl.sum(query[:, None] * state, 0))


def _slot(layer, attr):
    value = getattr(layer, attr)
    return value[0] if isinstance(value, (list, dict)) else value


def _stage(buffers, name, tensor):
    if name not in buffers:
        buffers[name] = torch.empty_like(tensor, memory_format=torch.contiguous_format)
    return buffers[name].copy_(tensor)


def _projection(linear, hidden, buffers, name, direct):
    if buffers is None:
        return linear(hidden)
    if (direct and type(linear) is torch.nn.Linear and linear.bias is None
            and hidden.is_contiguous() and not torch.is_grad_enabled()
            and not linear._forward_hooks and not linear._forward_pre_hooks
            and "forward" not in vars(linear)):
        if name not in buffers:
            buffers[name] = hidden.new_empty((*hidden.shape[:-1], linear.out_features))
        output = buffers[name]
        torch.mm(hidden.view(-1, linear.in_features), linear.weight.T,
                 out=output.view(-1, linear.out_features))
        return output
    return _stage(buffers, name, linear(hidden))


def _norm(module, output, gate, buffers):
    if buffers is None:
        return module.norm(output, gate)
    if type(module.norm).__name__ != "FusedRMSNormGated":
        return module.norm(output, gate)
    # Use the installed FLA operation with explicit output and reduction buffers.
    from fla.modules.fused_norm_gate import layer_norm_gated_fwd_kernel

    rows, width = output.shape
    if "gated" not in buffers:
        buffers["gated"] = torch.empty_like(output)
        buffers["rstd"] = output.new_empty(rows, dtype=torch.float32)
    layer_norm_gated_fwd_kernel[lambda meta: (triton.cdiv(rows, meta["BT"]),)](
        x=output, g=gate, y=buffers["gated"], w=module.norm.weight, b=None,
        residual=None, residual_out=None, mean=None, rstd=buffers["rstd"],
        eps=module.norm.eps, T=rows, D=width, BD=triton.next_power_of_2(width),
        NB=triton.cdiv(rows, 65536), ACTIVATION=module.norm.activation, IS_RMS_NORM=True)
    return buffers["gated"]


def prepare_decay(body):
    """Bind immutable decay factors to the recurrent layers of a loaded snapshot verifier."""
    layers = [layer for layer in body.modules() if hasattr(layer, "_axon_block_verifier")]
    if not layers or any(layer._axon_block_verifier[0] is not _snapshot_verify for layer in layers):
        raise ValueError("prepared decay requires a target with recurrent snapshot verification")
    for layer in layers:
        layer.register_buffer("_axon_decay", -layer.A_log.detach().float().exp(), persistent=False)


def prepare_snapshot_gates(body):
    """Bind the release's paired gate kernel to captured snapshot verification."""
    from .gdn_gates import gates_into

    prepare_decay(body)
    for layer in body.modules():
        if hasattr(layer, "_axon_block_verifier"):
            layer._axon_snapshot_gates = gates_into


def _snapshot_verify(module, cache, raw, conv, initial, a, b, buffers):
    batch, width, _ = raw.shape
    history_inputs = (conv, raw.transpose(1, 2))
    direct_history = buffers is not None and module._axon_direct_history
    if direct_history:
        if "history" not in buffers:
            buffers["history"] = conv.new_empty((*conv.shape[:-1], conv.shape[-1] + width))
        history = torch.cat(history_inputs, dim=-1, out=buffers["history"])
    else:
        history = torch.cat(history_inputs, dim=-1)
    # The first window ends at the first proposed input. Drop the previous window's first tap.
    mixed = F.conv1d(history[:, :, 1:], module.conv1d.weight, module.conv1d.bias,
                     groups=history.shape[1])
    if buffers is None:
        packed = F.silu(mixed).transpose(1, 2).contiguous()
    else:
        if "packed" not in buffers:
            buffers["packed"] = raw.new_empty(raw.shape)
        packed = buffers["packed"]
        torch.ops.aten.silu.out(mixed.transpose(1, 2), out=packed)
    decay = getattr(module, "_axon_decay", None)
    if decay is None:
        decay = -module.A_log.float().exp()
    paired = getattr(module, "_axon_snapshot_gates", None) if buffers is not None else None
    if paired is not None:
        if "g" not in buffers:
            buffers["g"] = a.new_empty(a.shape, dtype=torch.float32)
            buffers["beta"] = b.new_empty(b.shape)
        g, beta = buffers["g"], buffers["beta"]
        # The fixed async pool requires stable addresses for captured Triton arguments.
        a = _stage(buffers, "gate_a", a)
        b = _stage(buffers, "gate_b", b)
        paired(a, b, decay, module.dt_bias, beta, g)
    else:
        g = (decay * F.softplus(a.float() + module.dt_bias)).contiguous()
        beta = b.sigmoid().contiguous()
        if buffers is not None:
            g = _stage(buffers, "g", g)
            beta = _stage(buffers, "beta", beta)
    v, k, heads = module.head_v_dim, module.head_k_dim, module.num_v_heads
    scratch = cache._axon_prefix_states.get(module.layer_idx)
    if not torch.is_tensor(scratch) or scratch.shape[0] < width:
        scratch = initial.new_empty((width, *initial.shape))
        cache._axon_prefix_states[module.layer_idx] = scratch
    if buffers is None:
        output = raw.new_empty((batch, width, heads, v))
    else:
        if not direct_history:
            history = _stage(buffers, "history", history)
        if "output" not in buffers:
            buffers["output"] = raw.new_empty((batch, width, heads, v))
        output = buffers["output"]
    _verify[(batch, heads, v // 16)](packed, g, beta, initial.contiguous(), scratch, output,
                                    batch, width, module.num_k_heads, heads, k, v, 16)
    return output, (history, conv, initial, scratch)


def _snapshot_commit(transaction, accepted, mirror=None):
    if accepted:
        history, conv, initial, scratch = transaction
        committed = scratch[accepted - 1]
        tail = history[:, :, accepted:accepted + conv.shape[-1]]
        initial.copy_(committed)
        conv.copy_(tail)
        if mirror is not None:
            other_state, other_conv = mirror
            other_state.copy_(committed)
            other_conv.copy_(tail)


def _forward(original, module, hidden_states, cache_params=None, attention_mask=None, **kwargs):
    if "cache" in kwargs:
        if cache_params is not None:
            raise ValueError("multiple cache arguments")
        if getattr(kwargs["cache"], "_axon_verification", None) is None:
            return original(hidden_states, attention_mask=attention_mask, **kwargs)
        cache_params = kwargs.pop("cache")
    pending = getattr(cache_params, '_axon_verification', None)
    if pending is None:
        return original(hidden_states, cache_params=cache_params, attention_mask=attention_mask, **kwargs)
    batch, width, _ = hidden_states.shape
    if attention_mask is not None and attention_mask.ndim == 2:
        hidden_states = hidden_states * attention_mask[:, -width:, None].to(hidden_states.dtype)
    layer = cache_params.layers[module.layer_idx]
    conv = _slot(layer, 'conv_states')
    initial = _slot(layer, 'recurrent_states')
    verify, commit = module._axon_block_verifier
    capture = getattr(cache_params, "_axon_capture_inputs", None)
    buffers = None if capture is None else capture.setdefault(module.layer_idx, {})
    direct = module._axon_direct_graph_projections
    staged = buffers if direct or verify is not _snapshot_verify else None
    raw = _projection(module.in_proj_qkv, hidden_states, staged, "raw", direct)
    a = _projection(module.in_proj_a, hidden_states, staged, "a", direct)
    b = _projection(module.in_proj_b, hidden_states, staged, "b", direct)
    output, transaction = verify(module, cache_params, raw, conv, initial, a, b, buffers)
    pending[module.layer_idx] = (commit, transaction, width)
    v = module.head_v_dim
    gate = _projection(module.in_proj_z, hidden_states, buffers, "z", direct).reshape(-1, v)
    return module.out_proj(_norm(module, output.reshape(-1, v), gate, buffers).reshape(batch, width, -1))


def install(model, strategy="snapshots", *, direct_graph_projections=False):
    """Install on one loaded target instance. The model package chooses whether to enable this path."""
    if strategy == "compact":
        from . import speculative_gdn_fast

        def compact(module, cache, raw, conv, initial, a, b, buffers):
            ledgers = cache._axon_prefix_states
            storage = speculative_gdn_fast.ledger(initial, raw.shape[1], ledgers.get(module.layer_idx))
            ledgers[module.layer_idx] = storage
            return speculative_gdn_fast.verify(
                raw, conv, module.conv1d.weight, module.conv1d.bias, a, b,
                module.A_log, module.dt_bias, initial, module.num_k_heads, storage, buffers)

        operations = (compact, speculative_gdn_fast.commit)
    elif strategy in ("snapshots", "snapshots_direct_history"):
        operations = (_snapshot_verify, _snapshot_commit)
    else:
        raise ValueError(f"unknown GDN verification strategy {strategy!r}")
    cfg = model.config.get_text_config()
    if cfg.model_type != 'qwen3_5_text':
        raise ValueError('the GDN block verifier requires a dense qwen3_5_text checkpoint')
    layers = [m for m in model.modules() if type(m).__name__ == 'Qwen3_5GatedDeltaNet']
    if not layers:
        raise ValueError('the target has no Qwen3.5 Gated DeltaNet modules')
    for layer in layers:
        if layer.head_v_dim % 16 or layer.head_k_dim != triton.next_power_of_2(layer.head_k_dim):
            raise ValueError('unsupported GDN head dimensions')
        layer._axon_direct_history = strategy == "snapshots_direct_history"
        layer._axon_direct_graph_projections = direct_graph_projections
        if getattr(layer, '_axon_block_verifier', False):
            layer._axon_block_verifier = operations
            continue
        def verified(self, hidden_states, cache_params=None, attention_mask=None, _orig=layer.forward, **kw):
            return _forward(_orig, self, hidden_states, cache_params, attention_mask, **kw)
        layer.forward = MethodType(verified, layer)
        layer._axon_block_verifier = operations


def begin_block(cache):
    if getattr(cache, '_axon_verification', None) is not None:
        raise ValueError('previous speculative block is still pending')
    cache._axon_verification = {}
    if not hasattr(cache, '_axon_prefix_states'):
        cache._axon_prefix_states = {}


def commit_block(cache, accepted_inputs, mirror_cache=None):
    pending = cache._axon_verification
    if not pending:
        raise ValueError('no recurrent layers verified a block')
    width = next(iter(pending.values()))[-1]
    if not 0 <= accepted_inputs <= width:
        raise ValueError('committed input count exceeds the verification block')
    for idx, layer in enumerate(cache.layers):
        if idx in pending:
            commit, transaction, _ = pending[idx]
            mirror = None
            if mirror_cache is not None:
                other = mirror_cache.layers[idx]
                mirror = (_slot(other, 'recurrent_states'), _slot(other, 'conv_states'))
            commit(transaction, accepted_inputs, mirror)
            # Our verification bypasses the framework conv update. Account
            # only for accepted tokens on caches with a linear cursor.
            for slot in (layer, mirror_cache.layers[idx] if mirror_cache is not None else None):
                cursor = getattr(slot, "cumulative_length_linear", None)
                if cursor is not None:
                    cursor.add_(accepted_inputs)
        elif width != accepted_inputs:
            layer.crop(accepted_inputs - width)
    cache._axon_verification = None
