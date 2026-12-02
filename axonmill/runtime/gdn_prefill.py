"""Adapt packed FlashInfer prefill to a padded FLA block with key-major cache."""

import torch
from flashinfer.gdn_prefill import chunk_gated_delta_rule


def bind(model, root, stage):
    last_shape = None
    offsets = None

    def wrap(original):
        def forward(
            q,
            k,
            v,
            g,
            beta,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=False,
            **kwargs,
        ):
            nonlocal last_shape, offsets
            batch, length = q.shape[:2]
            if (kwargs or length < 64 or initial_state is not None
                    or q.shape != k.shape or q.shape != v.shape):
                return original(
                    q,
                    k,
                    v,
                    g=g,
                    beta=beta,
                    initial_state=initial_state,
                    output_final_state=output_final_state,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                    **kwargs,
                )
            key = (batch, length, q.device)
            if key != last_shape:
                offsets = torch.arange(
                    0, (batch + 1) * length, length, device=q.device, dtype=torch.int32
                )
                last_shape = key
            result = chunk_gated_delta_rule(
                q.flatten(0, 1).contiguous(),
                k.flatten(0, 1).contiguous(),
                v.flatten(0, 1).contiguous(),
                g=g.flatten(0, 1).float().contiguous(),
                beta=beta.flatten(0, 1).float().contiguous(),
                cu_seqlens=offsets,
                output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                backend="flashinfer",
                gate_domain="log",
                max_seqlen=length,
                use_cp=False,
            )
            out, state = result if output_final_state else (result, None)
            return out.reshape_as(v), state.transpose(
                -2, -1
            ).contiguous() if state is not None else None

        return forward

    if torch.cuda.get_device_capability() != (12, 0):
        raise ValueError("this prefill adapter was targeted to SM120")
    count = 0
    for layer in model.modules():
        if type(layer).__name__ in stage["classes"]:
            if (
                layer.head_k_dim != 128
                or layer.head_v_dim != 128
                or (layer.num_k_heads != layer.num_v_heads and not stage.get("expanded_query_heads"))
            ):
                raise ValueError("unsupported GDN head layout for this adapter")
            layer.chunk_gated_delta_rule = wrap(layer.chunk_gated_delta_rule)
            count += 1
    if not count:
        raise ValueError("no compatible GDN prefill block")
    return dict(
        operator="flashinfer-gdn-prefill", bound_layers=count, gate_domain="log"
    )
