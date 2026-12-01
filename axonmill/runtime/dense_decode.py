"""Batch-one BF16 full-attention decode. A session owns its mutable KV and scratch."""

import ctypes as C
from types import SimpleNamespace

import torch


class Decoder:
    def __init__(self, model, root, step):
        cfg = model.config
        body = model.model
        if ("sm_%d%d" % torch.cuda.get_device_capability()) != step["sm"]:
            raise ValueError("decode package was compiled for a different GPU ISA")
        if (
            type(model).__name__ != "Qwen3ForCausalLM"
            or cfg.hidden_act != "silu"
            or cfg.attention_bias
            or body.rotary_emb.rope_type != "default"
            or any(kind != "full_attention" for kind in cfg.layer_types)
        ):
            raise ValueError(
                "decode needs dense Qwen3 with full attention and default RoPE"
            )
        self.dims = step["dims"]
        self.eps = cfg.rms_norm_eps
        self.lib = C.CDLL(str(root / "libdense_decode.so"))
        self.lib.grid_size.argtypes = [C.POINTER(C.c_int)]
        self.lib.advance.argtypes = [C.POINTER(C.c_void_p), C.c_int, C.c_void_p]
        self.blocks = C.c_int()
        self.check(self.lib.grid_size(C.byref(self.blocks)))
        table = []
        d = self.dims
        hidden, inner = d["HIDDEN"], d["INTERMEDIATE"]
        q, k = d["HEADS"] * d["DIM"], d["KV_HEADS"] * d["DIM"]

        def weight(module, *shape):
            t = module.weight
            if (
                tuple(t.shape) != shape
                or t.dtype != torch.bfloat16
                or not t.is_cuda
                or not t.is_contiguous()
                or getattr(module, "bias", None) is not None
            ):
                raise ValueError("unexpected decode weight layout")
            return t.data_ptr()

        for layer in body.layers:
            a, m = layer.self_attn, layer.mlp
            table.append(
                [
                    weight(layer.input_layernorm, hidden),
                    weight(a.q_proj, q, hidden),
                    weight(a.k_proj, k, hidden),
                    weight(a.v_proj, k, hidden),
                    weight(a.q_norm, d["DIM"]),
                    weight(a.k_norm, d["DIM"]),
                    weight(a.o_proj, hidden, q),
                    weight(layer.post_attention_layernorm, hidden),
                    weight(m.gate_proj, inner, hidden),
                    weight(m.up_proj, inner, hidden),
                    weight(m.down_proj, hidden, inner),
                ]
            )
        if len(table) != d["LAYERS"]:
            raise ValueError("decoder depth differs from compiled package")
        self.table = torch.tensor(table, dtype=torch.int64, device=model.device)
        inv = body.rotary_emb.inv_freq
        if (
            inv.dtype != torch.float32
            or not inv.is_cuda
            or not inv.is_contiguous()
            or inv.numel() != d["DIM"] // 2
        ):
            raise ValueError("unexpected rotary frequency layout")
        self.constants = [
            self.table.data_ptr(),
            weight(body.embed_tokens, d["VOCAB"], hidden),
            weight(body.norm, hidden),
            weight(model.lm_head, d["VOCAB"], hidden),
            inv.data_ptr(),
        ]

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError(f"cooperative CUDA decoder returned error {code}")

    @staticmethod
    def supports(state):
        return len(state.lengths) == 1

    def prepare(self, cache, capacity):
        d = self.dims
        position = cache.get_seq_length()
        options = dict(device=self.table.device, dtype=torch.bfloat16)
        kv = torch.empty((d["LAYERS"], 2, d["KV_HEADS"], capacity, d["DIM"]), **options)
        for i, layer in enumerate(cache.layers):
            kv[i, 0, :, :position].copy_(layer.keys[0])
            kv[i, 1, :, :position].copy_(layer.values[0])
        size = (
            2 * d["HIDDEN"]
            + (3 * d["HEADS"] + 2 * d["KV_HEADS"]) * d["DIM"]
            + d["INTERMEDIATE"]
        )
        return SimpleNamespace(
            kv=kv,
            work=torch.empty(size, **options),
            scores=torch.empty(
                (d["HEADS"], capacity), dtype=torch.float32, device=kv.device
            ),
            logits=torch.empty((1, 1, d["VOCAB"]), **options),
            position=position,
            capacity=capacity,
        )

    def advance(self, token, session):
        if session.position >= session.capacity:
            raise ValueError("decode cache exhausted")
        tensors = (token, session.kv, session.work, session.scores, session.logits)
        pointers = self.constants + [t.data_ptr() for t in tensors]
        args = [
            *(C.c_void_p(p) for p in pointers),
            C.c_int(session.position),
            C.c_int(session.capacity),
            C.c_float(self.eps),
        ]
        params = (C.c_void_p * len(args))(*(C.addressof(arg) for arg in args))
        self.check(
            self.lib.advance(
                params, self.blocks, torch.cuda.current_stream().cuda_stream
            )
        )
        session.position += 1
        return session.logits
