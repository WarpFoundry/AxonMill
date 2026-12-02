"""Validate the checkpoint family and derive a size-independent text projection plan."""

import json
from pathlib import Path

PROFILE = json.loads(
    (
        Path(__file__).resolve().parents[1] / "profiles" / "rotary-folded-transfer.json"
    ).read_text()
)


def text_plan(root):
    config = json.loads((Path(root) / "config.json").read_text())
    text = config.get("text_config", {})
    types = config.get("model_type"), text.get("model_type")
    if types != (PROFILE["model_type"], PROFILE["text_model_type"]):
        raise ValueError(
            f"unsupported model_type pair {types!r}; expected dense qwen3_5/qwen3_5_text"
        )
    layers = text["layer_types"]
    if (
        len(layers) != text["num_hidden_layers"]
        or not layers
        or set(layers) - {"linear_attention", "full_attention"}
    ):
        raise ValueError("inconsistent or unsupported decoder layer_types")
    if (
        text.get("hidden_act") != "silu"
        or text.get("attention_bias")
        or not text.get("attn_output_gate")
    ):
        raise ValueError(
            "transfer currently supports bias-free gated attention and SwiGLU"
        )
    k, v = text["linear_num_key_heads"], text["linear_num_value_heads"]
    if min(k, v) <= 0 or v % k:
        raise ValueError("GDN value heads must be a positive multiple of the key heads")
    h, intermediate = text["hidden_size"], text["intermediate_size"]
    d, q, kv = (
        text["head_dim"],
        text["num_attention_heads"],
        text["num_key_value_heads"],
    )
    kd, vd = text["linear_key_head_dim"], text["linear_value_head_dim"]
    rope = int(d * text["rope_parameters"].get("partial_rotary_factor", 1.0))
    if (
        min(h, intermediate, d, q, kv, kd, vd) <= 0
        or h % 128
        or intermediate % 64
        or d & (d - 1)
        or not 0 < rope <= d
        or rope % 2
        or q % kv
    ):
        raise ValueError(
            "incompatible projection alignment, rotary width or attention head grouping"
        )
    return {
        "model_type": types[0],
        "text_model_type": types[1],
        "layers": layers,
        "hidden": h,
        "intermediate": intermediate,
        "dim": d,
        "q_heads": q,
        "kv_heads": kv,
        "rotary": rope,
        "gdn_qkv": 2 * k * kd + v * vd,
        "gdn_z": v * vd,
        "gdn_key_heads": k,
        "gdn_value_heads": v,
        "gdn_key_dim": kd,
        "gdn_value_dim": vd,
    }


def projection_plan(plan):
    result = {}
    for family, fraction, attrs in [
        ("mlp", 18 / 24, ("mlp.gate_proj", "mlp.up_proj")),
        ("gdn", 15 / 18, ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z")),
    ]:
        indices = [
            i
            for i, kind in enumerate(plan["layers"])
            if family == "mlp" or kind == "linear_attention"
        ]
        count = round(fraction * len(indices))
        for j in range(count):
            idx = indices[round(j * (len(indices) - 1) / max(1, count - 1))]
            result[f"{family}-{idx}"] = tuple(
                f"model.language_model.layers.{idx}.{a}.weight" for a in attrs
            )
    return result


def checkpoint_plan(root):
    """Read tensor headers only. Return the checked model plan and shard ownership."""
    root = Path(root)
    plan = text_plan(root)
    h, ff = plan["hidden"], plan["intermediate"]
    q = plan["q_heads"] * plan["dim"]
    kv = plan["kv_heads"] * plan["dim"]
    expected = {}
    for i, kind in enumerate(plan["layers"]):
        shapes = {
            "mlp.gate_proj": (ff, h),
            "mlp.up_proj": (ff, h),
            "mlp.down_proj": (h, ff),
        }
        if kind == "linear_attention":
            shapes.update(
                {
                    "linear_attn.in_proj_qkv": (plan["gdn_qkv"], h),
                    "linear_attn.in_proj_z": (plan["gdn_z"], h),
                    "linear_attn.out_proj": (h, plan["gdn_z"]),
                }
            )
        else:
            shapes.update(
                {
                    "self_attn.q_proj": (2 * q, h),
                    "self_attn.k_proj": (kv, h),
                    "self_attn.v_proj": (kv, h),
                    "self_attn.o_proj": (h, q),
                }
            )
        for name, shape in shapes.items():
            if shape[1] % 64 or shape[0] % 16:
                raise ValueError(
                    f"projection {name} violates W4A8/FP8 alignment: {shape}"
                )
            expected[f"model.language_model.layers.{i}.{name}.weight"] = shape
    index = root / "model.safetensors.index.json"
    mapping = json.loads(index.read_text())["weight_map"] if index.exists() else None
    shards = (
        sorted(set(mapping.values()))
        if mapping
        else [p.name for p in root.glob("*.safetensors")]
    )
    if not mapping and len(shards) != 1:
        raise ValueError("expected one safetensors file or a sharded checkpoint index")
    found = {}
    for shard in shards:
        if Path(shard).name != shard:
            raise ValueError(f"invalid checkpoint shard {shard}")
        with (root / shard).open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            if not 0 < size <= min(100_000_000, (root / shard).stat().st_size - 8):
                raise ValueError(f"invalid tensor header in {shard}")
            entries = json.loads(f.read(size))
        for name in expected.keys() & entries.keys():
            entry = entries[name]
            if name in found or (mapping is not None and mapping.get(name) != shard):
                raise ValueError(f"ambiguous shard ownership for {name}")
            if entry["dtype"] != "BF16" or tuple(entry["shape"]) != expected[name]:
                raise ValueError(
                    f"expected BF16 {expected[name]} at {name}, got {entry}"
                )
            found[name] = shard
    missing = expected.keys() - found.keys()
    if missing:
        raise ValueError(f"missing required projection {min(missing)}")
    return plan, found
