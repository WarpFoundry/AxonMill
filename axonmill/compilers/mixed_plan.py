"""Plan one text worker from an audited mixed checkpoint without changing weights."""
import argparse
import json
from pathlib import Path

from .check_weights import digest, unique_object
from .mixed_layout import build

MIB = 1 << 20


class CapacityError(ValueError):
    """A valid placement request exceeds a memory grant."""


def graph(text):
    ops = []
    for layer in range(text["num_hidden_layers"]):
        if layer + 1 in text["ple_layer_ids"]:
            ops.append([layer, "ngram_lookup"])
        kind = text["layer_types"][layer]
        if kind not in ("linear_attention", "full_attention"):
            raise ValueError(f"unsupported operation at layer {layer}: {kind}")
        ops.extend([[layer, kind], [layer, "routed_shared_mlp"]])
    return ops


def residency(text, device_mib, chunk, host_mib=768, placement="max-lru", *, reserve_experts=None):
    """Fit complete packed expert triples into a fixed-pool device grant."""
    if type(chunk) is not int or not 1 <= chunk <= 512:
        raise ValueError("unsupported prefill chunk")
    if type(device_mib) is not int or device_mib <= 0:
        raise ValueError("invalid device budget")
    elements = text["hidden_size"] * text["moe_intermediate_size"] * 3
    if elements % 16:
        raise ValueError("unaligned NVFP4 block")
    slot = elements // 16 * 9
    # Worker v1 reserves an upload arena, scratch, CUDA overhead, work and session.
    fixed = 2560 + 384 + 448 + 16 + 128
    # The original reserve covers 32 rows. Include BF16 residuals and
    # inputs, four FP32 gains, the update and one vector per selected expert.
    row_bytes = text["hidden_size"] * (2 * (4 + 1) + 4 * (1 + text["num_experts_per_tok"])) + 4 * 4
    fixed += (max(0, chunk - 32) * row_bytes + MIB - 1) // MIB
    total = text["num_hidden_layers"] * text["num_experts"]
    slots = min(total, (device_mib - fixed) * MIB // slot)
    if slots < text["num_experts_per_tok"]:
        raise CapacityError("device budget cannot fit one routed row")
    allocation = dict(expert_slots=slots, slot_bytes=slot, chunk=chunk,
                      device_mib=fixed + (slots * slot + MIB - 1) // MIB,
                      host_mib=768)
    if type(host_mib) is not int or host_mib < 768:
        raise ValueError("invalid host budget")
    if placement not in ("max-lru", "min-host"):
        raise ValueError("unknown expert placement")
    if reserve_experts is not None:
        if placement != "min-host" or type(reserve_experts) is not int or reserve_experts < text["num_experts_per_tok"]:
            raise ValueError("reserve-experts requires min-host and at least one routed row")
        if reserve_experts > slots:
            raise CapacityError("expert reserve exceeds device slots")
    if placement == "min-host" and slots < total and host_mib == 768:
        raise CapacityError("min-host requires a host backing budget")
    if host_mib == 768 or slots == total:
        return allocation
    # Back every replaceable expert in RAM. An equal fixed quota per layer
    # keeps the table independent of request order, routing and benchmark data.
    layers = text["num_hidden_layers"]
    available = (host_mib - 768) * MIB // slot
    fixed_per_layer = max(0, (total - available + layers - 1) // layers)
    if placement == "min-host":
        # Preserve a full decode pass by default. Smaller explicit reserves
        # trade replacement capacity for more permanent device slots.
        required = reserve_experts if reserve_experts is not None else layers * text["num_experts_per_tok"]
        maximum = (slots - required) // layers
        if maximum < fixed_per_layer:
            if reserve_experts is not None:
                raise CapacityError("budgets cannot retain the requested expert reserve")
            raise CapacityError("budgets cannot retain a full decode pass with host backing")
        fixed_per_layer = maximum
    replaceable = slots - layers * fixed_per_layer
    if replaceable < text["num_experts_per_tok"]:
        raise CapacityError("host budget cannot back all replaceable experts")
    backed = total - layers * fixed_per_layer
    allocation.update(fixed_per_layer=fixed_per_layer, host_expert_slots=backed,
                      host_mib=768 + (backed * slot + MIB - 1) // MIB)
    return allocation


def fit_prefill(text, device_mib, prompt_tokens, host_mib=768, placement="max-lru", *, reserve_experts=None):
    """Minimize grants, then scratch size, over the worker's eight-row tiles."""
    if type(prompt_tokens) is not int or not 1 <= prompt_tokens <= 2048:
        raise ValueError("target prompt outside worker context")
    # As scratch grows, the available device slots never increase. Once
    # a grant is infeasible, no larger tile can restore the missing slots.
    best = residency(text, device_mib, 8, host_mib, placement, reserve_experts=reserve_experts)
    grants = (prompt_tokens + 7) // 8
    for chunk in range(16, 513, 8):
        if grants == 1:
            break
        count = (prompt_tokens + chunk - 1) // chunk
        if count >= grants:
            continue
        try:
            best = residency(text, device_mib, chunk, host_mib, placement, reserve_experts=reserve_experts)
        except CapacityError:
            break
        grants = count
    return best


def cache_state(dtype, quantization, tensors):
    if dtype == "bf16":
        return dict(linear_attention="fp32", full_attention="bf16")
    if dtype != "float8_e4m3fn":
        raise ValueError("unsupported KV format")
    if quantization.get("kv_cache_quant_algo", "unknown") is not None or any(
        key.endswith((".k_proj.k_scale", ".v_proj.v_scale")) for key in tensors
    ):
        raise ValueError("unit-scale KV requires an unscaled checkpoint")
    return dict(linear_attention="fp32", full_attention=dtype, kv_scale=1)


def routing_policy(text, tensors, activation):
    routing = {"experts": text["num_experts"], "top_k": text["num_experts_per_tok"]}
    if activation == "bf16":
        return routing
    if activation != "nvfp4":
        raise ValueError("unsupported expert activation")
    for layer in range(text["num_hidden_layers"] - 1):
        for expert in range(text["num_experts"]):
            for proj in ("gate", "up", "down"):
                base = f"model.language_model.layers.{layer}.mlp.experts.{expert}.{proj}_proj"
                matrix = tensors.get(base + ".weight", {})
                scale = tensors.get(base + ".input_scale", {})
                if (matrix.get("encoding") != "W4A16_NVFP4" or matrix.get("input_scale") != base + ".input_scale"
                        or scale.get("dtype") != "F32" or scale.get("shape") != []):
                    raise ValueError(f"missing calibrated NVFP4 projection {base}")
    routing["prefill_activation"] = "nvfp4_except_last_layer"
    return routing


def plan(root, budget, chunk, host_mib=768, kv_dtype="bf16", moe_prefill="bf16", placement="max-lru",
         *, fit_prompt=None, fixed_order="id", reserve_experts=None, pin_experts=0, preload_experts=False,
         cache_inputs=False):
    config = json.loads((root / "config.json").read_bytes(), object_pairs_hook=unique_object)
    text = config["text_config"]
    ops = graph(text)
    if (config["model_type"] != "qwen4_moe" or text["num_hidden_layers"] != 40
            or text["hidden_size"] != 2048 or text["moe_intermediate_size"] != 512
            or text["num_experts"] != 256 or text["num_experts_per_tok"] != 8
            or text["ple_layer_ids"] != [2] or text["indexer_budget"] != 2048
            or text["layer_types"] != (["linear_attention"] * 3 + ["full_attention"]) * 10):
        raise ValueError("unsupported text worker topology")
    if type(cache_inputs) is not bool or type(host_mib) is not int:
        raise ValueError("expected boolean input cache and integer host budget")
    audited = None
    if cache_inputs:
        audited = build(root)
        tensors = audited["tensors"]
        input_bytes = tensors["model.language_model.embed_tokens.weight"]["bytes"] + sum(
            t["bytes"] for t in tensors.values() if t["access"] == "lookup")
        cache_mib = (input_bytes + MIB - 1) // MIB
        host_mib -= cache_mib
        if host_mib < 768:
            raise CapacityError("insufficient host memory for input tables and worker")
    if fit_prompt is None:
        allocation = residency(text, budget, chunk, host_mib, placement, reserve_experts=reserve_experts)
    else:
        if chunk is not None:
            raise ValueError("choose either a fixed chunk or a target prompt")
        allocation = fit_prefill(text, budget, fit_prompt, host_mib, placement, reserve_experts=reserve_experts)
    if type(pin_experts) is not int or not 0 <= pin_experts <= allocation.get("host_expert_slots", 0):
        raise ValueError("pinned expert slots must fit the host backing")
    if pin_experts:
        allocation["pinned_expert_slots"] = pin_experts
    if fixed_order not in ("id", "first-route"):
        raise ValueError("unknown fixed expert order")
    if fixed_order == "first-route" and not allocation.get("fixed_per_layer"):
        raise ValueError("first-route requires a nonzero fixed expert quota")
    if type(preload_experts) is not bool or (preload_experts and fixed_order != "first-route"):
        raise ValueError("expert preloading requires first-route placement")
    if cache_inputs:
        allocation["input_cache_bytes"] = input_bytes
        allocation["host_mib"] += cache_mib
    else:
        audited = build(root)
    source = dict(audited["sha256"])
    for name in ("tokenizer.json", "chat_template.jinja"):
        key = "tokenizer-compat/" + name
        source[key] = digest(root / key)
    routing = routing_policy(text, audited["tensors"], moe_prefill)
    if fixed_order != "id":
        routing["fixed_order"] = fixed_order
    if preload_experts:
        routing["preload_experts"] = True
    return dict(format="axonmill.mixed-text.v1", graph=ops, context=2048,
                state=cache_state(kv_dtype, config["quantization_config"], audited["tensors"]),
                routing=routing,
                allocation=allocation, source_sha256=source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device-mib", type=int, required=True)
    sizing = parser.add_mutually_exclusive_group()
    sizing.add_argument("--chunk", type=int, help="Fixed prefill grant (default 32).")
    sizing.add_argument("--fit-prompt", type=int, metavar="TOKENS",
                        help="Minimize the number of prefill grants for a target length within both budgets.")
    parser.add_argument("--host-mib", type=int, default=768)
    parser.add_argument("--cache-inputs", action="store_true",
                        help="Reserve host memory for original token and n-gram tables, including block scales.")
    parser.add_argument("--placement", choices=("max-lru", "min-host"), default="max-lru",
                        help="For host-backed plans, maximize replaceable slots or minimize host backing "
                             "while retaining a full decode pass in replaceable slots.")
    parser.add_argument("--reserve-experts", type=int, metavar="SLOTS",
                        help="Minimum replaceable GPU slots with min-host (default layers times top-k).")
    parser.add_argument("--preload-experts", action="store_true",
                        help="Stage all experts at startup within the first-route GPU and host grants.")
    parser.add_argument("--pin-experts", type=int, default=0, metavar="SLOTS",
                        help="Maximum host expert slots to page-lock within the existing host grant.")
    parser.add_argument("--fixed-order", choices=("id", "first-route"), default="id",
                        help="Reserve fixed slots by expert ID or by first observed routing order within each layer.")
    parser.add_argument("--kv-dtype", choices=("bf16", "float8_e4m3fn"), default="bf16")
    parser.add_argument("--moe-prefill", choices=("bf16", "nvfp4"), default="bf16",
                        help="Routed activations before the final layer. Decode stays BF16.")
    args = parser.parse_args()
    if args.chunk is None and args.fit_prompt is None:
        args.chunk = 32
    result = plan(args.checkpoint, args.device_mib, args.chunk, args.host_mib,
                  args.kv_dtype, args.moe_prefill, args.placement, fit_prompt=args.fit_prompt,
                  fixed_order=args.fixed_order, reserve_experts=args.reserve_experts, pin_experts=args.pin_experts,
                  preload_experts=args.preload_experts, cache_inputs=args.cache_inputs)
    with args.output.open("x") as file:
        json.dump(result, file, sort_keys=True, separators=(",", ":"))
    print(json.dumps(result["allocation"]))


if __name__ == "__main__":
    main()
