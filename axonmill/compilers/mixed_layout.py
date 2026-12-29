"""Read-only, shard-relative access plans for mixed ModelOpt checkpoints."""
import argparse
import hashlib
from collections import Counter, defaultdict
import json
from math import prod
from pathlib import Path
import re

from .check_weights import digest, unique_object


WIDTH = {"F32": 4, "I64": 8, "BF16": 2, "F16": 2, "U8": 1, "F8_E4M3": 1}


def require(ok, where):
    if not ok:
        raise ValueError(f"invalid mixed layout: {where}")


def shard_entries(path, expected):
    with path.open("rb") as file:
        count = int.from_bytes(file.read(8), "little")
        require(0 < count <= 100 << 20, path.name)
        entries = json.loads(file.read(count), object_pairs_hook=unique_object)
    entries.pop("__metadata__", None)
    require(entries.keys() == expected, path.name)
    spans = []
    for name, spec in entries.items():
        shape, dtype = spec["shape"], spec["dtype"]
        start, end = spec["data_offsets"]
        require(isinstance(shape, list) and all(type(d) is int and d > 0 for d in shape), name)
        require(type(start) is int and type(end) is int and 0 <= start < end
                and end-start == prod(shape)*WIDTH.get(dtype, 0), name)
        spans.append((start, end))
        yield name, dict(shard=path.name, offset=8+count+start, bytes=end-start,
                         dtype=dtype, shape=shape)
    cursor = 0
    for start, end in sorted(spans):
        require(start == cursor, f"{path.name} gap or overlap")
        cursor = end
    require(cursor+8+count == path.stat().st_size, f"{path.name} length")


def read_index(root):
    index = root/"model.safetensors.index.json"
    require(not (root/"model.safetensors").exists(), "ambiguous index")
    source = json.loads(index.read_bytes(), object_pairs_hook=unique_object)
    shards = defaultdict(set)
    for name, file in source["weight_map"].items():
        require(name and re.fullmatch(r"[a-zA-Z0-9_-]+\.safetensors", file), file)
        shards[file].add(name)
    require(shards, "empty index")
    entries = {}
    for file, names in sorted(shards.items()):
        entries.update(shard_entries(root/file, names))
    require(sum(e["bytes"] for e in entries.values()) == source["metadata"]["total_size"],
            "index payload size")
    return entries, sorted(shards)


def bind(entries, rules):
    """Resolve packed matrix widths and scales without casting source data."""
    used, scales = set(), set()

    def check(name, dtype, shape):
        item = entries.get(name)
        require(item and item["dtype"] == dtype and item["shape"] == shape, name)
        scales.add(name)
        return name

    for name, item in entries.items():
        if not name.endswith(".weight"):
            continue
        base = name[:-7]
        rule = re.sub(r"\.experts\.\d+\.(gate|up|down)_proj$", ".experts", base)
        rule = re.sub(r"\.shard_\d+$", "", rule)
        if rule not in rules:
            require(item["dtype"] not in ("F8_E4M3", "U8"), name)
            continue
        used.add(rule)
        spec = rules[rule]
        algo = spec["quant_algo"]
        require(len(item["shape"]) == 2, name)
        rows, packed = item["shape"]
        if algo == "MXFP8":
            require(spec["group_size"] == 32 and item["dtype"] == "F8_E4M3" and not packed % 32, name)
            item["block_scale"] = check(base+".weight_scale", "U8", [rows, packed//32])
            item["columns"] = packed
        else:
            require(algo in ("W4A16_NVFP4", "NVFP4") and spec["group_size"] == 16
                    and item["dtype"] == "U8" and not packed % 8, name)
            item["columns"] = packed*2
            item["block_scale"] = check(base+".weight_scale", "F8_E4M3", [rows, packed//8])
            table = rule != base and not rule.endswith(".experts")
            item["global_scale"] = check((rule if table else base)+".weight_scale_2",
                                         "F32", [1] if table else [])
            if base+".input_scale" in entries:
                item["input_scale"] = check(base+".input_scale", "F32", [])
        item["encoding"] = algo
    for name in entries:
        if name.endswith((".weight_scale", ".weight_scale_2", ".input_scale")):
            require(name in scales, f"unbound scale {name}")
    return sorted(set(rules)-used)


def classify(name):
    if name.startswith(("model.visual.", "mtp.")):
        return "auxiliary"
    if ".mlp.experts." in name:
        return "routed"
    if ".ngram_embedding.shard_" in name:
        return "lookup"
    return "resident"


def check_text(config, entries):
    """Validate all target expert triples and the one-based PLE layer list."""
    text = config["text_config"]
    layers = text["num_hidden_layers"]
    hidden, inner = text["hidden_size"], text["moe_intermediate_size"]
    count = text["num_experts"]
    require(len(text["layer_types"]) == layers and 0 < text["num_experts_per_tok"] <= count, "layers")
    expected = set()
    for layer in range(layers):
        prefix = f"model.language_model.layers.{layer}."
        kind = {"linear_attention": "linear_attn", "full_attention": "self_attn"}[text["layer_types"][layer]]
        require(prefix+kind+(".in_proj_qkv.weight" if kind == "linear_attn" else ".q_proj.weight")
                in entries, prefix+kind)
        for expert in range(count):
            for proj in ("gate", "up", "down"):
                name = f"{prefix}mlp.experts.{expert}.{proj}_proj.weight"
                item = entries.get(name)
                rows, cols = (hidden, inner) if proj == "down" else (inner, hidden)
                require(item and item.get("encoding") == "W4A16_NVFP4" and "input_scale" in item
                        and item["shape"][0] == rows and item["columns"] == cols, name)
                expected.add(name)
    for layer in text["ple_layer_ids"]:
        require(1 <= layer <= layers, "PLE layer")
        prefix = f"model.language_model.layers.{layer-1}.ple.ple_embedding.ngram_embedding."
        for shard in range(text["split_ngram_parts"]):
            name = f"{prefix}shard_{shard}.weight"
            require(entries.get(name, {}).get("encoding") == "NVFP4", name)
            expected.add(name)
    require(expected == {n for n in entries if classify(n) in ("routed", "lookup")
                         and n.endswith(".weight")}, "unexpected sparse matrix")


def shard_digests(root, shards, entries, *, block=4 << 20):
    """Check finite FP8 codes while hashing the same bytes used for identity."""
    # Both signs of E4M3 NaN are invalid. E8M0 reserves only 255.
    # A U8 NVFP4 weight packs two nibbles and permits every byte.
    scales = {item["block_scale"] for item in entries.values()
              if item.get("encoding") == "MXFP8"}
    require(block > 0, "invalid digest block size")
    regions = defaultdict(list)
    for name, item in entries.items():
        if item["dtype"] == "F8_E4M3" or name in scales:
            start = item["offset"]
            regions[item["shard"]].append((start, start + item["bytes"], name))

    digests = {}
    for shard in shards:
        spans = iter(sorted(regions[shard]))
        span = next(spans, None)
        checksum = hashlib.sha256()
        offset = 0
        with (root / shard).open("rb") as stream:
            while data := stream.read(block):
                checksum.update(data)
                limit = offset + len(data)
                while span and span[0] < limit:
                    start, end, name = span
                    lo, hi = max(0, start - offset), min(len(data), end - offset)
                    for code in (255,) if name in scales else (127, 255):
                        bad = data.find(code, lo, hi)
                        if bad != -1:
                            raise ValueError(f"nonfinite code in {name} at byte {offset + bad - start}")
                    if end > limit:
                        break
                    span = next(spans, None)
                offset = limit
        require(span is None, f"{shard} truncated FP8 payload")
        digests[shard] = checksum.hexdigest()
    return digests


def build(root):
    config = json.loads((root/"config.json").read_bytes(), object_pairs_hook=unique_object)
    require(config["model_type"] == "qwen4_moe", "model_type")
    quant = config["quantization_config"]
    require(quant["quant_algo"] == "MIXED_PRECISION", "quantization")
    entries, shards = read_index(root)
    unused = bind(entries, quant["quantized_layers"])
    # The publisher lists both absolute and MTP-local layer numbering.
    alias = f"mtp.layers.{config['text_config']['num_hidden_layers']}.mlp.experts"
    rules = quant["quantized_layers"]
    require(not unused or (unused == [alias] and rules[alias] == rules.get("mtp.layers.0.mlp.experts")),
            f"unmatched quantization rules {unused}")
    check_text(config, entries)
    sizes = Counter()
    for name, entry in entries.items():
        entry["access"] = classify(name)
        sizes[entry["access"]] += entry["bytes"]
    source = ["config.json", "model.safetensors.index.json"]
    return dict(format="axonmill.mixed-layout.v1", model_type=config["model_type"],
                sha256={name: digest(root/name) for name in source} | shard_digests(root, shards, entries),
                payload_bytes=dict(sizes), unused_rules=unused, tensors=entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plan = build(args.checkpoint)
    with args.output.open("x") as file:
        json.dump(plan, file, sort_keys=True, separators=(",", ":"))
    print(json.dumps(dict(tensors=len(plan["tensors"]), payload_bytes=plan["payload_bytes"],
                          unused_rules=plan["unused_rules"])))


if __name__ == "__main__":
    main()
