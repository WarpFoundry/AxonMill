"""Audit BF16 decoder package parameters against a local safetensors checkpoint."""
import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
from pathlib import Path


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate checkpoint index key")
    return result


@contextmanager
def checkpoint_tensors(source):
    """Open each declared shard once and check both directions of the index."""
    from safetensors import safe_open

    index = source/"model.safetensors.index.json"
    single = source/"model.safetensors"
    with ExitStack() as stack:
        if not index.exists():
            original = stack.enter_context(safe_open(single, framework="pt", device="cpu"))
            yield dict.fromkeys(original.keys(), original), digest(single)
            return
        if single.exists():
            raise ValueError("ambiguous single and sharded checkpoint")
        raw = index.read_bytes()
        mapping = json.loads(raw, object_pairs_hook=unique_object)["weight_map"]
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("expected nonempty checkpoint index")
        parts = {}
        for name, part in mapping.items():
            if (not isinstance(part, str) or Path(part).name != part or "\x00" in part
                    or Path(part).suffix != ".safetensors"):
                raise ValueError("invalid checkpoint shard name")
            parts.setdefault(part, set()).add(name)
        tensors = {}
        hashes = {index.name: hashlib.sha256(raw).hexdigest()}
        for part, expected in parts.items():
            shard = stack.enter_context(safe_open(source/part, framework="pt", device="cpu"))
            if set(shard.keys()) != expected:
                raise ValueError(f"checkpoint shard contents differ from index: {part}")
            hashes[part] = digest(source/part)
            tensors.update(dict.fromkeys(expected, shard))
        identity = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
        yield tensors, identity


def read_extent(stream, size, name, checksum, *, expected=None, block=4 << 20):
    """Hash exactly the bytes compared, including unpaired derived tables."""
    if block <= 0 or size < 0 or (expected is not None and len(expected) != size):
        raise ValueError(f"invalid comparison extent for {name}")
    buffer = bytearray(min(block, size))
    for start in range(0, size, block):
        count = min(block, size-start)
        if count < len(buffer):
            del buffer[count:]
        if stream.readinto(buffer) != count:
            raise ValueError(f"truncated {name}")
        if expected is not None and buffer != expected[start:start+count]:
            raise ValueError(f"parameter mismatch for {name}")
        checksum.update(buffer)


def verify(source, package):
    import torch

    weights = package/"package"/"weights.bin"
    manifest = json.loads((package/"package"/"muxrt_model.json").read_text())
    graph = manifest["targets"]["cuda"]["worker_options"]["graph"]
    mapping = json.loads((package/"mapping.json").read_text())
    graph_hash = hashlib.sha256(json.dumps(graph, sort_keys=True).encode()).hexdigest()
    if graph["dtype"] != "bf16" or mapping["graph_sha256"] != graph_hash:
        raise ValueError("package identity mismatch")
    config = json.loads((source/"config.json").read_text())
    if config.get("quantization_config"):
        raise ValueError("expected an unquantized decoder")
    nodes = graph["nodes"]
    if nodes[0]["op"] != "embedding" or nodes[-1]["op"] != "linear":
        raise ValueError("expected embedding and output projection")
    embedding, head_key = nodes[0]["args"][0], nodes[-1]["args"][1]
    tied = embedding == head_key
    if config.get("tie_word_embeddings", False) is not tied:
        raise ValueError("output projection sharing disagrees with checkpoint")
    rotary = {tuple(n["args"][1:]) for n in nodes if n["op"] in ("rotary", "partial_rotary")}
    if len(rotary) != 1:
        raise ValueError("expected one shared rotary table pair")
    cosine, sine = rotary.pop()
    extra = set()
    with checkpoint_tensors(source) as (original, identity), weights.open("rb") as f:
        before = os.fstat(f.fileno())
        extent = before.st_size
        checksum = hashlib.sha256()
        remaining = set(original.keys())
        total = len(remaining)
        for i in range(len(graph["constants"])):
            key = f"w{i}"
            entry = graph["constants"][key]
            name = mapping["sources"][key]
            rows, cols = entry["shape"]
            if (any(type(v) is not int for v in (rows, cols, entry["offset"]))
                    or f.tell() != entry["offset"] or min(rows, cols) < 1):
                raise ValueError(f"invalid extent for {key}")
            size = 2*rows*cols
            if size > extent-f.tell():
                raise ValueError(f"truncated {key}")
            if name in ("cos", "sin", "cos.half", "sin.half"):
                name = name.removesuffix(".half")
                if key != (cosine if name == "cos" else sine):
                    raise ValueError("rotary source does not match graph operand")
                if name in extra:
                    raise ValueError("duplicate rotary table")
                extra.add(name)
                read_extent(f, size, key, checksum)
                continue
            # New captures preserve checkpoint parameter paths. Legacy exports
            # used renamed module shells and a separate embedding alias.
            if name.startswith("checkpoint."):
                name = name.removeprefix("checkpoint.")
            elif name in ("embed.weight", "head.weight"):
                name = "model.embed_tokens.weight" if name == "embed.weight" else "lm_head.weight"
            else:
                name = "model." + name.replace(".attn.", ".")
            if name in ("model.embed_tokens.weight", "lm_head.weight"):
                if key != (embedding if name == "model.embed_tokens.weight" else head_key):
                    raise ValueError("table alias does not match graph operand")
                if tied:
                    name = "model.embed_tokens.weight"
            elif key in (embedding, head_key):
                raise ValueError("unexpected embedding or output projection source")
            if name not in remaining:
                raise ValueError(f"unexpected or duplicated parameter {name}")
            remaining.remove(name)
            tensor = original[name].get_tensor(name)
            if (tensor.dtype != torch.bfloat16 or
                    list(tensor.shape) not in ([rows, cols], [cols] if rows == 1 else None)):
                raise ValueError(f"parameter mismatch for {name}")
            expected = memoryview(tensor.view(-1).view(torch.uint8).numpy())
            read_extent(f, size, name, checksum, expected=expected)
        # Some tied checkpoints serialize a second copy of the output table.
        # Compare bits, including signed zeros, before counting that alias.
        if tied and remaining == {"lm_head.weight"}:
            head = original["lm_head.weight"].get_tensor("lm_head.weight")
            embed = original["model.embed_tokens.weight"].get_tensor("model.embed_tokens.weight")
            if (head.dtype != torch.bfloat16 or head.shape != embed.shape
                    or not torch.equal(head.view(torch.uint8), embed.view(torch.uint8))):
                raise ValueError("tied output table differs from embedding")
            remaining.remove("lm_head.weight")
        if remaining or f.read(1) or extra != {"cos", "sin"}:
            raise ValueError("incomplete decoder weight coverage")
        after = weights.stat()
        if (not os.path.samestat(before, after) or before.st_size != after.st_size or
                before.st_mtime_ns != after.st_mtime_ns or before.st_ctime_ns != after.st_ctime_ns):
            raise ValueError("weights changed during audit")
        if checksum.hexdigest() != mapping["weights_sha256"]:
            raise ValueError("package identity mismatch")
    return dict(graph_sha256=graph_hash, weights_sha256=checksum.hexdigest(),
                checkpoint_sha256=identity, config_sha256=digest(source/"config.json"),
                verified_parameters=total, derived_tables=sorted(extra))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("package", type=Path)
    parser.add_argument("--peer", type=Path)
    args = parser.parse_args()
    report = verify(args.source, args.package)
    if args.peer and verify(args.source, args.peer) != report:
        parser.error("decoder imports have different parameter audits")
    print(json.dumps(report, indent=2))
