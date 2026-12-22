"""Optional, data-only text completion assets for native decoder deployments."""
import json
import shutil

from .artifacts import sha


def _decoder_config(checkpoint):
    config = json.loads((checkpoint/"config.json").read_bytes())
    if not isinstance(config, dict):
        raise ValueError("invalid decoder config")
    text = config.get("text_config", config)
    if not isinstance(text, dict):
        raise ValueError("invalid text_config")
    vocab = text.get("vocab_size")
    if type(vocab) is not int or not 0 < vocab <= 2**32:
        raise ValueError("invalid decoder vocabulary")
    return vocab, text.get("eos_token_id", config.get("eos_token_id"))


def settings(checkpoint):
    vocab, default_eos = _decoder_config(checkpoint)
    generation = checkpoint/"generation_config.json"
    overrides = json.loads(generation.read_bytes()) if generation.is_file() else {}
    eos = overrides.get("eos_token_id", default_eos)
    ids = eos if isinstance(eos, list) else [eos]
    if (not ids
            or any(type(i) is not int or not 0 <= i < vocab for i in ids)):
        raise ValueError("invalid decoder vocabulary or EOS IDs")
    return dict(schema="decoder-text-v1", tokenizer_sha256=sha(checkpoint/"tokenizer.json"),
                eos_token_ids=sorted(set(ids)))


def install(source, destination, profile, manifest):
    if (set(profile) != {"schema", "tokenizer_sha256", "eos_token_ids"}
            or profile["schema"] != "decoder-text-v1"
            or not isinstance(profile["eos_token_ids"], list) or not profile["eos_token_ids"]
            or any(type(i) is not int or not 0 <= i < 2**32 for i in profile["eos_token_ids"])):
        raise ValueError("invalid decoder text settings")
    shutil.copyfile(source/"tokenizer.json", destination/"tokenizer.json")
    if sha(destination/"tokenizer.json") != profile["tokenizer_sha256"]:
        raise ValueError("different text tokenizer")
    data = dict(profile, manifest_sha256=manifest)
    (destination/"text.json").write_text(json.dumps(data, sort_keys=True)+"\n")


def deployed(folder):
    """Validate an existing text binding before carrying it into another deployment."""
    path = folder/"text.json"
    if not path.exists() and not (folder/"tokenizer.json").exists():
        return None
    if not path.is_file() or not (folder/"tokenizer.json").is_file():
        raise ValueError("incomplete decoder text assets")
    data = json.loads(path.read_bytes())
    if data.pop("manifest_sha256", None) != sha(folder/"package/muxrt_model.json"):
        raise ValueError("text settings bound to a different manifest")
    if data.get("tokenizer_sha256") != sha(folder/"tokenizer.json"):
        raise ValueError("different text tokenizer")
    return data


def verify_graph(assets, folder, checks):
    """Bind the asset vocabulary and prompt limits to the imported greedy graph."""
    vocab, _ = _decoder_config(assets)
    manifest = json.loads((folder/"package/muxrt_model.json").read_bytes())
    nodes = manifest["targets"]["cuda"]["worker_options"]["graph"]["nodes"]
    if nodes[-1]["shape"][1] != vocab:
        raise ValueError("text vocabulary differs from the graph output")
    if any(len(case["token_ids"]) + 1 > nodes[0]["shape"][0] for case in checks):
        raise ValueError("check text exceeds graph capacity")


def check_cases(checkpoint, texts, capacity):
    """Encode an independent unlabeled panel with muxrt generate semantics."""
    if not isinstance(texts, list) or not texts or any(not isinstance(t, str) or not t for t in texts):
        raise ValueError("expected a nonempty array of nonempty strings")
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(checkpoint/"tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    seen = set()
    cases = []
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=True).ids
        if not ids or (capacity is not None and len(ids) + 1 > capacity):
            raise ValueError("check text must leave room for one prediction")
        if tuple(ids) in seen:
            raise ValueError("duplicate encoded check text")
        seen.add(tuple(ids))
        cases.append(dict(token_ids=ids))
    return cases


if __name__ == "__main__":
    from pathlib import Path
    import sys
    capacity = None if sys.argv[2] == "auto" else int(sys.argv[2])
    print(json.dumps(check_cases(Path(sys.argv[1]), json.load(sys.stdin), capacity)))
