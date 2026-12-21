"""Optional, data-only text completion assets for native decoder deployments."""
import json
import shutil

from .artifacts import sha


def settings(checkpoint):
    config = json.loads((checkpoint/"config.json").read_bytes())
    generation = checkpoint/"generation_config.json"
    overrides = json.loads(generation.read_bytes()) if generation.is_file() else {}
    eos = overrides.get("eos_token_id", config.get("eos_token_id"))
    ids = eos if isinstance(eos, list) else [eos]
    vocab = config["vocab_size"]
    if (type(vocab) is not int or not 0 < vocab <= 2**32 or not ids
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
