"""Expose untouched AngelSlim tensors under the architecture name recognized by SGLang 0.5.10."""

import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="new directory on the weights filesystem")
    a = parser.parse_args()
    config = json.loads((a.source / "config.json").read_text())
    if config.get("architectures") != ["Eagle3LlamaForCausalLM"]:
        parser.error("expected AngelSlim Eagle3LlamaForCausalLM architecture")
    a.output.mkdir(parents=True)
    config["architectures"] = ["LlamaForCausalLMEagle3"]
    (a.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    os.link(a.source / "model.safetensors", a.output / "model.safetensors")
