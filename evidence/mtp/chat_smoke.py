"""Exercise one installed native MTP package profile over the ordinary MuxRT chat API."""

import argparse
import hashlib
import json
from pathlib import Path

from axonmill.measure import endpoints, exchange


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "muxrt", "worker_python", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--profile", choices=("mtp-bf16", "mtp-draft-int8"))
    parser.add_argument("--prompt", default="What is the capital of China? Answer in one sentence.")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    manifest = args.package / "muxrt_model.json"
    model = json.loads(manifest.read_text())["model"]
    data = {"messages": [{"role": "user", "content": args.prompt}], "max_tokens": 32,
            "chat_template_kwargs": {"enable_thinking": False}}
    with endpoints(args.muxrt, [args.package], args.worker_python, args.cache, args.output,
                   1280, native=True, profile=args.profile) as sock:
        output = exchange(sock, dict(id="package-chat-smoke", model=model, task="chat", input=data))["ok"]
        active, = exchange(sock, {"instances": True})["instances"].values()
        probe = active["load_report"].get("plugin_warmups", {}).get("speculative_decoding")
        if (active["state"] != "ready" or not output["text"] or not output["token_ids"]
                or bool(probe and probe.get("ready")) != bool(args.profile)):
            raise ValueError("chat output or the selected decoder's startup probe was missing")
        result = dict(model=model, profile=args.profile or "default", request=data, output=output,
                      decoder_probe=probe, manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                      fixed_memory=active["load_report"].get("fixed_memory"))
    (args.output / "receipt.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
