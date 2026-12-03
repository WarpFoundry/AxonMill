"""Assemble measured AR and native MTP targets into a local MuxRT release."""

import argparse
import filecmp
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from axonmill.source import link


def assemble(base, bf16, int8, output, model):
    if output.exists():
        raise FileExistsError(output)
    sources = (("ar", base), ("mtp-bf16", bf16), ("mtp-draft-int8", int8))
    manifest = json.loads((base / "muxrt_model.json").read_text())
    profiles = []
    files = []
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "release"
        staged.mkdir()
        for profile, source in sources:
            item = json.loads((source / "muxrt_model.json").read_text())
            if any(item[field] != manifest[field] for field in ("model", "abi", "entrypoint", "tasks")):
                raise ValueError(f"incompatible release in {source}")
            target = dict(item["targets"]["cuda"])
            decoder = target.get("speculative_decoding")
            if profile == "ar":
                if decoder:
                    raise ValueError("expected an ordinary AR base")
            else:
                dtype = "bf16" if profile == "mtp-bf16" else "int8"
                if (not decoder or decoder["entrypoint"] != "qwen35_mtp:bind"
                        or decoder["options"].get("draft_vocab_precision", "bf16") != dtype):
                    raise ValueError(f"unexpected draft configuration for {profile}")
            for name in item["files"]:
                relative = Path(name)
                if (relative.is_absolute() or ".." in relative.parts
                        or relative == Path("muxrt_model.json")):
                    raise ValueError(f"invalid release payload path {name!r}")
                src, dst = source / relative, staged / relative
                if dst.exists():
                    if not src.samefile(dst) and not filecmp.cmp(src, dst, shallow=False):
                        raise ValueError(f"profile {profile} changes shared file {name}")
                else:
                    link(src, dst)
                    files.append(name)
            profiles.append(dict(target, profile=profile, files=item["files"]))
        manifest.update(model=model, files=files, targets={"cuda": profiles})
        (staged / "muxrt_model.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staged.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    for role in ("base", "bf16", "int8", "output"):
        parser.add_argument(role, type=Path)
    args = parser.parse_args()
    assemble(args.base, args.bf16, args.int8, args.output, args.model)


if __name__ == "__main__":
    main()
