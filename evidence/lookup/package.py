"""Assemble an AR-first model package with an optional prompt lookup profile."""
import argparse
import json
import os
from pathlib import Path
import shutil


def stage(args, package):
    def checkpoint(source, directory):
        dest = package / directory
        dest.mkdir(parents=True)
        files = []
        for file in sorted(source.iterdir()):
            if file.suffix in (".safetensors", ".json", ".txt", ".jinja", ".model"):
                os.link(file.resolve(), dest / file.name)
                files.append(f"{directory}/{file.name}")
        return files

    files = checkpoint(args.target, "target")
    assistant = getattr(args, "assistant", None)
    draft_files = checkpoint(assistant, "assistant") if assistant else []
    decoder = "assisted" if assistant else "prompt_lookup"
    profile = "assisted" if assistant else "lookup"
    shutil.copyfile(Path(__file__).resolve().parents[1] / "chat_request.py", package / "chat_request.py")
    shutil.copyfile(Path(__file__).with_name("target.py"), package / "target.py")
    shutil.copyfile(args.muxrt_root / f"src/plugins/decoding/{decoder}.py", package / f"{decoder}.py")
    memory = dict(context=args.context, requires=["cuda"],
                  resident_mib={"$device": args.grant - 768, "cpu:0": 2048},
                  work_mib={"$device": 512}, session_mib={"$device": 256})
    ordinary = dict(memory, profile="ar", files=["target.py", "chat_request.py", *files])
    options = dict(draft_tokens=args.width, max_ngram=args.ngram, rounds_per_step=args.rounds,
                   graph_capacity=args.graph_capacity, natural_width=args.natural_width)
    if assistant:
        options["draft"] = "assistant"
        options["assistant_graph_capacity"] = getattr(args, "assistant_graph_capacity", 0)
        del options["max_ngram"]
    lookup = dict(memory, profile=profile,
                  speculative_decoding=dict(entrypoint=f"{decoder}:bind", options=options),
                  plugin_warmups=dict(speculative_decoding=dict(input_ids=[1, 2, 3, 4, 1, 2])))
    manifest = dict(abi=1, model=args.target.name, tasks=["spec-generate", "chat"], entrypoint="target:load",
                    files=["target.py", "chat_request.py", f"{decoder}.py", *files, *draft_files], targets={"cuda": [ordinary, lookup]})
    (package / "muxrt_model.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return package


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("package", type=Path)
    parser.add_argument("--muxrt-root", type=Path, required=True)
    parser.add_argument("--grant", type=int, required=True, help="fixed CUDA memory grant in MiB")
    parser.add_argument("--assistant-graph-capacity", type=int, default=0)
    parser.add_argument("--assistant", type=Path, help="optional same-vocabulary pretrained draft checkpoint")
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--ngram", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--graph-capacity", type=int, default=0)
    parser.add_argument("--natural-width", action="store_true")
    args = parser.parse_args()
    stage(args, args.package)


if __name__ == "__main__":
    main()
