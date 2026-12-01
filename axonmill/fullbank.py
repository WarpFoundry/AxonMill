"""Render every portable flat sample and every recorded agent view with the package tokenizer."""

import argparse
import itertools
import json
import multiprocessing
import os
from pathlib import Path
import sys


def project(job):
    kind, raw = job
    if kind == "flat":
        yield raw
        return
    for step in raw["steps"]:
        views = ["full"]
        if step.get("has_compact"):
            views.append("compact")
        if step.get("recorded_messages"):
            views.append("recorded")
        for view in views:
            yield snapshot(raw, step, view)


def render_job(job, selected=None):
    rows = []
    for sample in project(job):
        if selected is not None and sample["id"] not in selected:
            continue
        tags = {
            k: sample[k]
            for k in ("id", "domain", "source", "profile", "view", "episode_id")
            if k in sample
        }
        try:
            template = tokenizer.get_chat_template(tools=sample.get("tools"))
            item = render_sample(
                sample, tokenizer, template, {"enable_thinking": False}
            )
            rows.append(
                {
                    **tags,
                    "input_ids": item["input_ids"],
                    "target_token_span": item["target_token_span"],
                }
            )
        except (TypeError, ValueError, IndexError) as error:
            rows.append({**tags, "render_error": str(error)})
    return rows


def configure(root, checkpoint):
    from transformers import AutoTokenizer

    global tokenizer, render_sample, snapshot
    sys.path.insert(0, str(root))
    from render import render_sample
    from agentic.replay import snapshot

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)


def render(root, checkpoint, output, workers):
    configure(root, checkpoint)
    output.mkdir(exist_ok=True, parents=True)
    from .controller import save
    from .source import digest

    identity = dict(
        renderer=digest(root / "render.py"),
        replay=digest(root / "agentic/replay.py"),
        flat=digest(root / "samples.jsonl"),
        agent=digest(root / "agentic/trajectories.jsonl"),
        tokenizer_files={
            p.name: digest(p)
            for p in checkpoint.iterdir()
            if "tokenizer" in p.name or "template" in p.name
        },
        kwargs={"enable_thinking": False},
    )
    stamp = output / "render-identity.json"
    if stamp.exists() and json.loads(stamp.read_text()) != identity:
        raise ValueError("rendering inputs changed")
    if not stamp.exists() and any(
        (output / (bank + ".jsonl")).exists() for bank in ("flat", "agent")
    ):
        raise ValueError("pre-existing bank lacks a source receipt")
    save(stamp, identity)
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        for kind, file in (
            ("flat", "samples.jsonl"),
            ("agent", "agentic/trajectories.jsonl"),
        ):
            final = output / (kind + ".jsonl")
            if final.exists():
                continue
            stage = final.with_suffix(".partial")
            with (root / file).open() as source, stage.open("w") as dest:
                jobs = zip(itertools.repeat(kind), map(json.loads, source))
                for group in pool.imap(
                    render_job, jobs, chunksize=8 if kind == "flat" else 1
                ):
                    for row in group:
                        dest.write(json.dumps(row, separators=(",", ":")) + "\n")
            stage.replace(final)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rsi", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    render(args.rsi.resolve(), args.checkpoint, args.output, args.workers)
