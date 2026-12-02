"""Prepare the original local checkpoint and re-render the transfer pilot with its chat template."""

import argparse
import gzip
import json
from collections import defaultdict, deque
from pathlib import Path

from transformers import AutoTokenizer

from axonmill.family_transfer import checkpoint_plan
from axonmill.fullbank import configure, render_job
from axonmill.package import emit
from axonmill.portable_speed import FIXTURE, short_screen_input
from axonmill.source import digest, link


def balanced(rows, count):
    groups = defaultdict(deque)
    for r in rows:
        if 8 <= len(r["input_ids"]) <= 3072:
            groups[(r["source"], r["domain"])].append(r)
    choices = []
    while len(choices) < count:
        before = len(choices)
        for group in sorted(groups):
            if groups[group]:
                choices.append(groups[group].popleft())
            if len(choices) == count:
                break
        if len(choices) == before:
            raise ValueError("too few candidate records")
    return choices


def prepare(model, previous, development, rsi, work):
    checkpoint_plan(model)
    source = work / "source"
    checkpoint = source / "checkpoint"
    checkpoint.mkdir(parents=True)
    for name in ("*.safetensors", "*.json", "*.jinja", "*.txt"):
        for p in model.glob(name):
            link(p, checkpoint / p.name)
    ref = previous / "packages/base"
    meta = json.loads((ref / "source.json").read_text())
    for name in ("architecture.py", "ARCHITECTURE-LICENSE"):
        link(ref / name, source / name)
    link(model / "LICENSE", source / "WEIGHTS-LICENSE")
    if json.loads((model / "config.json").read_text()).get("architectures") != [
        meta["architecture"]
    ]:
        raise ValueError(
            "the reference source loader does not implement this checkpoint class"
        )
    meta.update(
        hub=model.name,
        hub_revision=None,
        weights_sha256={p.name: digest(p) for p in model.glob("*.safetensors")},
    )
    (source / "source.json").write_text(json.dumps(meta, indent=2))
    emit(
        source,
        work / "packages/base",
        "base",
        [],
        context=4096,
        max_batch=4,
        attention="auto",
    )
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    source_data = FIXTURE / "longbench.jsonl.gz"
    assert (
        digest(source_data)
        == json.loads((FIXTURE / "manifest.json").read_text())[source_data.name]
    )
    with gzip.open(source_data, "rt") as stream:
        raw = {r["uid"]: r for r in map(json.loads, stream)}
    speed = {}
    for bucket in ("short", "long"):
        rows = []
        for split in ("search", "confirm"):
            for old in map(
                json.loads,
                (previous / "panels" / f"{split}-{bucket}.jsonl")
                .read_text()
                .splitlines(),
            ):
                view = raw[old["id"]]["views"][bucket]
                ids = tok.apply_chat_template(
                    view["messages"],
                    tools=view.get("tools"),
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=False,
                    enable_thinking=False,
                )
                if bucket == "long" and len(ids) > 1024:
                    ids = short_screen_input(tok, view)
                rows.append({"id": old["id"], "input_ids": ids})
        speed[bucket] = rows
    configure(rsi, model)
    banks = {}
    for bank, filename in (
        ("flat", "samples.jsonl"),
        ("agent", "agentic/trajectories.jsonl"),
    ):
        selections = {}
        for role, path, count in (
            ("fit", development / (bank + ".jsonl"), 24),
            ("eval", previous / "fidelity-panels" / ("confirm-" + bank + ".jsonl"), 32),
        ):
            choices = balanced(map(json.loads, path.read_text().splitlines()), count)
            selections[role] = {
                r["id"]: (r.get("episode_id") or r["id"]) for r in choices
            }
        assert not (set(selections["fit"].values()) & set(selections["eval"].values()))
        by_episode = defaultdict(set)
        for selected in selections.values():
            for key, episode in selected.items():
                by_episode[episode].add(key)
        rendered = {}
        with (rsi / filename).open() as f:
            for original in map(json.loads, f):
                if original["id"] in by_episode:
                    for row in render_job((bank, original), by_episode[original["id"]]):
                        if "input_ids" not in row:
                            raise ValueError(row)
                        rendered[row["id"]] = row
        for role, selected in selections.items():
            banks[role + "-" + bank] = [rendered[uid] for uid in selected]
    panel = {"speed": speed, "banks": banks}
    (work / "inputs.json").write_text(json.dumps(panel))
    (work / "inputs-identity.json").write_text(
        json.dumps(
            {
                "weights": meta["weights_sha256"],
                "architecture": meta["source_sha256"],
                "template": digest(model / "chat_template.jinja"),
                "tokenizer": digest(model / "tokenizer.json"),
                "inputs": digest(work / "inputs.json"),
                "fixture": digest(source_data),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("model", "previous", "development", "rsi", "work"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    prepare(**vars(a))
