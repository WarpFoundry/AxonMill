"""Render frozen throughput messages and tool schemas with the target tokenizer."""

import gzip
import hashlib
import json
from pathlib import Path

from .source import digest

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures/throughput-v0.2.0"


def short_screen_input(tokenizer, view, limit=1024):
    # Shorten document content before templating so the generation marker survives.
    messages = view["messages"]
    if len(messages) != 1 or messages[0]["role"] != "user":
        raise ValueError("the compact long-document view requires one user message")
    tokens = tokenizer.encode(messages[0]["content"], add_special_tokens=False)
    count = min(limit, len(tokens))
    while count > 0:
        left = count // 2
        text = (
            tokenizer.decode(tokens[:left], skip_special_tokens=False)
            + "\n…\n"
            + tokenizer.decode(tokens[-(count - left) :], skip_special_tokens=False)
        )
        ids = tokenizer.apply_chat_template(
            [{**messages[0], "content": text}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=False,
            enable_thinking=False,
        )
        if len(ids) <= limit:
            return ids
        count -= max(1, len(ids) - limit)
    raise ValueError("the chat template exceeds the screen context")


def render(checkpoint, out):
    from transformers import AutoTokenizer
    from tokenizers import Tokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    token_file = checkpoint / "tokenizer.json"
    vocab = (
        Tokenizer.from_file(str(token_file)).get_vocab()
        if token_file.exists()
        else tokenizer.get_vocab()
    )
    fingerprint = hashlib.sha256(
        json.dumps(vocab, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    hashes = json.loads((FIXTURE / "manifest.json").read_text())
    paths = {}
    for panel in ("longbench", "mixed"):
        p = FIXTURE / (panel + ".jsonl.gz")
        if digest(p) != hashes[p.name]:
            raise ValueError(f"portable fixture hash changed: {panel}")
        dest = out / (panel + ".jsonl")
        with gzip.open(p, "rt") as raw, dest.open("w") as sink:
            for row in map(json.loads, raw):
                item = {
                    k: row[k]
                    for k in ("uid", "task", "split", "context_tokens")
                    if k in row
                }
                for view, record in row["views"].items():
                    ids = tokenizer.apply_chat_template(
                        record["messages"],
                        tools=record.get("tools"),
                        add_generation_prompt=True,
                        tokenize=True,
                        return_dict=False,
                        enable_thinking=False,
                    )
                    if view == "long":
                        item["screen_ids"] = (
                            ids
                            if len(ids) <= 1024
                            else short_screen_input(tokenizer, record)
                        )
                    item["excerpt_ids" if view == "short" else "input_ids"] = ids
                sink.write(json.dumps(item, separators=(",", ":")) + "\n")
        paths[panel] = str(dest.resolve())
    return paths, fingerprint
