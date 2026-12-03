"""Freeze a small multilingual transfer panel from the RSI-evaluator source order."""

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--per-source", type=int, default=2)
    parser.add_argument("--skip-per-source", type=int, default=0)
    parser.add_argument("--sources", nargs="+", default=["MMLU-Pro", "MBPP", "CMRC2018", "CrossWOZ"])
    parser.add_argument("--max-input", type=int, default=192)
    parser.add_argument("--manifest", type=Path, help="only consider IDs in this frozen RSI panel")
    parser.add_argument("--exclude-panel", type=Path, action="append", default=[],
                        help="exclude every source group represented in this previous JSONL panel")
    args = parser.parse_args()
    if args.per_source < 1 or args.skip_per_source < 0:
        parser.error("--per-source must be positive and --skip-per-source must be nonnegative")
    wanted = args.per_source + args.skip_per_source
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    sources = list(dict.fromkeys(args.sources))
    chosen = {src: [] for src in sources}
    allowed = set(json.loads(args.manifest.read_text())["ids"]) if args.manifest else None
    excluded = {json.loads(line)["id"] for panel in args.exclude_panel for line in panel.read_text().splitlines()}
    seen_groups = set()
    distinct_groups = allowed is not None or bool(args.exclude_panel)
    if excluded:
        with args.samples.open() as sample_file:
            for line in sample_file:
                item = json.loads(line)
                if item["id"] in excluded:
                    seen_groups.add(item["group_id"])
    with args.samples.open() as sample_file:
        for line in sample_file:
            row = json.loads(line)
            if (allowed is not None and row["id"] not in allowed) or row["id"] in excluded:
                continue
            if distinct_groups and row["group_id"] in seen_groups:
                continue
            selection = chosen.get(row["source"])
            if selection is None or len(selection) == wanted:
                continue
            messages = row["messages"][:row["target_message_index"]]
            if not messages or not all(m["role"] in ("user", "assistant", "system") for m in messages):
                continue
            ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                enable_thinking=False)
            ids = ids.input_ids if hasattr(ids, "input_ids") else ids
            if 4 <= len(ids) <= args.max_input:
                selection.append(dict(id=row["id"], input_ids=[ids]))
                if distinct_groups:
                    seen_groups.add(row["group_id"])
            if all(len(rows) == wanted for rows in chosen.values()):
                break
    if any(len(rows) != wanted for rows in chosen.values()):
        raise ValueError(f"insufficient eligible prompts: { {src: len(rows) for src, rows in chosen.items() if len(rows) != wanted} }")
    with args.output.open("x") as stream:
        for src in sources:
            for row in chosen[src][args.skip_per_source:]:
                stream.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
