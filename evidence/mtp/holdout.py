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
    args = parser.parse_args()
    if args.per_source < 1 or args.skip_per_source < 0:
        parser.error("--per-source must be positive and --skip-per-source must be nonnegative")
    wanted = args.per_source + args.skip_per_source
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    sources = ("MMLU-Pro", "MBPP", "CMRC2018", "CrossWOZ")
    chosen = {src: [] for src in sources}
    with args.samples.open() as sample_file:
        for line in sample_file:
            row = json.loads(line)
            selection = chosen.get(row["source"])
            if selection is None or len(selection) == wanted:
                continue
            messages = row["messages"][:row["target_message_index"]]
            if not messages or not all(m["role"] in ("user", "assistant", "system") for m in messages):
                continue
            ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                enable_thinking=False)
            ids = ids.input_ids if hasattr(ids, "input_ids") else ids
            if 4 <= len(ids) <= 192:
                selection.append(dict(id=row["id"], input_ids=[ids]))
            if all(len(rows) == wanted for rows in chosen.values()):
                break
    if any(len(rows) != wanted for rows in chosen.values()):
        raise ValueError("there are too few eligible prompts in at least one source")
    with args.output.open("x") as stream:
        for src in sources:
            for row in chosen[src][args.skip_per_source:]:
                stream.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
