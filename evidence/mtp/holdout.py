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
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    sources = ("MMLU-Pro", "MBPP", "CMRC2018", "CrossWOZ")
    chosen = {src: [] for src in sources}
    with args.samples.open() as sample_file:
        for line in sample_file:
            row = json.loads(line)
            selection = chosen.get(row["source"])
            if selection is None or len(selection) == 2:
                continue
            messages = row["messages"][:row["target_message_index"]]
            if not messages or not all(m["role"] in ("user", "assistant", "system") for m in messages):
                continue
            ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                enable_thinking=False)
            ids = ids.input_ids if hasattr(ids, "input_ids") else ids
            if 4 <= len(ids) <= 192:
                selection.append(dict(id=row["id"], input_ids=[ids]))
            if all(len(rows) == 2 for rows in chosen.values()):
                break
    if any(len(rows) != 2 for rows in chosen.values()):
        raise ValueError("at least two eligible prompts are required from every source")
    with args.output.open("x") as stream:
        for src in sources:
            for row in chosen[src]:
                stream.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
