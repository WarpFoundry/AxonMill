"""Render the frozen, model-independent messages through the chosen checkpoint."""

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("messages", "model", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    with args.messages.open() as source, args.output.open("x") as result:
        for line in source:
            row = json.loads(line)
            ids = tokenizer.apply_chat_template(
                row["messages"], tokenize=True, add_generation_prompt=True, enable_thinking=False
            )
            ids = ids.input_ids if hasattr(ids, "input_ids") else ids
            print(json.dumps(dict(id=row["id"], input_ids=[ids])), file=result)


if __name__ == "__main__":
    main()
