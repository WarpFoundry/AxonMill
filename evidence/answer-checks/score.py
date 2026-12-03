"""Check emitted answers from existing traces against the frozen RSI references."""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

from transformers import AutoTokenizer


def choice(response):
    # Prefer an explicitly signalled answer over letters mentioned in a derivation.
    text = response.replace("*", "").replace("#", "")
    answers = re.findall(r"(?i:\b(?:final\s+|correct\s+)?answer(?:\s+is)?\s*[:：]?\s*)"
                         r"(?:\(\s*)?([A-J])(?=[\s.,):]|$)", text)
    if answers:
        return answers[-1]
    initial = re.match(r"\s*\(?([A-J])(?=[.):]|\s*$)", text)
    return initial.group(1) if initial else None


def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold()
                   if not c.isspace() and not unicodedata.category(c).startswith("P"))


def read_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        yield from map(json.loads, f)


def response_decoder(checkpoint):
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    generation = checkpoint / "generation_config.json"
    cfg = json.loads((checkpoint / "config.json").read_text())
    cfg = cfg.get("text_config", cfg)
    if generation.is_file():
        cfg = {**cfg, **json.loads(generation.read_text())}
    stops = cfg.get("eos_token_id", tok.eos_token_id)
    stops = {stops} if isinstance(stops, int) else set(stops or ())
    if tok.eos_token_id is not None:
        stops.add(tok.eos_token_id)

    def decode(ids):
        end = next((i for i, token in enumerate(ids) if token in stops), len(ids))
        return tok.decode(ids[:end], skip_special_tokens=True)

    return decode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("references", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("arms", nargs="+", metavar="NAME=TRIALS")
    args = p.parse_args()
    decode = response_decoder(args.checkpoint)
    gold = {r["id"]: r["messages"][r["target_message_index"]]["content"]
            for r in read_rows(args.references) if r["source"] in {"MMLU-Pro", "CMRC2018"}}
    result = {"checkpoint": args.checkpoint.name, "reference_sha256": sha256(args.references.read_bytes()).hexdigest(),
              "arms": {}}
    panel = None
    for item in args.arms:
        name, filename = item.split("=", 1)
        tally = defaultdict(Counter)
        outcomes = defaultdict(set)
        for r in read_rows(Path(filename)):
            key = r["id"]
            if key not in gold:
                continue
            ids, = r["token_ids"]
            answer = decode(ids)
            if key.startswith("MMLU-Pro/"):
                letter = choice(answer)
                expected = choice(gold[key])
                if expected is None:
                    raise ValueError(f"unrecognized reference letter for {key}")
                status = "unparsed" if letter is None else "correct" if letter == expected else "incorrect"
            else:
                status = "correct" if normalize(answer) == normalize(gold[key]) else "incorrect"
            outcomes[key].add(status)
        if not outcomes or (panel is not None and outcomes.keys() != panel):
            raise ValueError("all arms must cover the same scored questions")
        panel = outcomes.keys()
        for key, values in outcomes.items():
            tally[key.split("/")[0]][next(iter(values)) if len(values) == 1 else "varied_by_repeat"] += 1
        result["arms"][name] = {"counts_by_unique_question": tally,
                                "per_question": {k: sorted(v) for k, v in outcomes.items()}}
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
