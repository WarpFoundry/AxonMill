"""Check batch-four cached decode on distinct teacher-forced records."""

import argparse
import json
import os
from pathlib import Path
import shutil
from statistics import mean
from tempfile import TemporaryDirectory
import uuid

from axonmill.measure import endpoints, exchange
from axonmill.package import package_hashes
from axonmill.source import digest, link


def graph_boundaries(sock, panel_root, width, transitions=(), exact_lengths=None):
    # Exercise both ends of the captured interval and revisit the first request
    # after running unrelated inputs with shorter and longer physical shapes.
    lengths = [width // 2, width, width // 2 - 1, width - 1, width + 1, width // 2 + 1]
    for boundary in transitions:
        if not width // 2 < boundary < width:
            raise ValueError("intermediate graph boundary lies outside the captured interval")
        lengths.extend((boundary - 1, boundary, boundary + 1))
    if exact_lengths:
        if transitions or min(exact_lengths) < 2:
            raise ValueError("supply positive explicit lengths or interior transitions")
        lengths = exact_lengths
    lengths = list(dict.fromkeys(lengths))
    outcomes = {}
    for bank in ("flat", "agent"):
        file = panel_root / "fidelity-panels" / f"confirm-{bank}.jsonl"
        rows = [r for r in map(json.loads, file.read_text().splitlines())
                if len(r["input_ids"]) >= max(lengths) + 9]
        if len(rows) < len(lengths):
            raise ValueError(f"insufficient {bank} prefixes for the graph boundary test")
        cases = list(zip(rows[:len(lengths)], lengths, strict=True))
        scores = []
        for record, length in [*cases, cases[0]]:
            row = dict(record, target_token_span=[length + 1, length + 9])
            for role in ("base", "candidate"):
                reply = exchange(sock, dict(
                    id=uuid.uuid4().hex, model=role, task="rsi-score",
                    input=dict(role=role, rows=[row], steps=8, include_prefill=True),
                ))["ok"]
            scores.append(dict(id=row["id"], length=length,
                               prefill_kl=reply["kl"][0][0], cached_kl=reply["kl"][0][1:],
                               logits_sha256=reply["logits_sha256"]))
        if scores[0]["logits_sha256"] != scores[-1]["logits_sha256"]:
            raise ValueError("replaying an independent request changed the candidate logits")
        unique = scores[:-1]
        outcomes[bank] = dict(
            panel_sha256=digest(file),
            requests=len(unique),
            mean_prefill_kl=mean(r["prefill_kl"] for r in unique),
            max_prefill_kl=max(r["prefill_kl"] for r in unique),
            mean_cached_kl=mean(mean(r["cached_kl"]) for r in unique),
            max_cached_kl=max(max(r["cached_kl"]) for r in unique),
            repeat_logits_match=True,
            cases=scores,
        )
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "candidate", "panel_root", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--batch", type=int, choices=(1, 4), default=4)
    parser.add_argument("--include-prefill", action="store_true", help="also compare the first next-token logits")
    parser.add_argument("--samples-per-bank", type=int, default=16)
    parser.add_argument("--isolate-graph-width", type=int)
    parser.add_argument("--transitions", nargs="*", type=int, default=[])
    parser.add_argument("--lengths", nargs="+", type=int, help="explicit graph and fallback request lengths")
    args = parser.parse_args()
    if args.samples_per_bank < args.batch or args.samples_per_bank % args.batch:
        parser.error("sample count must be a positive multiple of the batch size")
    if args.lengths and not args.isolate_graph_width:
        parser.error("explicit graph lengths require a binding to isolate")
    if args.isolate_graph_width and args.base.resolve() != args.candidate.resolve():
        parser.error("graph isolation requires the same package for both roles")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    packages = []
    identity = {}
    for name in ("base", "candidate"):
        source = getattr(args, name)
        identity[name] = package_hashes(source)
        pkg = root / name
        shutil.copytree(source, pkg, copy_function=link)
        shutil.copyfile(
            Path(__file__).with_name("batch_worker.py"), pkg / "batch_worker.py"
        )
        if name == "base" and args.isolate_graph_width:
            recipe = pkg / "recipe.json"
            data = json.loads(recipe.read_text())
            expected = ("gdn_prefill_graph", args.isolate_graph_width)
            removed = [b for b in data["bindings"] if (b["module"], b.get("prefill_width")) == expected]
            if len(removed) != 1:
                raise ValueError("expected one matching prefill graph binding")
            data["bindings"].remove(removed[0])
            recipe.unlink()
            recipe.write_text(json.dumps(data))
            identity["disabled_base_binding"] = removed[0]
        manifest = pkg / "muxrt_model.json"
        spec = json.loads(manifest.read_text())
        spec.update(model=name, entrypoint="batch_worker:build")
        spec["files"].append("batch_worker.py")
        manifest.unlink()
        manifest.write_text(json.dumps(spec))
        packages.append(pkg)
    scores = {}
    with (
        TemporaryDirectory(dir=root) as transfer,
        endpoints(
            os.environ["MUXRT_BIN"],
            packages,
            os.environ["WORKER_PYTHON"],
            root / "cache",
            root,
            1000,
            native=True,
            worker_env={"AXON_BATCH_TRANSFER": transfer},
        ) as sock,
    ):
        if args.isolate_graph_width:
            cases = graph_boundaries(sock, args.panel_root, args.isolate_graph_width, args.transitions, args.lengths)
            (root / "graph-boundaries.json").write_text(
                json.dumps(dict(identity=identity, cases=cases), indent=2) + "\n"
            )
            return
        for bank in ("flat", "agent"):
            file = args.panel_root / "fidelity-panels" / f"confirm-{bank}.jsonl"
            identity[bank] = digest(file)
            chosen = []
            for line in file.read_text().splitlines():
                row = json.loads(line)
                start, end = row["target_token_span"]
                if 2 <= start <= 1024 and end - start >= 4:
                    chosen.append(row)
                if len(chosen) == args.samples_per_bank:
                    break
            if len(chosen) != args.samples_per_bank:
                raise ValueError("insufficient eligible records in " + bank)
            scores[bank] = []
            for offset in range(0, len(chosen), args.batch):
                rows = chosen[offset : offset + args.batch]
                steps = min(
                    8,
                    min(
                        r["target_token_span"][1] - r["target_token_span"][0]
                        for r in rows
                    ),
                )
                for role in ("base", "candidate"):
                    res = exchange(
                        sock,
                        dict(
                            id=uuid.uuid4().hex,
                            model=role,
                            task="rsi-score",
                            input=dict(role=role, rows=rows, steps=steps, include_prefill=args.include_prefill),
                        ),
                    )["ok"]
                for row, kl in zip(rows, res["kl"], strict=True):
                    scores[bank].append(
                        dict(
                            id=row["id"],
                            prefix_length=row["target_token_span"][0] - 1,
                            kl=kl[1:] if args.include_prefill else kl,
                            **({"prefill_kl": kl[0]} if args.include_prefill else {}),
                        )
                    )
    summary = dict(
        batch=args.batch,
        identity=identity,
        scores=scores,
        bank_mean_kl={
            k: mean(mean(r["kl"]) for r in rows) for k, rows in scores.items()
        },
    )
    if args.include_prefill:
        summary["prefill_bank_mean_kl"] = {k: mean(r["prefill_kl"] for r in rows) for k, rows in scores.items()}
    (root / "batch-kl.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary["bank_mean_kl"], flush=True)


if __name__ == "__main__":
    main()
