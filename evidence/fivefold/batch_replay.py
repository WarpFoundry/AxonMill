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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "candidate", "panel_root", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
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
        for bank in ("flat", "agent"):
            file = args.panel_root / "fidelity-panels" / f"confirm-{bank}.jsonl"
            identity[bank] = digest(file)
            chosen = []
            for line in file.read_text().splitlines():
                row = json.loads(line)
                start, end = row["target_token_span"]
                if 2 <= start <= 1024 and end - start >= 4:
                    chosen.append(row)
                if len(chosen) == 16:
                    break
            if len(chosen) != 16:
                raise ValueError("insufficient eligible records in " + bank)
            scores[bank] = []
            for offset in range(0, 16, 4):
                rows = chosen[offset : offset + 4]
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
                            input=dict(role=role, rows=rows, steps=steps),
                        ),
                    )["ok"]
                for row, kl in zip(rows, res["kl"], strict=True):
                    scores[bank].append(
                        dict(
                            id=row["id"],
                            prefix_length=row["target_token_span"][0] - 1,
                            kl=kl,
                        )
                    )
    summary = dict(
        batch=4,
        identity=identity,
        scores=scores,
        bank_mean_kl={
            k: mean(mean(r["kl"]) for r in rows) for k, rows in scores.items()
        },
    )
    (root / "batch-kl.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary["bank_mean_kl"], flush=True)


if __name__ == "__main__":
    main()
