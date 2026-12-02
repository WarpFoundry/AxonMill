"""Teacher-force identical suffixes through real request caches and the deployed decode head."""

import argparse
import json
from pathlib import Path

import torch

from ..exact_bank import load_worker
from .adapter import install


@torch.inference_mode()
def run(work, native, output, prefix):
    inputs = json.loads((work / "inputs.json").read_text())["banks"]
    for role in ("base", "rotary", "folded"):
        worker = load_worker(work / "packages/base", role)
        if role != "base":
            install(worker, work, role, native, reuse_alignment=True)
        emitted = []
        hook = worker.model.get_output_embeddings().register_forward_hook(
            lambda module, args, value, emitted=emitted: emitted.append(
                value[0, -1].detach().clone()
            )
        )
        stats = {}
        for name in ("eval-flat", "eval-agent"):
            items = []
            for index, row in enumerate(inputs[name]):
                ids = row["input_ids"]
                n = min(8, len(ids) - 2)
                start = len(ids) - n - 1
                session = worker.open(
                    "rsi-generate", {"input_ids": [ids[:start]], "output_tokens": n + 1}
                )
                worker.step(session)
                emitted.clear()
                for token in ids[start : start + n]:
                    session.ids.fill_(token)
                    worker.step(session)
                logits = torch.stack(emitted)
                emitted.clear()
                ref = work / "teacher" / f"cached-{name}-{index}.pt"
                targets = session.ids.new_tensor(ids[start + 1 :])
                if role == "base":
                    torch.save(logits.cpu(), ref)
                    teacher = logits
                else:
                    teacher = torch.load(ref, weights_only=True).cuda()
                p, q = (v.float().log_softmax(-1) for v in (teacher, logits))
                match = (p.argmax(-1) == q.argmax(-1)).sum().item()
                items.append(
                    {
                        "id": row["id"],
                        "positions": n,
                        "agreements": match,
                        "kl": (p.exp() * (p - q))
                        .sum(-1, dtype=torch.float64)
                        .mean()
                        .item(),
                        "nll": -q.gather(1, targets[:, None]).mean().item(),
                    }
                )
            stats[name] = {
                "positions": sum(r["positions"] for r in items),
                "mean_kl": sum(r["kl"] for r in items) / len(items),
                "top1_agreement": sum(r["agreements"] for r in items)
                / sum(r["positions"] for r in items),
                "rows": items,
            }
        hook.remove()
        (output / f"{prefix}-cached-{role}.json").write_text(
            json.dumps(stats, indent=2) + "\n"
        )
        print(role, {k: v["mean_kl"] for k, v in stats.items()}, flush=True)
        del worker, session, hook
        import gc

        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("work", "native", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("--prefix", default="transfer")
    run(**vars(p.parse_args()))
