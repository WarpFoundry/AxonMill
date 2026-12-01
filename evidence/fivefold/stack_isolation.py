"""Interleave independent caches and compare the whole decoder graph to per-layer replay."""

import argparse
import importlib
import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType

import torch

from axonmill.package import package_hashes
from axonmill.source import digest


@torch.inference_mode()
def check(package, panels):
    name = "_axon_isolation_package"
    pkg = ModuleType(name)
    pkg.__path__ = [str(package.resolve())]
    sys.modules[name] = pkg
    worker = importlib.import_module(name + ".model").Worker(dict(root=package, plan=dict(context=4096)))
    body = worker.model.model.language_model
    graph = body._axon_stack
    panel_rows = [json.loads(line)["input_ids"] for line in panels.read_text().splitlines()]
    results = []
    for batch in (1, 4):
        for size in (255, 510, 2046):
            rows = [r for r in panel_rows if len(r) >= max(530, size + 9)]
            sessions = []
            solo = {}
            matches = 0
            for j in range(2):
                prefixes = [r[:size - (3 * i if j == 0 else 0) - j] for i, r in enumerate(rows[j * batch:(j + 1) * batch])]
                opened = worker.open("rsi-generate", dict(input_ids=prefixes, output_tokens=10))
                if len(prefixes) != batch:
                    raise ValueError("insufficient long rows for two concurrent requests")
                # Run the same request to completion, then compare its logits
                # byte-for-byte when a different cache runs between each step.
                solo_open = worker.open("rsi-generate", dict(input_ids=prefixes, output_tokens=10))
                solo_cache = worker.model(input_ids=solo_open.ids, attention_mask=solo_open.mask,
                                          use_cache=True, **worker.last_logits).past_key_values
                for step in range(8):
                    token = torch.tensor([[r[size + step]] for r in rows[j * batch:(j + 1) * batch]],
                                         device=opened.ids.device)
                    if solo_open.mask is not None:
                        solo_open.mask = torch.cat((solo_open.mask, torch.ones_like(solo_open.mask[:, :1])), 1)
                    prediction = worker.model(input_ids=token, attention_mask=solo_open.mask,
                                              past_key_values=solo_cache, use_cache=True, **worker.last_logits)
                    solo[j, step] = hashlib.sha256(prediction.logits.float().cpu().numpy().tobytes()).digest()
                del solo_cache, prediction
                caches = []
                for _ in range(2):
                    reply = worker.model(input_ids=opened.ids, attention_mask=opened.mask,
                                         use_cache=True, **worker.last_logits)
                    caches.append(reply.past_key_values)
                sessions.append((opened, caches))
            points = []
            # A and B keep their caches alive across alternating forwards; the
            # longest family grows past 2,048 and switches between dense and padded masks.
            for step in range(8):
                for j, (opened, caches) in enumerate(sessions):
                    token = torch.tensor([[r[size + step]] for r in rows[j * batch:(j + 1) * batch]],
                                         device=opened.ids.device)
                    if opened.mask is not None:
                        opened.mask = torch.cat((opened.mask, torch.ones_like(opened.mask[:, :1])), 1)
                    logits = []
                    for side, cache in enumerate(caches):
                        body._axon_stack = graph if side else lambda *args: None
                        reply = worker.model(input_ids=token, attention_mask=opened.mask,
                                             past_key_values=cache, use_cache=True, **worker.last_logits)
                        logits.append(reply.logits[:, -1].double())
                    actual = hashlib.sha256(logits[1].float().cpu().numpy().tobytes()).digest()
                    matches += actual == solo[j, step]
                    p, q = (v.log_softmax(-1) for v in logits)
                    points.append(dict(max_kl=(p.exp() * (p - q)).sum(-1).max().item(),
                                       max_abs=(logits[0] - logits[1]).abs().max().item(),
                                       same_argmax=bool((p.argmax(-1) == q.argmax(-1)).all())))
            body._axon_stack = graph
            results.append(dict(batch=batch, width=size, comparisons=len(points)*batch,
                                isolated_replays=matches, expected_replays=len(solo),
                                worst_kl=max(p["max_kl"] for p in points),
                                max_logit_error=max(p["max_abs"] for p in points),
                                identical_top1=all(p["same_argmax"] for p in points)))
    return dict(cases=results, graphs=len(graph.graphs), packages=package_hashes(package),
                panel_sha256=digest(panels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("panels", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    result = check(args.package, args.panels)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result["cases"])
    if any(c["isolated_replays"] != c["expected_replays"] for c in result["cases"]):
        raise SystemExit("interleaving changed the candidate logits")
