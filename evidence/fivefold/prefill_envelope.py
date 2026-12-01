"""Time the incremental cost of recording layout preparation, embedding and head in a prefill graph."""

import argparse
import gc
import json
from pathlib import Path
from statistics import median
from time import monotonic

import torch

from axonmill.package import package_hashes
from axonmill.source import digest

from .eager_prefix_capture import Capture, errors
from .exact_bank import load_worker


@torch.inference_mode()
def measure(run, candidate):
    package = run / "packages" / candidate
    worker = load_worker(package, "envelope")
    agent = run / "fidelity-panels/confirm-agent.jsonl"
    rows = [r for r in map(json.loads, agent.read_text().splitlines()) if len(r["input_ids"]) >= 1040][:8]
    result = {}
    for length in ("short", "long"):
        panel = run / "panels" / f"confirm-{length}.jsonl"
        first = list(map(json.loads, panel.read_text().splitlines()))[:4]
        frozen = [r["input_ids"] for r in first]
        width = max(map(len, frozen))
        batches = [frozen]
        for batch, pads in enumerate(((0, 13, 4, 29), (11, 0, 21, 2))):
            batches.append(
                [
                    r["input_ids"][: width - pad]
                    for r, pad in zip(rows[4 * batch : 4 * batch + 4], pads, strict=True)
                ]
            )
        states = [worker.open("rsi-generate", dict(input_ids=b, output_tokens=9)) for b in batches]
        graphs = {}
        setup = {}
        for role in ("decoder", "envelope"):
            start = monotonic()
            graphs[role] = Capture(
                worker, states[1], variable=True, grouped=True, envelope=role == "envelope"
            )
            torch.cuda.synchronize()
            setup[role] = monotonic() - start

        def eager(state):
            reply = worker.model(
                input_ids=state.ids, attention_mask=state.mask, use_cache=True, **worker.last_logits
            )
            return reply.logits, reply.past_key_values

        checks = []
        for j, state in enumerate(states):

            def compare():
                a, b = outputs
                return {"equal_logits": torch.equal(a[0], b[0]), "cache_error": errors(a[1], b[1])}

            outputs = [graph.replay(state.ids, state.mask) for graph in graphs.values()]
            first_check = compare()
            snapshot = outputs[-1][0].clone()
            other = states[(j + 1) % len(states)]
            for graph in graphs.values():
                graph.replay(other.ids, other.mask)
            held = compare()
            independent = torch.equal(snapshot, outputs[-1][0])
            mask = state.mask
            cached = []
            for _ in range(8):
                token = outputs[0][0][:, -1].argmax(-1, keepdim=True)
                mask = torch.cat((mask, torch.ones_like(mask[:, :1])), 1)
                replies = [
                    worker.model(
                        input_ids=token,
                        attention_mask=mask,
                        past_key_values=c,
                        use_cache=True,
                        **worker.last_logits,
                    )
                    for _, c in outputs
                ]
                outputs = [(reply.logits, reply.past_key_values) for reply in replies]
                cached.append(compare())
            checks.append(
                dict(
                    lengths=state.lengths,
                    first=first_check,
                    held=held,
                    independent=independent,
                    cached=cached,
                )
            )
            if not independent or any(
                not c["equal_logits"] or c["cache_error"] != 0 for c in [first_check, held, *cached]
            ):
                raise ValueError(f"enveloped capture changed results for {length} group {j}: {checks[-1]}")
        times = {name: [] for name in ("eager", "decoder", "envelope")}
        for i in range(21):
            state = states[i % 3]
            # Cycle all six permutations independently of the three input groups.
            order = list(times)
            if (i // 3) % 2:
                order.reverse()
            off = (i // 3 + i) % 3
            for name in order[off:] + order[:off]:
                torch.cuda.synchronize()
                start = monotonic()
                logits, cache = (
                    eager(state) if name == "eager" else graphs[name].replay(state.ids, state.mask)
                )
                logits[:, -1].argmax(-1).tolist()
                torch.cuda.synchronize()
                if i >= 3:
                    times[name].append(1000 * (monotonic() - start))
                del logits, cache
        ms = {name: median(v) for name, v in times.items()}
        result[length] = dict(ms=times, median_ms=ms, setup_s=setup, checks=checks, panel=digest(panel))
        print(length, ms, setup, flush=True)
        del graphs, graph, outputs, replies
        gc.collect()
        torch.cuda.empty_cache()
    return dict(
        package=package_hashes(package),
        agent_panel=digest(agent),
        cases=result,
        device=torch.cuda.get_device_name(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("candidate")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(measure(a.run, a.candidate), indent=2, allow_nan=False) + "\n")
