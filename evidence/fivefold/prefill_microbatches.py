"""Compare one four-lane prefill with two equal-width microbatches on shared model weights."""

import argparse
import gc
import importlib
import json
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers.cache_utils import DynamicCache, DynamicLayer, LinearAttentionLayer

from axonmill.package import package_hashes
from axonmill.source import digest

from .batch_prefix_parity import divergences
from .eager_prefix_capture import Capture, errors
from .exact_bank import load_worker


@contextmanager
def private_workspace(worker, buffers):
    namespace = type(worker).__module__.rsplit(".", 1)[0]
    cls = importlib.import_module(namespace + ".blockscaled_matmul").Matmul
    project = cls.project

    def isolated(op, *args, **kwargs):
        if op not in buffers:
            buffers[op] = torch.empty_like(op.scratch)
        previous, op.scratch = op.scratch, buffers[op]
        try:
            return project(op, *args, **kwargs)
        finally:
            op.scratch = previous

    with patch.object(cls, "project", isolated):
        yield


class Split:
    def __init__(self, worker, seed):
        self.worker = worker
        self.streams = [torch.cuda.Stream() for _ in range(2)]
        self.graphs = []
        self.buffers = []
        for index, stream in enumerate(self.streams):
            # Capture each half with a real padding mask so the same graph can
            # subsequently accept unrelated lengths, including fully valid lanes.
            ids = seed.ids[index * 2 : index * 2 + 2]
            mask = seed.mask[index * 2 : index * 2 + 2].clone()
            mask[0, 0] = 0
            storage = {}
            with private_workspace(worker, storage):
                graph = Capture(worker, SimpleNamespace(ids=ids, mask=mask), variable=True, stream=stream)
            self.graphs.append(graph)
            self.buffers.append(storage)
        self.body = self.graphs[0].body
        self.source = self.graphs[0].saved

    def run(self, state, parallel):
        main = torch.cuda.current_stream()
        for i, graph in enumerate(self.graphs):
            stream = self.streams[i] if parallel else main
            stream.wait_stream(main)
            with torch.cuda.stream(stream):
                graph.layout.update(state.mask[2 * i : 2 * i + 2])
                graph.hidden.copy_(self.body.embed_tokens(state.ids[2 * i : 2 * i + 2]))
                graph.graph.replay()
        if parallel:
            for stream in self.streams:
                main.wait_stream(stream)
        hidden = torch.cat([g.last[:, -1:] for g in self.graphs])
        logits = self.worker.model.lm_head(self.body.norm(hidden))
        cache = DynamicCache(config=self.body.config)
        for dest, left, right in zip(cache.layers, *(g.saved.layers for g in self.graphs), strict=True):
            dest.device, dest.dtype = left.device, left.dtype
            if type(dest) is DynamicLayer:
                dest.keys = torch.cat((left.keys, right.keys))
                dest.values = torch.cat((left.values, right.values))
                dest.is_initialized = True
            elif type(dest) is LinearAttentionLayer:
                dest.conv_states = torch.cat((left.conv_states, right.conv_states))
                dest.recurrent_states = torch.cat((left.recurrent_states, right.recurrent_states))
                dest.max_batch_size, dest.conv_kernel_size = (
                    dest.conv_states.size(0),
                    dest.conv_states.size(-1),
                )
                dest.is_conv_states_initialized = dest.is_recurrent_states_initialized = (
                    dest.has_previous_state
                ) = True
            else:
                raise ValueError("unverified cache class")
        if hasattr(self.source, "_axon_text_owner"):
            cache._axon_text_owner = self.source._axon_text_owner
        return logits, cache


@torch.inference_mode()
def study(run, candidate):
    package = run / "packages" / candidate
    worker = load_worker(package, "microbatch")
    base = load_worker(run / "packages/base", "microbatch_reference")
    bank = run / "fidelity-panels/confirm-agent.jsonl"
    episodes = [r for r in map(json.loads, bank.read_text().splitlines()) if len(r["input_ids"]) >= 1040][:8]
    cases = {}

    def plain(w, state):
        reply = w.model(input_ids=state.ids, attention_mask=state.mask, use_cache=True, **w.last_logits)
        return reply.logits, reply.past_key_values

    for length in ("short", "long"):
        panel = run / "panels" / f"confirm-{length}.jsonl"
        frozen = list(map(json.loads, panel.read_text().splitlines()))[:4]
        width = max(len(r["input_ids"]) for r in frozen)
        batches = [[r["input_ids"] for r in frozen]]
        for i, pads in enumerate(((0, 7, 11, 18), (27, 0, 9, 44))):
            batches.append(
                [
                    r["input_ids"][: width - pad]
                    for r, pad in zip(episodes[4 * i : 4 * i + 4], pads, strict=True)
                ]
            )
        states = [worker.open("rsi-generate", dict(input_ids=b, output_tokens=9)) for b in batches]
        seed = states[1]
        torch.cuda.synchronize()
        initial = torch.cuda.memory_allocated()
        t = monotonic()
        whole = Capture(worker, seed, variable=True, grouped=True)
        torch.cuda.synchronize()
        before_split = torch.cuda.memory_allocated()
        whole_setup = monotonic() - t
        t = monotonic()
        split = Split(worker, seed)
        torch.cuda.synchronize()
        setup = dict(
            whole_s=whole_setup,
            whole_allocated=before_split - initial,
            split_s=monotonic() - t,
            split_allocated=torch.cuda.memory_allocated() - before_split,
        )
        paths = dict(
            bf16=lambda state: plain(base, state),
            parent=lambda state: plain(worker, state),
            whole=lambda state: whole.replay(state.ids, state.mask),
            serial=lambda state: split.run(state, False),
            parallel=lambda state: split.run(state, True),
        )
        fidelity = []
        for j, state in enumerate(states):
            outputs = {key: fn(state) for key, fn in paths.items()}
            serial_cache = outputs["serial"][1]
            parallel_cache = outputs["parallel"][1]
            relative = errors(serial_cache, parallel_cache)
            paths["parallel"](states[(j + 1) % len(states)])
            held = errors(serial_cache, parallel_cache)
            mask = state.mask
            series = []
            for step in range(9):
                row = {
                    k: divergences(outputs["bf16"][0], pair[0]) for k, pair in outputs.items() if k != "bf16"
                }
                row["parallel_vs_serial"] = divergences(outputs["serial"][0], outputs["parallel"][0])
                series.append(row)
                if step == 8:
                    break
                token = outputs["bf16"][0][:, -1].argmax(-1, keepdim=True)
                mask = torch.cat((mask, torch.ones_like(mask[:, :1])), 1)
                for key, (_, cache) in list(outputs.items()):
                    w = base if key == "bf16" else worker
                    reply = w.model(
                        input_ids=token,
                        attention_mask=mask,
                        past_key_values=cache,
                        use_cache=True,
                        **w.last_logits,
                    )
                    outputs[key] = (reply.logits, reply.past_key_values)
            fidelity.append(
                dict(
                    lengths=state.lengths,
                    parallel_cache_relative=relative,
                    parallel_cache_after_reuse=held,
                    kl=series,
                )
            )
            if relative or held or any(max(row["parallel_vs_serial"]) > 1.0e-8 for row in series):
                raise ValueError("concurrent microbatches differ from isolated serial execution")
        times = {key: [] for key in paths}
        for i in range(12):
            state = states[i % len(states)]
            order = list(paths)
            order = order[i % len(order) :] + order[: i % len(order)]
            for key in order:
                torch.cuda.synchronize()
                start = monotonic()
                logits, cache = paths[key](state)
                logits[:, -1].argmax(-1).tolist()
                torch.cuda.synchronize()
                elapsed = (monotonic() - start) * 1000
                if i >= 3:
                    times[key].append(elapsed)
                del logits, cache
        ms = {k: median(v) for k, v in times.items()}
        print(length, ms, flush=True)
        cases[length] = dict(
            ms=times,
            median_ms=ms,
            setup=setup,
            checks=fidelity,
            panel=digest(panel),
            ids=[r["id"] for r in frozen] + [r["id"] for r in episodes],
        )
        del whole, split, paths, outputs
        gc.collect()
        torch.cuda.empty_cache()
    return dict(package=package_hashes(package), agent_panel=digest(bank), cases=cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("candidate")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(study(a.run, a.candidate), indent=2, allow_nan=False) + "\n")
