"""Capture the ordinary decoder calls during a real prefill and verify owned request caches."""

import argparse
import gc
import importlib
import json
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import monotonic
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache

from axonmill.package import package_hashes
from axonmill.source import digest

from .batch_prefix_parity import divergences
from .exact_bank import load_worker
from .graph_cache_export import Export
from .variable_graph_layout import VariableLayout


def owned_cache(source, config):
    cache = DynamicCache(config=config)
    for i, layer in enumerate(source.layers):
        if hasattr(layer, "conv_states"):
            cache.update_conv_state(layer.conv_states.clone(), i)
            cache.update_recurrent_state(layer.recurrent_states.clone(), i)
        else:
            cache.update(layer.keys.clone(), layer.values.clone(), i)
    return cache


def errors(a, b):
    result = []
    for u, v in zip(a.layers, b.layers, strict=True):
        keys = ("conv_states", "recurrent_states") if hasattr(u, "conv_states") else ("keys", "values")
        for key in keys:
            x, y = getattr(u, key), getattr(v, key)
            if x.shape != y.shape:
                raise ValueError("cache shape mismatch")
            result.append((x.float() - y.float()).norm() / x.float().norm().clamp_min(1.0e-9))
    return torch.stack(result).max().item()


class Capture:
    def __init__(
        self,
        worker,
        state,
        variable=False,
        grouped=False,
        split_recurrence=False,
        stream=None,
        envelope=False,
    ):
        self.model = worker.model
        self.body = self.model.model.language_model
        self.graph = torch.cuda.CUDAGraph()
        mask = state.mask.clone()
        self.pad_id = worker.tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = worker.tokenizer.eos_token_id
        self.shift = 0
        self.recurrent_bounds = None
        if split_recurrence:
            ends = torch.arange(mask.size(0) + 1, dtype=torch.int32, device=mask.device) * mask.size(1)
            self.recurrent_bounds = ends.repeat_interleave(2)[:-1]
        self.layout = VariableLayout(mask) if variable else None
        self.envelope = envelope
        if envelope:
            if not variable or split_recurrence:
                raise ValueError("enveloped capture requires an exact-width variable layout")
            self.static_ids = state.ids.clone()
            self.static_mask = mask.clone()
        manager = None
        self.inputs = []

        def retain(layer, args, kwargs):
            if self.layout is not None:
                dest = kwargs.get("attention_mask")
                if envelope and dest is not None and id(dest) not in self.layout.masks:
                    self.layout.update_mask(dest, self.static_mask)
                self.layout.remember(dest)
            self.inputs.append({key: value for key, value in kwargs.items() if key != "hidden_states"})

        varlen = importlib.import_module(type(worker).__module__.rsplit(".", 1)[0] + ".varlen_attention")
        gdn = importlib.import_module(type(worker).__module__.rsplit(".", 1)[0] + ".gdn_prefill")
        chunk_rule = gdn.chunk_gated_delta_rule

        def pinned_chunk(*args, **kwargs):
            # The ordinary adapter caches only the most recent shape.
            self.inputs.append(kwargs["cu_seqlens"])
            if self.recurrent_bounds is not None:
                kwargs["cu_seqlens"] = self.recurrent_bounds
                output, states = chunk_rule(*args, **kwargs)
                return output, states[1::2]
            return chunk_rule(*args, **kwargs)

        left_padding = varlen.left_padding

        def pinned_layout(mask):
            layout = left_padding(mask)
            self.inputs.append(layout)
            return layout

        def start(module, args, kwargs):
            nonlocal manager
            self.rotary = kwargs["position_embeddings"]
            self.rotary_tables = [table.clone() for table in self.rotary]
            self.hidden = args[0] if args else kwargs["hidden_states"]
            manager = torch.cuda.graph(self.graph, stream=stream)
            manager.__enter__()
            if envelope:
                self.layout.update(self.static_mask)
                self.hidden.copy_(self.body.embed_tokens(self.static_ids))

        def stop(module, args, output):
            nonlocal manager
            self.last = output
            if envelope:
                self.logits = self.model.lm_head(self.body.norm(output[:, -1:]))
            manager.__exit__(None, None, None)
            manager = None

        def run():
            return self.model(input_ids=state.ids, attention_mask=mask, use_cache=True, **worker.last_logits)

        run()
        a = self.body.layers[0].register_forward_pre_hook(start, with_kwargs=True)
        pins = [layer.register_forward_pre_hook(retain, with_kwargs=True) for layer in self.body.layers]
        b = self.body.layers[-1].register_forward_hook(stop)
        try:
            with ExitStack() as stack:
                stack.enter_context(patch.object(gdn, "chunk_gated_delta_rule", pinned_chunk))
                stack.enter_context(
                    patch.object(varlen, "left_padding", self.layout.layout if variable else pinned_layout)
                )
                if variable:
                    stack.enter_context(patch.object(varlen, "attend", self.layout.wrap(varlen.attend)))
                response = run()
            self.saved = response.past_key_values
            self.exporter = Export(self.saved, self.body.config) if grouped else None
        finally:
            for handle in pins:
                handle.remove()
            a.remove()
            b.remove()
            if manager is not None:
                import sys

                exc = sys.exc_info()
                try:
                    manager.__exit__(*exc)
                except RuntimeError:
                    if exc[0] is None:
                        raise
        if not isinstance(self.last, torch.Tensor):
            raise ValueError("unexpected terminal hidden state")

    def replay(self, ids, mask):
        shift = self.hidden.size(1) - ids.size(1)
        if self.envelope and (ids.shape != self.static_ids.shape or mask.shape != self.static_mask.shape):
            raise ValueError("enveloped graph requires the captured batch and width")
        if shift < 0:
            raise ValueError("input exceeds captured decoder width")
        if shift != self.shift:
            if self.recurrent_bounds is not None:
                self.recurrent_bounds[1::2].copy_(self.recurrent_bounds[:-1:2] + shift)
            for table, original in zip(self.rotary, self.rotary_tables, strict=True):
                table[:, shift:].copy_(original[:, : ids.size(1)])
            self.shift = shift
        if shift:
            ids = F.pad(ids, (shift, 0), value=self.pad_id)
            mask = F.pad(mask, (shift, 0))
        if self.envelope:
            self.static_ids.copy_(ids)
            self.static_mask.copy_(mask)
            self.graph.replay()
            logits = self.logits.clone()
        else:
            if self.layout is not None:
                self.layout.update(mask)
            self.hidden.copy_(self.body.embed_tokens(ids))
            self.graph.replay()
            logits = self.model.lm_head(self.body.norm(self.last[:, -1:]))
        cache = self.exporter.copy() if self.exporter else owned_cache(self.saved, self.body.config)
        if shift:
            for layer in cache.layers:
                if hasattr(layer, "keys"):
                    layer.keys = layer.keys[:, :, shift:]
                    layer.values = layer.values[:, :, shift:]
        if hasattr(self.saved, "_axon_text_owner"):
            cache._axon_text_owner = self.saved._axon_text_owner
        return logits, cache


@torch.inference_mode()
def study(run, recipe, variable=False, grouped=False, bucket=False, split_recurrence=False):
    package = run / "packages" / recipe
    worker = load_worker(package, "native_capture")
    src = run / "fidelity-panels" / "confirm-agent.jsonl"
    records = [row for row in map(json.loads, src.read_text().splitlines()) if len(row["input_ids"]) >= 1040][
        :12
    ]
    cases = {}
    for width in (302, 1024):
        lengths = [width, width - 2, width - 9, width - 5]
        lengths_by_group = (
            [
                lengths,
                [width - 83, width, width - 51, width - 10],
                [width - 3, width - 102, width, width - 71],
            ]
            if variable
            else [lengths] * 3
        )
        if bucket:
            lengths_by_group = [
                [n - shift for n in lens] for shift, lens in zip((3, 11, 0), lengths_by_group, strict=True)
            ]
        groups = [records[i : i + 4] for i in (0, 4, 8)]
        states = [
            worker.open(
                "rsi-generate",
                dict(
                    input_ids=[r["input_ids"][:n] for r, n in zip(rows, lens, strict=True)], output_tokens=9
                ),
            )
            for rows, lens in zip(groups, lengths_by_group, strict=True)
        ]

        def eager(state):
            reply = worker.model(
                input_ids=state.ids, attention_mask=state.mask, use_cache=True, **worker.last_logits
            )
            return reply.logits, reply.past_key_values

        t = monotonic()
        graph = Capture(worker, states[-1] if bucket else states[0], variable, grouped, split_recurrence)
        torch.cuda.synchronize()
        setup = monotonic() - t
        times = {"eager": [], "graph": []}
        fidelity = []
        for j, (rows, state) in enumerate(zip(groups, states, strict=True)):
            logits, cache = eager(state)
            result, owned = graph.replay(state.ids, state.mask)
            cache_error = errors(cache, owned)
            first = divergences(logits, result)
            # Reusing the graph for an unrelated prompt must leave returned caches intact.
            other = states[(j + 1) % len(states)]
            graph.replay(other.ids, other.mask)
            after = errors(cache, owned)
            mask = state.mask
            cached = []
            for step in range(8):
                ids = torch.tensor(
                    [[row["input_ids"][n + step]] for row, n in zip(rows, lengths_by_group[j], strict=True)],
                    device="cuda",
                )
                mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
                logits, result = (
                    worker.model(
                        input_ids=ids,
                        attention_mask=mask,
                        past_key_values=c,
                        use_cache=True,
                        **worker.last_logits,
                    ).logits
                    for c in (cache, owned)
                )
                cached.append(divergences(logits, result))
            fidelity.append(
                dict(
                    ids=[r["id"] for r in rows],
                    first=first,
                    cached=cached,
                    cache_rms=cache_error,
                    cache_rms_after_reuse=after,
                )
            )
        for it in range(12):
            state = states[it % 3]
            for role in times if it % 2 == 0 else reversed(times):
                torch.cuda.synchronize()
                t = monotonic()
                obj = eager(state) if role == "eager" else graph.replay(state.ids, state.mask)
                torch.cuda.synchronize()
                if it >= 3:
                    times[role].append((monotonic() - t) * 1000)
                del obj
        cases[str(width)] = dict(
            lengths=lengths_by_group,
            setup_s=setup,
            ms=times,
            ratio=median(times["eager"]) / median(times["graph"]),
            fidelity=fidelity,
        )
        print(
            width,
            cases[str(width)]["ratio"],
            max(r["cache_rms"] for r in fidelity),
            max(max(max(x) for x in r["cached"]) for r in fidelity),
            flush=True,
        )
        del graph
        gc.collect()
        torch.cuda.empty_cache()
    return dict(
        package=package_hashes(package), panel=digest(src), cases=cases, device=torch.cuda.get_device_name()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("candidate")
    p.add_argument("output", type=Path)
    p.add_argument("--variable", action="store_true")
    p.add_argument("--grouped", action="store_true")
    p.add_argument("--bucket", action="store_true")
    p.add_argument("--split-recurrence", action="store_true")
    a = p.parse_args()
    a.output.write_text(
        json.dumps(
            study(a.run, a.candidate, a.variable, a.grouped, a.bucket, a.split_recurrence),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
