"""Optional native one-layer MTP decoder for dense Qwen3.5 text packages."""

import copy
from functools import partial
from pathlib import Path
from time import perf_counter, perf_counter_ns

import torch
from safetensors import safe_open
from torch import nn
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask


class MTPHead(nn.Module):
    """Only the auxiliary checkpoint layer is owned by this module."""

    def __init__(self, body):
        super().__init__()
        config = copy.copy(body.config)
        if (config.model_type != "qwen3_5_text"
                or getattr(config, "mtp_num_hidden_layers", 0) != 1
                or getattr(config, "mtp_use_dedicated_embeddings", False)):
            raise ValueError("native MTP requires a dense Qwen3.5 shared-embedding MTP checkpoint")
        layer = body.layers[config.layer_types.index("full_attention")]
        config.layer_types = ["full_attention"]
        config.num_hidden_layers = 1
        self.config = config
        self.fc = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)
        norm = type(body.norm)
        self.pre_fc_norm_embedding = norm(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_fc_norm_hidden = norm(config.hidden_size, eps=config.rms_norm_eps)
        self.layers = nn.ModuleList([type(layer)(config, 0)])
        self.norm = norm(config.hidden_size, eps=config.rms_norm_eps)

    @classmethod
    def from_checkpoint(cls, body, checkpoint):
        reference = body.embed_tokens.weight
        with torch.device("meta"):
            head = cls(body)
        weights = {}
        for shard in sorted(Path(checkpoint).glob("*.safetensors")):
            with safe_open(shard, framework="pt") as stream:
                for name in stream.keys():
                    if name.startswith("mtp."):
                        key = name.removeprefix("mtp.")
                        if key in weights:
                            raise ValueError(f"duplicate MTP tensor {name}")
                        weights[key] = stream.get_tensor(name).to(reference)
        head.load_state_dict(weights, assign=True)
        return head.eval()

    def fuse(self, body, hidden, shifted):
        embeds = body.embed_tokens(shifted)
        return self.fc(torch.cat((self.pre_fc_norm_embedding(embeds),
                                   self.pre_fc_norm_hidden(hidden)), dim=-1))

    def forward(self, body, hidden, shifted, cache):
        fused = self.fuse(body, hidden, shifted)
        seen = cache.get_seq_length()
        positions = torch.arange(seen, seen + shifted.shape[1], device=shifted.device)[None]
        mask = create_causal_mask(config=self.config, inputs_embeds=fused, attention_mask=None,
                                  past_key_values=cache, position_ids=positions)
        return self.block(body, fused, cache, positions, mask)

    def block(self, body, fused, cache, positions, mask):
        rotation = body.rotary_emb(fused, positions[None].expand(3, -1, -1))
        result = self.layers[0](fused, position_embeddings=rotation, attention_mask=mask,
                                position_ids=positions, past_key_values=cache, use_cache=True)
        return self.norm(result[:, -1:])


class Decoder:
    yield_requested = None

    def __init__(self, target, context, options):
        from . import speculative_gdn

        self.target = target
        self.yield_requested = getattr(target, "yield_requested", None)
        self.prefill_forward = None
        backbone = target.model.model
        self.body = getattr(backbone, "language_model", backbone)
        self.lm_head = target.model.lm_head
        self.width = options.get("draft_tokens", 2)
        if type(self.width) is not int or self.width < 1:
            raise ValueError("draft_tokens must be a positive integer")
        self.head = MTPHead.from_checkpoint(self.body, context["root"] / "checkpoint")
        if options.get("grouped_query_rows", False):
            from .masked_query_groups import bind_hybrid
            bind_hybrid(self.body)
            bind_hybrid(self.head)
        self.draft_lm_head = self.lm_head
        draft_dtype = options.get("draft_vocab_precision", "bf16")
        if draft_dtype not in ("bf16", "int8", "int4"):
            raise ValueError(f"unknown MTP draft vocabulary precision {draft_dtype!r}")
        if draft_dtype in ("int8", "int4"):
            from .mtp_draft_vocab import load
            self.draft_lm_head = load(self.lm_head, context["root"], bits=int(draft_dtype[3:]))
        norm_mode = options.get("norm")
        if norm_mode not in (None, "affine", "reduce", "static_gain"):
            raise ValueError(f"unknown Qwen3.5 normalization mode {norm_mode!r}")
        if norm_mode == "static_gain":
            from . import static_gain
            static_gain.bind(self.body)
            static_gain.bind(self.head)
        elif norm_mode is not None:
            from . import qwen35_norm
            qwen35_norm.bind(self.body, self.width + 1, reduction=norm_mode == "reduce")
            qwen35_norm.bind(self.head, self.width + 1, reduction=norm_mode == "reduce")
        if options.get("pack_mlp", False):
            from . import projections
            projections.bind(self.body, None, {})
            projections.bind(self.head, None, {})
        if options.get("pack_parallel", False):
            from . import grouped
            grouped.bind(self.body, None, {})
            grouped.bind(self.head, None, {})
        self.verifier = speculative_gdn
        self.graph_capacity = options.get("graph_capacity", 0)
        if type(self.graph_capacity) is not int or self.graph_capacity < 0:
            raise ValueError("graph_capacity must be a nonnegative integer")
        if not self.graph_capacity and any(options.get(key) for key in ("capture_draft", "resident_target", "pad_tail")):
            raise ValueError("graph-backed MTP options require a positive graph_capacity")
        strategy = options.get("gdn_strategy", "snapshots")
        self.verifier.install(target.model, strategy=strategy,
                              direct_graph_projections=options.get("direct_graph_projections", False))
        self.pad_tail = options.get("pad_tail", False)
        self.verifier_output_scope = options.get("verifier_output_scope", "round")
        if self.verifier_output_scope not in ("round", "turn"):
            raise ValueError("verifier_output_scope must be round or turn")
        self.rounds = options.get("rounds_per_step", 1)
        self.slice_ms = options.get("slice_ms", 32)
        if type(self.rounds) is not int or self.rounds < 1 or self.slice_ms <= 0:
            raise ValueError("rounds_per_step and slice_ms must be positive")
        self.graph = None
        self.resident_draft = options.get("resident_draft", False)
        if self.resident_draft and not options.get("capture_draft"):
            raise ValueError("resident draft KV requires the captured proposal chain")
        self.draft_graph = None
        self.resident = options.get("resident_target", False)
        if self.graph_capacity:
            from .speculative_graph import TargetGraph
            if self.resident:
                from .hybrid_verifier import ResidentHybridGraph
                self.graph = ResidentHybridGraph(self.body, self.lm_head)
            else:
                self.graph = TargetGraph(self.body, self.lm_head)
            if options.get("capture_draft", False):
                from .draft_chain_graph import DraftGraphs
                self.draft_graph = DraftGraphs(self.head, self.body, self.draft_lm_head, self.width, self.graph_capacity)
        self.plugin_warmups = dict(getattr(target, "plugin_warmups", {}),
                                   speculative_decoding=self.probe)

    def __getattr__(self, name):
        return getattr(self.target, name)

    def probe(self, config):
        ids = config.get("input_ids", [1, 2])
        state = self.open("rsi-generate", dict(input_ids=[ids], output_tokens=self.width + 2))
        result = self.step(state)
        while "output" not in result:
            result = self.step(state)
        return dict(ready=state.steps > 0, verification_steps=state.steps)

    def open(self, task, data):
        state = self.target.open(task, data)
        if task in ("chat", "rsi-generate") and len(state.lengths) == 1:
            if self.resident_draft:
                from .dense_verifier import CursorCache
                state.draft_cache = CursorCache(config=self.head.config)
            else:
                state.draft_cache = DynamicCache(config=self.head.config)
            state.stop_ids = set(data.get("stop_ids", ()))
            if task == "chat":
                state.stop_ids.add(self.target.tokenizer.eos_token_id)
            state.steps = state.proposed = state.accepted = 0
            state.measure_decode = task == "rsi-generate" and data.get("measure_decode", False)
        return state

    def step(self, state):
        return self.step_with_budget(state, None)

    def step_with_budget(self, state, budget_ms):
        if not hasattr(state, "draft_cache"):
            limited = getattr(self.target, "step_with_budget", None)
            return limited(state, budget_ms) if budget_ms is not None and callable(limited) else self.target.step(state)
        if self.rounds == 1 or not state.generated:
            return self._step_once(state, budget_ms=budget_ms)
        from .verification import decode_slice
        budget = self.slice_ms if budget_ms is None else min(budget_ms, self.slice_ms)
        steps = state.steps
        start = perf_counter()
        # No other session can replay the graph within this synchronous worker turn.
        advance = partial(self._step_once, borrow=True) if self.verifier_output_scope == "turn" else self._step_once
        result = decode_slice(advance, state, max_rounds=self.rounds, budget_ms=budget,
                              yield_requested=self.yield_requested)
        if state.borrowed_verification and "output" not in result:
            self.own_verification(state)
        if state.task == "rsi-generate":
            if not hasattr(state, "slice_times"):
                state.slice_times, state.slice_rounds = [], []
            state.slice_times.append((perf_counter() - start) * 1000)
            state.slice_rounds.append(state.steps - steps)
            if "output" in result:
                result["output"].update(slice_ms=state.slice_times, slice_rounds=state.slice_rounds)
        return result

    @torch.inference_mode()
    def _step_once(self, state, borrow=False, budget_ms=None):
        if not hasattr(state, "draft_cache"):
            return self.target.step(state)
        prefill = not state.generated
        start = perf_counter()
        if prefill:
            if self.prefill_forward is None:
                cache = None
                if self.resident:
                    from .dense_verifier import CursorCache
                    cache = CursorCache(config=self.body.config)
                out = self.body(input_ids=state.ids, use_cache=True, past_key_values=cache)
                state.cache, state.verified_hidden = out.past_key_values, out.last_hidden_state
            else:
                progress = self.prefill_forward(state, budget_ms)
                if progress is not None:
                    state.prefill += perf_counter() - start
                    return progress
            state.anchor = self.lm_head(state.verified_hidden[:, -1:]).argmax(dim=-1)
            state.shifted = torch.cat((state.ids[:, 1:], state.anchor), dim=1)
            emitted = [state.anchor.item()]
            if state.measure_decode:
                state.decode_started_ns = perf_counter_ns()
            state.prefill += perf_counter() - start
        else:
            emitted = self.verify(state, borrow=borrow)
            state.decode += perf_counter() - start
        state.generated.extend(emitted)
        report = dict(phase="prefill" if prefill else "decode",
                      work=dict(unit="tokens", count=state.lengths[0] if prefill else len(emitted)))
        if len(state.generated) == state.limit or emitted[-1] in state.stop_ids:
            if state.task == "chat":
                report["output"] = dict(token_ids=state.generated,
                                        text=self.target.tokenizer.decode(state.generated, skip_special_tokens=True))
            else:
                report["output"] = dict(input_tokens=state.lengths, output_tokens=[len(state.generated)],
                                        token_ids=[state.generated], prefill_s=state.prefill,
                                        decode_s=state.decode, cached_input_tokens=[0],
                                        vocab_sha256=self.target.vocab, proposed_tokens=state.proposed,
                                        accepted_tokens=state.accepted, verification_steps=state.steps,
                                        verification_tokens=len(state.generated) - 1)
                if state.measure_decode:
                    report["output"]["decode_started_ns"] = state.decode_started_ns
        return report

    @staticmethod
    @torch.inference_mode()
    def own_verification(state):
        state.shifted = state.shifted.clone()
        state.verified_hidden = state.verified_hidden.clone()
        state.anchor = state.shifted[:, -1:]
        state.borrowed_verification = False

    def verify(self, state, borrow=False):
        from .verification import greedy_commit

        remaining = state.limit - len(state.generated)
        width = min(self.width, remaining - 1)
        proposed = []
        seen = state.draft_cache.get_seq_length()
        if (self.draft_graph and width == self.width and seen and
                seen + state.shifted.shape[1] + width <= self.graph_capacity):
            proposed = [self.draft_graph.propose(state.draft_cache, state.verified_hidden, state.shifted)]
        elif width:
            if self.resident_draft:
                self.draft_graph.release(state.draft_cache)
            hidden = self.head(self.body, state.verified_hidden, state.shifted, state.draft_cache)
            confirmed_draft_cache = state.draft_cache.get_seq_length()
            for i in range(width):
                token = self.draft_lm_head(hidden).argmax(dim=-1)
                proposed.append(token)
                if i + 1 != width:
                    hidden = self.head(self.body, hidden, token, state.draft_cache)
            state.draft_cache.crop(confirmed_draft_cache)

        inputs = torch.cat([state.anchor, *proposed], dim=1)
        graph_width = self.width + 1
        captured = (self.graph is not None and (width == self.width or self.pad_tail) and
                    state.cache.get_seq_length() + graph_width <= self.graph_capacity)
        if captured:
            check = inputs
            if width < self.width:
                # Earlier causal predictions cannot attend to these extra positions.
                suffix = inputs[:, -1:].expand(-1, self.width - width)
                check = torch.cat((inputs, suffix), dim=1)
            hidden, predictions, _ = self.graph.verify(state.cache, check, self.graph_capacity)
            if width < self.width:
                hidden = hidden[:, :width + 1]
                predictions = predictions[:, :width + 1]
        else:
            if self.resident:
                self.graph.release(state.cache)
            self.verifier.begin_block(state.cache)
            checked = self.body(input_ids=inputs, past_key_values=state.cache, use_cache=True)
            hidden = checked.last_hidden_state
            predictions = self.lm_head(hidden).argmax(dim=-1)
        trace = torch.cat((inputs[:, 1:], predictions), dim=1)[0].tolist()
        emitted, matched = greedy_commit(trace[:width], trace[width:], remaining, state.stop_ids)
        if captured:
            self.graph.commit(state.cache, len(emitted))
        else:
            self.verifier.commit_block(state.cache, len(emitted))
        state.shifted = predictions[:, :len(emitted)]
        state.verified_hidden = hidden[:, :len(emitted)]
        state.anchor = state.shifted[:, -1:]
        state.borrowed_verification = captured
        if captured and not borrow:
            self.own_verification(state)
        state.steps += 1
        state.proposed += width
        state.accepted += matched
        return emitted


def bind(target, context, options):
    return Decoder(target, context, options)


def bind_staged(target, context, options):
    """Attach the selected model stages before warmup on the shared decoder."""
    decoder = bind(target, context, options)
    stages = context["stage_providers"]

    def bind_stages(selected):
        confirmed = {}
        if "recurrent" in stages.get("verify", {}):
            stages["verify"]["recurrent"](decoder.body)
            confirmed["verify"] = {"recurrent": selected["verify"]["recurrent"]}
        if "prediction" in stages.get("verify", {}):
            if not hasattr(decoder.graph, "prediction_factory"):
                raise ValueError("the selected target graph does not support a prediction provider")
            decoder.graph.prediction_factory = stages["verify"]["prediction"](decoder.lm_head)
            confirmed.setdefault("verify", {})["prediction"] = selected["verify"]["prediction"]
        if "forward" in stages.get("prefill", {}):
            decoder.prefill_forward = stages["prefill"]["forward"](decoder, options["layers_per_check"])
            confirmed["prefill"] = {"forward": selected["prefill"]["forward"]}
        return confirmed

    decoder.bind_stages = bind_stages
    return decoder


bind_recurrent_stage = bind_staged
