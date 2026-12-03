"""Cooperative EAGLE3 linear-tree inference using one target and one trained draft head."""

from types import SimpleNamespace

import torch
from transformers import DynamicCache

from .dense_verifier import DenseVerifier
from .eagle3_head import Head
from .draft_chain_graph import DraftGraphs


class Session(SimpleNamespace):
    def close(self):
        if getattr(self, "target_cache", None):
            self.target_cache.close()


class Decoder:
    def __init__(self, target, context, opts):
        self.base = target
        self.model = model = target.speculative_target
        if opts["target_revision"] != target.speculative_target_id:
            raise ValueError("EAGLE3 target revision differs from its trained target")
        self.width = opts["draft_tokens"]
        self.capacity = opts["capacity"]
        self.rounds = opts.get("rounds_per_step", 4)
        if self.width < 1 or self.rounds < 1:
            raise ValueError("draft_tokens and rounds_per_step must be positive")
        self.head = Head.from_checkpoint(context["root"] / "draft", model)
        depth = model.config.num_hidden_layers
        # SGLang collects the inputs to layers 2, N/2 and N-3 by default.
        trained = (getattr(self.head.config, "eagle_config", None) or {}).get("eagle_aux_hidden_state_layer_ids")
        self.taps = tuple(opts.get("target_layers", trained or (1, depth // 2 - 1, depth - 4)))
        if len(self.taps) != 3 or not all(0 <= x < depth for x in self.taps):
            raise ValueError("three target feature layers are required")
        if opts.get("pack_parallel", False):
            from .grouped import bind as pack_attention
            from .projections import bind_qwen3, bind as pack_mlp
            bind_qwen3(model)
            pack_attention(self.head, None, {})
            pack_mlp(self.head, None, {})
        if opts.get("rms") in ("affine", "fused"):
            from .graph_norm import bind as graph_norm
            reduction = opts["rms"] == "fused"
            graph_norm(model, self.width + 1, reduction, classes=("Qwen3RMSNorm",))
            graph_norm(self.head, self.width + 1, reduction, classes=("LlamaRMSNorm",))
        self.body = model.model
        verifier = model
        if opts.get("fused_residual", False):
            from .eagle3_residual import ResidualTarget
            self.body = ResidualTarget(model.model, self.capacity, native_ops=opts.get("native_ops", False))
            if opts.get("native_ops", False):
                self.body.bind_gates(self.head)
            verifier = SimpleNamespace(model=self.body, config=model.config,
                                       get_output_embeddings=model.get_output_embeddings)
        if opts.get("draft_int8"):
            from .eagle3_int8 import bind as bind_draft_int8
            bind_draft_int8(self.head, context["root"])
        self.target_graph = DenseVerifier(verifier, self.taps, self.capacity)
        self.proposals = DraftGraphs(self.head, model.model, self.head.scores, self.width, self.capacity,
                                     token_map=self.head.token_map)
        self.plugin_warmups = {"speculative_decoding": self.probe}
        self.fixed_warmup = target.fixed_warmup

    def open(self, task, data):
        format_output = None
        if task != "spec-generate":
            prepare = getattr(self.base, "prepare_speculative_request", None)
            prepared = prepare(task, data) if prepare else None
            if prepared is None:
                return Session(fallback=(task, data))
            data, format_output = prepared
        ids = data["input_ids"]
        limit = data["max_new_tokens"]
        if not ids or limit < 1 or len(ids) + limit + self.width > self.capacity:
            raise ValueError("request exceeds the selected EAGLE3 graph profile")
        return Session(ids=ids, limit=limit, stop=set(data.get("stop_ids", [])), emitted=[],
                       target_cache=self.target_graph.open(), draft_cache=DynamicCache(config=self.head.config),
                       accepted=0, proposed=0, steps=0, format_output=format_output)

    @torch.inference_mode()
    def step(self, s):
        if hasattr(s, "fallback"):
            return {"phase": "forward", "output": self.base(*s.fallback)}
        from runtime.speculation import greedy_commit
        initial = not s.emitted
        if initial:
            ids = torch.tensor([s.ids], device=self.model.device)
            if hasattr(self.body, "forward_tapped"):
                hidden, features = self.body.forward_tapped(ids, s.target_cache.cache, self.taps)
            else:
                out = self.body(input_ids=ids, past_key_values=s.target_cache.cache,
                                use_cache=True, output_hidden_states=True)
                hidden = out.last_hidden_state
                features = [out.hidden_states[i + 1] for i in self.taps]
            s.anchor = self.model.lm_head(hidden[:, -1:]).argmax(-1)
            s.emitted.append(s.anchor.item())
            s.features = torch.cat(features, dim=-1)
            s.shifted = torch.cat((ids[:, 1:], s.anchor), dim=1)
            work = len(s.ids)
        else:
            work = 0
            for _ in range(self.rounds):
                remaining = s.limit - len(s.emitted)
                if self.width + s.draft_cache.get_seq_length() + s.shifted.shape[1] > self.capacity:
                    raise ValueError("request exceeds draft KV capacity")
                if s.draft_cache.get_seq_length():
                    draft = self.proposals.propose(s.draft_cache, s.features, s.shifted)
                else:
                    raw = self.head.prime(self.model.model, s.features, s.shifted, s.draft_cache)
                    confirmed = s.draft_cache.get_seq_length()
                    guesses = []
                    for i in range(self.width):
                        token = self.head.token_map[self.head.scores(raw).argmax(-1)]
                        guesses.append(token)
                        if i + 1 < self.width:
                            raw = self.head.prime(self.model.model, raw, token, s.draft_cache)
                    s.draft_cache.crop(confirmed)
                    draft = torch.cat(guesses, dim=1)
                batch = torch.cat((s.anchor, draft), dim=1)
                predictions, features = s.target_cache.verify(batch)
                trace = torch.cat((draft, predictions), dim=1)[0].tolist()
                emitted, accepted = greedy_commit(trace[:self.width], trace[self.width:], remaining, s.stop)
                n = len(emitted)
                s.target_cache.commit(n, self.width + 1)
                s.features = torch.cat([layer[:, :n] for layer in features], dim=-1)
                s.shifted = predictions[:, :n].clone()
                s.anchor = s.shifted[:, -1:]
                s.emitted.extend(emitted)
                s.proposed += self.width
                s.accepted += accepted
                s.steps += 1
                work += n
                if len(s.emitted) == s.limit or s.emitted[-1] in s.stop:
                    break
        result = {"phase": "prefill" if initial else "decode", "work": {"unit": "tokens", "count": work}}
        if len(s.emitted) == s.limit or s.emitted[-1] in s.stop:
            result["output"] = dict(token_ids=s.emitted, accepted_tokens=s.accepted, proposed_tokens=s.proposed,
                                    verification_steps=s.steps, verification_tokens=len(s.emitted) - 1)
            if s.format_output is not None:
                result["output"] = s.format_output(result["output"])
            s.close()
        return result

    def probe(self, request):
        state = self.open("spec-generate", request)
        while "output" not in self.step(state):
            pass
        return {"ready": state.steps > 0, "verification_steps": state.steps}


def bind(target, context, options):
    return Decoder(target, context, options)
