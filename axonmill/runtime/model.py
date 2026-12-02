"""MuxRT ABI 1 model worker used for inference and RSI measurements."""

import hashlib
import importlib
import importlib.util
import inspect
import json
import sys
import time
from types import SimpleNamespace

import torch
import transformers
from transformers import AutoTokenizer
from tokenizers import Tokenizer


def fingerprint(data, sort=False):
    return hashlib.sha256(
        json.dumps(data, sort_keys=sort, separators=(",", ":")).encode()
    ).hexdigest()


def load_class(root, source):
    if transformers.__version__ != source["transformers"]:
        raise RuntimeError(
            f"package needs transformers {source['transformers']}, found {transformers.__version__}"
        )
    if source.get("custom_loader"):
        return getattr(transformers, source["custom_loader"])
    name = source["module"]
    importlib.import_module(name.rpartition(".")[0])
    spec = importlib.util.spec_from_file_location(name, root / "architecture.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return getattr(module, source["architecture"])


class Worker:
    def __init__(self, context):
        root = context["root"]
        source = json.loads((root / "source.json").read_text())
        cls = load_class(root, source)
        self.remote = bool(source.get("custom_loader"))
        config_path = root / "runtime.json"
        runtime = json.loads(config_path.read_text()) if config_path.exists() else {}
        attention = runtime.get("attention", "eager")
        attention_args = (
            {} if attention == "auto" else {"attn_implementation": attention}
        )
        self.model = (
            cls.from_pretrained(
                root / "checkpoint",
                local_files_only=True,
                trust_remote_code=self.remote,
                dtype="auto",
                **attention_args,
            )
            .eval()
            .to("cpu" if runtime.get("stage_weights_on_cpu") else "cuda")
        )
        self.score_suffix_logits = runtime.get("score_suffix_logits", False)
        self.last_logits = (
            {"logits_to_keep": 1}
            if "logits_to_keep" in inspect.signature(self.model.forward).parameters
            else {}
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            root / "checkpoint", local_files_only=True, trust_remote_code=self.remote
        )
        token_file = root / "checkpoint/tokenizer.json"
        tokens = (
            Tokenizer.from_file(str(token_file)).get_vocab()
            if token_file.exists()
            else self.tokenizer.get_vocab()
        )
        active = self.tokenizer.get_vocab()
        if any(active.get(word) != index for word, index in tokens.items()):
            raise ValueError("runtime tokenizer changed a published token ID")
        self.vocab = fingerprint(tokens, sort=True)
        self.context = context["plan"]["context"]
        self.batch_limit = runtime.get("max_batch", 1)
        self.recipe = json.loads((root / "recipe.json").read_text())
        self.load_report = {
            "source_sha256": source["source_sha256"],
            "initial_attention": self.model.config.get_text_config()._attn_implementation,
            "transforms": [],
        }
        self.decoder = None
        for step in self.recipe.get("bindings", []):
            plugin = importlib.import_module("." + step["module"], __package__)
            if step.get("phase") == "decode":
                if len(self.recipe["bindings"]) != 1:
                    raise ValueError(
                        "whole-model decode requires an exclusive weight layout"
                    )
                self.decoder = plugin.Decoder(self.model, root, step)
                self.load_report["transforms"].append(
                    dict(operator=step["module"], phase="decode")
                )
            else:
                self.load_report["transforms"].append(
                    plugin.bind(self.model, root, step)
                )

    def fixed_warmup(self, plan):
        # Compiler warmup also happens in RSI's separate, untimed generation wave.
        state = self.open("rsi-generate", {"input_ids": [[1, 2]], "output_tokens": 2})
        while "output" not in self.step(state):
            pass
        lengths = sorted({n for binding in self.recipe["bindings"] for n in binding.get("warm_prefill", [])})
        if lengths:
            start = time.perf_counter()
            for length in lengths:
                if length + 1 > self.context:
                    raise ValueError("prefill warmup exceeds the granted context")
                item = Worker.open(self, "rsi-generate", dict(input_ids=[[1] * length], output_tokens=1))
                Worker.step(self, item)
            torch.cuda.synchronize()
            return {"tokens": 2, "prefill_lengths": lengths, "prefill_warmup_s": time.perf_counter() - start}
        return {"tokens": 2}

    def open(self, task, data):
        if task == "rsi-score":
            if len(data["input_ids"]) > self.context:
                raise ValueError("quality input exceeds context")
            return SimpleNamespace(task=task, data=data)
        chat = task == "chat"
        if chat:
            encoded = self.tokenizer.apply_chat_template(
                data["messages"],
                tools=data.get("tools"),
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                **data.get("chat_template_kwargs", {}),
            )
            rows, limit = [encoded["input_ids"]], data.get("max_tokens", 32)
        else:
            rows, limit = data["input_ids"], data["output_tokens"]
        lengths = [len(row) for row in rows]
        if (
            not 1 <= len(rows) <= self.batch_limit
            or min(lengths) < 1
            or limit < 1
            or max(lengths) + limit > self.context
        ):
            raise ValueError("generation exceeds the configured batch or context")
        width = max(lengths)
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = self.tokenizer.eos_token_id
        ids = torch.tensor(
            [[pad] * (width - len(row)) + list(row) for row in rows], device="cuda"
        )
        mask = (
            None
            if len(rows) == 1
            else torch.tensor(
                [[0] * (width - n) + [1] * n for n in lengths], device="cuda"
            )
        )
        return SimpleNamespace(
            task=task,
            ids=ids,
            lengths=lengths,
            mask=mask,
            limit=limit,
            cache=None,
            decoder_steps=0,
            generated=[],
            prefill=0.0,
            decode=0.0,
        )

    def replay_logits(self, ids, start, end):
        """Score the actual cached decode path using teacher tokens and a stock prefill."""
        if ids.dtype != torch.long or bool(
            ((ids < 0) | (ids >= self.model.config.vocab_size)).any()
        ):
            raise ValueError("token outside decode vocabulary")
        prefix = max(1, start)
        out = self.model(input_ids=ids[:, :prefix], use_cache=True, **self.last_logits)
        if start == 0:
            yield out.logits[0, -1:]
        if prefix == end:
            return
        session = self.decoder.prepare(out.past_key_values, end)
        del out
        for pos in range(prefix, end):
            yield self.decoder.advance(ids[:, pos : pos + 1], session)[0]

    @torch.inference_mode()
    def score(self, data):
        ids, (start, end), k = data["input_ids"], data["logits_span"], data["k"]
        if not 0 <= start < end <= len(ids):
            raise ValueError("invalid scoring span")
        forced = data.get("token_ids_by_position")
        tokens_gpu = torch.tensor([ids], device="cuda")
        if self.decoder:
            blocks = self.replay_logits(tokens_gpu, start, end)
        else:
            # The text worker may use a different vocabulary kernel for one or
            # four rows. Keep a dense tile when eliding unobserved prefix logits.
            lo = min(start, max(0, len(ids) - 16)) if self.last_logits and self.score_suffix_logits else 0
            options = {"logits_to_keep": len(ids)-lo} if lo else {}
            logits = self.model(input_ids=tokens_gpu, use_cache=False, **options).logits[0]
            blocks = logits[start-lo:end-lo].split(16)
        rows = []
        begin = start
        for logits_block in blocks:
            stop = begin + len(logits_block)
            block = logits_block.float()
            width = block.shape[-1]
            index = (
                block.topk(k).indices
                if forced is None
                else torch.tensor(forced[begin - start : stop - start], device="cuda")
            )
            selected = block.gather(-1, index)
            argmax = block.argmax(-1).tolist()
            labels = ids[begin + 1 : stop + 1]
            observed = (
                block[: len(labels)]
                .gather(
                    -1, torch.tensor(labels, device="cuda", dtype=torch.long)[:, None]
                )
                .flatten()
            )
            tail = block.scatter(-1, index, -torch.inf).logsumexp(-1)
            norm = torch.cat((selected, tail[:, None]), -1).logsumexp(-1)
            gold = (observed - norm[: len(labels)]).tolist()
            for j, (tokens, values, remaining) in enumerate(
                zip(
                    index.tolist(),
                    (selected - norm[:, None]).tolist(),
                    (tail - norm).tolist(),
                )
            ):
                rows.append(
                    dict(
                        ids=tokens,
                        logp=values,
                        tail_logp=remaining,
                        gold_logp=gold[j] if j < len(gold) else None,
                        argmax=argmax[j],
                    )
                )
            begin = stop
        return dict(
            vocab_sha256=self.vocab,
            vocab_size=width,
            input_sha256=fingerprint(ids),
            logits_span=[start, end],
            rows=rows,
        )

    @torch.inference_mode()
    def step(self, state):
        if state.task == "rsi-score":
            return {"phase": "score", "output": self.score(state.data)}
        prefill = not state.generated
        torch.cuda.synchronize()
        start = time.perf_counter()
        if self.decoder and not prefill and self.decoder.supports(state):
            if len(state.generated) == 1:
                state.cache = self.decoder.prepare(
                    state.cache, state.lengths[0] + state.limit - 1
                )
            logits = self.decoder.advance(state.ids, state.cache)
            state.decoder_steps += 1
        else:
            out = self.model(
                input_ids=state.ids,
                attention_mask=state.mask,
                past_key_values=state.cache,
                use_cache=True,
                **self.last_logits,
            )
            state.cache = out.past_key_values
            logits = out.logits
        state.ids = logits[:, -1].argmax(-1, keepdim=True)
        tokens = state.ids.flatten().tolist()
        if state.mask is not None:
            state.mask = torch.cat(
                [state.mask, torch.ones_like(state.mask[:, :1])], dim=1
            )
        elapsed = time.perf_counter() - start
        state.generated.append(tokens)
        if prefill:
            state.prefill = elapsed
        else:
            state.decode += elapsed
        report = {
            "phase": "prefill" if prefill else "decode",
            "work": {
                "unit": "tokens",
                "count": sum(state.lengths) if prefill else len(state.lengths),
            },
        }
        if len(state.generated) == state.limit or (
            state.task == "chat" and tokens[0] == self.tokenizer.eos_token_id
        ):
            if state.task == "chat":
                ids = [row[0] for row in state.generated]
                report["output"] = dict(
                    token_ids=ids,
                    text=self.tokenizer.decode(ids, skip_special_tokens=True),
                )
            else:
                report["output"] = dict(
                    input_tokens=state.lengths,
                    output_tokens=[len(state.generated)] * len(tokens),
                    prefill_s=state.prefill,
                    decode_s=state.decode,
                    cached_input_tokens=[0] * len(tokens),
                    vocab_sha256=self.vocab,
                    token_ids=list(map(list, zip(*state.generated))),
                )
        if self.decoder and "output" in report and state.task == "rsi-generate":
            report["output"]["decode_plugin_steps"] = state.decoder_steps
        return report


def build(context):
    return Worker(context)
