"""Evaluation-only MuxRT entrypoint for tiled full-vocabulary, teacher-aligned KL."""

import hashlib
import inspect
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .model import Worker


class BankWorker(Worker):
    def __init__(self, context):
        super().__init__(context)
        self.side = json.loads((context["root"] / "bank.json").read_text())["side"]
        self.transfer = Path(os.environ["AXONMILL_SCORE_TRANSFER"])

    def open(self, task, data):
        if task == "bank-score":
            return SimpleNamespace(task=task, data=data)
        return super().open(task, data)

    @torch.inference_mode()
    def step(self, state):
        if state.task != "bank-score":
            return super().step(state)
        data = state.data
        rows = data["input_ids"]
        lengths = list(map(len, rows))
        width = max(lengths)
        if min(lengths) < 1 or width > self.context or len(rows) > self.batch_limit:
            raise ValueError("bank batch exceeds qualification bounds")
        device = self.model.device
        n = sum(lengths)
        k = 127
        shape = (n, k)
        digest = hashlib.sha256(
            json.dumps(rows, separators=(",", ":")).encode()
        ).hexdigest()
        teacher = self.side == "base"
        if not teacher and (self.transfer / "identity").read_text() != digest:
            raise ValueError("teacher observations belong to different inputs")
        mode = "w+" if teacher else "r"
        indices = np.memmap(
            self.transfer / "ids", dtype="int32", shape=shape, mode=mode
        )
        values = np.memmap(
            self.transfer / "logp", dtype="float32", shape=(n, k + 1), mode=mode
        )
        losses = []
        i = 0
        for logits in self.logit_blocks(rows):
            block = logits.float()
            interval = slice(i, i + len(block))
            i += len(block)
            if teacher:
                ix = block.topk(k).indices
                indices[interval] = ix.int().cpu().numpy()
            else:
                ix = torch.tensor(indices[interval], device=device, dtype=torch.long)
            selected = block.gather(-1, ix)
            tail = block.scatter_(-1, ix, -torch.inf).logsumexp(-1, keepdim=True)
            buckets = torch.cat([selected, tail], -1)
            logp = buckets - buckets.logsumexp(-1, keepdim=True)
            if teacher:
                values[interval] = logp.cpu().numpy()
            else:
                p = torch.tensor(values[interval], device=device, dtype=torch.float64)
                d = (p.exp() * (p - logp)).sum(-1)
                losses.append(d)
        if i != n:
            raise ValueError("causal LM returned the wrong number of logit positions")
        output = {"identity": digest, "positions": n, "vocab": self.vocab}
        if teacher:
            (self.transfer / "identity").write_text(digest)
        else:
            divergences = torch.cat(losses)
            if not torch.isfinite(divergences).all() or divergences.min() < -2e-5:
                raise ValueError("invalid grouped KL")
            output["sample_kl"] = [
                v.mean().item() for v in divergences.clamp_min_(0).split(lengths)
            ]
        return dict(phase="score", output=output)

    def logit_blocks(self, rows):
        device = self.model.device
        if getattr(self, "decoder", None):
            for row in rows:
                ids = torch.tensor([row], device=device)
                tile = torch.empty(
                    (min(32, len(row)), self.model.config.vocab_size),
                    dtype=torch.bfloat16,
                    device=device,
                )
                for pos, logits in enumerate(self.replay_logits(ids, 0, len(row))):
                    slot = pos % len(tile)
                    tile[slot].copy_(logits[0])
                    if slot + 1 == len(tile) or pos + 1 == len(row):
                        yield tile[: slot + 1]
            return
        if self.model.config.model_type == "qwen3_5":
            lengths = [len(r) for r in rows]
            width = max(lengths)
            ids = torch.tensor(
                [r + [0] * (width - len(r)) for r in rows], device=device
            )
            hidden = self.model.base_model(
                input_ids=ids, use_cache=False
            ).last_hidden_state
            hidden = torch.cat([h[:n] for h, n in zip(hidden, lengths)])
            head = self.model.get_output_embeddings()
            for start in range(0, len(hidden), 128):
                yield head(hidden[start : start + 128])
            return
        # Evaluate the whole causal prefix, including any model-specific logits transforms.
        # HF models supporting an index tensor can restrict the vocabulary projection
        # without changing the hidden-state prefill computation.
        selective = "logits_to_keep" in inspect.signature(self.model.forward).parameters
        config = self.model.config.get_text_config()
        window = max(1, (256 * 1024**2) // (4 * config.vocab_size))
        for row in rows:
            ids = torch.tensor([row], device=device)
            if len(row) <= window or not selective:
                logits = self.model(input_ids=ids, use_cache=False).logits[0]
                yield from logits.split(128)
                continue
            for start in range(0, len(row), window):
                positions = torch.arange(
                    start, min(start + window, len(row)), device=device
                )
                logits = self.model(
                    input_ids=ids, use_cache=False, logits_to_keep=positions
                ).logits[0]
                if len(logits) != len(positions):
                    raise ValueError("model did not honor its logits_to_keep selector")
                yield from logits.split(128)


def build(context):
    return BankWorker(context)
