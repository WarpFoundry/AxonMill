"""Compare mixed-length, left-padded cached decode against full teacher logits."""

import hashlib
import os
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import torch

from .model import Worker


class BatchWorker(Worker):
    def open(self, task, data):
        if task != "rsi-score":
            return super().open(task, data)
        if len(data["rows"]) not in (1, 4) or not 1 <= data["steps"] <= 8:
            raise ValueError("invalid batch replay request")
        for row in data["rows"]:
            start, end = row["target_token_span"]
            if (
                not 2 <= start < end <= len(row["input_ids"])
                or start + data["steps"] > end
            ):
                raise ValueError("invalid teacher-forced target span")
        return SimpleNamespace(task=task, data=data)

    @torch.inference_mode()
    def score(self, data):
        rows = data["rows"]
        steps = data["steps"]
        starts = [row["target_token_span"][0] for row in rows]
        prefixes = [row["input_ids"][: s - 1] for row, s in zip(rows, starts)]
        gen = super().open(
            "rsi-generate", dict(input_ids=prefixes, output_tokens=steps + 1)
        )
        out = self.model(
            input_ids=gen.ids,
            attention_mask=gen.mask,
            use_cache=True,
            **self.last_logits,
        )
        mask = gen.mask
        cache = out.past_key_values
        logits = [out.logits[:, -1].float()] if data.get("include_prefill") else []
        for i in range(steps):
            token = torch.tensor(
                [[r["input_ids"][s - 1 + i]] for r, s in zip(rows, starts)],
                device=gen.ids.device,
            )
            if mask is not None:
                mask = torch.cat((mask, torch.ones_like(mask[:, :1])), dim=1)
            out = self.model(
                input_ids=token,
                attention_mask=mask,
                past_key_values=cache,
                use_cache=True,
                **self.last_logits,
            )
            logits.append(out.logits[:, -1].float())
            cache = out.past_key_values
        actual = torch.stack(logits, 1)
        path = Path(os.environ["AXON_BATCH_TRANSFER"]) / "reference.npy"
        if data["role"] == "base":
            np.save(path, actual.cpu().numpy(), allow_pickle=False)
            return dict(rows=len(rows))
        expected = torch.from_numpy(np.load(path, allow_pickle=False)).to(actual.device)
        if actual.shape != expected.shape:
            raise ValueError("reference and candidate logits have different shapes")
        p = expected.double().log_softmax(-1)
        kl = (p.exp() * (p - actual.double().log_softmax(-1))).sum(-1)
        if not torch.isfinite(kl).all():
            raise ValueError("non-finite batch KL")
        result = dict(kl=kl.tolist())
        if data.get("include_prefill"):
            result["logits_sha256"] = hashlib.sha256(actual.cpu().numpy().tobytes()).hexdigest()
        return result


def build(context):
    return BatchWorker(context)
