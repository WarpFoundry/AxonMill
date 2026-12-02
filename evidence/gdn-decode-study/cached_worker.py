"""Study-only MuxRT worker for a full-vocabulary KL check on cached decode steps."""

import os
from pathlib import Path

import numpy as np
import torch

from .model import Worker


class CachedWorker(Worker):
    @torch.inference_mode()
    def score(self, data):
        if "logits_span" in data:
            return super().score(data)
        tokens = torch.tensor([data["input_ids"]], device="cuda")
        start, end = data["target_token_span"]
        assert 2 <= start < end <= tokens.shape[1] <= self.context
        prefix = self.model(input_ids=tokens[:, : start - 1], use_cache=True, **self.last_logits)
        cache = prefix.past_key_values
        logits = []
        for pos in range(start - 1, end - 1):
            result = self.model(
                input_ids=tokens[:, pos : pos + 1], past_key_values=cache,
                use_cache=True, **self.last_logits,
            )
            cache = result.past_key_values
            logits.append(result.logits[0, -1].float())
        actual = torch.stack(logits)
        path = Path(os.environ["AXON_STUDY_TRANSFER"]) / "teacher.npy"
        if data["side"] == "base":
            np.save(path, actual.cpu().numpy(), allow_pickle=False)
            return {"positions": len(logits)}
        expected = torch.from_numpy(np.load(path, allow_pickle=False)).to(actual.device)
        assert actual.shape == expected.shape
        p = expected.double().log_softmax(-1)
        q = actual.double().log_softmax(-1)
        kl = (p.exp() * (p - q)).sum(-1)
        assert torch.isfinite(kl).all()
        return {
            "positions": len(logits), "kl": kl.tolist(),
            "equal_logits": (expected == actual).all(-1).tolist(),
        }


def build(context):
    return CachedWorker(context)
