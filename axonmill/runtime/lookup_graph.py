"""Run dense prompt-lookup verification in a shared worker-local CUDA graph."""

import torch

from .dense_verifier import DenseVerifier


def verifier_factory(model, proposal_width, capacity, natural_width=False):
    verifier = DenseVerifier(model, (), capacity, variable_width=natural_width)
    width = proposal_width + 1

    class Session:
        def __init__(self):
            self.slot = verifier.open()
            self.cache = self.slot.cache
            self.graph_width = None

        def verify(self, pending, candidates):
            tokens = pending + candidates
            length = self.cache.get_seq_length()
            if length and length + width <= capacity and len(pending) == 1:
                padded = tokens if natural_width else tokens + [0] * (width - len(tokens))
                ids = torch.tensor([padded], device=model.device)
                predictions, _ = self.slot.verify(ids)
                self.graph_width = len(tokens)
                return predictions[0, :len(tokens)].tolist()

            self.slot.finish_graph()
            ids = torch.tensor([tokens], device=model.device)
            result = model(ids, past_key_values=self.cache, use_cache=True,
                           logits_to_keep=len(candidates) + 1)
            self.graph_width = None
            return result.logits[0].argmax(-1).tolist()

        def discard(self, count):
            if self.graph_width is not None:
                self.slot.commit(self.graph_width - count, width)
            elif count:
                self.cache.crop(-count)

        def close(self):
            self.slot.close()

    return Session
