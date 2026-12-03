"""Keep verified assistant KV in a one-token CUDA graph shared by model-worker sessions."""
from .dense_verifier import DenseVerifier


def runner_factory(model, capacity):
    graph = DenseVerifier(model, (), capacity)

    class DraftRunner:
        def __init__(self):
            self.slot = graph.open()
            self.cache = self.slot.cache

        def truncate(self, length):
            excess = self.cache.get_seq_length() - length
            if excess <= 0:
                return
            if self.cache.graph_length is None:
                self.cache.crop(-excess)
            else:
                # Inactive sessions are materialized before giving up the graph.
                self.cache.graph_length = length
                graph.graph.cached_length = length

        def next_token(self, inputs):
            length = self.cache.get_seq_length()
            if not length or length + inputs.shape[1] > capacity:
                self.slot.finish_graph()
                result = model(inputs, past_key_values=self.cache, use_cache=True, logits_to_keep=1)
                return result.logits[:, -1:].argmax(-1)
            for token in inputs.split(1, dim=1):
                predictions, _ = self.slot.verify(token)
                self.slot.commit(1, 1)
            # The caller retains all proposals until verification; graph output is borrowed.
            return predictions.clone()

        def close(self):
            self.slot.close()

    return DraftRunner
