"""Capture full DFlash blocks with target-owned hybrid state and eager short tails."""

from .dense_verifier import CursorCache
from .hybrid_verifier import ResidentHybridGraph
from .speculative_gdn import begin_block, commit_block


def open_hybrid_verifier(model, capacity):

    body = getattr(model.model, "language_model", model.model)
    graph = None

    def open_session(taps, width, length):
        nonlocal graph
        if length + width > capacity:
            return None
        if graph is None:
            graph = ResidentHybridGraph(body, model.get_output_embeddings(), tuple(taps))

        class Session:
            def __init__(self):
                self.cache = CursorCache(config=body.config)
                self.tail = False

            def verify(self, ids):
                self.tail = ids.shape[1] < width
                if self.tail:
                    graph.release(self.cache)
                    begin_block(self.cache)
                    result = model(ids, past_key_values=self.cache, use_cache=True, output_hidden_states=True)
                    return result.logits.argmax(-1), tuple(result.hidden_states[i + 1] for i in taps)
                _, tokens, features = graph.verify(self.cache, ids, capacity)
                return tokens, features

            def commit(self, consumed, verified):
                if self.tail:
                    commit_block(self.cache, consumed)
                else:
                    graph.commit(self.cache, consumed)

            def close(self):
                # The inactive slot is overwritten by the next request's committed state.
                if graph.active is not None and graph.active() is self.cache:
                    graph.active = None
                    graph.static._axon_verification = None

        return Session()

    return open_session
