"""Verify packed tree-path compaction against ordinary tensor slice copies."""

from importlib.util import find_spec
from types import SimpleNamespace
import unittest

@unittest.skipUnless(find_spec("torch") and find_spec("triton"), "needs the optional CUDA worker")
class TreeColumnsTest(unittest.TestCase):
    def setUp(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA device unavailable")

    def test_noncontiguous_path_preserves_each_layer_and_head(self):
        import torch
        from axonmill.runtime.tree_kv_columns import ColumnBank

        def layer():
            # Each view has padding between heads and token rows.
            def tensor():
                return torch.randn(1, 3, 22, 32, device="cuda", dtype=torch.bfloat16)[:, :, ::2, :17]
            return SimpleNamespace(keys=tensor(), values=tensor())
        layers = [layer(), layer()]
        tensors = [tensor for slot in layers for tensor in (slot.keys, slot.values)]
        expected = [tensor.clone() for tensor in tensors]
        bank = ColumnBank.from_layers(layers)
        for slot, node in [(1, 3), (2, 5), (3, 8)]:
            bank.copy(1 + slot, 1 + node)
            for tensor in expected:
                tensor[:, :, 1 + slot].copy_(tensor[:, :, 1 + node])
        for tensor, reference in zip(tensors, expected):
            self.assertTrue(torch.equal(tensor, reference))
        layers[1].keys = layers[1].keys[:, :1]
        self.assertIsNone(ColumnBank.from_layers(layers))


    @unittest.skipUnless(find_spec("transformers"), "needs the optional model worker")
    def test_two_sessions_resume_from_their_committed_branches(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from axonmill.runtime.dense_tree_verifier import DenseTreeVerifier

        with torch.inference_mode():
            torch.manual_seed(73)
            cfg = Qwen3Config(vocab_size=96, hidden_size=64, intermediate_size=128,
                              num_hidden_layers=2, num_attention_heads=4,
                              num_key_value_heads=2, head_dim=16)
            model = Qwen3ForCausalLM(cfg).eval().to(device="cuda", dtype=torch.bfloat16)
            parents = (-1, 0, 1, 0, 3, 4)
            sessions = []
            for compact in (False, True):
                verifier = DenseTreeVerifier(model, (0,), 32, parents, compact_columns=compact)
                pair = []
                for prompt in ([5, 7, 9], [6, 8, 10, 12]):
                    txn = verifier.open()
                    model.model(input_ids=torch.tensor([prompt], device="cuda"),
                                past_key_values=txn.cache, use_cache=True)
                    pair.append(txn)
                sessions.append(pair)

            for turn, (owner, path) in enumerate(((0, [0, 3, 4]), (1, [0, 1]),
                                                   (0, [0, 1, 2]), (1, [0, 3, 4, 5]))):
                ids = torch.arange(11 + turn, 17 + turn, device="cuda")[None]
                results = []
                for pair in sessions:
                    txn = pair[owner]
                    predictions, taps = txn.verify(ids)
                    results.append((predictions.clone(), taps[0].clone()))
                    txn.commit_tree(path)
                for actual, expected in zip(results[1], results[0]):
                    self.assertTrue(torch.equal(actual, expected))
            for pair in sessions:
                pair[1].finish_graph()
            for baseline, candidate in zip(*sessions):
                for a, b in zip(baseline.cache.layers, candidate.cache.layers):
                    self.assertTrue(torch.equal(a.keys, b.keys))
                    self.assertTrue(torch.equal(a.values, b.values))


if __name__ == "__main__":
    unittest.main()
