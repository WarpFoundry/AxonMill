"""Check tiled top-two selection against all vocabulary rows, including ties."""
from types import SimpleNamespace
import unittest


class MarkovSiblings(unittest.TestCase):
    def test_second_choice_and_partial_last_tile(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        from axonmill.runtime.dspark_markov import CachedMarkov
        torch.manual_seed(71)
        vocab, rank = 67, 8
        mats = [torch.randint(-2, 3, (vocab, rank), device="cuda").bfloat16() for _ in range(2)]
        embed, proj = mats
        head = SimpleNamespace(markov_head_type="vanilla", markov_w1=SimpleNamespace(weight=embed),
                               markov_w2=SimpleNamespace(weight=proj))
        selector = CachedMarkov(SimpleNamespace(markov_head=head), slots=1)
        scores = torch.randint(-1, 2, (1, 7, vocab), device="cuda").bfloat16()
        for token in [6, 13, 6]:
            prev = torch.tensor([[token]], device="cuda")
            both = selector.top_two(scores, prev)
            expected = []
            for step in range(scores.shape[1]):
                row = scores[0, step] + (proj.float() @ embed[token].float()).bfloat16()
                top = torch.argsort(row, descending=True, stable=True)[:2]
                expected.append(top)
                token = int(top[0])
            torch.testing.assert_close(both, torch.stack(expected, dim=1))
            torch.testing.assert_close(both[:1], selector(scores, prev, None))
