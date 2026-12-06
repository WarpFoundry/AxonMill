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
        vocab, rank = 131, 8
        mats = [torch.randint(-2, 3, (vocab, rank), device="cuda").bfloat16() for _ in range(2)]
        embed, proj = mats
        head = SimpleNamespace(markov_head_type="vanilla", markov_w1=SimpleNamespace(weight=embed),
                               markov_w2=SimpleNamespace(weight=proj))
        draft = SimpleNamespace(markov_head=head)
        scores = torch.randint(-1, 2, (1, 7, vocab), device="cuda").bfloat16()
        for tile in (32, 128):
            self.check_choices(CachedMarkov(draft, slots=1, tile=tile), embed, proj, scores)

    def check_choices(self, selector, embed, proj, scores):
        import torch
        buffer = torch.empty((2, scores.shape[1]), device=scores.device, dtype=torch.long)
        for token in [6, 13, 6]:
            prev = torch.tensor([[token]], device="cuda")
            both = selector.top_two(scores, prev)
            self.assertIs(selector.top_two_into(scores, prev, buffer), buffer)
            torch.testing.assert_close(buffer, both)
            expected = []
            for step in range(scores.shape[1]):
                row = scores[0, step] + (proj.float() @ embed[token].float()).bfloat16()
                top = torch.argsort(row, descending=True, stable=True)[:2]
                expected.append(top)
                token = int(top[0])
            torch.testing.assert_close(both, torch.stack(expected, dim=1))
            torch.testing.assert_close(both[:1], selector(scores, prev, None))

    def test_colliding_tokens_keep_independent_biases_on_graph_replay(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        from axonmill.runtime.dspark_markov import CachedMarkov

        torch.manual_seed(904)
        vocab, rank = 131, 8
        embedding, projection = [torch.randint(-2, 3, (vocab, rank), device="cuda").bfloat16() for _ in range(2)]
        head = SimpleNamespace(markov_head_type="vanilla", markov_w1=SimpleNamespace(weight=embedding),
                               markov_w2=SimpleNamespace(weight=projection))
        selector = CachedMarkov(SimpleNamespace(markov_head=head), slots=4, tile=128, two_way=True)
        scores = torch.randint(-1, 2, (1, 1, vocab), device="cuda").bfloat16()
        previous = torch.zeros((1, 1), device="cuda", dtype=torch.long)
        output = torch.empty((2, 1), device="cuda", dtype=torch.long)
        selector.top_two_into(scores, previous, output)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            selector.top_two_into(scores, previous, output)

        selector.tags.fill_(-1)
        selector.next_way.zero_()
        sets = [[], []]
        for token in [0, 4, 0, 8, 0, 4, 1, 5, 3, 5, 3, 7, 1]:
            group = sets[token % 2]
            if token in group:
                group.remove(token)
            elif len(group) == 2:
                group.pop(0)
            group.append(token)

            previous.fill_(token)
            graph.replay()
            logits = scores[0, 0] + (projection.float() @ embedding[token].float()).bfloat16()
            torch.testing.assert_close(output[:, 0], torch.argsort(logits, descending=True, stable=True)[:2])
            tags = selector.tags.tolist()
            for index, expected in enumerate(sets):
                self.assertEqual(set(tags[index::2]) - {-1}, set(expected))
