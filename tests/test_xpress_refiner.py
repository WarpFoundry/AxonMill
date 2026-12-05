"""Check proposal refinement, gathered readout, and the causal channel mixer."""
import unittest


class Refiner(unittest.TestCase):
    def test_dense_and_gathered_readouts_follow_the_same_causal_steps(self):
        import torch
        from torch.nn import functional as F
        from axonmill.runtime.xpress_refiner import XPressRefiner

        torch.manual_seed(301)
        vocab, dim, rank, span = 33, 12, 5, 6
        sizes = {"w1.weight": (vocab, rank), "w2.weight": (vocab, rank), "down_h.weight": (rank, dim),
                 "down_g.weight": (rank, dim), "in_proj.weight": (rank, rank * 3), "mix.L": (rank, span, span),
                 "mlp.gate_proj.weight": (11, rank), "mlp.up_proj.weight": (11, rank), "mlp.down_proj.weight": (rank, 11)}
        w = {name: torch.randn(shape) * .4 for name, shape in sizes.items()}
        h = torch.randn(1, span, dim)
        base = torch.randn(1, span - 1, vocab)
        anchor, previous = torch.tensor([[7]]), torch.tensor([[19]])
        for candidates in (0, 9, vocab):
            tokens = base.argmax(-1)
            ids = base.topk(candidates, dim=-1).indices if candidates else None
            def iterate(tokens, root=None):
                for _ in range(3):
                    prev = torch.cat((previous, anchor, tokens[:, :-1]), dim=1)
                    state = torch.cat((h @ w["down_h.weight"].T, (h.mean(1, keepdim=True) @ w["down_g.weight"].T).expand(-1, span, -1),
                                       w["w1.weight"][prev]), -1) @ w["in_proj.weight"].T
                    mixed = torch.stack([state[:, i] + (state[:, :i+1] * w["mix.L"][:, i, :i+1].T).sum(1)
                                         for i in range(span)], dim=1)
                    ff = (F.silu(mixed @ w["mlp.gate_proj.weight"].T) * (mixed @ w["mlp.up_proj.weight"].T)) @ w["mlp.down_proj.weight"].T
                    logits = base + (mixed + ff)[:, 1:] @ w["w2.weight"].T
                    if ids is not None:
                        logits = torch.full_like(logits, -torch.inf).scatter(-1, ids, logits.gather(-1, ids))
                    tokens = logits.argmax(-1)
                    if root is not None:
                        tokens[:, :1] = root
                return tokens, logits
            tokens, logits = iterate(tokens)
            result, alt = XPressRefiner(w, 3, candidates).propose(h, base, anchor, previous, 3)
            torch.testing.assert_close(result, tokens)
            torch.testing.assert_close(alt, logits[:, :3].topk(2).indices[:, :, 1])

            primary, continuation = XPressRefiner(w, 3, candidates, 4).propose(h, base, anchor, previous, 4)
            forced = alt[:, :1]
            branch_seed = tokens.clone()
            branch_seed[:, :1] = forced
            expected, _ = iterate(branch_seed, forced)
            torch.testing.assert_close(primary, tokens)
            torch.testing.assert_close(continuation, expected[:, :4])

    def test_partial_tile_preserves_first_tie_and_nan(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        from axonmill.runtime.xpress_choices import GatheredChoice

        hidden = torch.zeros((1, 4, 1), device="cuda", dtype=torch.bfloat16)
        workspace = GatheredChoice(hidden, 5)
        workspace.base.copy_(hidden.new_tensor([[[-3, 1, 1, -1, 0], [2, float("nan"), 4, float("nan"), 1],
                                                 [float("-inf")] * 5]]))
        workspace.ids.copy_(torch.arange(5, device="cuda").flip(0))
        readout = hidden.new_zeros((*workspace.base.shape, 1))
        expected = workspace.ids.gather(-1, workspace.base.argmax(-1, keepdim=True)).squeeze(-1)
        torch.testing.assert_close(workspace.step(readout, hidden[:, 1:]), expected)

    def test_cuda_projection_replays_new_inputs_and_matches_eager_tail(self):
        import torch
        from axonmill.runtime.xpress_refiner import ProjectedRefiner, XPressRefiner

        if not torch.cuda.is_available():
            self.skipTest("requires a CUDA device")
        torch.manual_seed(32)
        span, dim, rank, vocab = 8, 32, 16, 128
        def weight(*shape):
            return torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * 0.15
        w = {"w1.weight": weight(vocab, rank), "w2.weight": weight(vocab, rank),
             "down_h.weight": weight(rank, dim), "down_g.weight": weight(rank, dim),
             "in_proj.weight": weight(rank, 3 * rank), "mix.L": weight(rank, span, span),
             "mlp.gate_proj.weight": weight(dim, rank), "mlp.up_proj.weight": weight(dim, rank),
             "mlp.down_proj.weight": weight(rank, dim)}
        vocab_weight = weight(vocab, dim)
        def project(value):
            return torch.nn.functional.linear(value, vocab_weight)
        refiner = XPressRefiner(w, 3, 32)
        graph = ProjectedRefiner(refiner, project, span, True)
        with torch.inference_mode():
            for width, forks in [(span, 3), (span, 3), (span, 0), (4, 2), (span, 3)]:
                hidden = weight(1, width, dim)
                anchor, prev = torch.randint(vocab, (2, 1, 1), device="cuda")
                eager = refiner.propose(hidden, project(hidden[:, 1:]), anchor, prev, forks)
                out = graph(hidden, anchor, prev, forks)
                torch.testing.assert_close(out, eager)
            single = ProjectedRefiner(refiner, project, span, True)
            for width, forks in [(span, 0), (4, 0), (span, 2), (span, 0)]:
                hidden = weight(1, width, dim)
                anchor, prev = torch.randint(vocab, (2, 1, 1), device="cuda")
                expected = refiner.propose(hidden, project(hidden[:, 1:]), anchor, prev, forks)
                actual = single(hidden, anchor, prev, forks)
                torch.testing.assert_close(actual, expected)
            self.assertIsNotNone(single.workspace)
        self.assertIsNotNone(graph.graph)
