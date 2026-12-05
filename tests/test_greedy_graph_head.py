import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("triton"),
                     "requires the optional CUDA model worker")
class GraphHeadTest(unittest.TestCase):
    def test_capture_owns_its_width_and_matches_linear_argmax(self):
        import torch
        from axonmill.runtime.greedy_graph_head import bind

        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        with torch.inference_mode():
            torch.manual_seed(716)
            head = torch.nn.Linear(16, 2051, bias=False, device="cuda", dtype=torch.bfloat16).eval()
            factory = bind(head)
            live = []
            for width in (3, 5):
                hidden = torch.randn((1, width, 16), device="cuda", dtype=torch.bfloat16)
                predict = factory(width)
                output = predict(hidden)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    actual = predict(hidden)
                self.assertEqual(output.data_ptr(), actual.data_ptr())
                live.append((hidden, graph, actual))
            self.assertNotEqual(live[0][2].data_ptr(), live[1][2].data_ptr())
            for fill in ("random", "ties", "infinite", "nan"):
                for hidden, graph, actual in live:
                    hidden.normal_()
                    if fill != "random":
                        hidden.fill_(1)
                        head.weight.fill_(-1)
                        peak = {"ties": 2., "infinite": torch.inf, "nan": torch.nan}[fill]
                        head.weight[1033].fill_(peak)
                        head.weight[2050].fill_(peak)
                    graph.replay()
                    expected = head(hidden).argmax(-1)
                    self.assertTrue(torch.equal(actual, expected), fill)
                    if fill != "random":
                        self.assertTrue((actual == 1033).all().item())
            hook = head.register_forward_hook(lambda module, args, output: -output)
            with self.assertRaisesRegex(ValueError, "unmodified"):
                bind(head)
            hook.remove()
