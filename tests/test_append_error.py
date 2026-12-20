from io import BytesIO
import struct
import unittest

from axonmill.compilers.append_error import blocks


def record(position, node, rows, value):
    return struct.pack("<QQQQ", position, node, rows, 1)+struct.pack("<H", value)*rows


class AppendCaptureTest(unittest.TestCase):
    nodes = [dict(physical=name, width=1) for name in ("embedding", None, "linear")]
    prompt = record(0, 0, 2, 0x3f80)+record(0, 2, 1, 0x4000)
    step = record(2, 0, 1, 0x4000)+record(2, 2, 1, 0x4040)

    def test_append(self):
        sizes, chunks = blocks(BytesIO(self.prompt+self.step), self.nodes, 3, 1)
        self.assertEqual(sizes, [2, 1])
        self.assertEqual(set(chunks), {0, 2})
        self.assertEqual([len(t) for t in chunks[0]], [2, 1])
        self.assertEqual([t.item() for t in chunks[2]], [3.0])

    def test_corrupt(self):
        for raw in (self.prompt+self.prompt, self.prompt+self.step[:-1],
                    self.prompt+record(2, 0, 2, 0), record(0, 0, 3, 0),
                    record(0, 0, 0, 0), record(0, 1, 2, 0)):
            with self.assertRaises(ValueError):
                blocks(BytesIO(raw), self.nodes, 3, 1)


class CpuReferenceTest(unittest.TestCase):
    def test_propagated_difference_is_not_local(self):
        import torch
        from types import SimpleNamespace
        from axonmill.compilers.append_error import compare

        graph = torch.fx.Graph()
        ids, table, weight = (graph.placeholder(name) for name in ("ids", "table", "weight"))
        emb = graph.call_function(torch.ops.aten.embedding.default, (table, ids))
        out = graph.call_function(torch.ops.aten.linear.default, (emb, weight))
        graph.output(out)
        params = {table: torch.tensor([[1., 0.]], dtype=torch.bfloat16),
                  weight: torch.eye(2, dtype=torch.bfloat16)}
        specs = [dict(source=n.name, width=2, physical=op)
                 for n, op in ((emb, "embedding"), (out, "linear"))]
        raw = b"".join(struct.pack("<QQQQHH", 0, i, 1, 2, 0, 0x3f80) for i in (0, 1))
        case = dict(prompt_index=0, tokens=[0], step=0, native_id=1, baseline_id=0)
        result = compare(SimpleNamespace(graph=graph), params, case, specs, BytesIO(raw), "cpu")
        self.assertTrue(result["reproduces_baseline"])
        self.assertEqual(result["first_local"]["index"], 0)
        self.assertEqual(result["local_nodes"], {"embedding": 1})
        self.assertEqual(result["candidate_scores"][0], dict(token_id=1, torch=0., native=1.))
        self.assertEqual(result["controls"]["linear_fp32"]["winner"], 0)
        self.assertNotIn("linear_cuda", result["controls"])

    def test_reject_invalid_reference_before_loading(self):
        from axonmill.compilers.append_error import audit
        with self.assertRaises(ValueError):
            audit(None, None, "unknown")
        with self.assertRaises(ValueError):
            audit(None, None, "cuda", cuda_linear=True)
