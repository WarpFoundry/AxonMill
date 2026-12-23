from io import BytesIO
import struct
import unittest

import torch

from axonmill.compilers.hybrid_replay import compare, controls, rows_at


def record(role, rows, cols, x):
    data = x.contiguous().view(torch.uint8).numpy().tobytes()
    return BytesIO(struct.pack("<QQQ", role, rows, cols) + data)


class ReplayTest(unittest.TestCase):
    def test_graph_options_are_not_weight_bindings(self):
        from axonmill.compilers.hybrid_replay import block_weights
        block = dict(kind="delta", input="norm", rounding="graph", prefill_tail="matrix")
        self.assertEqual(block_weights(block, {"norm": 7}), {"input": 7})
        for invalid in (dict(rounding="missing"), dict(prefill_tail="delta-matrix"), dict(kind="other")):
            with self.assertRaises(ValueError):
                block_weights({**block, **invalid}, {"norm": 7})
        with self.assertRaises(KeyError):
            block_weights(block, {})

    def test_final_projection_row_contract(self):
        from axonmill.compilers.hybrid_replay import live_rows
        for kind, role in (("gqa", 15), ("delta", 7)):
            for mode in ("scalar", "mixer-matrix", "ffn-matrix", "matrix"):
                block = dict(kind=kind, prefill_tail=mode)
                for n in (1, 13, 16, 17, 127, 128, 511, 512):
                    tail = (n-1) % 16 + 1
                    for count in {0, 1, 2, tail, 17}:
                        stream = BytesIO(struct.pack("<QQQ", role, count, 8))
                        single = mode in ("scalar", "mixer-matrix") and tail < 16
                        if count == tail or (single and count == 1):
                            self.assertEqual(live_rows(stream, block, n, True), count)
                        else:
                            with self.assertRaises(ValueError):
                                live_rows(stream, block, n, True)
                        self.assertEqual(stream.tell(), 0)
                        self.assertEqual(live_rows(stream, block, n, False), n)

    def test_legacy_and_malformed_final_records(self):
        from axonmill.compilers.hybrid_replay import live_rows
        block = dict(kind="gqa")
        def header(role, rows):
            return BytesIO(struct.pack("<QQQ", role, rows, 4))

        self.assertEqual(live_rows(header(8, 3), block, 19, True), 3)
        self.assertEqual(live_rows(header(15, 1), block, 19, True), 1)
        for stream in (BytesIO(b""), header(7, 1), header(8, 1), header(16, 3)):
            with self.assertRaises(ValueError):
                live_rows(stream, block, 19, True)

    def test_attention_operands_preserve_positions(self):
        from axonmill.compilers.hybrid_replay import attention_operands
        query = torch.arange(24).reshape(3, 8).bfloat16()
        key = torch.arange(12).reshape(3, 4).bfloat16()
        value = -key
        projected = [query, key, value]
        errors = {}

        def measure(name, observed, expected):
            errors[name] = compare(observed, expected)

        legacy = record(8, 1, 4, key[:1]).getvalue()
        stream = BytesIO(legacy)
        self.assertIsNone(attention_operands(stream, projected, 1, measure))
        self.assertEqual(stream.tell(), 0)
        for live in (1, 3):
            data = (record(15, live, 8, query[-live:] + 1).getvalue()
                    + record(16, 3, 4, key).getvalue()
                    + record(17, 3, 4, value).getvalue())
            stream = BytesIO(data + legacy)
            q, k, v = attention_operands(stream, projected, live, measure)
            self.assertTrue(torch.equal(q[:-live], query[:-live]))
            self.assertTrue(torch.equal(q[-live:], query[-live:] + 1))
            self.assertTrue(torch.equal(k, key) and torch.equal(v, value))
            self.assertEqual(errors["query"], [8 * live, 8 * live, 1.])
            self.assertEqual(stream.read(), legacy)
            for bad in (b"", data[:-1], data[8:], data.replace(struct.pack("<Q", 16),
                                                            struct.pack("<Q", 17), 1)):
                with self.assertRaises(ValueError):
                    attention_operands(BytesIO(bad), projected, live, measure)

    def test_header_does_not_consume_operand(self):
        stream = record(1, 2, 4, torch.zeros(2, 4, dtype=torch.bfloat16))
        self.assertEqual(rows_at(stream, 4), 2)
        self.assertEqual(stream.tell(), 0)
        for suspect in (BytesIO(b""), record(2, 2, 4, torch.zeros(8)), stream):
            with self.assertRaises(ValueError):
                rows_at(suspect, 5)

    def test_control_projection_layouts(self):
        for n, h, paired in ((13, 16, False), (16, 16, True), (17, 3, False)):
            x = torch.arange(n * 2 * h).bfloat16().reshape(n, 2, h)
            wire = x if paired else x.transpose(0, 1)
            stream = record(4 if paired else 5, n, 2 * h, wire)
            self.assertTrue(torch.equal(controls(stream, n, h), x.reshape(n, -1)))
            with self.assertRaises(ValueError):
                controls(BytesIO(stream.getvalue()[:-1]), n, h)

    def test_no_broadcast_or_nonfinite_metrics(self):
        x = torch.tensor([[1., 2.]], dtype=torch.bfloat16)
        self.assertEqual(compare(x, x.flip(1)), [2, 2, 1.])
        for bad in (x[0], x.float(), x * float("nan")):
            with self.assertRaises(ValueError):
                compare(x, bad)

    def test_reduction_audit_preserves_individual_changes(self):
        from axonmill.compilers.reduction_audit import audit
        panel = dict(letters={"A": 1}, rows=[dict(id=i, tokens=[i], answer="A") for i in (1, 2)])
        ref = dict(samples=[dict(id=i, token=i) for i in (1, 2)])
        predict = lambda ids, allow: (ids[0] if allow else 3 - ids[0], 1 if allow else 2)
        result = audit(panel, ref, predict)
        self.assertEqual((result["lost"], result["gained"]), ([1], [2]))
        self.assertEqual(result["policies"]["disabled"]["ties"], 2)
        ref["samples"].reverse()
        with self.assertRaises(ValueError):
            audit(panel, ref, predict)

    def test_join_prefill_windows_and_greedy_steps(self):
        from axonmill.compilers.hybrid_replay import replay_sequence
        plan = dict(dimensions=dict(max_position_embeddings=4, hidden_size=2),
                    embedding="e", blocks=[dict(input="x")])
        emb = torch.eye(2, dtype=torch.bfloat16)

        def segment(offset, ids, token=None):
            raw = struct.pack("<QQQ", offset, len(ids), int(token is not None))
            raw += record(1, len(ids), 2, emb[ids]).getvalue()
            if token is not None:
                raw += record(14, 1, 2, emb[token]).getvalue()
            return raw

        def replay(data, steps=2):
            return replay_sequence(BytesIO(data), plan, {"e": emb},
                                   lambda name, x: (name, x.tolist()), steps)

        first = segment(0, [0, 1]) + segment(2, [0], 1)
        data = first + segment(3, [1], 0)
        joined = replay(data)
        whole = replay(segment(0, [0, 1, 0, 1], 0), 1)
        self.assertEqual(joined["selected"], [1, 0])
        self.assertEqual(joined["segments"], [2, 1, 1])
        for field in ("suffixes", "logits_sha256", "residual_sha256"):
            self.assertEqual(joined[field], whole[field])
        for bad in (first, data[:-1], data + b"x", first + segment(2, [1], 0),
                    first + segment(3, [0], 0), first + segment(3, [1, 1], 0)):
            with self.assertRaises(ValueError):
                replay(bad)
