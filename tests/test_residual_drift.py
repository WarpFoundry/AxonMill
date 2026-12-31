import io
import json
import struct
import unittest
from importlib.util import find_spec

from axonmill.compilers.residual_drift import compare, parse


PLAN = {"format": "axonmill.mixed-text.v1", "context": 8, "allocation": {"chunk": 2},
        "graph": [[0, "linear_attention"], [0, "routed_shared_mlp"]]}
REQUEST = {"input_ids": [7, 4], "continuation": [1], "max_new_tokens": 2}


def stream(word=0x3f80, width=1, position=2, graph=None):
    out = io.BytesIO()

    def put(obj):
        out.write(json.dumps(obj).encode() + b"\n")

    put({"format": "axonmill.residuals.v1", "width": width, "plan": PLAN})
    for pos, ids in [(0, [7, 4]), (position, [1])]:
        put({"position": pos, "ids": ids})
        for i, op in enumerate(graph or PLAN["graph"]):
            put(op)
            out.write(struct.pack("<H", word if i else 0))
    return io.BytesIO(out.getvalue())


@unittest.skipUnless(find_spec("numpy"), "graph extra required")
class ResidualDriftTest(unittest.TestCase):
    def test_boundaries(self):
        result = compare(PLAN, [REQUEST], stream(), stream(0x4000))
        self.assertEqual([x["first_changed"] for x in result["steps"]], [1, 1])
        for phase in ("prefill", "decode"):
            first, second = result["phases"][phase]
            self.assertIsNone(first["relative_l2"])
            self.assertEqual(first["changed"], 0)
            self.assertEqual(second["relative_l2"], 1)
            self.assertEqual(second["rmse"], 1)
        exact = compare(PLAN, [REQUEST], stream(), stream())
        self.assertTrue(all(s["first_changed"] is None for s in exact["steps"]))

    def test_reference_observer(self):
        raw = stream().getvalue()
        tagged = io.BytesIO(raw.replace(b"{", b'{"observer":"external",', 1))
        result = compare(PLAN, [REQUEST], tagged, stream())
        self.assertEqual(result["observers"], ["external", None])
        with self.assertRaises(ValueError):
            compare(PLAN, [REQUEST], io.BytesIO(raw.replace(b"{", b'{"observer":7,', 1)), stream())

    def test_reject(self):
        raw = stream().getvalue()
        for wrong in (stream(0x7f80), stream(0x7fc1), stream(position=3), stream(width=2),
                      stream(graph=PLAN["graph"][::-1]), io.BytesIO(raw[:-1]), io.BytesIO(raw+b"x")):
            with self.assertRaises(ValueError):
                compare(PLAN, [REQUEST], stream(), wrong)
        with self.assertRaises(ValueError):
            compare(dict(PLAN, context=9), [REQUEST], stream(), stream())
        with self.assertRaises(ValueError):
            compare(PLAN, [dict(REQUEST, continuation=[2])], stream(), stream())
        with self.assertRaises(ValueError):
            parse('{"width": 1, "width": 1}')
