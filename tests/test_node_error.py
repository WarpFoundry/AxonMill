import hashlib
from io import BytesIO
import json
from pathlib import Path
import struct
import tempfile
import unittest

import torch

from axonmill.compilers.node_error import accumulation, audit, read_tensor


class NodeErrorTest(unittest.TestCase):
    def test_isolate_rounding_with_captured_inputs(self):
        from axonmill.compilers.decoder_attention import causal_sdpa, causal_gqa
        from axonmill.compilers.node_error import node_detail

        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        node = graph.call_function(causal_sdpa, (x, x, x, 4, False))
        data = torch.arange(16, dtype=torch.bfloat16).view(4, 4)
        actual = causal_gqa(data, data, data, 4)
        args = (0, node, {x: data}, actual, torch.ones_like(data), torch.zeros_like(data))
        self.assertNotIn("eager_bf16_differing", node_detail(*args, False))
        row = node_detail(*args, True)
        self.assertEqual(row["eager_bf16_differing"], 0)
        self.assertEqual((row["propagated_elements"], row["differing"]), (16, 0))

    def test_layout_and_order(self):
        payload = struct.pack("<QQQ", 7, 1, 2)+struct.pack("<HH", 0x3f80, 0xbf80)
        self.assertEqual(read_tensor(BytesIO(payload), 7, 1, 2).tolist(), [[1., -1.]])
        for data in (payload[:12], payload[:-1], struct.pack("<QQQ", 6, 1, 2), struct.pack("<QQQ", 7, 2, 1)):
            with self.assertRaises(ValueError):
                read_tensor(BytesIO(data), 7, 1, 2)

    def test_tampered_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/"index.json").write_text(json.dumps(dict(
                version=1, source_sha256=hashlib.sha256(b"program").hexdigest(),
                values_sha256=hashlib.sha256(b"original").hexdigest())))
            (path/"values.bin").write_bytes(b"wrong")
            (path/"source").write_bytes(b"program")
            with self.assertRaisesRegex(ValueError, "checksum"):
                audit(path/"source", path)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_control_restoration(self):
        with accumulation(None) as before:
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                with accumulation(("cublaslt", False, False)) as mode:
                    self.assertFalse(mode["reduced_precision"])
                    self.assertFalse(mode["split_k"])
                    raise RuntimeError("interrupted")
        with accumulation(None) as after:
            self.assertEqual(before, after)
