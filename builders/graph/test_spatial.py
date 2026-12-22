"""Exercise the byte contract independently of Diffusers or CUDA."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from .denoiser import Denoiser
from .spatial import checkpoint_file
from .vae import Decoder


class CheckpointSlices(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/"test.safetensors"

    def test_partial_final_rows(self):
        for graph in (Decoder, Denoiser):
            # Row width does not divide 4 MiB. Last row contains a noncanonical
            # NaN and a signed zero to distinguish bit identity from equality.
            rows = (4 << 20)//(3*np.dtype(graph.dtype).itemsize)
            data = np.zeros((rows+1, 3), dtype=graph.dtype)
            data[-1, 0] = np.nan
            data.view("u1")[-1, 0] ^= 1
            data[-1, 1] = -0.
            save_file({"decoder.a": data, "decoder.b": data.copy()}, self.path)
            with checkpoint_file(self.path) as reader:
                g = graph(reader)
                sizes = []

                def blocks(n, limit):
                    self.assertEqual(n, rows)
                    self.assertLessEqual(limit, 4 << 20)
                    for part in (data[:n], data[n:]):
                        sizes.append(part.nbytes)
                        yield part

                w = g.weight("decoder.a", data.shape, blocks)
                self.assertEqual(sum(sizes), data.nbytes)
                self.assertEqual(g.alias("decoder.b", w).shape, data.shape)
                data[-1, 1] = 0.
                with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
                    g.weight("decoder.a", data.shape, blocks)
                with self.assertRaises(ValueError):
                    g.weight("decoder.a", data.shape, lambda n, _: [data[:n]])

    def test_legacy_reader(self):
        def legacy(path, *, framework):
            return safe_open(path, framework=framework)

        data = np.array([1.], dtype=np.float32)
        save_file({"decoder.x": data}, self.path)
        with patch(__package__+".spatial.safe_open", legacy), checkpoint_file(self.path) as reader:
            Denoiser(reader).weight("model.decoder.x", (1,), lambda *_: [data])
            with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
                Decoder(reader).weight("decoder.x", (1,), lambda *_: [data])
