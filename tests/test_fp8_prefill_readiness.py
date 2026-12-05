import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("triton"),
                     "requires the optional FP8 worker")
class PrefillReadiness(unittest.TestCase):
    def test_cache_policy_only_applies_during_qualified_kernel_import(self):
        from axonmill.runtime import fp8_prefill_readiness as provider
        from triton import knobs

        with tempfile.TemporaryDirectory() as directory, knobs.autotuning.scope():
            root = Path(directory)
            pin = root / "fp8_kernel_revision.txt"
            pin.write_text(provider.KERNEL_REVISION)
            knobs.autotuning.cache = False
            calls = []

            def load(path):
                self.assertIs(path, root)
                calls.append(knobs.autotuning.cache)

            self.assertIs(provider.install(root, load), provider.readiness)
            self.assertFalse(knobs.autotuning.cache)
            pin.write_text("another-revision")
            with self.assertRaisesRegex(ValueError, "kernel revision"):
                provider.install(root, load)
            self.assertEqual(calls, [True])

    def test_probe_never_exceeds_the_selected_context(self):
        from axonmill.runtime.fp8_prefill_readiness import readiness

        class Target:
            device = "cpu"

            def __call__(self, *, input_ids, **kwargs):
                self.rows.append(input_ids.shape[1])

        model = Target()
        for limit, expected in ((1, [1]), (17, [16, 17]), (64, [16, 32, 64]), (513, [16, 32, 64, 128])):
            model.rows = []
            with patch("torch.cuda.synchronize") as sync:
                receipt = readiness(model, limit)({})
            self.assertEqual(expected, model.rows)
            self.assertEqual(sync.call_count, len(expected))
            self.assertEqual(expected, [row["rows"] for row in receipt["shapes"]])
            self.assertTrue(receipt["ready"])
