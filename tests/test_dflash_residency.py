"""A closed DFlash request must release its cache before the next admission."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import weakref


class CacheLifetimeTest(unittest.TestCase):
    def test_prefill_callback_does_not_retain_its_transaction(self):
        from axonmill.runtime import dflash_dense

        class Slot:
            def __init__(self):
                self.cache = Cache()

        class Cache:
            pass

        model = SimpleNamespace(model=object(), config=object(), get_output_embeddings=lambda: None)
        with patch.object(dflash_dense, "ResidualTarget", return_value=object()), \
                patch.object(dflash_dense, "DenseVerifier", return_value=SimpleNamespace(open=Slot)):
            factory = dflash_dense.fused_verifier(model, 288)
            slot = factory((0,), 16, 80)
            cache = weakref.ref(slot.cache)
            del slot
            self.assertIsNone(cache())
