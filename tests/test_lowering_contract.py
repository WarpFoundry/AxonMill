import tempfile
import unittest
from pathlib import Path

from axonmill.package import emit
from axonmill.runtime.mlp_contract import standard_mlp


class Standard:
    def forward(self, x):
        output = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return output


class Scaled(Standard):
    def forward(self, x):
        return 0.5 * self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class LoweringContractTest(unittest.TestCase):
    def test_operator_semantics_and_instance_overrides(self):
        self.assertTrue(standard_mlp(Standard()))
        self.assertFalse(standard_mlp(Scaled()))
        instance = Standard()
        instance.forward = Scaled().forward
        self.assertFalse(standard_mlp(instance))

    def test_emitted_binding_ships_its_matcher(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            source.mkdir()
            emit(source, root / "package", "test", [{"plugin": "lowering", "kind": "projections"}])
            self.assertTrue((root / "package" / "mlp_contract.py").is_file())

    def test_packed_sequences_use_reference_convolution(self):
        try:
            from axonmill.runtime.conv import bind
        except ImportError:
            self.skipTest("worker dependencies are optional")
        from types import SimpleNamespace
        layer = SimpleNamespace(conv1d=SimpleNamespace(bias=None), activation="silu",
                                causal_conv1d_fn=lambda x, w, b, activation, seq_idx: seq_idx,
                                causal_conv1d_update=None)
        bind(SimpleNamespace(modules=lambda: [layer]), None, {})
        marker = object()
        self.assertIs(layer.causal_conv1d_fn(None, None, None, "silu", marker), marker)
