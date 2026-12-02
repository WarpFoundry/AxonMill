import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("triton"), "requires GPU kernels")
class AttentionOutputTest(unittest.TestCase):
    def test_head_strides_inverse_mapping_and_padded_fp8_rows(self):
        import torch

        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("requires SM120")
        from axonmill.runtime.attention_output import PrefillOutput

        generator = torch.Generator(device="cuda").manual_seed(3952)
        def sample(shape):
            return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)

        b, t, h, d = 4, 263, 8, 256
        rows, width = b*t, h*d
        op = PrefillOutput(dict(dim=d, heads=h, kv_heads=2, bounds=[[4,256,1024]]))
        gate = sample((b, t, h, 2*d))[..., d:]
        self.assertTrue(op.supports(gate))
        self.assertFalse(op.supports(gate.contiguous()))
        self.assertFalse(op.supports(gate[:, :100]))
        dense = sample((b, h, t, d)).transpose(1, 2)
        mask = torch.arange(t, device="cuda")[None, :] >= torch.tensor([[0], [2], [11], [7]], device="cuda")
        indices = mask.flatten().nonzero().flatten()
        packed = dense.reshape(rows, h, d)[indices]
        inverse = torch.full((rows,), -1, device="cuda", dtype=torch.int32)
        inverse[indices] = torch.arange(len(indices), device="cuda", dtype=torch.int32)
        for y, mapping in ((dense, None), (packed, inverse)):
            with self.subTest(packed=mapping is not None):
                logical = dense if mapping is None else dense.masked_fill(~mask[:, :, None, None], 0.)
                target = ((logical * gate.sigmoid()).float() * 4.).clamp(-448., 448.)
                target = target.to(torch.float8_e4m3fn).view(torch.uint8).reshape(rows, width)
                out = torch.full(((rows+15)//16*16, width), 255, device="cuda", dtype=torch.uint8)
                op.encode(y, gate, out, mapping)
                self.assertTrue(torch.equal(out[:rows], target))
                self.assertFalse(out[rows:].any().item())
