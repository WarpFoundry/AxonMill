import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("flashinfer") and importlib.util.find_spec("triton"),
                     "requires the CUDA worker")
class NormalizedConvolutionTest(unittest.TestCase):
    def test_padded_heads_strided_input_and_captured_output(self):
        import torch
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("requires an SM120 GPU")
        from flashinfer.gdn_kernels.qk_l2norm import normalize_qk
        from axonmill.runtime.gdn_conv_layout import convolve
        from axonmill.runtime.gdn_conv_norm import _conv_norm, normalized_convolve, prepare_convolution

        generator = torch.Generator(device="cuda").manual_seed(103)
        width = 384
        w = torch.randn(3 * width, 1, 4, device="cuda", generator=generator).bfloat16()
        prepare_convolution(w, 4, 1024)
        cache = _conv_norm.device_caches[torch.cuda.current_device()][0]
        prepared = set(cache)
        for batch, length in ((1, 67), (4, 129), (4, 769)):
            storage = torch.randn(batch, length + 5, 3 * width, device="cuda", generator=generator).bfloat16()
            x = storage[:, 3:3 + length].transpose(1, 2)
            dst = x.new_empty(3, batch, length, width)
            normalized_convolve(x, w, dst)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                normalized_convolve(x, w, dst)
            self.assertEqual(set(cache), prepared)
            for gain in (1., -1.5):
                x.mul_(gain)
                graph.replay()
                q, k, v = convolve(x, w)
                qr, kr = normalize_qk(q.view(-1, 3, 128), k.view(-1, 3, 128))
                self.assertTrue(torch.equal(v, dst[2]))
                for i, ref in enumerate((qr, kr)):
                    ref = ref.view_as(dst[i]).float()
                    self.assertLess(((ref - dst[i].float()).norm() / ref.norm()).item(), 0.0001)

    def test_joint_qkv_z_rows_match_materialized_inputs(self):
        import torch
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("requires an SM120 GPU")
        from fla.modules import FusedRMSNormGated
        from axonmill.runtime.gdn_conv_norm import normalized_convolve
        from axonmill.runtime.gdn_prefill_precision import encode_output

        b, t, h, d = 4, 133, 4, 128
        rng = torch.Generator(device="cuda").manual_seed(918)
        sample = lambda shape: torch.randn(shape, device="cuda", generator=rng).bfloat16()
        pair = sample((b, t, 4*h*d))
        qkv, z = pair.split((3*h*d, h*d), -1)
        weight = sample((3*h*d, 1, 4))
        x = qkv.transpose(1, 2)
        expected = normalized_convolve(qkv.contiguous().transpose(1, 2), weight)
        actual = normalized_convolve(x, weight)
        self.assertTrue(all(torch.equal(a, e) for a, e in zip(actual, expected, strict=True)))
        core = sample((b, t, h, d))
        gate = z.view_as(core)
        norm = FusedRMSNormGated(d).to("cuda",torch.bfloat16)
        a, e = (encode_output(core, g, norm) for g in (gate, gate.contiguous()))
        self.assertTrue(torch.equal(a.view(torch.uint8), e.view(torch.uint8)))
