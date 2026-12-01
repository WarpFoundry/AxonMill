import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("flashinfer") and importlib.util.find_spec("torchao"),
                     "requires the SM120 quantization environment")
class CompensatedGateTest(unittest.TestCase):
    def test_graph_replays_native_codes_scales_and_correction(self):
        import torch
        from packaging.version import Version
        from flashinfer.jit.cpp_ext import get_cuda_version

        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("requires an SM120 GPU")
        if get_cuda_version() < Version("12.9"):
            self.skipTest("the fused CuTe backend requires CUDA 12.9+")

        from flashinfer.gemm.gemm_svdquant import mm_nvfp4_svdquant
        from torchao.prototype.mx_formats.kernels import triton_quantize_nvfp4
        from axonmill.compilers.nvfp4_scales import pack_fitted
        from axonmill.runtime.svd_gate import Gate

        rng = torch.Generator(device="cuda").manual_seed(439)
        def sample(shape):
            return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=rng)

        n, k, rank = 512, 256, 32
        pack = {key: v.cuda() for key, v in pack_fitted(sample((n, k))).items()}
        scale = torch.full((1,), .01, device="cuda")
        alpha = pack["scale"] * scale
        down, up = sample((k, rank)), sample((n, rank))
        gate = Gate(dict(**{key: pack[key] for key in ("codes", "blocks")}, scale=scale, alpha=alpha,
                         down=down, up=up))
        from axonmill.runtime.fp4_input_kernel import configure
        configure(gate, [
            dict(shape=[97, n, k, rank], prepare=[16, 64, 4]),
            dict(shape=[256, n, k, rank], product=[[64, 128], 128, False]),
        ])
        for m in (97, 128, 256):
            x = sample((m, k))
            out = x.new_empty((m, n))
            scratch = {}
            gate(x, out, scratch)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                gate(x, out, scratch)
            x.copy_(sample(x.shape))
            graph.replay()
            scales, codes = triton_quantize_nvfp4(x, scale)
            reference = mm_nvfp4_svdquant(codes, pack["codes"], scales.view(torch.uint8).flatten(),
                                          pack["blocks"].view(torch.uint8), alpha, x @ down, up,
                                          backend="cute-dsl")
            self.assertTrue(torch.equal(reference, out))
