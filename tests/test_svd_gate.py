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

    def test_adaptive_encoder_reduces_per_group_error_and_initializes_padding(self):
        import torch
        import triton

        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("requires an SM120 GPU")
        from torchao.prototype.mx_formats.kernels import triton_quantize_nvfp4
        from torchao.prototype.mx_formats.nvfp4_tensor import unpack_uint4, f4_unpacked_to_f32
        from axonmill.runtime.adaptive_fp4_input import quantize_nvfp4_triton_kernel

        m, k = 193, 256
        rng = torch.Generator(device="cuda").manual_seed(42)
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=rng)
        x[::9].zero_()
        gain = x.new_tensor([0.01], dtype=torch.float32)
        baseline_scales, baseline_codes = triton_quantize_nvfp4(x, gain)
        codes = torch.empty_like(baseline_codes)
        scales = torch.full_like(baseline_scales.view(torch.uint8), 255)
        quantize_nvfp4_triton_kernel[(triton.cdiv(k, 64), triton.cdiv(m, 128))](
            x, gain, codes, scales.view(torch.float8_e4m3fn), *x.stride(), m, k,
            USE_TENSOR_SCALE=True, MASK_SCALES=True)
        row = torch.arange(triton.cdiv(m, 128) * 128, device="cuda")[:, None]
        group = torch.arange(k // 16, device="cuda")[None, :]
        address = ((row // 128 * (k // 64) + group // 4) * 512
                   + row % 32 * 16 + row % 128 // 32 * 4 + group % 4)
        self.assertEqual(scales.flatten()[address[m:]].count_nonzero().item(), 0)

        def group_error(packed, blocked):
            coeff = blocked.view(torch.uint8).flatten()[address[:m]].view(torch.float8_e4m3fn).float()
            levels = f4_unpacked_to_f32(unpack_uint4(packed)).view(m, k // 16, 16)
            restored = levels * (coeff * gain).unsqueeze(-1)
            return (x.float().view_as(restored) - restored).square().sum(-1)

        before = group_error(baseline_codes, baseline_scales)
        after = group_error(codes, scales)
        self.assertTrue(torch.all(after <= before + 1.e-5))
        self.assertGreater((after < before - 1.e-3).sum().item(), 50)
