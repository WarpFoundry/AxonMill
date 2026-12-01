import importlib.util
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch


@unittest.skipUnless(importlib.util.find_spec("flashinfer") and os.getenv("CUDA_HOME"),
                     "requires the CUDA worker and toolkit")
class B12xRoutingTest(unittest.TestCase):
    @torch.inference_mode()
    def test_measured_tile_and_adjacent_fallback_apply_each_layers_scale_on_replay(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("requires SM120")
        from axonmill.plugins.nvfp4_overlay import build_library
        from axonmill.runtime.fp8 import FP8Linear
        from axonmill.runtime.mxfp8 import bind

        rng = torch.Generator(device="cuda").manual_seed(481)
        k, n = 1024, 6144
        w = torch.randn(n, k, generator=rng, device="cuda").to(torch.float8_e4m3fn)
        def make(scale):
            return FP8Linear(w, torch.tensor([scale], device="cuda"), "gemv")
        routes = dict(versions={}, routes=[dict(shape=[320,n,k], tile=[64,128], swap=False, prefetch=False)])
        with TemporaryDirectory() as temp:
            root = Path(temp)
            build_library(root, mxfp8=True)
            reference = make(.025)
            routed = [make(.025), make(.2)]
            stage = dict(minimum_rows=192, maximum_rows=512)
            bind(torch.nn.ModuleList([reference]), root, stage)
            bind(torch.nn.ModuleList(routed), root, dict(stage, b12x=routes))
            for rows in (304,320,336):
                a = torch.randn(rows,k,generator=rng,device="cuda").to(w.dtype)
                outputs = [torch.empty(rows,n,device="cuda",dtype=torch.bfloat16) for _ in routed]
                for op,out in zip(routed,outputs):
                    self.assertTrue(op.native_into(a,out))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for op,out in zip(routed,outputs):
                        op.native_into(a,out)
                a.copy_(torch.randn(rows,k,generator=rng,device="cuda").to(w.dtype))
                graph.replay()
                expected = reference.project_encoded(a,rows,(rows,),torch.bfloat16).float()
                for out,gain in zip(outputs,(1,8)):
                    rel = (out.float()/gain-expected).norm()/expected.norm()
                    self.assertLess(rel.item(), .001)
