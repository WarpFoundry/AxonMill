"""Exercise the FP8 verifier with captured temporaries and changing activations."""
import os
import unittest


@unittest.skipUnless(os.environ.get("AXON_FP8_V4_REVISION") or os.environ.get("AXON_FP8_V1_REVISION"),
                     "requires a pinned FP8 CUDA worker")
class Fp8GraphTest(unittest.TestCase):
    def test_replay_matches_eager_for_each_activation(self):
        self.check_replay(0)

    def test_narrow_column_tiles_match_eager_for_each_activation(self):
        self.check_replay(64)

    def test_partial_large_row_tile_matches_eager(self):
        self.check_replay(64, width=23)

    def check_replay(self, column_tile, width=16):
        import torch
        from torch import nn
        from transformers.integrations.finegrained_fp8 import FP8Linear
        from axonmill.runtime.fp8_shared_input import pin_cuda_kernel
        from axonmill.runtime.fp8_graph import bind

        if os.environ.get("AXON_FP8_V1_REVISION"):
            from pathlib import Path
            from huggingface_hub import hf_hub_download
            from kernels import get_local_kernel
            from transformers.integrations.hub_kernels import _KERNEL_MODULE_MAPPING
            revision = os.environ["AXON_FP8_V1_REVISION"]
            metadata = hf_hub_download("kernels-community/finegrained-fp8", "build/torch-cuda/metadata.json",
                                       revision=revision, local_files_only=True)
            _KERNEL_MODULE_MAPPING["finegrained-fp8"] = get_local_kernel(Path(metadata).parents[2], "finegrained_fp8")
        else:
            pin_cuda_kernel(os.environ["AXON_FP8_V4_REVISION"])
        torch.manual_seed(619)

        class Model(nn.Module):
            def get_input_embeddings(self):
                return self.embedding

        with torch.inference_mode():
            model = Model()
            model.embedding = nn.Embedding(1, 512, device="cuda", dtype=torch.bfloat16)
            model.projection = FP8Linear(512, 768, block_size=(128, 128)).cuda()
            w, scale = model.projection.weight, model.projection.weight_scale_inv
            w.copy_(torch.randn(w.shape, device=w.device).to(w.dtype))
            scale.copy_(torch.rand(scale.shape, device=w.device))
            inputs = [torch.randn(1, width, 512, device=w.device, dtype=torch.bfloat16) for _ in range(3)]
            expected = [model.projection(x + 1) for x in inputs]
            self.assertEqual(bind(model, width, column_tile=column_tile), 1)
            source = torch.empty_like(inputs[0])
            dest = torch.empty_like(expected[0])
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                dest.copy_(model.projection(source + 1))
            for x, reference in zip(inputs, expected):
                source.copy_(x)
                graph.replay()
                self.assertTrue(torch.equal(dest, reference))
