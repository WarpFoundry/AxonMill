import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("triton"), "requires the Triton environment")
class StreamConvTest(unittest.TestCase):
    def test_strided_graph_replay_and_fallback(self):
        import torch
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("requires an SM120 GPU")
        from axonmill.runtime.gdn_conv_norm import normalized_convolve
        from axonmill.runtime.stream_conv import bind

        rng = torch.Generator(device="cuda").manual_seed(2)
        width = 256
        layer = torch.nn.Module()
        layer.conv1d = torch.nn.Conv1d(3*width, 3*width, 4, groups=3*width, bias=False,
                                      device="cuda", dtype=torch.bfloat16)
        layer.in_proj_z = torch.nn.Linear(1, width)
        layer.head_k_dim = 128
        layer.svd_input_pair = True
        fallback = []
        def original(x, w, out=None):
            fallback.append(x.size(-1))
            return normalized_convolve(x, w, out)
        layer.normalized_qkv_prefill = original
        routes = [dict(batch=1, min_length=256, max_length=384, tile=[4,128,4,4,True]),
                  dict(batch=4, min_length=256, max_length=384, tile=[8,128,4,4,False]),
                  dict(batch=1, min_length=960, max_length=1024, tile=[8,128,4,4,True])]
        bind(layer, None, dict(routes=routes))
        w = layer.conv1d.weight
        for batch, length, gap in ((1,289,0), (4,301,width), (1,973,width), (4,1024,0)):
            x = torch.randn(batch,length,3*width+gap,device="cuda",dtype=w.dtype,generator=rng)
            with torch.no_grad():
                w.copy_(torch.rand(w.shape, device="cuda", dtype=w.dtype, generator=rng) - .5)
            x = x[:,:,:3*width].transpose(1,2)
            out = w.new_empty((3,batch,length,width))
            layer.normalized_qkv_prefill(x,w,out)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                layer.normalized_qkv_prefill(x,w,out)
            x.mul_(.75)
            g.replay()
            expected = normalized_convolve(x,w)
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(out,expected,strict=True)))
        self.assertEqual(set(fallback), {1024})
