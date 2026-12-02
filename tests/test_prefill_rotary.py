import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("triton"), "requires the GPU kernel worker")
class PrefillRotaryTest(unittest.TestCase):
    def test_partial_tables_and_owned_key_value_buffers(self):
        import torch
        from types import SimpleNamespace

        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("requires SM120")
        from axonmill.runtime.norm import _rms
        from axonmill.runtime.prefill_rotary import RotaryPreparation

        b, d, h, kv, rot, length = 4, 256, 8, 2, 64, 263
        rng = torch.Generator(device="cuda").manual_seed(151)
        def sample(*shape):
            return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=rng)
        norm = SimpleNamespace(weight=sample(d), eps=1e-6)
        layer = SimpleNamespace(head_dim=d, q_norm=norm, k_norm=norm,
                                q_proj=SimpleNamespace(out_features=2*h*d),
                                k_proj=SimpleNamespace(out_features=kv*d))
        op = RotaryPreparation(layer, dict(bounds=[[4,256,1024]], rotary=rot))
        pair, key, v = sample(b,length,2*h*d), sample(b,length,kv*d), sample(b,length,kv*d)
        rope = tuple(sample(b,length+7,rot)[:, :length] for _ in range(2))
        self.assertTrue(op.supports(b,length,rope))
        self.assertFalse(op.supports(b,length,(rope[0],rope[1].contiguous())))
        def expected(x):
            x = x.contiguous()
            y = torch.empty_like(x)
            _rms[(x.numel()//d,)](x,op.q_gain,y,d,norm.eps,d,enable_fp_fusion=False)
            rotated, tail = y[...,:rot], y[...,rot:]
            a,bottom = rotated.chunk(2, -1)
            turn = torch.cat((-bottom,a),-1)
            return torch.cat((rotated*rope[0][:,:,None]+turn*rope[1][:,:,None],tail),-1).transpose(1,2)
        truth = (expected(pair.view(b,length,h,2*d)[...,:d]),expected(key.view(b,length,kv,d)),
                 v.view(b,length,kv,d).transpose(1,2))
        destinations = [sample(*t.shape) for t in truth]
        outputs = op.launch(pair,key,v,rope,*destinations)
        for out, dest, reference in zip(outputs,destinations,truth,strict=True):
            self.assertIs(out, dest)
            self.assertTrue(torch.equal(out,reference))
