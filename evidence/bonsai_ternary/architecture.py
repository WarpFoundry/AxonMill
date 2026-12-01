"""Load Prism's MLX affine checkpoint as dense floating-point or as packed PQ2_0 projections."""

import ctypes
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
import triton
import triton.language as tl
from safetensors import safe_open
from transformers import Qwen3Config, Qwen3ForCausalLM


@triton.jit
def _matmul(X, W, Y, M, N: tl.constexpr, K: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for step in range(K // BK):
        kk = step * BK + k
        x = tl.load(X + rows[:, None] * K + kk[None, :], rows[:, None] < M, other=0)
        block = W + (cols * (K // 128) + (step * BK) // 128) * 34
        scale = tl.load(block.to(tl.pointer_type(tl.float16)), cols < N, other=0)
        packed = tl.load(block[:, None] + 2 + (kk[None, :] % 128) // 4, cols[:, None] < N, other=0)
        code = ((packed >> ((kk % 4) * 2)[None, :]) & 3).to(tl.int32) - 1
        weight = code.to(tl.float16) * scale[:, None]
        acc = tl.dot(x, tl.trans(weight), acc)
    tl.store(Y + rows[:, None] * N + cols[None, :], acc, (rows[:, None] < M) & (cols[None, :] < N))


class PackedWeight(nn.Module):
    def __init__(self, codes, scales, library):
        super().__init__()
        n, groups = scales.shape
        blocks = torch.empty((n, groups, 34), dtype=torch.uint8)
        blocks[:, :, :2] = scales.contiguous().view(torch.uint8).reshape(n, groups, 2)
        blocks[:, :, 2:] = codes.view(torch.uint8).reshape(n, groups, 32)
        self.register_buffer("blocks", blocks)
        self.n, self.k = n, groups * 128
        self.project = library.project
        self.prompt = library.prompt

    def forward(self, x):
        if x.dtype != torch.float16:
            raise TypeError("PQ2_0 study expects FP16 activations")
        m = x.numel() // self.k
        x = x.contiguous()
        is_decode_shape = m in (1, 4)
        if is_decode_shape or (self.n % 128 == 0 and self.k % 256 == 0):
            rows = m if is_decode_shape else triton.cdiv(m, 128) * 128
            op = self.project if is_decode_shape else self.prompt
            scratch = x.new_empty((rows, self.k * 9 // 8), dtype=torch.uint8)
            out = x.new_empty((m, self.n), dtype=torch.float32)
            rc = op(self.blocks.data_ptr(), x.data_ptr(), scratch.data_ptr(), out.data_ptr(),
                              m, self.n, self.k, torch.cuda.current_stream().cuda_stream)
            if rc:
                raise RuntimeError(f"Prism CUDA launch error {rc}")
            return out.half().reshape(*x.shape[:-1], self.n)
        out = x.new_empty((*x.shape[:-1], self.n))
        _matmul[(triton.cdiv(m, 32), triton.cdiv(self.n, 64))](
            x, self.blocks, out, m, self.n, self.k, 32, 64, 32,
        )
        return out


class PackedEmbedding(nn.Module):
    def __init__(self, matrix):
        super().__init__()
        self.matrix = matrix

    def forward(self, ids):
        blocks = self.matrix.blocks[ids]
        scales = blocks[..., :2].contiguous().view(torch.float16)
        shifts = torch.arange(0, 8, 2, device=ids.device, dtype=torch.uint8)
        codes = (blocks[..., 2:, None] >> shifts) & 3
        return ((codes.flatten(-2).half() - 1) * scales).reshape(*ids.shape, self.matrix.k)


class StudyModel:
    @staticmethod
    def from_pretrained(path, **kwargs):
        settings = json.loads((path.parent / "study.json").read_text())
        packed = settings["packed"]
        dtype = torch.float16 if packed else getattr(torch, settings.get("reference_dtype", "float16"))
        config = Qwen3Config.from_pretrained(path, local_files_only=True)
        config.dtype = dtype
        config._attn_implementation = "sdpa"
        if not config.tie_word_embeddings:
            raise ValueError("expected tied embedding and output projection")
        with torch.device("meta"):
            model = Qwen3ForCausalLM(config)
        rotary = model.model.rotary_emb
        model.model.rotary_emb = type(rotary)(config, device="cpu")
        if packed:
            library = ctypes.CDLL(str(path.parent / "decode.so"))
            library.project.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
            library.project.restype = ctypes.c_int
            library.prompt.argtypes = library.project.argtypes
            library.prompt.restype = ctypes.c_int
        with safe_open(path / "model.safetensors", framework="np") as f:
            for key in sorted(f.keys()):
                if not key.endswith(".weight"):
                    continue
                name = key.removesuffix(".weight")
                parent, field = name.rsplit(".", 1)
                owner = model.get_submodule(parent)
                if name + ".scales" not in f.keys():
                    model.get_submodule(name).weight = nn.Parameter(torch.from_numpy(f.get_tensor(key)).to(dtype), False)
                    continue
                words = f.get_tensor(key)
                scales = f.get_tensor(name + ".scales")
                biases = f.get_tensor(name + ".biases")
                if words.dtype != np.uint32 or words.shape[1] != scales.shape[1] * 8:
                    raise ValueError(f"incompatible group layout in {name}")
                if packed:
                    if not np.array_equal(biases, -scales):
                        raise ValueError(f"affine offsets in {name} do not match ternary PQ2_0")
                    layer = PackedWeight(torch.from_numpy(words), torch.from_numpy(scales), library)
                    if name == "model.embed_tokens":
                        model.lm_head = layer
                        layer = PackedEmbedding(layer)
                    setattr(owner, field, layer)
                else:
                    # Compute the reference directly from the published affine representation.
                    weight = np.empty((len(words), words.shape[1] * 16), np.float16)
                    shifts = np.arange(0, 32, 2, dtype=np.uint32)
                    for i in range(0, len(words), 1024):
                        sl = slice(i, i + 1024)
                        c = ((words[sl, :, None] >> shifts) & 3).reshape(len(words[sl]), -1, 128)
                        weight[sl] = (c * scales[sl, :, None].astype(np.float32)
                                      + biases[sl, :, None]).reshape(len(c), -1)
                    parameter = nn.Parameter(torch.from_numpy(weight).to(dtype), False)
                    model.get_submodule(name).weight = parameter
                    if name == "model.embed_tokens":
                        model.lm_head.weight = parameter
        if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
            raise ValueError("incomplete Bonsai checkpoint")
        if not packed and any(p.dtype != dtype for p in model.parameters()):
            raise ValueError("dense reference parameter dtype mismatch")
        return model
