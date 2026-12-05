"""Write a packed Qwen3 MLP gate into reusable verifier graph buffers."""
import torch
import triton
import triton.language as tl


@triton.jit
def _activate(Packed, Table, Output, count: tl.constexpr, width: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    src = (i // width) * (2 * width) + i % width
    bits = tl.load(Packed + src, i < count, 0).to(tl.uint16, bitcast=True).to(tl.int32)
    gate = tl.load(Table + bits).to(tl.float32)
    up = tl.load(Packed + src + width, i < count, 0).to(tl.float32)
    product = tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", constraints="=f,f,f", args=[gate, up],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    tl.store(Output + i, product, i < count)


def silu_table(device):
    encodings = torch.arange(65536, dtype=torch.int32, device=device).short()
    return torch.nn.functional.silu(encodings.view(torch.bfloat16))



class CapturedGate:
    def __init__(self, mlp, rows, table):
        self.table = table
        self.ordinary = mlp.forward
        self.projection = mlp.gate_up
        self.down = mlp.down_proj
        weight = self.projection.weight
        self.width = self.projection.out_features // 2
        self.packed = weight.new_zeros((rows, 2 * self.width))
        self.output = weight.new_empty((1, rows, self.width))
        self.input_shape = (1, rows, self.projection.in_features)
        self.activate()

    def activate(self):
        count = self.output.numel()
        _activate[(triton.cdiv(count, 256),)](self.packed, self.table, self.output, count, self.width, 256)

    def __call__(self, x):
        if x.shape != self.input_shape or not torch.cuda.is_current_stream_capturing():
            return self.ordinary(x)
        torch.mm(x.reshape(-1, x.shape[-1]), self.projection.weight.T, out=self.packed)
        self.activate()
        return self.down(self.output)


def bind(model, rows):
    from transformers.activations import SiLUActivation
    from .projections import grouped_gate_forward
    from .mlp_contract import plain_call

    if type(rows) is not int or rows < 1 or model.config.hidden_act != "silu":
        raise ValueError("the captured MLP gate requires a positive row count and SiLU")
    tables = {}
    for layer in model.model.layers:
        mlp = layer.mlp
        projection = getattr(mlp, "gate_up", None)
        if (getattr(mlp.forward, "__func__", None) is not grouped_gate_forward or mlp.training
                or type(mlp.act_fn) not in (torch.nn.SiLU, SiLUActivation) or not plain_call(mlp.act_fn)
                or type(projection) is not torch.nn.Linear or projection.bias is not None
                or not plain_call(projection) or projection.weight.dtype != torch.bfloat16
                or projection.weight.device.type != "cuda"):
            raise ValueError("expected a grouped BF16 CUDA MLP with a plain gate projection")
        device = projection.weight.device
        if device not in tables:
            tables[device] = silu_table(device)
        mlp.forward = CapturedGate(mlp, rows, tables[device])
