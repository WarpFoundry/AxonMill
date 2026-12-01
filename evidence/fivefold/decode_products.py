"""Compare grouped INT4 dot products and native NVFP4 at decode batch sizes."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from axonmill.plugins.nvfp4_overlay import build_library
from axonmill.runtime.int8_decode import Projection, library
from axonmill.runtime.nvfp4 import pack
from axonmill.runtime.nvfp4_overlay import Matmul
from .prefill_products import milliseconds


def probes(native, lib, n, k, rng):
    weight = torch.randn((n, k), dtype=torch.bfloat16, device="cuda", generator=rng).mul_(0.02)
    w4 = Projection(lib, SimpleNamespace(forward=None), weight, bits=4)
    quant = pack(weight)
    codes, blocks = quant["codes"].cuda(), quant["blocks"].cuda()
    alpha = quant["scale"].item()
    results = {}
    for batch in (1, 4):
        x = torch.randn((batch, k), generator=rng, dtype=torch.bfloat16, device="cuda")
        ref = torch.nn.functional.linear(x, weight).float()
        def error(out):
            return ((out.float()-ref).norm() / ref.norm()).item()
        row = dict(w4a8_ms=milliseconds(lambda: w4(x)), w4a8_l2=error(w4(x)))
        for padded in (False, True):
            def call():
                data = torch.nn.functional.pad(x, (0, 0, 0, 16-batch)) if padded else x
                return native(data, codes, blocks, alpha)[:batch]
            name = "nvfp4_padded" if padded else "nvfp4"
            try:
                row[name] = dict(ms=milliseconds(call), relative_l2=error(call()))
            except RuntimeError as exc:
                if "plan for" not in str(exc):
                    raise
                row[name] = dict(unavailable=str(exc))
        results[str(batch)] = row
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "int4_library", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    build_library(args.output)
    native, lib = Matmul(args.output / "libnvfp4_matmul.so"), library(args.int4_library)
    cfg = json.loads(args.config.read_text())
    cfg = cfg.get("text_config", cfg)
    width = cfg["hidden_size"]
    rng = torch.Generator(device="cuda").manual_seed(73)
    results = {}
    for name, n, k in (("gate-up", 2*cfg["intermediate_size"], width),
                       ("down", width, cfg["intermediate_size"]), ("vocabulary", cfg["vocab_size"], width)):
        results[name] = dict(n=n, k=k, batches=probes(native, lib, n, k, rng))
    (args.output / "results.json").write_text(json.dumps(dict(device=torch.cuda.get_device_name(),
        torch=torch.__version__, seed=73, results=results), indent=2) + "\n")


if __name__ == "__main__":
    main()
