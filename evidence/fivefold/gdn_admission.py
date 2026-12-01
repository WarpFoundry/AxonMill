"""Check the first calls after DeltaNet operator admission in an empty Triton cache."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter


def measure():
    import torch
    import triton
    from axonmill.runtime.gdn_conv_norm import _conv_norm, normalized_convolve, prepare_convolution

    device = torch.cuda.current_device()
    w = torch.ones(6144, 1, 4, device=device, dtype=torch.bfloat16)
    torch.cuda.synchronize()
    start = perf_counter()
    variants = prepare_convolution(w, 4, 4096)
    torch.cuda.synchronize()
    admission_ms = (perf_counter() - start) * 1000
    cache = _conv_norm.device_caches[device][0]
    if len(cache) != variants:
        raise RuntimeError("unexpected number of admission specializations")
    cases = []
    for batch, width in ((1, 297), (1, 1024), (2, 1537), (3, 1023), (3, 1024),
                         (4, 301), (4, 1024), (1, 3073)):
        x = torch.zeros(batch, width, 6144, device=device, dtype=w.dtype)
        torch.cuda.synchronize()
        start = perf_counter()
        normalized_convolve(x.transpose(1, 2), w)
        torch.cuda.synchronize()
        call_ms = (perf_counter() - start) * 1000
        if len(cache) != variants:
            raise RuntimeError(f"first request compiled another specialization at {batch}x{width}")
        cases.append(dict(batch=batch, length=width, first_call_ms=call_ms, loaded=len(cache)))
    return dict(device=torch.cuda.get_device_name(), triton=triton.__version__, prepared=variants,
                cold_admission_ms=admission_ms, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        os.environ["TRITON_CACHE_DIR"] = temp
        report = measure()
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report, flush=True)
