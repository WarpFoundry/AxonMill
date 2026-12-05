"""Prepare the row tiles of the pinned block-scaled FP8 prefill operator."""
from pathlib import Path
from time import perf_counter

import torch


KERNEL_REVISION = "11ecd2182a4efedc61eaf8f91f599e62e77791e1"


def install(root, load_kernel):
    from triton import knobs

    if (Path(root) / "fp8_kernel_revision.txt").read_text().strip() != KERNEL_REVISION:
        raise ValueError("the FP8 prefill readiness provider requires its qualified kernel revision")
    # Triton snapshots this flag when it constructs the imported matmul autotuners.
    with knobs.autotuning.scope():
        knobs.autotuning.cache = True
        load_kernel(root)
    return readiness


def readiness(model, context_limit):
    if type(context_limit) is not int or context_limit < 1:
        raise ValueError("FP8 prefill readiness needs a positive context limit")
    # The operator rounds M to a power of two, with a floor of 16 and a ceiling of 128.
    rows = sorted({min(context_limit, tile) for tile in (16, 32, 64, 128)})

    @torch.inference_mode()
    def probe(config):
        timings = []
        for width in rows:
            start = perf_counter()
            prompt = torch.zeros((1, width), device=model.device, dtype=torch.long)
            model(input_ids=prompt, use_cache=True, output_hidden_states=True, logits_to_keep=1)
            torch.cuda.synchronize(model.device)
            timings.append(dict(rows=width, elapsed_ms=(perf_counter() - start) * 1000))
        return dict(ready=True, shapes=timings)

    return probe
