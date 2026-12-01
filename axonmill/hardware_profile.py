"""Time the selected device and a representative checkpoint projection before search."""

import json
import re
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

from .source import digest


def family(recipe, name):
    """Match a quantized projection actually covered by this recipe."""
    for step in recipe:
        if step.get("plugin") == "weights" and step.get("mode") in (
            "fp8",
            "int8",
            "nvfp4",
        ):
            if name.startswith(step.get("prefix", "")) and any(
                name.endswith(s)
                for s in step.get("suffixes", [".mlp.gate_proj.weight"])
            ):
                return step["mode"]
        if step.get("plugin") == "torchao" and re.fullmatch(step["selector"], name):
            return f"ao{step['bits']}-g{step.get('group_size', 0)}"
    return None


def collect(work, settings, source, panels):
    panel = panels["search"]
    batches = panel["batches"]
    cases = {}
    for label in panel["speed_sets"]:
        lengths = [
            len(json.loads(s)["input_ids"])
            for s in Path(panel["datasets"][label]["path"]).read_text().splitlines()
        ]
        for batch in batches:
            padded = [
                max(group) * len(group)
                for i in range(0, len(lengths), batch)
                if (group := lengths[i : i + batch])
            ]
            cases[f"prefill/{label}/b{batch}"] = int(statistics.median_low(padded))
    cases.update({f"decode/b{b}": b for b in batches})
    candidates = {
        n: row["recipe"]
        for n, row in settings["catalog_plan"]["strategies"].items()
        if row["status"] == "pending"
    }
    request = dict(
        target=settings["target"],
        weights=json.loads((source / "source.json").read_text())["weights_sha256"],
        cases=cases,
        candidates=candidates,
    )
    output = work / "hardware-profile.json"
    if not output.exists():
        subprocess.run(
            [
                settings["worker_python"],
                "-m",
                "axonmill.hardware_profile",
                str(source.resolve()),
                str(output.resolve()),
            ],
            cwd=Path(__file__).resolve().parents[1],
            input=json.dumps(request),
            text=True,
            check=True,
        )
    report = json.loads(output.read_text())
    if report["request"] != request:
        raise ValueError("hardware profile inputs changed; use a fresh experiment")
    return {
        "file": output.name,
        "sha256": digest(output),
        "order": report["trial_order"],
    }


def elapsed_us(fn, torch):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    samples = []
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(5):
        start.record()
        for _ in range(8):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / 8)
    return statistics.median(samples)


def projection(source):
    from safetensors import safe_open
    from .plugins.parameters import parameter_names

    active = parameter_names(source)
    shapes = Counter()
    examples = {}
    for file in sorted((source / "checkpoint").glob("*.safetensors")):
        with safe_open(file, framework="pt") as shard:
            for name in sorted(shard.keys()):
                if name in active and name.endswith(".mlp.gate_proj.weight"):
                    view = shard.get_slice(name)
                    if view.get_dtype() == "BF16":
                        shape = tuple(view.get_shape())
                        shapes[shape] += 1
                        examples.setdefault(shape, (file, name))
    if not shapes:
        return None
    file, name = examples[shapes.most_common(1)[0][0]]
    with safe_open(file, framework="pt") as shard:
        return name, shard.get_tensor(name).cuda()


def operator(kind, weight):
    import torch

    if kind == "bf16":
        return lambda x: torch.nn.functional.linear(x, weight)
    if kind == "nvfp4":
        from .runtime.nvfp4 import NVFP4Linear, pack

        return NVFP4Linear(**{k: v.cuda() for k, v in pack(weight).items()})
    if kind == "fp8":
        from .runtime.fp8 import FP8Linear

        scale = (weight.float().abs().amax().clamp_min(1e-12) / 448).reshape(1)
        return FP8Linear(
            (weight.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn),
            scale,
            "gemv",
        )
    if kind == "int8":
        from .runtime.int8 import Int8Linear

        scale = weight.float().abs().amax(dim=1).clamp_min(1e-12) / 127
        return Int8Linear(
            (weight.float() / scale[:, None]).round().clamp(-127, 127).to(torch.int8),
            scale,
        )
    from torchao.quantization import (
        Int4WeightOnlyConfig,
        Int8WeightOnlyConfig,
        quantize_,
    )

    bits, group = kind.removeprefix("ao").split("-g")
    layer = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="meta")
    layer.weight = torch.nn.Parameter(weight, requires_grad=False)
    cfg = (
        Int4WeightOnlyConfig(group_size=int(group), set_inductor_config=False)
        if bits == "4"
        else Int8WeightOnlyConfig(set_inductor_config=False)
    )
    quantize_(layer, cfg)
    if type(layer.weight.detach()) is torch.Tensor:
        raise ValueError("torchao skipped projection")
    return layer


def measure(request, source):
    import torch

    torch.manual_seed(42)
    device = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    # The pair exceeds L2 so the copy exercises device memory on the tested GPU.
    size = min(max(64 << 20, 2 * device.L2_cache_size), free // 8)
    src = torch.empty(size, device="cuda", dtype=torch.uint8).fill_(1)
    dest = torch.empty_like(src)
    copy_us = elapsed_us(lambda: dest.copy_(src), torch)
    del src, dest
    a = torch.randn(4096, 4096, dtype=torch.bfloat16, device="cuda")
    b = torch.empty_like(a)
    gemm_us = elapsed_us(lambda: torch.mm(a, a, out=b), torch)
    del a, b
    bandwidth = 2 * size / (copy_us * 1e3)
    tflops = 2 * 4096**3 / (gemm_us * 1e6)
    report = dict(
        request=request,
        device=dict(
            name=device.name,
            sm_count=device.multi_processor_count,
            l2_bytes=device.L2_cache_size,
            free_bytes=free,
            total_bytes=total,
            torch=torch.__version__,
            cuda=torch.version.cuda,
        ),
        reference=dict(
            copy_bytes_per_buffer=size,
            copy_gb_s=bandwidth,
            bf16_4096_gemm_tflops=tflops,
        ),
        trial_order=list(request["candidates"]),
    )
    try:
        selected = projection(source)
    except (ImportError, RuntimeError, ValueError) as e:
        report["projection"] = {"status": "unmeasured", "reason": str(e)}
        return report
    if selected is None:
        report["projection"] = {"status": "no BF16 MLP gate projection"}
        return report
    name, weight = selected
    n, k = weight.shape
    modes = {
        recipe: family(steps, name) for recipe, steps in request["candidates"].items()
    }
    timings = {}
    ms = sorted(set(request["cases"].values()))
    for kind in ["bf16", *sorted(set(modes.values()) - {None})]:
        try:
            op = operator(kind, weight)
            times = {}
            for m in ms:
                x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
                full = elapsed_us(lambda: op(x), torch)
                row = {
                    "linear_us": full,
                    "effective_tflops": 2 * m * n * k / (full * 1e6),
                }
                if kind == "bf16":
                    # First-order roofline assuming one read of weights/input and one output write.
                    bytes_moved = 2 * (n * k + m * k + m * n)
                    row["intensity_flop_per_byte"] = 2 * m * n * k / bytes_moved
                    row["copy_reference_us"] = bytes_moved / (bandwidth * 1e3)
                    row["compute_reference_us"] = 2 * m * n * k / (tflops * 1e6)
                if kind == "nvfp4":
                    from torchao.prototype.mx_formats.kernels import (
                        triton_quantize_nvfp4,
                    )

                    row["activation_pack_us"] = elapsed_us(
                        lambda: triton_quantize_nvfp4(x), torch
                    )
                times[str(m)] = row
            timings[kind] = times
            del op
        except (
            RuntimeError,
            ImportError,
            ValueError,
            AssertionError,
            NotImplementedError,
        ) as e:
            timings[kind] = {"error": str(e)}
    # Use the same phase balance as release ranking. Unprofiled candidates keep neutral priority.
    scores = {}
    for candidate, kind in modes.items():
        impl = timings.get(kind, {})
        if not all(str(m) in impl and str(m) in timings["bf16"] for m in ms):
            continue
        ratio = {
            c: timings["bf16"][str(m)]["linear_us"] / impl[str(m)]["linear_us"]
            for c, m in request["cases"].items()
        }
        scores[candidate] = min(
            statistics.geometric_mean(v for c, v in ratio.items() if c.startswith(p))
            for p in ("decode/", "prefill/")
        )
    report.update(
        projection=dict(name=name, n=n, k=k, timings_by_rows=timings),
        priority_scores=scores,
        trial_order=sorted(modes, key=lambda n: -scores.get(n, 1.0)),
    )
    return report


if __name__ == "__main__":
    import torch
    from .controller import save

    with torch.inference_mode():
        save(Path(sys.argv[2]), measure(json.load(sys.stdin), Path(sys.argv[1])))
