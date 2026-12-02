"""Compare GDN verification and prefix commit on the same synthetic projected inputs."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from axonmill.runtime import speculative_gdn as snapshots
from axonmill.runtime import speculative_gdn_fast as compact


def inputs(config, width, batch):
    k, v = config["linear_key_head_dim"], config["linear_value_head_dim"]
    kh, vh = config["linear_num_key_heads"], config["linear_num_value_heads"]
    channels, taps = 2 * kh * k + vh * v, config["linear_conv_kernel_dim"]
    rng = torch.Generator(device="cuda").manual_seed(317 + width)

    def sample(shape, dtype=torch.bfloat16):
        return torch.randn(shape, device="cuda", dtype=dtype, generator=rng)

    return dict(raw=sample((batch, width, channels)), conv=sample((batch, channels, taps)),
                weight=sample((channels, 1, taps)) / taps**0.5,
                a=sample((batch, width, vh)), b=sample((batch, width, vh)),
                a_log=sample((vh,)), dt_bias=sample((vh,)),
                initial=sample((batch, vh, k, v), torch.float32), kh=kh)


def variant(x, name):
    raw, w, a, b = (x[k] for k in ("raw", "weight", "a", "b"))
    conv, initial = x["conv"].clone(), x["initial"].clone()
    bs, width, channels = raw.shape
    _, vh, k, v = initial.shape
    states = None
    if name == "snapshots":
        states = initial.new_empty((width, *initial.shape))

    def run(accepted):
        if states is None:
            out, txn = compact.verify(raw, conv, w, None, a, b, x["a_log"], x["dt_bias"], initial, x["kh"])
            compact.commit(txn, accepted)
        else:
            history = torch.cat((conv, raw.transpose(1, 2)), dim=2)
            packed = F.silu(F.conv1d(history[:, :, 1:], w, groups=channels)).transpose(1, 2).contiguous()
            g = (-x["a_log"].float().exp() * F.softplus(a.float() + x["dt_bias"])).contiguous()
            beta = b.sigmoid().contiguous()
            out = raw.new_empty((bs, width, vh, v))
            snapshots._verify[(bs, vh, v // 16)](packed, g, beta, initial, states, out,
                                                  bs, width, x["kh"], vh, k, v, 16)
            if accepted:
                initial.copy_(states[accepted - 1])
                conv.copy_(history[:, :, accepted:accepted + conv.shape[-1]])
        return out

    def reset():
        initial.copy_(x["initial"])
        conv.copy_(x["conv"])
    return run, reset, initial, conv


def timed(run, reset, accepted, repeats):
    reset()
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    torch.cuda.synchronize()
    clock = perf_counter()
    start.record()
    for _ in range(repeats):
        run(accepted)
    end.record()
    end.synchronize()
    return dict(wall_us=(perf_counter() - clock) * 1e6 / repeats,
                gpu_us=start.elapsed_time(end) * 1e3 / repeats)


def compare(x, repeats, trials):
    bs, width, _ = x["raw"].shape
    methods = {n: variant(x, n) for n in ("compact", "snapshots")}
    rows = []
    for accepted in dict.fromkeys((0, 1, width // 2, width)):
        outputs = {}
        for n, (run, reset, state, conv) in methods.items():
            reset()
            outputs[n] = [run(accepted).clone(), state.clone(), conv.clone()]
        out, state, conv = outputs["compact"]
        ref_out, ref_state, ref_conv = outputs["snapshots"]
        torch.testing.assert_close(out.float(), ref_out.float(), rtol=0.02, atol=0.003)
        torch.testing.assert_close(state, ref_state, rtol=0.02, atol=0.005)
        torch.testing.assert_close(conv, ref_conv, rtol=0, atol=0)
        row = dict(batch=bs, width=width, accepted_inputs=accepted,
                   max_output_abs_error=(out-ref_out).abs().max().item(),
                   max_state_abs_error=(state-ref_state).abs().max().item())
        rows.append(row)
        if not accepted:
            continue
        measurements = {n: [] for n in methods}
        for i in range(trials):
            for n in (("compact", "snapshots") if i % 2 == 0 else ("snapshots", "compact")):
                run, reset, _, _ = methods[n]
                measurements[n].append(timed(run, reset, accepted, repeats))
        row["trials"] = measurements
        row["median_us"] = {n: {k: median(m[k] for m in results) for k in ("gpu_us", "wall_us")}
                            for n, results in measurements.items()}
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--widths", type=int, nargs="+", default=[2, 4, 8])
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--trials", type=int, default=5)
    args = p.parse_args()
    config = json.loads(args.config.read_bytes())
    arch = config.get("text_config", config)
    report = dict(model=args.config.parent.name, config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
                  device=torch.cuda.get_device_name(), torch_version=torch.__version__, repeats=args.repeats,
                  scope="One layer from projected QKV and gate inputs through accepted-prefix cache commit.",
                  rows=[])
    for width in args.widths:
        x = inputs(arch, width, args.batch)
        report["rows"].extend(compare(x, args.repeats, args.trials))
        args.output.write_text(json.dumps(report, indent=2) + "\n")
