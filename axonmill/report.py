"""Render an RSI measurement without modifying its full-precision evidence."""

import json
from pathlib import Path


def render(report, ceiling):
    quality = report["tasks"]["quality"]["quality"]["metrics"]
    mean = quality["mean_kl"]
    status = "pass" if mean <= ceiling else "fail"
    lines = [
        f"Quality {status} (mean KL limit {ceiling:g}, {quality['n_samples']} samples, {quality['n_positions']} positions)."
    ]
    for name, key in [("Mean", "mean_kl"), ("P95", "p95_kl"), ("Maximum", "max_kl")]:
        value = quality[key]
        if value != 0:
            lines.append(f"{name} sample KL {value}")
    lines.extend(
        [
            "",
            "| Panel | Batch | Prefill (base → candidate, tok/s) | Decode (base → candidate, tok/s) |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for name, section in report["tasks"]["speed"].items():
        for row in section["metrics"]:
            cells = []
            for phase in ["prefill", "decode"]:
                field = phase + "_tok_s"
                cells.append(
                    f"{row['base'][field]:,.2f} → {row['candidate'][field]:,.2f} ({row[phase + '_speedup']:.3f}×)"
                )
            lines.append(f"| {name} | {row['batch_size']} | {cells[0]} | {cells[1]} |")
    return "\n".join(lines)


def read_report(path, ceiling):
    return render(json.loads(Path(path).read_text()), ceiling)
