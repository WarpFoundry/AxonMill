"""Resolve published panel aliases against the full banks without duplicating work."""

import json
from pathlib import Path
from statistics import mean, quantiles


def named_panels(rsi):
    panels = {}
    for path in sorted((rsi / "panels").glob("*.json")):
        panels["flat/" + path.stem] = json.loads(path.read_text())["ids"]
    for name in ("quick", "confirmation", "holdout"):
        path = rsi / "agentic" / (name + ".json")
        panels["agent/" + name] = [
            f"{r['episode']}@{r['event']}/{r['view']}"
            for r in json.loads(path.read_text())["samples"]
        ]
    return panels


def panel_quality(panels, values):
    result = {}
    for name, ids in panels.items():
        measured = [values[rid] for rid in ids if rid in values]
        row = dict(expected=len(ids), measured=len(measured))
        if len(measured) == len(ids):
            row.update(
                mean_kl=mean(measured),
                p95_kl=quantiles(measured, n=100, method="inclusive")[94],
                max_kl=max(measured),
            )
        result[name] = row
    return result
