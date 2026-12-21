#!/usr/bin/env python3
"""Exercise independent search and selection with an explicit stopping rule."""
import json
import sys


def decide(message):
    if message["version"] != 1:
        raise ValueError("unsupported protocol")
    rows = message["candidates"]
    if message["role"] == "select":
        return min(rows, key=lambda row: (row["session_mib"], row["workspace_bytes"] or 0))["name"]
    plan = message["request"]["plan"]
    if message["role"] == "propose":
        return [dict(name="seed", plan=plan)]
    if message["role"] != "search":
        raise ValueError("unknown role")
    if len(rows) >= 3:
        return None
    if rows[0]["workspace_bytes"] is not None:
        width = plan["prefill_rows"] // (2 ** len(rows))
        if not width:
            return None
        plan["prefill_rows"] = width
    else:
        keep = len(plan["choices"]) - len(rows)
        if keep < 1:
            return None
        plan["choices"] = plan["choices"][:keep]
    return dict(name=f"alternative-{len(rows)}", plan=plan)


if __name__ == "__main__":
    print(json.dumps(dict(version=1, result=decide(json.load(sys.stdin)))))
