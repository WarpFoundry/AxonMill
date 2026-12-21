#!/usr/bin/env python3
"""Reduce the block size or remove the last optional lowering."""
import json
import sys

message = json.load(sys.stdin)
assert message["version"] == 1 and message["role"] == "transform"
plan = message["request"]["plan"]
if "prefill_rows" in plan:
    plan["prefill_rows"] = max(1, plan["prefill_rows"] // 2)
else:
    plan["choices"] = plan["choices"][:-1]
print(json.dumps(dict(version=1, result=plan)))
