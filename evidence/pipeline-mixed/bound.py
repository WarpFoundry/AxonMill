#!/usr/bin/env python3
"""Limit the number of rows or keep at most half the optional choices."""
import json
import sys

message = json.load(sys.stdin)
assert message["version"] == 1 and message["role"] == "transform"
plan = message["request"]["plan"]
if "prefill_rows" in plan:
    plan["prefill_rows"] = min(32, plan["prefill_rows"])
else:
    plan["choices"] = plan["choices"][:len(plan["choices"]) // 2]
print(json.dumps(dict(version=1, result=plan)))
