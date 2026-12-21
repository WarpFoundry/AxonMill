#!/usr/bin/env python3
import json,sys
m=json.load(sys.stdin)
role=m['role']
if role=='propose':
    result=[dict(name="seed",plan=m["request"]["plan"])]
elif role=='search':
    p=m["request"]["plan"]
    result=dict(name="half",plan=dict(p,prefill_rows=p["prefill_rows"]//2)) if len(m['candidates'])==1 else None
elif role=='select':
    result=min(m["candidates"],key=lambda x:x["workspace_bytes"])["name"]
print(json.dumps(dict(version=1,result=result)))
