# Offline blocked scan comparison

RTX 5060 Ti, Torch 2.14.0+cu130, Transformers 5.25.1, Qwen3.5-0.8B,
BF16 weights, eager attention and the Transformers reference blocked solve.
The candidate keeps prepared FP32 inputs and evaluates a recurrent scan.
The matcher checks ordered writes through temporary views and all consumers
before replacing a region. Each of the six static graphs has 18 matches.

The panel supplies token histories only. All three paths recompute the full
prefix without a serving cache. No Hyperflare timing or output quality is
inferred here. A smaller FX graph does not demonstrate a speedup.

Each row counts argmax differences across eight inputs. Capture compares eager
with export, rewrite compares export with scan, and combined compares eager
with scan. Added and repaired count disagreements with eager introduced and
removed by the rewrite. The verifier also checks that the prediction at the
last prompt position agrees across all three paths in both runs.

| Prompt | Positions scored | Capture | Rewrite | Combined | Added | Repaired |
|---:|---|---:|---:|---:|---:|---:|
|16|all prompt positions|1|1|0|0|1|
|128|all prompt positions|24|31|30|18|12|
|512|all prompt positions|144|141|146|68|66|
|16|15 subsequent predictions|0|1|1|1|0|
|128|15 subsequent predictions|3|3|3|1|1|
|512|15 subsequent predictions|2|3|1|1|2|

Keep this candidate offline. The later predictions condition on the same
15 recorded IDs, so disagreements cannot compound across generation steps.
These random inputs have no answer labels. Qualification requires separate
native generation, labeled accuracy and matched latency runs.

## Reproduce from the AxonMill root

Set MODEL to the checkpoint directory and MUXRT to the independent checkout.
Use a new output directory. To audit the committed reports only, run the first
two commands.

```sh
manifest="$MUXRT/replays/evidence/graph-checkpoint/hyperflare-baseline/samples.json"
python3 -B evidence/blocked-scan/verify.py "$manifest"
work=$(mktemp -d)
jq '[.samples[] | select(.warmup==false) | .prompt]' "$manifest" > "$work/panel.json"
jq '[.samples[] | select(.warmup==false) | (.prompt + .ids[:15])]' "$manifest" > "$work/history.json"
python3 -B -m axonmill.compilers.check_chunk_scan "$MODEL" "$work/panel.json" --device cuda --output "$work/prompts.json"
python3 -B -m axonmill.compilers.check_chunk_scan "$MODEL" "$work/history.json" --device cuda --output "$work/continued.json"
cp evidence/blocked-scan/verify.py "$work/"
python3 -B "$work/verify.py" "$manifest"
```
