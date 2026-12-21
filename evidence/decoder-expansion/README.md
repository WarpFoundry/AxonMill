# Joint decoder candidate comparison

This is an internal plan comparison on one RTX 5060 Ti. The inputs are
synthetic token IDs. It checks generation consistency and execution costs
within MuxRT. It does not measure task accuracy or external engine parity.

## Reproduce the candidate set

Use a local BF16 SmolLM2-135M-Instruct checkpoint and the MuxRT graph
builder with cuBLAS 13 available. This run used the decoder-memory-27138b8
host with the graph worker rebuilt from MuxRT 55bc7bdd and updated graph
import modules. The raw reports record the binary and graph digests.
Export the checkpoint with capacity 128, then import decoder.pt2 and
decoder.onnx independently to base directories pt2 and onnx. From the
AxonMill checkout, set HOST to the installed muxrt and WORK to the
directory containing the two imports.

```sh
python3 - "$WORK" "$HOST" <<'PY'
from pathlib import Path
import sys
from axonmill.compilers.decoder_pair import measured
root, host = map(Path, sys.argv[1:])
panels = {key: [dict(token_ids=list(range(start, start+n))) for n in (8, 32, 96)]
          for key, start in (("screen", 3), ("holdout", 101))}
measured(host, [root/"pt2", root/"onnx"], root/"result", panels, 512,
         prefill_rows=96, linear_provider="cublas-prefill",
         direct_stream=dict(turns=16, cpu_placement="inherit"))
PY
```

## Verify the recorded choice offline

```sh
e=evidence/decoder-expansion
python3 -m axonmill select-graph-v1 "$e/run-0.json.gz" --repeat "$e/run-1.json.gz" \
  --max-session-mib 512 --min-speedup 1 --verify-policy "$e/policy.json" >/dev/null
```

The trial list maps each candidate to a complete plan and its workspace
in bytes. Run 0 uses Torch Export and run 1 uses ONNX. Each input has
seven samples per order, measuring first token and the next 16 separately.

## Result on 2026-12-21

The selector retained the native combined rewrite with paged history
(`combined`). Both sources measured 24 plans each, yielding 96 runs
per source. All 18 backend variants failed the peak memory check.
No candidate failed the generated token comparison. The table gives
the lowest original-to-selected median latency ratio across lengths,
execution orders and both imports for each phase. Higher is faster.

| Panel | First token | Next 16 tokens |
| --- | ---: | ---: |
| Screen | 1.0450 | 1.0833 |
| Holdout | 1.0656 | 1.0812 |

The previous backend-only search would have excluded the winning plan.
These comparisons do not establish a gain over the existing default
native search. A backend request now leaves that search available.
