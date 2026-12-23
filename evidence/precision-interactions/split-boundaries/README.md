# Separate BF16 rounding decisions across a shared worker

The split candidate fails answer retention on every checkpoint. Do not
enable it in the runtime. Higher totals on the larger models mask losses.

| Qwen3.5 | Control | Candidate | Hyperflare | Lost control | Lost peer |
|---|---:|---:|---:|---:|---:|
| 0.8B | 109 | 107 | 106 | 4 | 2 |
| 2B | 131 | 133 | 130 | 2 | 1 |
| 4B | 185 | 188 | 189 | 1 | 2 |

The [experimental patch](split.patch) allows the last partial recurrent
tile to be padded. It retains FP32 intermediates in rotary embedding
on the aligned path regardless of grouping, while rounding the update
gate and normalized recurrent output to BF16 before later operations.
This separates choices that the default worker makes together. The
[reference graph](https://github.com/local-inference-lab/hyperflare-recipes/blob/00a856af7f1e320bfe35762a10afe9957304b3cc/hyperflare_recipes/components/gated_delta.py#L752-L758)
specifies rounding normalized values before weighting. The experiment
does not establish that every other intermediate matches that graph.

## Reproduce

Use the original inputs and manifests from the [source panel](../source-panel/).
In a clean MuxRT 91845a1f checkout on the RTX 5060 Ti, apply the patch
with `git apply --unidiff-zero`. Build with CUDA 13 and cuBLAS enabled.
Use the installed d27ac834 host for all sizes. The test uses BF16 weights
and KV cache with a single session and no speculation, pruning or reuse
of prefixes. No answer labels enter generation.

```sh
MUXRT_HYBRID_ARCH=sm_120 sh extensions/hybrid-cuda/build.sh "$PLUGINS"
for size in 0.8 2 4; do
    bash replays/benchmarks/decoder_panel/capture-worker.sh "$HOST" \
        "$PLUGINS/hybrid/worker" "$MODELS/Qwen3.5-${size}B" \
        "checkpoint$size.sha256" "$QUESTIONS" "split$size.json"
done
```

Run `bash recheck.sh MUXRT QUESTIONS` in this evidence directory. It
reuses the archived control and independent peer from the earlier
[precision screen](../prefill-boundaries/) and adds the split worker.
Exit 1 is expected. Compare the emitted JSON with [summary.json](summary.json).
These are accuracy checks only.

A separate forward-only run reproduced all 1,152 forward token IDs
and scores. The 1,152 reverse responses matched the forward responses
exactly. The candidate still lost two, one and three source answers
respectively.
