# Two BF16 execution choices on Qwen3.5-4B

See the [original checkpoint comparison](source-panel/) for all three sizes.

Reject all three alternatives. Padding alone scored 190/384 against
Hyperflare's 189/384, yet missed two answers Hyperflare got right and one
the original worker got right. Combining the changes recovered that native
answer but still missed two peer answers.

| Capture | Correct | Changed tokens vs control | Disagreements with peer | Lost control answers | Lost peer answers |
|---|---:|---:|---:|---:|---:|
| control | 185 | 0 | 7 | 0 | 4 |
| fused (left) | 185 | 5 | 9 | 1 | 4 |
| padded (right) | 190 | 13 | 12 | 1 | 2 |
| aligned (both) | 189 | 8 | 10 | 0 | 2 |

On six prompts at least one individual change altered the selected token
but the combined build returned the original token. On one prompt only
the combination changed the token. Evaluate the actual combined build
before accepting a proposed set of changes.

## Capture procedure

Use the [MuxRT host and checkpoint setup](https://github.com/WarpFoundry/MuxRT/tree/92319a3d/replays/evidence/graph-checkpoint/hyperflare-bf16/resident-views)
with the archived Hyperflare 0.7.8 peer. The host was MuxRT 0.2.0 on Linux,
RTX 5060 Ti, driver 595.112.07, CUDA 13.0.88 and cuBLAS 13. Starting from
MuxRT revision 4bfcdaf8, build each variant in a separate directory with
`MUXRT_HYBRID_ARCH=sm_120 sh extensions/hybrid-cuda/build.sh PLUGIN_DIR`.

- Control uses the unchanged worker.
- Left removes `&& s.key_heads==s.channels` from the fused path selection in
  `extensions/hybrid-cuda/worker.cu`, allowing grouped heads to retain
  FP32 intermediates through the fused operations.
- Right removes `if(window%16) return 0;` in
  `extensions/hybrid-cuda/trials/shape.hpp` so eligible prefill windows
  can use a padded final tile.
- Both applies the two edits together. These builds were temporary.

For each build, import the same original BF16 checkpoint directly. Use
context 1024, one session, no pruning or speculation. Send the 384 prompts
once in panel order to `muxrt stream DEPLOYMENT --reuse`. Pass input IDs,
temperature 0, top_k 1, max_new_tokens 1 and return_logprobs true. Associate
each response with the corresponding input ID in order. No answer labels
enter generation. This diagnostic uses an existing panel and measures
neither export parity nor latency.

## Recheck

With AxonMill installed, jq and a local copy of the original decoder panel,
run from this directory:

```sh
bash recheck.sh /path/to/MuxRT /path/to/questions.json
```

The script checks the captures, compares the control against the default
multi-architecture build token by token including log probabilities, then
recomputes [the summary](summary.json). Success reproduces the rejection.

The [cross-checkpoint screen](rounding/) tracks score drift on common choices and answer losses across three model sizes.
