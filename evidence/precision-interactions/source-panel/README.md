# Comparing the original checkpoint with two engines

We ran the original Qwen3.5 text checkpoints on one RTX 5060 Ti using
Torch 2.14.0+cu130, Transformers 5.25.1, eager attention, BF16 loading
with the original recurrence tensor types, no cache and one prompt at
a time. The optional fast convolution and recurrent extensions were
absent. This is an independent greedy reference for the development
panel. It does not measure runtime speed or change release requirements.

| Size | Source correct | MuxRT correct | Hyperflare correct | MuxRT matches source | Source top ties | Peer answers lost by source |
|---|---:|---:|---:|---:|---:|---:|
| 0.8B | 103 | 109 | 106 | 357/384 | 37 | 4 |
| 2B | 133 | 131 | 130 | 377/384 | 26 | 1 |
| 4B | 189 | 185 | 189 | 375/384 | 25 | 3 |

Each original model ran twice. All 1,152 pairs of predictions matched
including log probabilities, margins and correct-token ranks. The 0.8B
choices also match the earlier source capture. Service results come from
the same [archived runs](../prefill-boundaries/) as the candidate screen.

## What the six lost peer answers tell us

On 2B both correct tokens tied for first in the source logits. MuxRT
matched the source choice on one of them. On 4B the correct token led
outright once, tied once and ranked second twice, 0.125 below the top.
MuxRT matched the source on three of the four missed questions.
Replicating the original greedy choice exactly would still lose four
of the six. A tie in the original output does not establish a tie in
either engine.

The [joint assessment](summary.json) also revisits three candidate
workers. For example, on 2B the deferred worker matches 381 original
choices and still loses a peer answer. The attention worker matches
377, retains the peer answers and loses one control answer. All three
workers fail the existing cross-checkpoint requirements. None was enabled.

## Reproduction

Run in the AxonMill graph environment. Use the MuxRT archive at
4736998f and the questions file with the hash in the captures.
The raw manifest bytes identify the checkpoint. Preserve file order.

```sh
base="$MUXRT/replays/evidence/graph-checkpoint/hyperflare-bf16"
jq -r '.local_source_sha256|to_entries[]|"\(.value)  \(.key)"' \
    "$base/../hyperflare-baseline/samples.json" >checkpoint0.8.sha256
for size in 0.8 2 4; do
    manifest="$base/direct-2b-4b/checkpoint$size.sha256"
    if [[ $size == 0.8 ]]; then manifest=checkpoint0.8.sha256; fi
    python -m axonmill.compilers.source_panel "$MODELS/Qwen3.5-${size}B" \
        "$QUESTIONS" "$manifest" >"new$size.json"
    cmp "new$size.json" "verified$size.json"
done
bash recheck.sh "$MUXRT" "$QUESTIONS" >new-summary.json
```

The last command exits 1 for the rejected workers. Compare its output
with summary.json. Omitting the optional source captures reproduces
the prior verdict and counts. Source margins use the top two returned
logits, gaps use the maximum minus the answer logit, and higher counts
only strictly greater logits. The selected ID uses the first maximum.
