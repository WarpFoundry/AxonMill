# Greedy choice changes across prefill stages

We replayed the same 314 short prompts in both orders at three Qwen3.5
sizes. The filter was length only, before scoring. No answer, peer ID
or predicted margin entered execution. These are diagnostic runs and
do not qualify a release.

## What a cut measures

At cut zero the native decoder uses its existing attention path. At cut
*k* the first *k* full attention blocks compute the unrounded FP32 score,
round the exponential weights to BF16 and divide after accumulating
values. All later blocks use the original path. Each cut runs the entire
decoder from the original input IDs with fresh state. The last cut
reproduces [the attention-only experiment](../prefill-boundaries/).
Inputs below 256 tokens avoid the separate batched attention path.

The probe records the final top 16 BF16 logits at each cut. A change in
that list is the effect of extending the modification through a stage.
It does not identify the first differing internal tensor or prove the
peer runs exactly the same math. A change in the winning ID can disappear
or recur as more stages switch. No cut may be selected per prompt.

## Reproduce

Use MuxRT cf361f32 with [probe.patch](probe.patch) applied in a temporary
checkout. Build with the [same settings and direct imports](../) as the
earlier experiment. The instrumentation deliberately disables prefill
graph replay and requires one fresh, unsplit prefill per request. Use
the 10066887 host, BF16, one session, context 1024, an RTX 5060 Ti and
the identical checkpoints. Use a fresh rank file at each size.

```sh
jq -c --arg mdl "$MODEL" '
  [.rows[]|select((.tokens|length)<256)] | (. + reverse) | to_entries[] |
  {model:$mdl, task:"generate", id:(.key|tostring),
   input:{input_ids:.value.tokens,max_new_tokens:1,top_k:1,
          temperature:0,return_logprobs:true}}' "$QUESTIONS" |
  MUXRT_RANKED="$RANKS" "$HOST" stream "$DEPLOY" --reuse >"$RESPONSES"
jq -c --slurpfile seq "$RANKS" --slurpfile result "$RESPONSES" \
  --slurpfile panel "$QUESTIONS" --slurpfile conf "$SOURCE/config.json" \
  --arg worker "$(sha256sum <"$WORKER" | cut -d' ' -f1)" -f trace.jq \
  "../prefill-boundaries/attention$SIZE.json" | gzip -n >"$SIZE.json.gz"
```

Run `bash recheck.sh "$MUXRT_SOURCE" "$QUESTIONS"` from this directory
with AxonMill installed. It verifies the ordered top lists in both passes,
the control and candidate winners, the final candidate log probabilities,
and the archived reports. It also checks that all sizes used the same
probe. The peer answers come from the archived reference captures, with
one peer order for 0.8B. No peer hidden states or live speed were measured.

## Observations

Each size contributed 314 prompts. For every prompt both passes reproduced
every recorded ranking at every cut. In all, the probe captured 14,444
rankings. The first two numeric columns below count prompts affected by
the first full attention stage. The last two count transitions across
all adjacent cuts, so one prompt may contribute multiple times.

| Size | Top 16 changed | Winner changed | All switches | Both winners unique |
|---|---:|---:|---:|---:|
| 0.8B | 311 | 16 | 76 | 3 |
| 2B | 314 | 8 | 30 | 0 |
| 4B | 313 | 7 | 39 | 2 |

| Size | Switched repeatedly | Returned to control | Control misses vs peer | Misses strictly below best | Peer answers no cut recovered |
|---|---:|---:|---:|---:|---:|
| 0.8B | 22 | 14 | 0 | 0 | 0 |
| 2B | 9 | 7 | 2 | 1 | 0 |
| 4B | 12 | 4 | 4 | 2 | 1 |

At least one side had a top tie in 140 of 145 transitions. Changing tie
handling alone cannot restore three of the six missed reference answers
because the corresponding control logits were strictly lower. Even
allowing a different prefix for every question would miss one 4B answer.
No nonzero cut retained every control and peer answer on any size.
See the [0.8B](0.8.json), [2B](2.json) and [4B](4.json) reports.

## Can one fixed token priority recover the reference answers?

No for the 4B control. On question 4997 tokens 32 and 33 both scored
22.25 and Hyperflare correctly chose 33. On 10853 the same pair scored
22.375 and Hyperflare correctly chose 32. Any fixed priority between
these tokens loses at least one answer, even if the two strict misses
are handled separately. This result concerns the captured rankings
for prompts up to 255 tokens. It does not identify how Hyperflare broke
ties or establish a tie in its own logits.

For each stage cut, every correct reference choice at the top of the
native ranking must precede all other tied tokens. A directed cycle
proves these requirements conflict. The report lists question IDs for
one cycle under `peer_order_conflict`. Each cut is checked independently.
An empty list only means no conflict was demonstrated. Unseen tokens may
tie when the entire returned list ties, counted in `peer_truncated_ties`.
Strict misses remain separate under `lost_peer_below_max`. This diagnostic
does not generate a priority table or change greedy selection.
