# BF16 prefill precision across three checkpoints

These are **rejected offline experiments**. Each worker ran all 384
questions at each size in one order. The runs use direct import, a 1024
token context, one session, identical BF16 weights and KV, FP32 recurrent
state, greedy top-1 and no pruning, draft or prefix reuse. The hardware was
an RTX 5060 Ti 16 GiB. The development panel was used during selection.

## Experiments

Apply each patch separately to [MuxRT cf361f32](https://github.com/WarpFoundry/MuxRT/tree/cf361f32).
The host was the 10066887 archive. The patches are diagnostic changes to
the existing native worker. None calls an external engine.

- [Combined](combined.patch) uses matrix projections on incomplete prefill
  tiles, pads the terminal recurrent tile, rounds the update gate to BF16
  and accumulates logarithmic decay in base two.
- [Deferred](deferred.patch) starts from combined, rounds normalization
  intermediates even for equal head counts and changes the tiled attention
  path to FP32 scores with BF16 exponential weights and late normalization.
- [Attention](attention.patch) applies only that attention change to the
  control. The batched path remains unchanged. The 256-token boundary
  marks eligibility for batched attention, not guaranteed dispatch.

The [peer recipe](https://github.com/local-inference-lab/hyperflare-recipes/blob/00a856af7f1e320bfe35762a10afe9957304b3cc/hyperflare_recipes/components/gated_delta.py#L705-L758)
and the corresponding [precision contract](https://github.com/local-inference-lab/flashinfer/blob/1d45cfcf8ae0e0985cbac7667d1733cd5eb73519/flashinfer/experimental/b12x/sequence/gdn_prefill/_impl.py)
and [chunk implementation](https://github.com/local-inference-lab/flashinfer/blob/1d45cfcf8ae0e0985cbac7667d1733cd5eb73519/flashinfer/experimental/b12x/sequence/_shared/delta_prefill/_cute_kernels.py)
informed these choices. We did not observe peer intermediate values.

## Recheck

Follow the [parent capture procedure](../) with the revisions above.
Check source files against the three manifests in the [preceding screen](../cross-checkpoint/).
Record the worker and source manifest SHA-256 in every capture. With
AxonMill installed, run the following from this directory with Bash.
Exit 1 from the screen is expected. Compare the report to distinguish
rejection from a failed measurement.

```sh
rc=0
bash recheck.sh "$MUXRT_SOURCE" "$QUESTIONS" >recomputed.json || rc=$?
test "$rc" = 1 && cmp recomputed.json summary.json
```

## Results

Each cell gives correct answers out of 384, lost native answers and
lost Hyperflare answers, in that order. The reference scored 106, 130
and 189 respectively. The full [report](summary.json) includes every band
and the worker and manifest hashes.

| Policy | 0.8B | 2B | 4B |
|---|---|---|---|
| Native control | 109 / 0 / 0 | 131 / 0 / 2 | 185 / 0 / 4 |
| Combined | 105 / 4 / 2 | 132 / 2 / 1 | 189 / 0 / 1 |
| Deferred | 105 / 4 / 2 | 133 / 2 / 1 | 189 / 1 / 2 |
| Attention | 104 / 5 / 2 | 135 / 1 / 0 | 189 / 1 / 2 |

Even the union of all four 4B runs misses one correct reference answer.
No selection among these results could recover it. On 2B the attention
change retains all peer answers but loses one native answer. It also
increases the error on the short prompts below.

Mean absolute difference in greedy log probability on prompts under
256 tokens, restricted to the same selected ID in all five captures
including the reference. Each checkpoint had 314 short prompts.

| Size | Common | Control | Combined | Deferred | Attention |
|---|---:|---:|---:|---:|---:|
| 0.8B | 285 | .03222 | .03350 | .03060 | .02866 |
| 2B | 298 | .03004 | .02969 | .02868 | .03071 |
| 4B | 297 | .02085 | .02110 | .01997 | .01891 |

Deferred reduces short-prompt error across all sizes but loses correct
answers on every size. The common-choice metric cannot assess changed
predictions. Peer scores varied with order on one 2B and two 4B prompts
over 512 tokens. These rows were excluded only from the score metric.
There is only one peer order in the 0.8B capture. No speed, export
equivalence or repeatability claim follows from these experiments.
