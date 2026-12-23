# Classifier rounding across three checkpoints

This is a rejected offline alternative. A CUDA probe captured the existing
FP32 dot product immediately before the classifier wrote BF16 logits.
The worker still selected its usual greedy token and reported its usual
BF16-based log probability. The diagnostic tests whether preferring the
higher accumulator **only among tied maxima** could keep all correct
Hyperflare answers. Exact accumulator ties keep the lower token ID.

The probe checks that every vocabulary entry rounds back to the emitted
BF16 value. It rejects a truncated maximum set. The offline check verifies
the retained values independently, compares both prompt orders, and
requires the observed answers and scores to reproduce the uninstrumented
worker. It never emits a replacement decoding policy.

| Size | BF16 top ties | Changed choices | Native correct | Hypothetical correct | Lost native answers | Peer losses before → after |
|---|---:|---:|---:|---:|---:|---:|
| 0.8B | 30 | 21 | 109 | 106 | 5 | 0 → 3 |
| 2B | 22 | 11 | 131 | 130 | 2 | 3 → 3 |
| 4B | 21 | 10 | 185 | 187 | 1 | 4 → 3 |

The development panel has 384 questions. Peer losses count the union
of the correct answers in the captures loaded by recheck.py. The
comparison includes the two installed 0.8B graph runs, the archived and
rebuilt 2B and 4B peers, and four additional paired 2B captures.
No new Hyperflare timing or accuracy measurements were made here.

On 4B the alternative recovers 4997 and 11095 but loses 10853.
On 2B it recovers 11012 and loses 4832. Questions 7324 and 7152 on
2B and 8920 and 10802 on 4B have strictly lower BF16 scores for the
correct answer. No choice among tied maxima can recover those four
answers while keeping these logits fixed.

## Reproduce

Use MuxRT 079d8d94 and the frozen 384-question panel. From the AxonMill
root with AxonMill on the module path run

```sh
here=evidence/precision-interactions/classifier-rounding
PYTHONPATH=. python3 "$here/recheck.py" "$MUXRT" "$QUESTIONS" | cmp - "$here/report.json"
```

For fresh diagnostics apply probe.patch with patch -p1 in a disposable
MuxRT tree. Build with CUDA 13, cuBLAS and
`MUXRT_HYBRID_ARCH=sm_120 sh extensions/hybrid-cuda/build.sh OUTPUT`.
Use the installed 0efcfcf2 host and the [whole worker capture procedure](../whole-prefill/).
Set MUXRT_RANKED to a fresh absolute path for each capture. Each JSON
line lists the tied maxima in ascending token order as triples of token
ID, BF16 score and FP32 accumulator. The compressed files combine the
capture-worker.sh result under `capture` and those lines under `groups`.
The probe requires the packed tied classifier and is unsuitable for timing.
