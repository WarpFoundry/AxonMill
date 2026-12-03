# Native MTP on Qwen3.5-4B

This experiment compares the checkpoint's native one-layer MTP head on a
16 GiB RTX 5060 Ti. A resident SGLang 0.5.10 server and the MuxRT package
read the same two BF16 checkpoint shards. The supplementary INT8 package
represents the draft vocabulary matrix with one scale per row. All 248,320
draft rows and the full BF16 target vocabulary remain present.

## Independent 16-prompt comparison

We kept the pilot's package settings and tested the next four eligible
questions per source, 16 distinct prompts and five fully warmed passes.
The 80 waves per role each emitted 64 measured tokens, 5,120 in total.
One CMRC question reused a source passage from the pilot with a different
question. The table reports exact matches across the 16 distinct prompts.

| Decoder | Output tok/s | vs SGLang MTP, 64 tokens | vs SGLang MTP, through EOS | vs own AR, 64 tokens | vs own AR, through EOS |
| --- | ---: | ---: | ---: | ---: | ---: |
| SGLang BF16 native MTP | 70.68 | 16/16 | 16/16 | 9/16 | 11/16 |
| MuxRT BF16 MTP | 70.87 | 9/16 | 10/16 | 6/16 | 7/16 |
| MuxRT MTP, INT8 draft vocabulary | 76.26 | 9/16 | 10/16 | 6/16 | 7/16 |

The MuxRT and SGLang AR baselines produced 39.89 and 44.90 tok/s. MuxRT MTP
with an INT8 draft ran 1.91× its own AR speed. The native SGLang MTP result
was 1.57× SGLang AR. [All five timed traces and pairwise matches](confirmation/pairwise.json).

The full BF16 deployment was 0.27% faster than SGLang on this panel and
the INT8-draft deployment was 7.89% faster. The one-sided 95% lower bounds
on the paired median speed ratios were 1.0015 and 1.0764 respectively.
The narrow BF16 difference is specific to this device and measurement.
MuxRT's two speculative profiles produced identical 64-token outputs on
15 of 16 prompts. Their output fidelity against AR fell short of SGLang's
on this panel, even with a completely BF16 target and draft.

For the EOS comparison each sequence ends at its own first chat end
(`248046`) or end-of-text (`248044`), including the token. A sequence
without either token retains its 64-token cap. Two distinct prompts emitted
an EOS within this cap in SGLang MTP. Speed always uses the full timed
64-token response. The original task's answer accuracy is a separate metric and was not measured.

The INT8 representation keeps every row of the 248,320 × 2,560 draft vocabulary
matrix and adds 609 MiB to the model's GPU resident allowance. On identical
random hidden vectors, the complete vocabulary projection plus argmax took
3.092 ms in BF16 and 1.509 ms with INT8 codes. The measured kernel speedup was
2.05×. Both methods chose the same token for 29 of 32 random vectors.
[Kernel timings](draft-vocabulary-kernel.json).

## Eight-prompt pilot

Each service warmed all eight prompts before its eight measured passes. The
measurement covers the resident client request through delivery of the last
token, with one request in flight, greedy generation and exactly 64 output
tokens. The two MuxRT speculative profiles use two proposals per verification
round and the snapshot GDN verifier. SGLang uses the same proposal width.

| Engine and mode | Output tok/s | Exact vs SGLang MTP | Exact vs SGLang AR | Exact vs MuxRT AR |
| --- | ---: | ---: | ---: | ---: |
| SGLang AR | 44.93 | 40/64 | 64/64 | 40/64 |
| SGLang native MTP | 72.22 | 64/64 | 40/64 | 48/64 |
| MuxRT AR | 39.92 | 48/64 | 40/64 | 64/64 |
| MuxRT BF16 MTP | 75.34 | 56/64 | 40/64 | 56/64 |
| MuxRT MTP, INT8 draft vocabulary | 79.88 | 56/64 | 48/64 | 48/64 |

MuxRT measured 4.3% faster with the BF16 drafter and 10.6% faster with
the INT8 draft projection than native SGLang MTP. The one-sided 95% lower
bounds on the paired median speed ratios were 1.040 and 1.103. Both
profiles diverged from the SGLang MTP transcript on one of eight distinct
prompts, repeated eight times. On that Chinese dialogue prompt, SGLang's
own MTP and AR departed at token 17. MuxRT with the INT8 draft matched the
SGLang AR transcript throughout that prompt. All Python and Chinese reading
prompts matched across all five roles. Repeated deterministic trials measure
timing variation. They add no new input coverage.

The package forward uses fixed target and draft graphs of capacity 256,
keeps the active request's attention and recurrent states resident, and
pads the final verification block. The BF16 arm uses packed projections,
a framework RMS reduction with a fused affine operation, up to eight rounds
and a 64 ms soft scheduling budget. The INT8 arm uses packed projections,
stock RMS operations, up to four rounds and a 32 ms soft budget. The
unaltered AR profiles serve as independent engine-specific references.
No layers were removed. See the [pairwise traces](pilot/pairwise.json) and
the [BF16](pilot/bf16-report.json) and [INT8](pilot/int8-report.json) paired
reports for every comparison.

A two-pass control kept the INT8 arm and its scheduling parameters, disabling
packed input and MLP projections. It measured 77.28 tok/s and matched
10 of 16 SGLang MTP outputs. The packed arm matched 14 of the corresponding
16 outputs. The ordinary BF16 graph without packing or affine RMS reached
70.23 tok/s in that control. See [the control measurements](pilot/packing-control.json).

## Local deployment

The assembled release is `Qwen3.5-4B-MTP-edge`. Its default profile uses
ordinary autoregressive generation. Deployment entries may select
`"profile": "mtp-bf16"` or `"profile": "mtp-draft-int8"` to opt into the
measured speed and fidelity trade-off. Both profiles use the original
checkpoint shards. The default and BF16 profiles require a 14,592 MiB
fixed GPU grant on this host, and the INT8 draft profile requires 15,201 MiB.

We loaded all three profiles separately through the MuxRT service. The
ordinary chat API returned the same seven output IDs, including EOS, on
a short Chinese question. The default loaded with no speculative decoder.
Both named profiles reported their verifier ready. The [stage-specific
receipts](installed-chat.json) retain the release manifest digest, memory
receipts and exact chat output.

To assemble the identical three-profile format from measured local staging
directories, run `python -m evidence.mtp.assemble MODEL BASE BF16 INT8 OUTPUT`
from AxonMill. The assembler hard-links shared weights and rejects conflicting
payloads. To exercise the assembled release on the installed worker, run
`python -m evidence.mtp.chat_smoke --help`.

## Reproduction

Use the [parent runner](../muxrt.py) with the checkpoint's stock AxonMill
MuxRT package. The BF16 and INT8 benchmark commands respectively take these options.

```sh
--width 2 --graph-capacity 256 --resident-target --capture-draft \
--gdn-strategy snapshots --pack-mlp --pack-parallel --pad-tail \
--rounds-per-step 8 --slice-ms 64 --norm affine --tokens 64 --warm-panel
```

```sh
--width 2 --graph-capacity 256 --resident-target --capture-draft \
--gdn-strategy snapshots --pack-mlp --pack-parallel --pad-tail \
--rounds-per-step 4 --slice-ms 32 --draft-int8 PATH --tokens 64 --warm-panel
```

The draft preparation command uses the indexed checkpoint tensor
`model.language_model.embed_tokens.weight`. The private package staging
directory contains the INT8 codes, scales and local compiled SM120 kernel.
The BF16 source shards have SHA-256 digests
`26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61` and
`cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188`.

Follow the [SGLang launch arguments](../README.md) with the Qwen3.5-4B
checkpoint and `--mem-fraction-static 0.81`. Use `--warm-panel` in both
clients. The 4B tokenizer produced exactly the existing [pilot input token
IDs](../holdout-panel.jsonl) from the frozen messages. The independently
frozen [confirmation messages](confirmation-messages.jsonl) select the next
four eligible items per source. Their [4B rendered IDs](confirmation-panel.jsonl)
exclude target answers.
