# Qwen3.5 native MTP on RTX 5060 Ti

The SGLang reference uses the MTP layer included in the unchanged BF16
Qwen3.5-0.8B checkpoint. The comparison uses eight entries in source order from
[DeepSpec's GSM8K panel](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/eval_datasets/gsm8k.jsonl), the checkpoint
chat template with thinking disabled, a single request at a time, one warmup
and five measured passes of 64 greedy tokens per prompt. EOS is ignored to keep
the decode budget identical. The rendered IDs are in `gsm8k-panel.jsonl`.

The local SGLang 0.5.10 image contains upstream commit
`1519acf37c23f2189adb93f57ca9cd2db1bebf18`. Its `NEXTN` setting selects the
checkpoint's native MTP head through the EAGLE worker. The same target
directory supplies its 15 MTP tensors. Start the resident official server with
the following arguments, then send the fixed panel. For the autoregressive
reference, omit the four speculative arguments starting at `--speculative-algorithm`.

```sh
python -m sglang.launch_server --model-path /path/to/Qwen3.5-0.8B \
  --host 127.0.0.1 --port 8080 --context-length 2048 --max-running-requests 1 \
  --mem-fraction-static 0.7 --chunked-prefill-size 512 --cuda-graph-max-bs 1 \
  --attention-backend triton --disable-radix-cache --speculative-algorithm NEXTN \
  --speculative-num-steps 2 --speculative-eagle-topk 1 --speculative-num-draft-tokens 3
python sglang.py http://127.0.0.1:8080 gsm8k-panel.jsonl official.jsonl
```

`sglang-mtp-08.jsonl.gz` records the measured CPU wall time, including delivery
of output IDs. Input tokenization, server startup and graph capture precede the
measurements. These 40 waves emitted 2,560 tokens at 257.01 tok/s. SGLang
reported 1,540 accepted draft tokens, 2,070 proposed tokens and 1,035 verification
steps. Its raw acceptance counter also counts matches verified beyond the
final output boundary. The trace retains this counter and SGLang's own
acceptance-length statistic. For RSI, `accepted_tokens` counts the committed
draft prefix, and `verification_tokens` excludes the prefill token. See the
[upstream counter implementation](https://github.com/sgl-project/sglang/blob/1519acf37c23f2189adb93f57ca9cd2db1bebf18/python/sglang/srt/speculative/eagle_info.py).

The optional package entrypoint is `qwen35_mtp:bind`. It loads only the MTP
tensors from the package's own checkpoint and uses the target's existing
embeddings, vocabulary head and selected attention implementation. Each
request owns its target and draft caches. The cooperative worker proposes
`draft_tokens` tokens per round, verifies pending anchor and proposals in one
target forward and advances both caches to the accepted prefix. The initial
adapter supports single-sequence greedy generation. Other tasks and accepted
batch sizes use the package worker's existing path.

From the AxonMill checkout, `python -m evidence.mtp.muxrt --help` describes the
staging and measurement command. Supply an AxonMill text package, rendered
panel, a new measurement directory, the MuxRT executable, worker Python
interpreter and artifact cache. Width 0 selects autoregressive execution. The
runner creates a private package manifest and uses the MuxRT deployment and
startup probe before timing resident requests. Use the same file system for
the package and measurement directory to hard-link unchanged weights.

The first full comparison paired each MTP implementation against the same
MuxRT autoregressive reference. All 40 output sequences matched exactly.
At width 2 the eager MuxRT plugin measured 157.6 tok/s and MuxRT
autoregressive generation measured 71.8 tok/s. SGLang MTP measured 257.0
tok/s. SGLang's own autoregressive server measured 223.7 tok/s and generated
different greedy tokens for one of eight examples across all five repeats.
The compressed traces and `eager-comparison.json` retain both observations.

With a compact GDN verifier and a fixed target CUDA graph of capacity 256,
the same panel measured 183.8 tok/s. Four passes after the first measured
pass ranged from 82% to 86% of SGLang throughput. On fixture `gsm8k/7` the
first different token occurred at offset 15 on each repeat. The remaining
seven prompts matched. The graph is an opt-in package option.

Adding `--capture-draft` records the native MTP proposal chain for each
accepted prefix length. Shared draft KV is restored on request switches.
The compact and snapshot verifiers measured 230.6 and 225.8 tok/s,
respectively, on the full panel. The snapshot verifier reproduced every
output ID, while the compact verifier retained its earlier divergence.
The comparison files and compressed traces preserve all five repeats.

With `--resident-target --capture-draft --gdn-strategy snapshots` the active
hybrid cache stays in the graph. Scheduler switches and eager tails materialize
its committed state. This option measured 233.0 tok/s and reproduced all 40
reference sequences, a 3.2% increase over the snapshot graph with mirrored
caches.
