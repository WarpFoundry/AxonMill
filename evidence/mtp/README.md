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
