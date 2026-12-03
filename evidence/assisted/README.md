# Autoregressive draft assistance across two pretrained checkpoints

The target is SmolLM2-1.7B-Instruct and the assistant is SmolLM2-135M-Instruct. Both checkpoints are BF16. Their tokenizer JSON files have SHA-256 `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`. At binding the MuxRT plugin independently checks token IDs and model output vocabulary sizes. The target validates the small model's proposals. Cancellation and rollback are private to the request. Both models fit within one worker's 6,400 MiB grant for the tested 1,024-token context.

Use the [shared benchmark runner](../lookup/benchmark.py) with `--assistant` set to the local 135M checkpoint. The official arm calls Hugging Face `generate(assistant_model=...)`. Set four draft tokens, constant scheduling and a zero assistant-confidence threshold in both arms. Each runtime warms the same 16 prompts and measures three passes with 64 generated tokens, at batch one. Run each library version in a separate interpreter and compare whole arms within each version. Local checkpoint files, prompts and GPU are shared. The 5.15.0 upstream assistant encountered an empty model input during warmup and produced no timing result. Its candidate generator crops a fixed suffix on rollback; the 5.5.4 and 5.24.1 reference releases use the committed sequence length.

To install this pair with ordinary and assisted chat profiles, run the following from AxonMill.

```sh
python evidence/lookup/package.py "$TARGET" "$PACKAGE" \
  --assistant "$DRAFT" --muxrt-root "$MUXRT" --width 4 --context 1024 --grant 6400 --assistant-graph-capacity 1024
```

The normal service smoke used conversation history, the target's own chat template and EOS. Both deployed profiles returned the same token sequence and the speculative reply reported actual verifier work. [Service receipt](chat.json)


## Matched measurements

Each rate is all returned tokens divided by total measured request time in tok/s. Each version and arm generated 3,072 tokens in 48 requests. The graph arm replays a one-token draft step and keeps an independent KV cursor for each request. Rejected proposals roll back the cursor before the next round. Both weights and target verification remain BF16.

| Transformers release | Official assisted | MuxRT eager assisted | MuxRT graph assisted | Official ordinary | MuxRT ordinary | Graph vs official assisted, identical complete outputs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5.24.1 | 79.38 | 74.16 | 106.34 | 95.17 | 94.03 | 48/48 |
| 5.5.4 | 82.15 | 75.78 | 105.48 | — | — | 48/48 |

For 5.24.1 the graph arm improved throughput by 34.0% over the same version's independent assisted implementation and 13.1% over MuxRT ordinary decoding. The paired prompt bootstrap interval for the first ratio was 1.322–1.356. For 5.5.4 the gain over upstream assisted was 28.4% (interval 1.266–1.301). Each graph arm matched every official assisted output on all three passes. Both ordinary arms on 5.24.1 matched official assisted in 33/48 requests. MuxRT's graph-assisted and ordinary chat profiles also produced the same completed reply and EOS on a separate multi-turn request. [5.24.1 paired results](5.24.1/comparison.json) · [5.5.4 paired results](5.5.4/comparison.json) · [Deployed graph chat](chat-graph.json) · [Answer spot checks](../answer-checks/assisted-1.7b.json)
