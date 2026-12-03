# Autoregressive draft assistance across two pretrained checkpoints

The target is SmolLM2-1.7B-Instruct and the assistant is SmolLM2-135M-Instruct. Both checkpoints are BF16. Their tokenizer JSON files have SHA-256 `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`. At binding the MuxRT plugin independently checks token IDs and model output vocabulary sizes. The target validates the small model's proposals. Cancellation and rollback are private to the request. Both models fit within one worker's 6,400 MiB grant for the tested 1,024-token context.

Use the [shared benchmark runner](../lookup/benchmark.py) with `--assistant` set to the local 135M checkpoint. The official arm calls Hugging Face `generate(assistant_model=...)`. Set four draft tokens, constant scheduling and a zero assistant-confidence threshold in both arms. Each runtime warms the same 16 prompts and measures three passes with 64 generated tokens, at batch one. Run each library version in a separate interpreter and compare whole arms within each version. Local checkpoint files, prompts and GPU are shared. The 5.15.0 upstream assistant encountered an empty model input during warmup and produced no timing result. Its candidate generator crops a fixed suffix on rollback; the 5.5.4 and 5.24.1 reference releases use the committed sequence length.

To install this pair with ordinary and assisted chat profiles, run the following from AxonMill.

```sh
python evidence/lookup/package.py "$TARGET" "$PACKAGE" \
  --assistant "$DRAFT" --muxrt-root "$MUXRT" --width 4 --context 1024 --grant 6400
```

The normal service smoke used conversation history, the target's own chat template and EOS. Both deployed profiles returned the same token sequence and the speculative reply reported actual verifier work. [Service receipt](chat.json)
