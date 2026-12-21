# Reselect a deployed decoder stream

MuxRT aa3a9847 on RTX 5060 Ti, SmolLM2-135M-Instruct BF16, capacity 128,
16 prefill rows. The paired control came from AxonMill 2cdac43 with
`decoder-v1 --checkpoint "$CHECKPOINT" --capacity 128 --prefill-rows 16
--stream-turns 16 --text`. Use the updated standalone optimizer from this
checkout in the following commands from this directory.

```bash
"$OPTIMIZER" compete-streams-v1 --muxrt "$HOST" --decoder \
  --base "$PAIR/onnx" --base "$PAIR/pt2" --profile single 1 inherit \
  --screen screen.json --holdout holdout.json --max-session-mib 512 \
  --repeats 7 --output "$DEST"
"$HOST" generate "$DEST" "The capital of France is" 12
```

Replay the recorded measurements without rebuilding.

```bash
"$OPTIMIZER" select-graph-v1 run-0.json --repeat run-1.json \
  --min-speedup 1 --max-session-mib 512 --verify-policy policy.json
```

The original 16-turn control won. Single-turn holdout throughput relative
to the control was 1.010 for the first token and 0.912 for decode. These
fixed-length token measurements compare internal policies only. Separate
native text checks on both inputs and the selected deployment returned
identical continuations for the geography prompt above and an arithmetic
chat prompt with EOS. External release qualification remains separate.
