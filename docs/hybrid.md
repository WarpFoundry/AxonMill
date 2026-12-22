# Gated hybrid export

The optional frontend targets a tied-embedding BF16 text decoder with
alternating full attention and gated delta blocks. Its source adapter
currently reads the Qwen3.5 language layout. It preserves FP32 recurrence
parameters directly from SafeTensors. Use trusted local graphs only.

```sh
python3 -m axonmill.compilers.hybrid_export "$CHECKPOINT" graphs --capacity 1024
for kind in pt2 onnx; do
  python3 -m axonmill.compilers.hybrid_plan "graphs/decoder.$kind" "$CHECKPOINT/tokenizer.json" "$kind"
done
```

The export contains two independent graph representations. Torch Export
uses registered custom operations. ONNX uses opset 24 and
org.axonmill.decoder version 1 for UnitRMS, GatedGQA and DeltaFilter.
The external initializers point into graphs/model.safetensors.
Deployment consumes just one graph, its tensors and a tokenizer.
No source checkpoint or model implementation is consulted during lowering.
The ONNX reader validates each external location, extent and type.
The compiler consumes all nodes and validates the projection, residual,
normalization and feed-forward edges before producing muxrt_blocks_v1.
The native runtime validates the resulting parameter types and shapes.

This is a bounded graph dialect. Generic unmodified exports with different
operator boundaries need their own rewrite rules. Use `python3 -m unittest
discover -s tests -p test_hybrid_plan.py` for CPU validation.

Token length is dynamic from 1 through the requested capacity for exports
with capacity greater than one. The ONNX sequence axis is named tokens
and the model metadata contains axonmill.max_tokens. Both importers
validate the sequence axis and bound. Execute a prompt at its original
length. Padding to capacity can change reduction order and predictions.
