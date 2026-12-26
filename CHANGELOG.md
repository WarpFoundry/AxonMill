# AxonMill changelog

## Unreleased

- Check original BF16 predictions during native and paired plan selection with `--development-source`. Report losses shared by all candidates.

- Document the additional Qwen3.5-2B export replay and separate decoder guides from experimental workflows.

## 0.1.0

- Add the installable planner and optional graph frontends for Python 3.12.
- Verify paired PT2 and ONNX graphs and emit a single muxrt_blocks_v1 checkpoint for MuxRT 0.2.0.
- Support equal and grouped recurrent heads in BF16 Qwen3.5 text checkpoints.
- Allow the offline planner to reject a fixed graph at the first lost reference answer.
- Track accepted token counts across cache rollback and cursor handoff in experimental verifiers.
