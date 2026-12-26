# Offline graph preparation

Start with the [single-checkpoint workflow](getting-started.md). When diagnosing a mismatch, keep both imports and compare their plans before measuring runtime speed. See [how the selection screen checks original answers](benchmarks.md).

```mermaid
flowchart LR
    W[Trusted checkpoint] --> T[Torch Export]
    W --> O[ONNX]
    T --> V[Check plans and tensors]
    O --> V
    V --> C[Verified checkpoint]
    C --> M[MuxRT on device]
```

The [hybrid workflow](hybrid.md) checks two graph representations of the
same text model. The build report identifies its inputs. The device needs
the resulting checkpoint and the native runtime only.

## Extending the planner

Use the [operator registry](strategies.md#one-registry-for-torch-and-onnx)
to describe custom operations shared by both importers. Keep the semantics
of an operation separate from candidate implementations. Use
[strategies](strategies.md) for alternative plans and
[replay](prefix-plan.md) to measure candidates against a fixed input.
A successful graph import alone says nothing about device speed.

[Runtime scheduling and session memory](https://github.com/WarpFoundry/MuxRT/blob/main/docs/architecture.md)
belong to MuxRT. Keep live request state out of exported artifacts.
