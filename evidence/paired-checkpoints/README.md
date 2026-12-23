# Paired checkpoint verification

## Native shape limits

On 24 December 2026 we rebuilt the three BF16 models at capacity 1024
with the same environment and paired command as the activation check
below. The compiler now rejects unsupported native dimensions and
fractional rotary spans before deployment. The [manifests](geometry/)
record the original exports and both sets of checkpoint hashes. The
ONNX digests and all lowered files matched the activation check. The
Torch Export archive digest can change between serializations.

For each model we ran the MuxRT a61f45d6 runtime on one RTX 5060 Ti
using the raw checkpoint and each of the two lowered directories.
We used `replays/benchmarks/decoder_panel/trace.sh` and the 30 requests
in `replays/evidence/graph-checkpoint/hyperflare-baseline/samples.json`.
All three traces matched byte for byte within each model, covering
480 greedy tokens and their log probabilities per path. We kept one
compressed trace per model. Run `bash recheck.sh` to compare each trace
to the three recorded digests and check the file manifests. These
checks measure import consistency only. They do not retest Hyperflare
or establish answer retention.

## Activation declarations

On 24 December 2026 we used Torch 2.14.0+cu130, Transformers 5.25.1 and
ONNX 1.24.0 to export the three original BF16 checkpoints at capacity
1024. We ran `python -m axonmill.compilers.hybrid_bundle SOURCE OUTPUT --paired`
in a 14 GiB scope with swap disabled for the export process. The new ONNX
graphs record intermediate tensor types and shapes. All 18 lowered files
matched the previous digests when hashed on disk. Run `bash recheck.sh`
to compare the recorded [0.8B](activations/0.8.json), [2B](activations/2.json)
and [4B](activations/4.json) results with the archived manifests.

We also rebuilt the seven-layer synthetic decoder with
`tests/check_frozen_decoder.py`. Its 105 ONNX operators produced 104
intermediate BF16 declarations and one declared output. Both checkpoints
and the prompts and answers matched the [frozen inputs](activations/inputs.sha256).
We used MuxRT 47be4d4e's verify-topology.sh and SDK example with the
installed a61f45d6 runtime on an RTX 5060 Ti. All [88 positions](activations/comparison.json)
matched the source in full-prefix and incremental execution. These checks
do not establish language accuracy or numerical equivalence inside fused
operators.

## Installed compiler and runtime

The [ed26c93 wheel](ed26c93/SHA256SUMS) produced the same six native
files per size as the earlier builds. We hashed the files on disk after
each paired export and checked the [0.8B](ed26c93/0.8.json),
[2B](ed26c93/2.json) and [4B](ed26c93/4.json) reports with
`bash recheck.sh`. The runtime test used the d27ac834 MuxRT archives.
See [native replay](https://github.com/WarpFoundry/MuxRT/tree/main/replays/evidence/graph-checkpoint/import-replay)
for per-response checks across all three input paths. The runtime
comparison measures output equivalence and includes no export timing.

## Independent imports

Each Qwen3.5 size produced identical native files from separate Torch
Export and ONNX imports. All six sets of file digests match the previously
recorded checkpoints. Export archives can have different hashes between
builds. The comparison uses the lowered configuration, weight file and
tokenizer.

| Size | Independent imports | Previous checkpoint |
|---|---|---|
| 0.8B | [Digests](0.8.sha256) | [Manifest](../qualified-0.1.0/report-08.json) |
| 2B | [Digests](2.sha256) | [Manifest](../qwen35-2b/manifest.json) |
| 4B | [Digests](4.sha256) | [Manifest](../qualified-0.1.0/report-4.json) |

The [two local wheels](wheels.sha256) used Python 3.12.16, Torch 2.14.0,
Transformers 5.25.1, ONNX 1.24.0 and SafeTensors 0.8.0 on Linux x86-64.
The first wheel used revision 69891ec. Run in a separate new directory
for each trusted original checkpoint.

```sh
axonmill hybrid-export "$CHECKPOINT" graphs --capacity 1024
for kind in pt2 onnx; do
    axonmill hybrid-plan "graphs/decoder.$kind" "$CHECKPOINT/tokenizer.json" "$kind"
done
sha256sum graphs/decoder.* {pt2,onnx}/*
```

The second wheel used the [paired build](../../docs/hybrid.md#one-deployable-checkpoint)
at 06ace9b on 0.8B. Its [output](installed.json) matched the independent
build on both exported graph hashes and all six lowered files. The 2B and
4B rows above cover the separate commands only.

Run `bash recheck.sh` here with jq to compare the stored manifests. These
checks concern checkpoint contents. They do not establish runtime speed
or answer retention against another engine.

## Wheel built from the source distribution

The [candidate package](candidate/SHA256SUMS) from 5cad2c2 was checked
with a clean standalone install and a separate graph environment on
Linux x86-64. With CUDA hidden, the source distribution test suite ran
646 cases with 57 skipped. The graph builder suite ran 127 cases with
three skipped. Both suites reported zero failures. All six native files
per size matched the independent builds after running the installed wheel
once for [0.8B](candidate/0.8.json), [2B](candidate/2.json) and
[4B](candidate/4.json). Use an empty destination per size.

```sh
axonmill hybrid-bundle "$CHECKPOINT" "$OUTPUT" --capacity 1024 --paired
(cd "$OUTPUT" && sha256sum {pt2,onnx}/{config.json,model.safetensors,tokenizer.json}) |
  cmp - <(grep -v ' graphs/' "$SIZE.sha256")
```

The native files were hashed on disk before the temporary checkpoints
were removed. Torch Export archive hashes can change between invocations.
Matching file contents establishes packaging parity only. See MuxRT's
separate results for runtime latency, memory and accuracy.
