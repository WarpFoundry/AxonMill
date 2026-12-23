# Installed BF16 graph imports on a single CUDA target

On December 24, 2026 we used an RTX 5060 Ti and built the MuxRT 0.2.0
decoder runtime and builder from a61f45d6. The installed runtime passed
the decoder smoke test. AxonMill 0.1.0 from 66aab7d produced paired
Torch Export and ONNX checkpoints from each original Qwen3.5 model.
All six lowered directories matched the [earlier fingerprints](../../paired-checkpoints/candidate/).
See packages.sha256 for the build artifacts and evaluator.sha256 for
the wheel and source package from 56d580b used to check the captures.

The new MuxRT [capture driver](https://github.com/WarpFoundry/MuxRT/blob/2552a6c4/replays/benchmarks/decoder_panel/capture-graphs.sh)
used the installed gated-blocks plugin without substituting a worker.
The [direct controls](../cuda-shortlist/) were recorded previously
with the same host and worker digests, CUDA configuration, 1024-token
context, one session and greedy decoding. No Hyperflare process was
started for this import comparison.

| Qwen3.5 | PT2 responses | ONNX responses | Differences vs direct | Correct / 384 | Lost across peers | Lost vs source |
|---|---:|---:|---:|---:|---:|---:|
| 0.8B | 768 | 768 | 0 | 109 | 0 | 0 |
| 2B | 768 | 768 | 0 | 131 | 3 | 3 |
| 4B | 768 | 768 | 0 | 185 | 4 | 4 |

Each import ran the frozen development questions in both orders.
All selected IDs and log probabilities matched. Both paths also
reproduced the errors. Only 0.8B met the answer requirement for
further timing. No new performance or release claim follows.

## Verify

With the evaluator wheel installed, run from this directory

```sh
bash evaluate.sh "$MUXRT" "$QUESTIONS" >new.json
test "$?" = 1
cmp new.json report.json
```

Exit 1 is the expected retention failure. Verify the report even
when the exit status matches. Each compressed file holds the paired
build report and the two CUDA captures. To collect new records from
trusted inputs use a new directory per model.

```sh
axonmill hybrid-bundle "$CHECKPOINT" pair --capacity 1024 --paired >build.json
bash "$MUXRT/replays/benchmarks/decoder_panel/capture-graphs.sh" \
    "$HOST" pair build.json "$QUESTIONS" capture.json
```

The evaluator source distribution ran 680 tests with 57 skips and
127 graph builder tests with 3 skips, all without failures. CUDA was
hidden for these two suites. The GPU measurements above ran separately.
