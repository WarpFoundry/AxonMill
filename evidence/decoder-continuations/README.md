# Independent greedy continuation checks

SmolLM2-135M-Instruct, BF16 on one RTX 5060 Ti, driver 595.112.07.
MuxRT 6c19f761 provided the native decoder archives with build version
`proof`. AxonMill 73f61dd built the offline tools and optimizer.

The [text checks](checks.json) request 8, 4 and 1 predictions including the
first ID. The [encoded inputs](prompts.json) are independent of the timed
panel and contain no expected answers. For each candidate, the original
plan supplies the expected IDs in an untimed stream on the same import.
Changing the original outputs across imports invalidates the comparison.

## Recompute without a GPU

From the AxonMill checkout use a new temporary path for the optimizer.
The packaged selector reads both raw reports, checks the ordered prompt
hashes and lengths, recomputes the policy, and compares its exact bytes.
The script checks the selected artifact against the bundle receipt.

```sh
set -eu
root=evidence/decoder-continuations
work=$(mktemp -d)
trap 'rm -r -- "$work"' EXIT
python3 -B axonmill/compilers/build_optimizer.py "$work/optimizer" --decoder-only
for run in external builtin; do
    "$root/verify.sh" "$work/optimizer" "$root/$run"
done
```

## Collect on a GPU

Set DIST to the directory of trusted native decoder archives and checksums,
VERSION to their version, CHECKPOINT to the local checkpoint, OPTIMIZER to
the optimizer built above and OUT to a new private directory. Use absolute
paths. The external run exercises a standalone proposer that changes the
storage policy. The builtin run uses the default search.

```sh
set -eu
root=$PWD/evidence/decoder-continuations
mkdir "$OUT"
for kind in runtime builder; do
    archive=muxrt-decoder-$kind-$VERSION-linux-x86_64.tar.gz
    (cd "$DIST" && sha256sum -c "$archive.sha256")
    tar -xzf "$DIST/$archive" -C "$OUT"
done
prefix=$OUT/muxrt-$VERSION-linux-x86_64
builders/tools/install.sh "$prefix"
"$OPTIMIZER" decoder-v1 --muxrt "$prefix/bin/muxrt" --checkpoint "$CHECKPOINT" \
    --capacity 640 --auto-tune --max-session-mib 512 --check-texts "$root/checks.json" \
    --propose-with "$root/propose.sh" --audit-weights --bundle-runtime \
    --save-trials "$OUT/external-trials" --output "$OUT/external"
builders/tools/smoke-decoder-bundle.sh "$OUT/external"
builders/tools/build-decoder-bundle.sh "$VERSION" "$DIST" "$OPTIMIZER" "$CHECKPOINT" \
    "$OUT/builtin" --auto-tune 512 --check-texts "$root/checks.json" --save-trials "$OUT/builtin-trials"
```

For the external run the candidate matched the original outputs, but
first-token latency regressed and the original was retained. Restoring
the winner with `restore-decoder-v1` produced matching worker, weight and
manifest bytes for both ONNX and Torch Export. Cold and warm native text
generation agreed with only the bundle's bin directory on PATH.

The synthetic rejection test in `tests/test_select_regions.py` perturbs
only the last prediction on one import while keeping the timing results
unchanged. This disqualifies a faster candidate. The records here contain
unmodified outputs. These checks establish preservation of the original
predictions on these prompts only. They supply no external accuracy or
performance qualification.

## Verify installed outputs

For a matching **trusted** local bundle and report directory, compare the
actual partial and final replies with the original plan on both imports.
For example, use the unmodified bundle
that corresponds to the recorded receipt.

```sh
root=evidence/decoder-continuations
"$root/replay-runtime.sh" "$root/external" "$OUT/external"
```

The script checks the receipt and sends requests to a single native
process with no offline tools on its search path. It requires sha256sum, jq, gzip
and Bash on the validation machine. A new measurement may select a
different plan and hence require its own report directory.

## Built-in selection

The saved run is a fresh measurement after discarding an earlier trial
that overlapped with another GPU check. Both imports measured 17 plans
including the original. All 17 reproduced the independent continuations.
The screening winner, blocked_graph, achieved a 1.1833 decode speedup
on holdout but only a 0.9957 first-token ratio against the original.
Both phases must reach 1.0, so the optimizer kept the original.

As a negative control, changing just the eighth ID of the screening
winner in a private copy of run-1 excluded that plan with a check_tokens
failure. The other import and all timing data were unchanged. Changing
a control output instead invalidates the entire comparison.
