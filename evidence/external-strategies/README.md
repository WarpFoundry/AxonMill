# Independent strategy executable smoke check

On 2026-12-21 the installed MuxRT memory host and graph builder imported
two decoder exports with AxonMill 025b21d. The same executable supplied
three callbacks outside both checkouts. The proposer kept the original
seed, the searcher proposed a second plan after the first inspection,
and the selector chose the smallest inspected workspace. This fixture
expects a prefix plan with at least two prefill rows.

The Torch capture used legacy custom operations. The offline upgrade_torch
command replaced those with ATen operations and checked exact equality on
the stored example before import. Both resulting choice receipts match
byte for byte, including the source, weights and trial hashes. Per-session
workspace fell from 4,136,704 to 2,447,104 bytes in the importer. This
check covers publication only. It measures neither peak GPU use nor speed.

Use fresh output paths and matching exports of the same graph.

```sh
policy="$PWD/evidence/external-strategies/policy.py"
for format in onnx pt2
do
  "$OPTIMIZER" decoder-v1 --muxrt "$HOST" --graph "$GRAPHS/decoder.$format" \
    --output "$OUT/$format" --propose-with "$policy" --search-with "$policy" --select-with "$policy"
done
cmp "$OUT/onnx/plan-choice.json" "$OUT/pt2/plan-choice.json"
```

| Artifact | SHA-256 |
| --- | --- |
| axonmill-strategies | 69b35cb6f0418e100e7a973223e9a0ade2adf0f12f9fb0c2793bf5bfa7c7c549 |
| muxrt-memory-linux-x86_64.tar.gz | 36dac4a58b23977ab0b9068b1bf3da9503d83eedf6a9ca0534c321865ed61f19 |
| muxrt-graph-builder-memory-linux-x86_64.tar.gz | 7ea1ad23f1b282574abd0cb10e233d52bebe508d09cf2a09b47704bd8cf6a036 |
| policy.py | e7759f02095b7cc9ba89874f7364502b37cc1b8446d601d71487901037d7bafa |
