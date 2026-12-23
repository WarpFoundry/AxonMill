# AxonMill 0.1.0 local qualification

2026-12-23 · Linux x86_64 · NVIDIA RTX 5060 Ti · MuxRT 0.2.0

The wheel and source distribution were built from 1cb8631. Run
`sha256sum -c SHA256SUMS` in the distribution directory. The CLI was
checked without graph dependencies. On the offline build host, Python
3.12 with the graph extra exported the BF16 text portions of Qwen3.5-0.8B
and Qwen3.5-4B at capacity 1024. See the two export manifests.
Compared with the preceding build, the PT2 file digests changed, while
the ONNX and prepared checkpoint digests matched. The native builder
fixture matched all 32 values for both inputs in run and stream modes.

The installed MuxRT archives identified here passed the local 0.8B comparison
against Hyperflare 0.7.8 with matched BF16 settings and its persistent
scheduler cost cache disabled. Three earlier runs had peer score drift.
MuxRT retained all 109 required answers on a 384-question panel also used
to screen plans. This does not measure accuracy on unseen questions.
4B scored 185/384 in a local regression check. It has no matched Hyperflare
result. See MuxRT replays/evidence/graph-checkpoint/hyperflare-bf16/fused-release
for the raw comparisons and recheck script.

## Test environments

The source suites passed in the minimal environment and with graph plus
gpu-tests dependencies. The latter passed 614 core and 124 builder tests
with 21 and 3 skips respectively. See test-results.txt for counts.
An additional environment inheriting vLLM libraries with FlashInfer and
FLA 0.6.2 failed three experimental tests involving a missing B12x cache
entry, a missing convolution update attribute and incorrect recurrent
state replay. These integrations are outside the supported graph extra.
Use an isolated build environment with the declared dependencies.
