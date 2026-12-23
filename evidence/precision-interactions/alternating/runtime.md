# Optional GPU adapter checks on 24 December 2026

The offline graph compiler and the experimental GPU adapters run in
AxonMill. These tests add no dependencies to MuxRT. We used the same
RTX 5060 Ti 16 GiB and two isolated Python 3.12 environments.

| Transformers | fla-core | Scope | Result |
|---|---|---|---|
| 5.25.1 | 0.6.2 | tests | 701 run, 7 skipped, no failures |
| 5.25.1 | 0.6.2 | builders/graph | 127 run, 3 skipped, no failures |
| 5.5.4 | 0.5.2 | Three adapter suites | 7 run, no skips or failures |

Run `python -m unittest discover -s tests -t .` and
`python -m unittest discover -s builders/graph -t .` in the current
environment. For the historical worker use flash-linear-attention 0.5.2,
fla-core 0.5.2 and Transformers 5.5.4. Run
`python -m unittest tests.test_fixed_gdn_graph tests.test_request_memory tests.test_fp8_gated_input`.
The historical environment is separate from the graph extra.

The former two-dimensional recurrent launch updated only one lane with
fla-core 0.6.2. The adapter now uses that version's flat grid and retains
the two-dimensional grid on 0.5.2. Unknown launch interfaces are rejected.
The request test checks BF16 and FP32 state and verifies the inactive
request after each replay. The legacy fixed graph requires per-layer
hooks. Transformers 5.25.1 lacks those hooks, so its test checks rejection
without changing the layer. Actual fixed graph execution and equality
against eager outputs and both state buffers were tested on 5.5.4.

The gate encoder now obtains the normalized activation from the supplied
module before encoding. This preserves the reference FP8 codes and zeros
the unused rows. It requires an intermediate activation buffer. We did
not measure the performance cost of that change.
