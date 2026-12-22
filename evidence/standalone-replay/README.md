# Offline reference replay

RTX 5060 Ti, unchanged BF16 weights, MuxRT c2f47300. Re-exporting the
decoder before the scan change reproduced the archived PT2 digest. All
three runs loaded that same program after the change. The program refers
to a registered operator, so the separate operator digest matters.

Run graph_trial with --verify-source, --preserve-local and --screen-only.
Use MuxRT hyperflare-bf16/aligned-service/bundle/paired/pt2 as the reference,
the ONNX peer capture as --repeat-peer, all 56 entries in bundle/history.sha256
in file order and aligned-service/aligned as the candidate. Use the original
panel and graphs/reloaded.json without changing the answer key.

|Torch and CUDA|Transformers installed|Changed source choices out of 384|
|---|---|---:|
|2.14.0 cu130|5.25.1|0|
|2.14.0 cu130|absent|0|
|2.8.0 cu128|5.5.4|25|

The two current environments give identical reports apart from installed
package metadata. Legacy replay remains ineligible. These observations
do not isolate individual framework or driver changes. No candidate passed
the full retention check. This is independent of online service timing.

In the environment without Transformers, tests/check_frozen_decoder.py
also reproduced the frozen prompts, choices and all six PT2 and ONNX
deployment input digests. The scan tests compare with token-by-token
updates on multiple batches, heads, block boundaries and extreme decays.
