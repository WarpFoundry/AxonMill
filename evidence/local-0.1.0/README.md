# Local package qualification for 0.1.0

Built from 585b6e9 on Linux x86_64 using Python 3.12.16. The wheel was built from the source archive. Verify the files with sha256sum -c SHA256SUMS in the distribution directory. No publication or license grant is implied.

The base wheel loaded all twelve strategy profiles without graph dependencies. The graph environment passed dependency checks. From the unpacked source distribution, unittest discovery used the repository root as the top level.

| Environment | Core passed / skipped | Graph passed / skipped |
|---|---:|---:|
| CUDA, RTX 5060 Ti | 610 / 21 | 124 / 3 |
| GPU hidden | 574 / 57 | 124 / 3 |

Both suites completed without failures. Hardware and optional dependency skips do not certify experimental features. In a separate private prefix, builders.graph.check_runtime verified 32 BF16 values each for PT2 and ONNX in both run and stream modes with MuxRT 0.2.0.

The two hybrid-bundle reports used the b08862a wheel. Its compiler, runtime and builder directories matched the final wheel byte for byte. Both outputs used capacity 1024. Installed MuxRT reproduced all 480 historical token IDs for each checkpoint. The 384-question results including log probabilities matched previous records, with 108 correct for Qwen3.5-0.8B and 185 correct for Qwen3.5-4B. Only the smaller checkpoint was compared to Hyperflare. All 24 timing comparisons passed. Two correct peer answers were lost in this run and three across the full history. Joint qualification remains open.
