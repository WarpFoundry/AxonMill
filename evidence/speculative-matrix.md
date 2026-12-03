# Speculative decoding on an RTX 5060 Ti

The measurements below use resident MuxRT model workers reached through the service socket. Each reference runs independently on the same 16 GiB GPU. Throughput is returned output tokens divided by elapsed request time, including prompt prefill, verification, scheduling and final delivery. Model loading and warmup occur before timing. The runs use batch one, greedy decoding and one in-flight request. Each model uses its own tokenizer and chat template. A faster configuration can still change a sequence. The agreement column counts distinct prompts whose complete returned tokens match the indicated reference in every repeat.

## Learned decoders

| Target and workload | Method and MuxRT target/draft precision | Upstream reference | Reference tok/s | MuxRT tok/s | Complete agreement |
| --- | --- | --- | ---: | ---: | ---: |
| Qwen3.5-0.8B, GSM8K, 8 × 16 | MTP, BF16 target and INT8 draft vocabulary | SGLang 0.5.10 NEXTN | 266.52 | 290.12 | 8/8 |
| Qwen3.5-0.8B, mixed, 8 × 5 | Same MTP package variant | SGLang 0.5.10 NEXTN | 210.09 | 275.02 | 4/8 |
| Qwen3.5-4B, mixed, 16 × 5 | MTP, full BF16 | SGLang 0.5.10 NEXTN | 70.68 | 70.87 | 9/16 |
| Qwen3.5-4B, mixed, 16 × 5 | MTP, BF16 target and INT8 draft vocabulary | SGLang 0.5.10 NEXTN | 70.68 | 76.26 | 9/16 |
| Qwen3-4B, four-source panel, 14 × 5 | DSpark, BF16 target and draft | DeepSpec evaluator | 150.30 | 155.99 | 14/14 |
| Qwen3-8B-FP8, same 14 × 5 | DSpark, FP8 target and BF16 draft in both engines | DeepSpec evaluator | 82.38 | 94.06 | 14/14 |
| Qwen3-4B, mixed, 16 × 3 | EAGLE3, three proposals, full BF16 | SGLang 0.5.10 EAGLE3, clean rerun | 59.45 | 57.73 | 10/16 |
| Qwen3-4B, same mixed 16 × 3 | EAGLE3, BF16 target and W8A8 draft | SGLang 0.5.10 EAGLE3, clean rerun | 59.45 | 60.69 | 10/16 |
| Qwen3-4B, four-source panel, 14 × 5 | First-generation DFlash, BF16 | z-lab Transformers reference | 134.85 | 135.08 | 14/14 |
| Qwen3-4B, mixed, 16 × 5 | First-generation DFlash, BF16 grouped target | z-lab Transformers reference | 80.20 | 79.41 | 12/16 |
| Qwen3-4B, same mixed 16 × 5 | First-generation DFlash, BF16 unpacked target with affine normalization | z-lab Transformers reference | 80.20 | 80.39 | 16/16 |
| Qwen3-4B, same mixed 16 × 5 | Grouped DFlash profile | SGLang 0.5.23 DFLASH | 91.56 | 79.41 | 8/16 |
| Qwen3-4B, same mixed 16 × 5 | DFlash, fastest tested dense serving profile (`residual`) | SGLang 0.5.23 DFLASH | 91.56 | 85.54 | 11/16 |
| Qwen3.5-4B, mixed, 16 × 5 | First-generation DFlash, BF16 hybrid verifier graph | SGLang 0.5.23 DFLASH | 86.59 | 80.04 | 10/16 |
| Qwen3.5-4B, same mixed 16 × 5 | DFlash, BF16 hybrid graph and packed target/draft projections | SGLang 0.5.23 DFLASH | 86.59 | 81.90 | 10/16 |
| SmolLM2-1.7B-Instruct, mixed, 16 × 3 | Autoregressive assistance, BF16 135M draft with CUDA graph | Transformers 5.24.1 assisted generation | 79.38 | 106.34 | 16/16 |
| Same BF16 target and draft, mixed, 16 × 3 | Same graph policy in a different library environment | Transformers 5.5.4 assisted generation | 82.15 | 105.48 | 16/16 |

Each panel above has a 64-token output cap. The DSpark protocol honors EOS. The MTP and DFlash trials use a fixed 64-token budget. Counts such as 14 × 5 mean 14 prompts evaluated in five passes. The 0.8B mixed MTP reference's first pass was slower; the paired median advantage was 11.09%. On the fully warmed 0.8B GSM8K panel the BF16-only MuxRT profile ran at 265.46 tok/s. The 4B MTP INT8 head retains every vocabulary row and uses a separate matrix for proposals. Independent ordinary decoding on that panel reached 39.89 tok/s in MuxRT and 44.90 in SGLang. On 8B DSpark the independent FP8 ordinary baseline reached 25.08 tok/s. MuxRT and DeepSpec each reproduced ordinary greedy token sequences on 9/14 distinct prompts. Excluding the first timed 8B panel pass, MuxRT reached 105.96 tok/s and DeepSpec 95.92. [0.8B MTP protocols and traces](mtp/README.md) · [4B MTP](mtp/qwen35-4b/README.md) · [DFlash author loop](dflash/README.md) · [DFlash mixed-panel traces](dflash/transformers-mixed16/comparison.json) · [SGLang DFlash protocol](dflash/sglang-0.5.23/README.md)

The 4B and 8B DSpark evidence is checked into MuxRT under `tests/evidence/dspark-qwen3-4b` and `tests/evidence/dspark-qwen3-8b-fp8`. Each directory contains the independent reference, ordinary and service traces. The 8B operator shares the same quantized input between independent projections and caches immutable FP8 scales. Its target weights, projection dimensions and activation quantization rule follow the reference. The 8B comparison uses Qwen's FP8 release; the DeepSpec paper used a BF16 target.

On the three EAGLE3 confirmation passes, the INT8-draft MuxRT/stock throughput ratios were 1.0207, 1.0217 and 1.0202. On the 15 items excluded from the earlier EAGLE3 tuning set, MuxRT measured 61.50 tok/s vs 60.32. The BF16 and INT8 MuxRT drafts produced identical service tokens in all 48 confirmation requests and 40 pilot requests. Mixed-panel MuxRT and SGLang agreed on 10/16 full sequences and 11/16 through the first stop. The test applies to a three-proposal greedy chain. [EAGLE3 protocols, ablations and clean reference](eagle3/README.md)

On the independent 32-prompt mixed panel, 8B DSpark honored EOS with a 256-token cap. MuxRT delivered 59.62 tok/s, DeepSpec 54.80. Both returned the same 8,996 tokens in 64 requests (32/32 unique prompts, two passes). The paired throughput ratio was 1.088 (95% prompt bootstrap interval 1.079–1.094). This broader workload includes requests that stop early. Detailed output and wall times are in the MuxRT 8B evidence directory under `long/`. [Independent answer check](answer-checks/dspark-8b-long.json)

The independent 135M assistant uses its own KV state and four proposals per round. On Transformers 5.24.1 the unoptimized MuxRT draft took 74.16 tok/s. Replaying the small model in a CUDA graph raised throughput to 106.34, 13.1% above MuxRT ordinary decoding (94.03). Both speculative engines matched all 48 requests; each ordinary arm reproduced 33/48 speculative outputs. [Both library releases, raw timings and chat](assisted/README.md)

## Prompt lookup

The checkpoint supplies the target. The proposer indexes the current request's prompt and committed tokens. On the short panel the MuxRT/Transformers rates in tok/s were 52.32/50.20 (Qwen3-4B), 128.78/119.30 (SmolLM2-1.7B) and 202.76/201.35 (SmolLM2-135M). All 48 outputs per model matched. On 32 separate prompts at 256 tokens, the rates were 58.56/55.61 for Qwen3-4B and 120.50/112.31 for SmolLM2-1.7B. Both reproduced all 64 upstream outputs. The 135M confidence interval includes equal speed. [Paired intervals, raw token IDs and deployed chat checks](lookup/README.md)

## Workload and fidelity

The mixed short panel covers MMLU-Pro, MBPP, CMRC2018 and CrossWOZ with four prompts per source. The long panel draws 32 different items with eight per source. Exact token comparison and scoring against a dataset reference answer are separate measurements. The answer-level spot checks use the stored gold answers for multiple-choice and extractive QA. They count every unique question once and expose unparsed responses and exact-string failures. The short output cap truncates some answers before a choice is stated. [Frozen short messages](mtp/qwen35-4b/confirmation-messages.jsonl) · [Long messages](lookup/long-messages.jsonl) · [Scoring rules and reports](answer-checks/README.md)

These comparisons characterize single-user decoding on this hardware. Concurrency, sampling, long-context prefill, and the EAGLE-4, DFlash 2 and JetSpec++ publication configurations require their own evidence. DSpark and DFlash use the drafts trained for the target checkpoint; using a different model in the same family requires rechecking compatibility and measurement.
