# DFlash on the RTX 5060 Ti

The first comparison uses Qwen3-4B BF16 and its block-16 first-generation DFlash drafter. Both sides use SDPA and Transformers 5.15.0. The official arms invoke the upstream Transformers implementation with block sizes 1 and 16. The engine arm sends a full request over the MuxRT service socket, with a resident BF16 target, grouped MLP projections, and four verification rounds per scheduler step. Timing includes prefill and the final token transfer to the caller. Model loading and two warmup requests are outside timing.

All three arms run serially at batch 1 on the same RTX 5060 Ti, with greedy decoding, a fixed 64 generated tokens and five repeats of 14 fixed prompts (8 GSM8K, 2 MATH500, 2 MBPP, 2 MT-Bench). The compressed trials include exact input IDs, output IDs and wall times. This is a short-generation local workload. The upstream paper used different hardware and output lengths.

| Implementation | Output tokens/s | vs ordinary target |
| --- | ---: | ---: |
| Ordinary target, official loop at width 1 | 42.29 | 1.00× |
| Official DFlash, width 16 | 134.85 | 3.19× |
| MuxRT DFlash, width 16 | 135.08 | 3.19× |

The engine matched all 70 official DFlash token traces. Both speculative implementations differed from ordinary greedy decoding on 6 of 14 prompts in every repetition. The strict three-way RSI verdict was `greedy_output_mismatch`. The pooled engine-to-official throughput ratio was 1.0017. The measured difference is too small to justify selecting this optimization for speed alone. [RSI report](first-comparison.json)

The separate Qwen3.5 hybrid-state rollback checker uses the original model and accepts zero, partial and full prefixes. Run it with `--strategy compact` to exercise the fused recurrent verifier. It checks the cache against ordinary decoding independently of draft quality.

The comparison program accepts `ar`, `official`, and `muxrt` arms. Supply the same `--panel`, `--target`, `--draft`, `--tokens`, and a fresh `--output` directory for each arm. The MuxRT arm additionally requires `--muxrt-root`, `--binary`, `--worker-python`, `--cache` and `--target-revision`. Keep staged packages on the filesystem containing the weights to share hard links. Install the optional DFlash reference and AxonMill bindings in the worker environment.

[Reference implementation at the evaluated commit](https://github.com/z-lab/dflash/tree/07ebd93db9f472af339b644bb70221ad8428328a) · [Target release](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c) · [Draft release](https://huggingface.co/z-lab/Qwen3-4B-DFlash-b16/tree/b74e3a329c4d963783143b1e970d95b002be72bd)

## Verifier experiments

The author-trained width of 16 was fastest in a two-prompt tuning sweep. Widths 16, 12 and 8 produced 142.48, 107.47 and 113.56 tokens/s respectively after packing dense target projections and draft KV projections. The width changes also altered how many draft positions the target accepted.

The first captured verifier used full-width blocks through the end of a request. It achieved 133.93 tokens/s across the entire 14-prompt panel and matched 60/70 official traces. Keeping the active request's KV in the graph and verifying short tails eagerly achieved 134.99 tokens/s and matched 65/70. Both are opt-in experiments. The simpler eager variant remains the qualified choice for reproducing stock DFlash outputs in this comparison. The 70-trial runs provide evidence beyond the two tuning cases. [Sweep results](verification-sweep.json)

The staged model exports both an ordinary `ar` profile and an explicit `dflash` profile. `--graph-capacity` selects the optional fixed-shape verifier. The target falls back to eager verification above its graph capacity. `--resident-kv` keeps the active dense KV on the device and materializes the accepted prefix when another request takes the slot. Short final blocks use their natural length.

## Local Qwen3.5-4B hybrid target

On eight frozen GSM8K prompts and five repetitions at 64 generated tokens, the local BF16 Qwen3.5-4B target reached 38.76 tokens/s with ordinary decoding. The MuxRT service with the checkpoint's matching DFlash draft and snapshot rollback reached 118.58 tokens/s at width 8 (3.06×), matching the ordinary target on 35/40 traces. At the draft's native width of 16 the service reached 122.75 tokens/s (3.17×), matching 30/40. Compact rollback reached 115.94 tokens/s at width 16 with the same match count. These runs used the same output cap and prompt IDs. The ordinary baseline ran the upstream single-token loop on the local model. [Measurements](hybrid-comparison.json)

The upstream Transformers block loop does not restore the rejected recurrent state for this hybrid configuration. On the first prompt at width 8 its sixth token was 3117 whereas ordinary decoding produced 51864. The MuxRT target restores its own convolution and recurrent state when a block is partially accepted. The supported vanilla Qwen3-4B comparison above is the direct official speed comparison. [Hybrid draft release](https://huggingface.co/z-lab/Qwen3.5-4B-DFlash/tree/9a1996ccf887b79ab3af4fcbf8c1d1f4b5658bcf)

## Mixed-panel confirmation against two upstream implementations

On 16 different prompts from MMLU-Pro, MBPP, CMRC2018 and CrossWOZ, an unpacked BF16 target with the reference RMS reduction and a fused affine pass reached 80.39 tok/s through MuxRT. The authors' Transformers loop reached 80.20. Their tokens matched on all 80 requests. The paired prompt bootstrap interval on the speed ratio is 1.0003–1.0045. The unpacked unmodified target reached 79.34 with the same output agreement. Grouping dense target projections reached 79.41 and matched 60/80 outputs. Every implementation ran the same 64-token greedy budget. [Author reference and MuxRT variants](transformers-mixed16/comparison.json)

SGLang 0.5.23's independent serving implementation reached 91.56 tok/s. The affine arm matched 55/80 of its complete outputs. Both runtime and input mix affect comparisons. [Stock SGLang measurements](sglang-0.5.23/Qwen3-4B/comparison.json)

Use the `package` action of the benchmark script to export a two-profile model directory with an ordinary default and an explicit `dflash` profile. Supply the local checkpoints, target revision, MuxRT checkout, output directory and relevant optimization switches. A real multi-turn chat over the local service returned the same text, token IDs and EOS in both profiles. [Service receipt](chat.json)

## Stock FP8 target with a block-16 draft

For the 8B FP8 experiment install the optional Transformers 5.15.0 worker with PyTorch 2.8.0+cu128, Triton 3.8.0 and kernels 0.16.0. The dense projections use the CUDA variant of the finegrained-FP8 v4 operator. Download its pinned files into the worker's cache before starting the offline benchmark.

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download("kernels-community/finegrained-fp8", revision="3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8", allow_patterns=["build/torch-cuda/**"])'
```

Pass `--fp8-kernel-revision 3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8` to each arm. The MuxRT eager profile adds `--fp8-packed --pack-draft`. Its grouped QKV and gate/up matrices preserve the target checkpoint's original FP8 codes. The independent author loop uses the stock target with the same CUDA operator. The separately measured SGLang server uses its own FP8 implementation. This combination uses the published Qwen3-8B draft with the FP8 version of its base model. [Target revision](https://huggingface.co/Qwen/Qwen3-8B-FP8/tree/220b46e3b2180893580a4454f21f22d3ebb187d3) · [Draft revision](https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16/tree/9b41424b7109f9c5413454f481b09a82b85333f4)

The FP8 verifier can use `--graph-capacity 288 --resident-kv --group-projections`. It preallocates activation and output storage for each block-scaled FP8 operator before capture in the fixed async pool. `--pad-verification` runs the short final target block through the same causal graph while the draft uses its natural tail width. The graph only commits accepted positions. Use `--min-width 4 --width 16` to test the per-request acceptance controller on this variable-length interface.

For a full-width W4A16 proposal, export the draft MLPs and a private copy of the target vocabulary before staging. The packer can read an explicit output projection or a tied embedding from a dense target checkpoint. The MuxRT decoder uses this private head only for proposal logits. Target verification keeps its declared checkpoint precision.

```bash
python evidence/dspark/pack.py "$DFLASH_DRAFT" "$OVERLAY" --proposal-head-from "$TARGET"
```

Add `--draft-mlp-overlay "$OVERLAY"` to the MuxRT benchmark arm. The evaluated overlay uses TorchAO 0.13.0 and group size 128.

With a fused dense resident target, `--width 9 --sibling-count 7` uses nine
draft positions (including the anchor) and verifies seven additional second
choices from the same draft forward. The physical target graph has 16 rows.
The verifier shares a prefix among alternatives and commits the selected path.
`--width 12 --sibling-count 4` keeps the same number of target rows while
spending more of them on the primary continuation. Both use the existing draft
checkpoint and can be compared with upstream width 16 on the same token panel.

The optional XPress package takes a co-trained DFlash backbone and causal
refiner in one safetensors checkpoint. Use `--xpress` and point `--draft` at
that checkpoint. The target supplies the refinement callback. The checkpoint
selects the number of Jacobi passes and candidate count. An override of
`--refine-candidates 0` evaluates the entire draft vocabulary. All modes verify
emitted tokens with the original target. `--capture-refiner` records the
full-width passes in one CUDA graph per worker and runs shorter tails eagerly.
The optional `--sibling-count` can use the second choices after the last pass.
[Author implementation](https://github.com/Supercomputing-System-AI-Lab/xPress/tree/4718c90b5885dbdf83048c045431f47a834b4251)
