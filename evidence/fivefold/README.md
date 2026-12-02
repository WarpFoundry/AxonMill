# Full-depth CUDA optimization study

Qwen3.5-0.8B ran through MuxRT on one RTX 5060 Ti (16 GiB, SM120, driver 595.112.07). The reference uses the original 24 decoder layers, BF16 weights and automatic attention selection. The target requires at least 5× reference throughput for both phases and at most 0.5 mean forward KL in each quality bank. The full-depth catalog preserves all layers, attention heads and FFN channels. It is opt-in.

## Retained SM120 candidates on the current fivefold policy

All packages below preserve the original layer count, attention heads and FFN width. Speed ratios are against the identical BF16 model on the frozen short/long, batch-one/four matrix. Exact KL columns are unweighted record means over the complete flat and agent banks.

| Package | Standard prefill / decode | Independent warm prefill / decode | Exact flat / agent KL |
| --- | ---: | ---: | ---: |
| Six four-bit MLPs and six four-bit DeltaNet input pairs, shape-routed FP8 | 3.450× / 5.846× | 3.430× / 5.729× | 0.06135 / 0.43641 |
| Six / six with measured FP4 input and product kernels | 3.473× / 5.878× | 3.243× / 5.852× | 0.06135 / 0.43641 |
| Eight / nine with calibrated output head | 3.283× / 5.772× | 3.411× / 5.909× | 0.08121 / 0.40637 |
| Twelve / twelve with shape-routed FP8 and calibrated output head | 3.446× / 5.789× | 3.599× / 5.814× | 0.09713 / 0.49645 |
| Eighteen / fifteen with block-adaptive FP4, distilled output correction and register convolution | 3.441× / 5.815× | 3.327× / 5.735× | 0.11874 / 0.48087 |
| Eighteen / fifteen with a short-batch precision route and refitted output head | 3.451× / 5.862× | 3.379× / 5.780× | 0.11592 / 0.48160 |
| Short-batch route with hardware adaptive FP4 packing and matched convolution reductions | 3.514× / 5.760× | 3.603× / 5.859× | 0.11604 / 0.48054 |
| Three fitted FP4 down projections with 256 corrected channels | 3.522× / 5.837× | 3.553× / 5.785× | 0.11895 / 0.49246 |
| Hardware-packed projections with a 64-channel singleton DeltaNet consumer | 3.638× / 5.861× | 3.696× / 5.819× | 0.11604 / 0.48054 |
| Singleton DeltaNet with fused Q/K normalization, rotary and KV export | 3.784× / 5.812× | 3.839× / 5.890× | 0.11604 / 0.48054 |
| Rotary and singleton DeltaNet with folded FP4 projections and a refitted head | 3.940× / 5.870× | 4.058× / 5.636× | 0.11548 / 0.46217 |

Twelve/twelve measured 3.599× warm prefill, close to the hardware-packing package at 3.603× in a separate run. In a direct comparison with six/six on identical held-out prompts, its prefill gains were +0.1% on short/b1, −16.2% on short/b4, +2.9% on long/b1 and +3.4% on long/b4. The official selector continues to release BF16. [Standard timing](results/aligned-frontier12-official.json) · [Warm timing](results/aligned-frontier12-sealed.json) · [Nine paired measurements](results/aligned-frontier12-direct.json)

Twelve/twelve passed the 0.5 bound on both bank means, with a margin of 0.00355 on agent trajectories. Nine of 320 flat and 77 of 192 agent records exceeded 0.5 individually. The 23 SWE-Gym/OpenHands tool-call records averaged 1.288, and all 23 exceeded 0.5. The separate mixed-batch cached replay returned mean KL 0.20934 flat and 0.14454 agent over eight steps. The exact scorer examined 498,433 positions and all 248,320 classes in 111.2 seconds. The portable artifact has 52 files and fingerprint `cdf6acc0a796538aba0d030a929a773a1b0d5c76f3a54ee955198bffc15d798a`. [Exact scores](results/aligned-frontier12-exact.json) · [Source and task breakdown](results/aligned-frontier12-domains.json) · [Grouped service scores](results/aligned-frontier12-independent.json) · [Cached replay](results/aligned-frontier12-b4.json) · [Fresh installation](results/aligned-frontier12-portable.json)

The warm long/b4 CUPTI window spanned 51.97 ms. The BF16 trace implies a 39.70 ms fivefold budget. Native FP8 and corrected FP4 GEMMs occupied 16.68 ms and 5.82 ms exclusively. Host/device gaps accounted for 3.13 ms on long/b4 and 5.36 ms on short/b4. These are individual traced service windows; the uninstrumented paired trials above measure throughput. [Raw trace summary by shape and phase](results/aligned-frontier12-activity.json)

Two operator studies measured an alternative four-bit output projection and a rank-32 correction against the actual pre-encoded FP8 input path. At 320 rows the corrected MLP down and recurrent output operators were 1.21× and 1.30× faster. At 1,216 rows both were slower (0.89× and 0.80×), and the corrected MLP down projection ran at 0.74× at 4,096 rows. These ratios cover one projection, before any full-model KL selection. [MLP output](results/down-fp4-corrected.json) · [Recurrent output](results/recurrent-out-fp4-corrected.json)

To reproduce twelve/twelve, start with the routed six/six run below. The frontier command seals the expanded input weights with the production SVD plugin, measures their generation path and exports the output corrections. The alignment catalog applies the selected correction to the corresponding expanded strategy.

```sh
parent=compensated-gdn-6-fp8-feedback-b12x
"$WORKER_PYTHON" -Bm evidence.fivefold.precision_frontier "$ROUTED_RUN" "$ROUTED_ID" frontier.json \
  --counts 12 12 --calibrations "$AXONMILL_SVD_CALIBRATION" "$AXONMILL_SVD_GDN_CALIBRATION" \
  --export "$FACTORS" --catalog "$ROUTED_CATALOG" --parent-strategy "$parent" --catalog-output twelve.json
export AXONMILL_HEAD_ALIGNMENT="$FACTORS/ridge0.1-rank128.safetensors"
python -Bm evidence.fivefold.alignment_catalog twelve.json "$AXONMILL_HEAD_ALIGNMENT" aligned.json \
  --parent "$parent-g12-r12"
```

## Short-batch precision routing

A seven-assignment search on the real batch-four service path selected six compensated FP4 gate/up projections and fifteen compensated DeltaNet input pairs at 256–320 tokens per lane. Other requests keep the 18/15 assignment. Quality control used eight BF16-greedy continuation tokens and the full vocabulary. The output correction was refitted against the exact routed recipe, using the original disjoint development panel and terminal activations from 10 flat and 32 agent four-lane groups. A new package must pass the parent's weight checks and the prefix recipe fingerprint at load time. [Precision sweep](results/batched-precision.json) · [Calibration](results/short-batch-alignment.json)

Nine paired measurements against 18/15 on the frozen confirmation panel showed **12.59% higher short/b4 prefill throughput**. The other prefill comparisons ranged from −0.25% to +0.15%, and all four decode comparisons were within 0.14% of their parent. Against BF16 the independent short/b4 prefill ratio was 2.688× and long/b4 was 3.966×. Across 498,433 positions and all 248,320 vocabulary entries, 9 of 320 flat records and 68 of 192 agent records exceeded 0.5. Exact scoring took 111.1 s. A fresh installation verified the package with 54 files and reproduced all nine recorded output IDs. [Direct comparison](results/routed-short-direct.json) · [Standard screen](results/routed-short-official.json) · [Independent warm ratios](results/routed-short-sealed.json) · [Exact bank scores](results/routed-short-exact.json) · [Batched cached scores](results/routed-short-b4.json) · [Portable artifact](results/routed-short-portable.json)

To replay from the retained 18/15 run, measure assignments before fitting the new output correction. The examples use the original worker, disjoint development panel and CUDA setup documented below.

```sh
parent=compensated-gdn-6-fp8-feedback-b12x-g18-r15-adaptive-aligned-stream-conv
"$WORKER_PYTHON" -Bm evidence.fivefold.batched_precision "$RUN" "$CANDIDATE" short-batch.json
"$WORKER_PYTHON" -Bm evidence.fivefold.routed_alignment "$RUN" "$CANDIDATE" \
  "$DISJOINT_PANEL" "$FACTORS" routed-fit.json --timing short-batch.json
export AXONMILL_HEAD_ALIGNMENT="$FACTORS/kl_epoch12.safetensors"
python3 -Bm evidence.fivefold.batch_precision_catalog "$CATALOG" short-batch.json \
  routed-catalog.json --parent "$parent" --alignment "$AXONMILL_HEAD_ALIGNMENT"
```

The catalog uses the search-panel timing margin and projection names from the selected model. On another model, collect new measurements and fit the correction to its own recipe.

A seeded convolution control found three one-ULP differences in the old short/b1 schedule's normalized keys across 16 random input/weight pairs. The maximum absolute difference was 0.00048828125. The corrected runtime preserves the reference kernel's time, channel and warp reduction layout when reusing convolution taps. Across those same seeds, the matched layout was bit-identical. Retuning with this constraint kept faster routes for short/b4 and long/b1. Short/b1 stayed on the reference convolution in the new catalog. The original portable packages retain their original code and recorded fidelity. [Multi-seed control](results/register-conv-layout-control.json) · [Matched-layout timing](results/register-conv-layout-search.json)

A hardware E2M1 conversion compares the reconstruction error of both candidate scales, then reuses the winning packed code. On captured MLP and DeltaNet activations, a common 8 × 128 tile improved the preparation kernel by at least 1.26× over twelve layer/row combinations. Codes and physical scale bytes matched the scalar reference on those cases; a separate regression includes midpoint, zero, tiny and saturated blocks. This measurement covers activation preparation only. A broader held-out check sampled 16 flat/agent prompts across all 33 installed projections. Of 186,937,344 code bytes, 44 differed, and 6 of 24,600,576 scale bytes differed. This operator is qualified by full-model fidelity; its scale decisions can differ on close reconstruction losses. [Native scale-selection measurements](results/native-adaptive-pack.json) · [Layer-wide byte comparison and example](results/hardware-pack-byte-coverage.json)

The production hardware-packing package bound 33 projections. The independent BF16 comparison measured 3.690×, 3.324×, 3.410× and 4.031× warm prefill in short/b1, short/b4, long/b1 and long/b4 respectively. Decode cleared 5× on every shape. Nine paired trials against the preceding routed package yielded +1.73%, −0.57%, +0.50% and +0.66% prefill; this direct comparison estimates the incremental gain from the packing and convolution changes together. Exact KL under the two banks was 0.11604/0.48054 across 498,433 positions. There were 9/320 flat and 68/192 agent records above 0.5. The 23 SWE-Gym/OpenHands tool-call records averaged 1.353. A clean cache installation verified all 55 package files and reproduced nine generation IDs. [Standard matrix](results/hardware-pack-official.json) · [Warm matrix](results/hardware-pack-sealed.json) · [Direct comparison](results/hardware-pack-direct.json) · [Exact bank](results/hardware-pack-exact.json) · [Domain breakdown](results/hardware-pack-domains.json) · [Batch-four cache replay](results/hardware-pack-b4.json) · [Portable package](results/hardware-pack-portable.json)

The hardware packing catalog can be reproduced from the routed catalog. Recollect the packing and convolution receipts when changing checkpoint or device. New packing receipts record the measured input width. The historical 1,024-column receipt requires the explicit width.

```sh
python3 -Bm evidence.fivefold.hardware_pack_catalog routed-catalog.json \
  evidence/fivefold/results/native-adaptive-pack.json hardware-pack.json \
  --parent "$parent-short-batch" --legacy-width 1024 \
  --convolution evidence/fivefold/results/register-conv-layout-search.json
```

A different experiment interleaved the gate and up weights, issued native block-scaled FP4 MMA, accumulated the rank-32 BF16 correction and wrote FP8 SwiGLU activations directly. Triton 3.8 compiled the native instructions offline; the ordinary worker launched the verified cubins against the installed CuTe reference in the same CUDA context. All six tile schedules matched the FP8 output bytes, but even the fastest fused kernel took 0.064 ms at 320 rows and 0.760 ms at 4,096 rows. The reference took 0.031 ms and 0.403 ms respectively. The separate production operations remain faster. [FP4 product and gated output](results/fp4-gated-epilogue.json)

An independent decoder fusion combined residual addition and post-attention RMS normalization, and combined input RMS and padding for the recurrent blocks. It exercised all 23 nonterminal blocks in the ordinary batch-four path. The first logit, all exported states and eight cached steps matched their parent on both frozen short/long splits. Nine alternating warm timings measured 1.027× and 1.003× prefill on search and 1.023× and 1.022× on confirmation. These are in-process comparisons within the hardware-packing package. [Fused decoder control](results/batched-residual-norm.json)

## Capturing the ordinary batched decoder

On the 18/15 package, CUPTI measured a 21.57 ms short/b4 prefill window, with 7.42 ms between device activities. The long/b4 window was 50.26 ms, including 2.47 ms between activities. The short/b4 Python trace counted 207 Triton launches. A graph spanning the first through last ordinary decoder calls retained the same per-layer operators, packed attention indices, position tensors and masks. Each replay embedded fresh token IDs and returned independent KV, convolution and recurrence states. At four lanes of 302 or 1,024 padded tokens, three unrelated batches per shape matched the eager logits on the first and eight cached steps; measured cache relative error was zero before and after reuse. Median short latency fell from 15.81 to 14.42 ms and long latency from 48.77 to 48.52 ms. These paired ratios compare two paths within the candidate at fixed per-lane lengths. [Device profile](results/frontier1815-activity.json) · [Host profile](results/frontier1815-host.json) · [Paired timings and divergence](results/eager-prefix-capture.json)

At a fixed maximum width, the same graph also serves batches with different padding masks. The study packs all real sequences first and assigns inactive tokens separate sequences with stable storage. Copying KV, convolution and recurrent states into fresh request allocations by layout gave 1.128× short/b4 and 1.003× long/b4 versus eager. All six masks matched the parent on every compared cache and logits check. Extending this to *different maximum widths* by adding 3 or 11 leading tokens failed: maximum cached-token KL reached 4.997 and 12.537 on the short and long cases. An eager per-layer control localized the first change on real tokens to the chunked recurrence while the QKV projection and normalized queries remained identical. A shift of 64 aligned the first recurrence chunk, but later blocks still diverged. Separating extra prefix tokens into additional recurrence sequences reduced the long cached divergence, but the short and long maxima were still 4.178 and 0.662. Keep the maximum width fixed when replaying this variant. [Variable-length replay](results/variable-prefix-capture.json) · [Grouped cache export](results/grouped-variable-prefix.json) · [Cross-width failure](results/bucket-variable-prefix.json) · [Eager per-layer control](results/batched-padding-origin.json) · [Separate recurrence segments](results/bucket-split-recurrence.json)

The hardware-packed package also supports an experimental capture that records the mask layout, input embedding, final normalization and output projection alongside the decoder. For three four-lane inputs per width, released caches and logits remained identical to the decoder-only graph before and after an unrelated replay and through eight cached steps. In 18 alternating warmed samples, eager, decoder-only and extended capture took 15.27, 14.74 and 14.59 ms at width 302, and 48.68, 48.53 and 48.34 ms at width 1024. The extended graph took 195 and 236 ms to build after the original graph had warmed the operators. Those marginal setup times understate a cold worker's cost. Reproduce with `python -m evidence.fivefold.prefill_envelope RUN CANDIDATE OUTPUT`. [Raw timings and ownership checks](results/prefill-envelope.json)

## Selecting FP8 matrix-multiplication tiles on the target device

The full-width, 24-layer package with four measured FlashInfer B12x routes reached **3.450× prefill and 5.846× decode** against BF16. A second, warm comparison using the sealed package reached **3.430× and 5.729×**. None of the four prefill shapes reached 5×. Against the preceding package on identical weights and prompts, nine alternating measurements gave prefill gains of **5.35% short/b1**, **3.00% short/b4**, **0.56% long/b1** and **−0.16% long/b4**. [Standard measurements](results/b12x-routed-official.json) · [Sealed comparison](results/b12x-routed-sealed.json) · [Direct comparison](results/b12x-routed-direct.json)

All 498,433 positions and 248,320 vocabulary outcomes were scored. The exact bank means were **0.06135 flat** and **0.43641 agent**, identical to the preceding package to the recorded precision. Nine flat and 66 agent records had individual means above 0.5. Exact scoring took 111.3 seconds. On separate mixed-batch generation inputs the first-prediction mean KL was 0.000070 and 0.000024, and the eight following cached steps averaged 0.16613 and 0.10857. The standalone 50-file artifact has fingerprint `8b98c411dbe8e84b968671a61e4f8df87168e7782aef66cf51a26b8745bf7651`. MuxRT reproduced the recorded nine tokens after installing from an empty cache. [Exact scores](results/b12x-routed-exact.json) · [Grouped scores](results/b12x-routed-independent.json) · [Cached generation](results/b12x-routed-b4.json) · [Installation](results/b12x-routed-portable.json)

To transfer this experiment, profile the actual encoded input, packed weights and per-projection output scale. The package uses the measured CuTe tile only for its exact physical row count and weight geometry. Unlisted geometries keep the existing projection. The pinned kernel versions and parent package hashes are recorded in the tile sweep.

```sh
"$WORKER_PYTHON" -Bm evidence.fivefold.b12x_tactics "$PARENT_PACKAGE" tactics.json
"$WORKER_PYTHON" -Bm evidence.fivefold.b12x_catalog "$PARENT_CATALOG" tactics.json \
  "$PARENT_PACKAGE" routed.json --parent "$PARENT_STRATEGY" --minimum 1.05
```

Use the resulting `-b12x` strategy in the same catalog workflow and repeat the independent speed, KL and service checks before retaining it.

The tactic probe now discovers all distinct eligible weight geometries through the deployed modules, and accepts workload-specific physical sizes with `--rows`. Replaying a legacy report still reconstructs the original four routes. On this package, profiling 304, 320, 1,024, 1,216, 1,232 and 4,096 physical rows covered 42 cases across seven weight geometries. Seventeen cases cleared the 5% operator threshold. The largest relative output RMS across all tested tiles was 0.000019. With the same six/six weights, the seventeen-route package increased prefill throughput over the four-route package by 2.0% on short/b1 and 1.5% on short/b4. Long/b1 changed −0.3% and long/b4 +0.1%. First-prediction and eight-step cached KL against the four-route package were zero in this 32-record-per-bank mixed-batch check. These are package-to-package results; the seventeen-route table has no independent BF16 release qualification. [Complete geometry sweep](results/all-geometry-b12x.json) · [Nine-repeat service replay](results/all-geometry-b12x-paired.json) · [Cached parity](results/all-geometry-b12x-cached.json)

### Selecting compensated FP4 input and product kernels

The calibrated six/six package uses a BF16 rank-32 correction alongside its FP4 products. We measured the full activation preparation and the corrected product separately. At 320 rows the selected 64×128×128 GEMM tile accelerated the product by 14% on a 7,168-output MLP and 17% on an 8,192-output recurrent projection. At 4,096 rows, one Triton kernel packed activations and accumulated the BF16 correction while reading the inputs once. It improved the complete one-layer operation by 4.6% and 3.7%, respectively. At 320 rows this fused preparation was slower than the deployed two-step preparation after including every padded scale row. The configuration applies each winner only to its measured geometry. [GEMM sweep](results/fp4-tactics.json) · [MLP preparation](results/fp4-input-pair.json) · [Recurrent preparation](results/fp4-input-gdn.json)

The resulting package reached 3.473× prefill and 5.878× decode in standard MuxRT timing. Against its identical-weight six/six parent, nine alternating service runs measured prefill ratios of 1.007× short/b1, 1.031× short/b4, 1.001× long/b1 and 1.001× long/b4. These are measured differences for the complete packages. The long MLP splits 4,096 rows into four 1,024-row calls, so its 4,096-row preparation improvement does not apply to those calls. A separate mixed-batch comparison with the parent produced zero KL on first predictions and eight cached steps over 32 records per bank. [Standard BF16 timing](results/measured-fp4-official.json) · [Direct comparison](results/measured-fp4-direct.json) · [Cached parity](results/measured-fp4-b4.json)

Independent warm timing gave 3.243× prefill and 5.852× decode against BF16. Short/b4 prefill reached just 2.339× in that replay. The 512 individual full-vocabulary scores matched the parent exactly, including 66 agent trajectories above 0.5. The flat/agent bank means were 0.06135/0.43641 across 498,433 positions, scored in 115.5 seconds. MuxRT installed the 51-file package from an empty cache and reproduced the recorded nine tokens. Artifact fingerprint `a9f80f02d4147c62bd34321dee09b2411e04a43410c311f9168e1af8b336d665`. [Warm BF16 replay](results/measured-fp4-sealed.json) · [Independent bank](results/measured-fp4-independent.json) · [Exact KL](results/measured-fp4-exact.json) · [Installation](results/measured-fp4-portable.json)

To transfer this procedure, use real activations from the installed parent. Run the three probes before generating the catalog. The generator verifies package fingerprints and accepts exact-output tiles whose measured speedup clears the configured threshold.

```sh
parent=compensated-gdn-6-fp8-feedback-b12x
panel="$RUN/panels/search-long.jsonl"
"$WORKER_PYTHON" -Bm evidence.fivefold.fp4_tactics "$PACKAGE" "$panel" products.json
"$WORKER_PYTHON" -Bm evidence.fivefold.fp4_input_pair "$PACKAGE" "$panel" mlp.json --projection mlp
"$WORKER_PYTHON" -Bm evidence.fivefold.fp4_input_pair "$PACKAGE" "$panel" gdn.json --projection gdn
"$WORKER_PYTHON" -Bm evidence.fivefold.fp4_route_catalog "$CATALOG" "$PACKAGE" products.json routed.json \
  --preparation mlp.json gdn.json --parent "$parent" --minimum 1.03
```

### Adaptive activation scale and wider projection coverage

The optional `svd_gate` setting `activation_scaling: minimum-block-mse` selects an E4M3 scale separately for each token and 16-channel block by comparing two representable scales. Both choices keep the calibrated tensor gain, packed weights and rank-32 residual. The fused absmax input producer is incompatible with this setting. Append `--adaptive --counts 24 18` to the frontier workflow above to cover every MLP gate/up and recurrent input pair. Its strategy name ends in `-g24-r18-adaptive`.

On the twelve held-out search episodes per bank, after rank-128 output alignment, the conventional scale gave 0.122 flat and 0.529 agent KL. The adaptive scale gave 0.116 and 0.488. The packaged adaptive model then scored 0.14239 and 0.69840 on full-vocabulary independent confirmation (320 and 192 records, 498,433 positions). The 23 SWE-Gym/OpenHands records averaged 1.775. Standard speed was 3.428× prefill and 5.795× decode. This wider configuration failed confirmation and stays out of the portable candidate store. [Search comparison](results/adaptive-fp4-full.json) · [Timings](results/aligned-adaptive24-official.json) · [Exact positions](results/aligned-adaptive24-exact.json) · [Domain breakdown](results/aligned-adaptive24-domains.json)

### Distilling a fixed-size correction and reusing convolution taps

A rank-128 correction can also minimize teacher KL directly. `distill_alignment` freezes the deployed model and the BF16 vocabulary projection, samples hidden-state pairs from independent training episodes and differentiates a full-vocabulary objective only through the two correction matrices. The first comparison used 52 flat and 20 agent training episodes, with 12 other episodes in each bank for validation. After 16 epochs the validation mean was 0.153 flat and 0.363 agent (initial alignment 0.116 and 0.488). [Learning curve and episode IDs](results/distilled-adaptive24-extended.json)

The four-tap convolution experiment reuses input values across adjacent timesteps. Across eight combinations of layout and shape, each tested schedule had to match every BF16 output element. The catalog selects the schedule with the largest minimum speed gain across the strided QKV/Z view and contiguous QKV. Dispatch covers short inputs at batch one and four, and long inputs at batch one. The candidate keeps the original kernel for long batch four. [Operator measurements](results/stream-conv-search.json)

The 16-epoch correction with this convolution measured 3.442× prefill and 5.783× decode on the standard screen, and 3.501× and 5.811× on a fresh sealed installation. Its independent exact KL was 0.15494 flat and 0.58773 agent. This was an improvement over 0.69840 agent for the original output correction, but still failed the 0.5 bank gate. [Standard timing](results/distill16-official.json) · [Independent exact KL](results/distill16-exact.json) · [Cached and warm timing](results/distill16-sealed.json)

```sh
"$WORKER_PYTHON" -Bm evidence.fivefold.distill_alignment "$ADAPTIVE_RUN" "$ADAPTIVE_ID" \
  "$FACTORS/ridge0.1-rank128.safetensors" fit.json --epochs 16 --export distilled
export AXONMILL_HEAD_ALIGNMENT="$PWD/distilled/kl_epoch16.safetensors"
python -Bm evidence.fivefold.alignment_catalog adaptive-parent.json "$AXONMILL_HEAD_ALIGNMENT" aligned.json \
  --parent "$parent-g24-r18-adaptive"
python -Bm evidence.fivefold.conv_catalog aligned.json evidence/fivefold/results/stream-conv-search.json final.json \
  --strategy "$parent-g24-r18-adaptive-aligned"
```

An additional calibration panel can be generated with `python -m evidence.fivefold.calibration_panel "$RSI_ROOT" "$ADAPTIVE_RUN" training-panel --count 128` and passed to the fit as `--extra-panel training-panel`. It uses development records, excludes the frozen panels and their entire source groups, checks token-sequence duplicates, and renders histories and tools with the package tokenizer. The recorded panel has 128 independent flat and 128 independent agent groups. [Calibration manifest](results/disjoint-dev128.json)

With those 256 additional training groups, the 24/18 candidate's 12-epoch correction reduced independent exact agent KL from 0.58773 to 0.54893. Flat KL was 0.14442. Standard throughput was 3.440× prefill and 5.800× decode. The sealed warm run measured 3.568× and 5.852×. The artifact remains an experiment. [Training](results/disjoint-adaptive24-fit.json) · [Standard timing](results/disjoint12-official.json) · [Exact KL](results/disjoint12-exact.json) · [Warm timing](results/disjoint12-sealed.json)

Eighteen calibrated MLPs and fifteen recurrent input pairs passed full-bank fidelity with the same architecture and full FFN width. Exact KL took 111 seconds for 498,433 positions; 9/320 flat and 67/192 agent samples exceeded 0.5 individually. The warm per-shape prefill ratios were 3.531× (short/b1), 2.561× (short/b4), 3.397× (long/b1), and 3.990× (long/b4). All four warm decode ratios exceeded 5×. [Training](results/distilled-frontier1815-fit.json) · [Standard timing](results/frontier1815-official.json) · [Full KL](results/frontier1815-exact.json) · [Sealed timings](results/frontier1815-sealed.json)

The 54-file artifact reproduced the recorded nine-token answer from a new MuxRT install cache. In a nine-repeat comparison with the routed six/six parent, long prefill was 4.5% faster at batch one and 5.2% faster at batch four. Short batch-four prefill was 9.7% slower. [Fresh installation](results/frontier1815-portable.json) · [Paired timing](results/frontier1815-direct.json)

For this recipe, run `evidence.fivefold.distill_frontier` on the routed six/six parent with `--counts 18 15 --epochs 12 --extra-panel training-panel` and both original SVD calibration paths. Supply its generated catalog to `alignment_catalog`, select the exported `kl_epoch12.safetensors`, then apply `conv_catalog` using the measured convolution receipt. On another architecture, remeasure the eligible FP4 shapes and convolution schedules, rerender a disjoint panel with that tokenizer, and refit the residuals and output correction.

### Fused dense MLP and trained width controls

A one-expert configuration sends every real row through both dense matrices and SwiGLU, with a fixed routing weight of one. Three FlashInfer SM120 implementations ran against the deployed layer on the same four input shapes. Relative to the deployed MLP, the fused FP8 path ran at 0.47–0.65× throughput, B12x NVFP4 at 0.51–0.96×, and B12x W4A16 at 0.21–0.37×. The NVFP4 operator also showed repeat-to-repeat relative output L2 differences up to 0.0074 at batch four. The experiment records BF16 errors, graph drift and operator times for each case. [SM12x FP8](results/fused-dense-sm12x_fp8.json) · [B12x NVFP4](results/fused-dense-b12x_nvfp4.json) · [B12x W4A16](results/fused-dense-b12x_w4a16.json)

A narrower prefill-only student trained all three MLP matrices on paired BF16 targets from 96 development episodes. The 1,024-channel layer was 2.80–3.31× faster than its 3,584-channel parent at layer 14. Full-vocabulary agent KL on twelve separate search episodes rose from 0.321 to 0.481 for one replacement, 0.649 for three and 0.849 for six. These are operator timings and search quality. All distributed candidate packages retain the original FFN width. [Layer selection, timings and episode scores](results/distilled-ffn-1024.json)

### Folding rank-32 correction into FP4 input projections

The existing MLP gate/up and recurrent QKV/Z operators add a BF16 rank-32 correction inside the output epilogue. An alternative computes the latent and encodes it into four 32-column FP4 terms. Both the activation and the output factor use a high term and a quantized residual. One native block-scaled GEMM over the extended input width accumulates all four cross-products with the original projected channels. The package checks that rescaling each original weight block by a power of two preserves its value. This transformation retains all decoder layers and model channels.

On real layer inputs, the fastest tested four-term operators ran 1.303× (MLP) and 1.336× (recurrent) at 320 rows versus the hardware-packed parent operator. At 4,096 rows the ratios were 1.058× and 1.059×. Relative output RMS against the parent was 0.0051–0.0061 across the ten measured cases. The two-term controls had substantially higher error. The schedule selector requires at least 3% operator speedup and less than 0.02 relative RMS across every measurement in each selected range. These local measurements do not establish model KL. [Per-input timings, errors and tactics](results/folded-gate.json)

Across nine interleaved MuxRT trials, folding all 33 projections improved prefill over the hardware-packed parent by 3.7%, 12.4%, 1.0% and 1.1% on short/b1, short/b4, long/b1 and long/b4. The independent warm comparison against BF16 measured 3.643× prefill and 5.722× decode overall. Long/b4 decode measured 4.988× in the standard screen and 5.332× in the separate warm run. [Paired parent timings](results/folded-direct.json) · [Standard matrix](results/folded-official.json) · [Warm matrix](results/folded-sealed.json)

The all-range folded package failed the full-vocabulary agent fidelity requirement. Exact bank means were 0.12329 flat and 0.51599 agent across 498,433 positions. The grouped agent estimate was 0.48644. The full check took 111.85 seconds. The experiment remains available for replay. This configuration has no qualified release. [Exact per-record scores](results/folded-exact.json) · [Grouped scores](results/folded-independent.json) · [Mixed-batch generation](results/folded-b4.json)

A second fit starts from the deployed folded head, freezes the decoder and original vocabulary weights, and updates only the two rank-128 matrices. It samples 256 positions per training context from 128 development episodes per bank, alternating singleton and mixed-length contexts. The 64 flat and 32 agent search episodes are disjoint from this fit. Every real position and vocabulary class contributes to each search record's validation KL. After 12 epochs, flat/agent search means fell from 0.12526/0.48088 to 0.11752/0.43267. The recipe binds those factors to the measured folded tactics and source weights before adding them to the rotary and recurrent package. [Training identities, search results and selected factors](results/folded-wave-fit.json)

The combined full-depth model lowered **exact** agent KL from 0.51599 on the earlier folded configuration to 0.46217. Flat KL was 0.11548. The check covered all 248,320 classes and 498,433 positions in 111.7 seconds. Nine of 320 flat records and 63 of 192 agent records exceeded 0.5 individually. The 23 SWE-Gym/OpenHands tool-call records averaged 1.339. Grouped agent KL was lower at 0.43431. On the standard four-shape MuxRT comparison, prefill ran at 4.144×, 3.626×, 3.894× and 4.117× BF16, and decode at 6.369×, 5.714×, 6.251× and 5.220×. The weakest prefill case requires a further 27.5% latency reduction at the same baseline speed. [Standard timing](results/folded-wave-official.json) · [Exact bank KL](results/folded-wave-exact.json) · [Source breakdown](results/folded-wave-domains.json) · [Grouped bank KL](results/folded-wave-independent.json)

On a separate warm BF16 run, prefill reached 4.537×, 3.551×, 4.029× and 4.179×, and decode reached 6.084×, 5.322×, 6.006× and 5.189×. Nine alternating comparisons with the rotary parent measured +3.97%, +2.67%, +0.99% and +1.28% prefill throughput on the four shapes. Short/b4 decode fell 3.77% in that comparison. The other three decode changes were within 0.12%. A fresh MuxRT installation matched nine reference tokens and verified 59 files. Candidate fingerprint `212ceea338ed363ae8496b24e3907884903497f16f24d631708a053a9045c9b2`. [Warm BF16 comparison](results/folded-wave-sealed.json) · [Paired timings](results/folded-wave-direct.json) · [Batch-four cached KL](results/folded-wave-b4.json) · [Portable installation](results/folded-wave-portable.json)

A device trace of that package measured short/b4 prefill at 15.83 ms and long/b4 at 47.32 ms. FP8 GEMMs occupied 5.72 and 12.90 ms exclusively, FP4 GEMMs occupied 1.52 and 7.53 ms exclusively, and gaps between device activities accounted for 1.98 and 1.86 ms. The gaps alone cannot recover the full four-shape target. [CUPTI trace summaries](results/folded-wave-activity.json)

For the full-attention layers, a Triton epilogue reads the original strided gate directly and emits the FP8 activation consumed by the output projection. On left-padded inputs it reads packed FlashAttention rows through an inverse map. A separate fused gather packs head-major Q, K and V without transposing and materializing three padded inputs. On ten combinations spanning two real layers, both batches and both length ranges, the common 4-row/256-channel output schedule measured 3.39–6.05× faster for gating and encoding. All output bytes matched. Across the four packed cases, the common 4-row gather measured 1.47–4.47× faster and reproduced every Q/K/V value. The complete finite BF16 sigmoid input range was also tested at six attention values. These operator results exclude matrix multiplication, attention itself, and the once-per-request inverse map. [Per-shape measurements and numeric sweep](results/folded-wave-attention-output.json)

A repeat with 256-token crops covered 14 cases and extended the measured interval to 256–1,024 at both batch sizes. The 4-row encoder matched all FP8 bytes and ran 3.37–6.01× faster in this repeat. The packed-input gather ran 1.42–4.43× faster. The compiler uses the existing attention scale, mask and FlashAttention operation. In ordinary packed forwards it constructs one inverse per request and restores the caller's layout after nested forwards. The singleton CUDA graph copies the attention result to a buffer reserved during eager warmup before invoking Triton. Passing the transient attention result directly worked with the native allocator but failed under the MuxRT fixed CUDA pool at startup. The reserved-buffer path ran both 320- and 1,024-token graph warmups under the original 6,524 MiB grant. [Boundary sweep](results/folded-wave-attention-boundaries.json)

Apply the measured transform to a compatible folded package with `python -m evidence.fivefold.attention_output_catalog PARENT_CATALOG PARENT_PACKAGE BOUNDARY_REPORT OUTPUT --parent STRATEGY`. The resulting strategy ends in `-attn-output`.

```sh
"$WORKER_PYTHON" -Bm evidence.fivefold.wave_alignment "$FOLDED_RUN" "$FOLDED_ID" \
  "$DEVELOPMENT" wave-factors wave-fit.json --epochs 12
export AXONMILL_HEAD_ALIGNMENT="$PWD/wave-factors/selected.safetensors"
"$WORKER_PYTHON" -Bm evidence.fivefold.wave_catalog "$ROTARY_CATALOG" "$ROTARY_PACKAGE" \
  "$FOLDED_RUN/packages/$FOLDED_ID" folded-tactics.json wave-fit.json \
  "$AXONMILL_HEAD_ALIGNMENT" wave-catalog.json --parent "$ROTARY_STRATEGY"
```

```sh
"$WORKER_PYTHON" -Bm evidence.fivefold.folded_gate "$PACKAGE" "$PANEL" "$NVFP4_LIBRARY" folded.json
"$WORKER_PYTHON" -Bm evidence.fivefold.folded_catalog "$PARENT_CATALOG" folded.json \
  "$PACKAGE" folded-catalog.json --parent "$PARENT"
```

### Native CUTLASS ABI and FP4 byte order

A separate CUDA 13.0 build of FlashInfer's rank-32 CUTLASS implementation exposed 83 tactics. The sweep timed every eligible tactic within a 16 MiB workspace budget for eight actual MLP and DeltaNet geometries. It retimed the four fastest eligible products per geometry with TorchAO activation preparation and the low-rank GEMM included. The fastest of those complete chains was 1.05× the six/six parent on the 320-row MLP and 0.96× at 4,096 rows. [Native routes, workspace and full-chain times](results/native-fp4-chain.json)

The native activation producer stores each adjacent FP4 pair in the opposite nibble order from the deployed TorchAO producer. Only 6.5–6.7% of unmodified activation bytes matched. Exchanging the two nibbles raised this to 99.94–99.97%, with exact agreement for the scale bytes. Exchanging nibbles once in the immutable weight matrix lets the native producer run directly. For the 320-row MLP, this reduced relative output L2 from 0.665 to about 0.0016. The native chain then ran 1.19× as fast as the six/six parent on that operation. At 4,096 rows it ran at 0.92×. The retained package uses its existing activation format. To repeat, build FlashInfer's SM120 rank-32 native module with its matching CUDA runtime available to the worker and run the following command. [Encoding checks and output drift](results/native-fp4-chain.json)

```sh
"$WORKER_PYTHON" -Bm evidence.fivefold.native_fp4_chain "$PACKAGE" "$RUN/panels/search-long.jsonl" native.json
```

### Prefill controls on the six/six package

Three independent experiments tested alternative ways to reduce the cost of prefill while keeping decode intact.

| Experiment | Measured outcome | Decision |
| --- | --- | --- |
| Remove 128, 256 or 512 of 3,584 channels from each of 18 FP8 MLPs | On the 24-record search panel the fitted 256-channel cut moved flat/agent KL from 0.0278/0.3175 to 0.1292/0.4314. Without refitting the remaining down weights the same cut reached 0.1583/0.8875. On one complete MLP the fitted cut saved 5.8–7.2% at 320–1,216 rows, but took 0.717 ms versus 0.702 ms for the deployed tiled path at 4,096 rows. Removing 512 channels raised agent KL to 0.5428. | Preserve full width. The compact prototype used an untiled long-input path. [Widths, layer timings and exact search scores](results/prefill-width-search.json) |
| Batch-four graphs with fixed capacities of 304, 320 or 1,024 | Each graph had to preserve all four request caches across an intervening replay and eight decode steps. At capacity 1,024 the eager path took approximately 52 ms and the graph approximately 54 ms. An exact-width mixed batch reached per-lane, per-step KL of 7.74 against the eager path. | Keep the production route off for these mixed batches. [All twelve cases](results/batched-bucket-fused-gates.json) |
| Fuse FP8 QKV multiplication, four-tap convolution, Q/K normalization and convolution-cache export | The fastest Triton tile took 0.111 vs. 0.043 ms on short/b1 and 1.358 vs. 0.583 ms on long/b4. The relative output L2 error of the fastest tiles was below 0.00001. | Keep the separate native GEMM and convolution. [Actual weights and four shape comparisons](results/qkv-conv-product.json) |

### Recurrent boundary state and token-routed MLPs

Resetting DeltaNet independently every 512 tokens let the long, batch-one recurrence run about 1.8× faster. Three deployed layers produced relative output L2 errors of 0.21–0.34. Overlapping windows also left errors in the final state consumed by decode. Capturing consecutive recurrent blocks with their original operators preserved all checked logits and cache tensors across an intervening request, at 0.996–1.009× relative prefill speed in nine batch-four cases. The largest observed increase in allocator-reserved memory was 1.69 GB. [Window experiment](results/windowed-recurrence.json) · [Nine graph replays](results/exact-recurrent-graphs.json)

The two-segment affine experiment retained the prefix state. It evaluated a third, zero-value suffix initialized with the identity matrix, then applied its transition to the prefix state. This recovered the serial outputs within 0.24% relative L2 in all twelve cases. The extra recurrence, packing, and matrix products outweighed the parallelism. Long/b1 ran at 0.48–0.49× serial speed and long/b4 at 0.21×. Both paths returned a decode-ready final state. [Output, state and per-layer timings](results/affine-recurrence.json)

A token router predicted which inputs could use a distilled 512-channel SwiGLU at prefill. Independent calibration episodes selected the layers. On the disjoint, stratified search check, the existing package gave flat/agent KL of 0.0677/0.4037. Routing one quarter of tokens in six layers increased those figures to 0.1354/0.5327. Routing half in six layers raised agent KL to 0.8117. The latter accelerated one full MLP from 0.708 to 0.527 ms at 4,096 rows. All routed variants failed the agent threshold on this search check. [Fit and check IDs, per-episode KL and MLP timings](results/routed-ffn-512.json)

## Restoring fidelity after widening four-bit coverage

The eight-MLP, nine-DeltaNet recipe previously exceeded the agent-bank KL limit. A rank-128 correction at the vocabulary head reduced exact agent KL from **0.51441 to 0.40637** on the same 192 held-out trajectories. Flat KL increased from **0.07012 to 0.08121** on 320 records. The corrected model exceeded 0.5 on 45 individual trajectories and nine flat records. Both figures are sample means within each bank; exact scoring covered 498,433 positions in 110.4 seconds. [Uncorrected scores](results/feedback-98-exact.json) · [Corrected scores](results/head-aligned-exact.json)

The calibration pairs pretrained and quantized final hidden states for the same real tokens on twelve distinct search episodes per bank. Ridge regression with a low-rank residual fits the map back toward the BF16 states. Each bank and episode carry equal calibration weight. The separate search validation split selected rank 128 and ridge 0.1. The correction uses the same head for uncached scoring, prefill and cached decode, including the small-row INT4 vocabulary projection. It preserves tied input embeddings. [Search controls](results/feedback-98-head-alignment.json)

The standard run reached **3.283× prefill and 5.772× decode**. The independent warm run reached **3.411× and 5.909×**. Against the uncorrected quantized parent in nine alternating trials, the short/b4 prefill rate fell 2.6%; the other three prefill rates changed by less than 0.1%. Cached decode throughput fell 0.6–1.3%. The mixed-batch eight-step mean KL was 0.18749 flat and 0.14040 agent. The 50-file package reproduced its nine recorded token IDs from an empty MuxRT cache. Artifact fingerprint `5cfde9dff9fd650bb85cfe67fb9bce5eef19145e37bc533ddff42f69e004ea20`. [Standard timing](results/head-aligned-official.json) · [Independent timing](results/head-aligned-sealed.json) · [Direct comparison](results/head-aligned-direct.json) · [Cached trajectories](results/head-aligned-b4.json) · [Installation](results/head-aligned-portable.json)

```sh
"$WORKER_PYTHON" -Bm evidence.fivefold.head_alignment "$PARENT_RUN" "$RECIPE_ID" \
  search-alignment.json --export "$FACTORS"
export AXONMILL_HEAD_ALIGNMENT="$FACTORS/ridge0.1-rank128.safetensors"
python -Bm evidence.fivefold.alignment_catalog "$PARENT_CATALOG" "$AXONMILL_HEAD_ALIGNMENT" \
  aligned.json --parent "$PARENT_STRATEGY"
```

Load the generated `-aligned` strategy through the normal package builder. The fitted tensors carry the parent package fingerprints. Compilation verifies the source and weight files, and admission checks the preceding recipe and binding order. Refit and remeasure on a new model.

### Singleton DeltaNet value tiling on SM120

The RTX 5060 Ti has 36 SMs. FlashInfer 0.7.3 restricts its public experimental CuTe recurrence to a 156-SM device. The operator study calls the low-level SM120 kernels explicitly, with real normalized activations and log gates captured at layers 0 and 12. Each timing includes producing the BF16 output and the FP32 final state into caller-owned buffers. Against the deployed recurrence, the 64-channel value tile measured 32.9 versus 42.8 µs at 290 tokens and 86.0 versus 123.8 µs at 1,024 tokens, both at batch one. At batch four, the deployed recurrence won at both lengths. Across all eight cases, the largest relative L2 differences were 0.00285 for output and 0.00236 for recurrent state. [Operator measurements and model fingerprints](results/recurrent-vtiles.json)

The package selector maps the successful singleton measurements to warm graph capacities of 320 and 1,024. At replay a persistent device length slot masks decay and update gates past the actual request end. Each graph owns its scratch tensors, shared by the 18 sequential recurrent layers. The adapter pins FlashInfer, the SM count, the source of the graph adapter and the recurrent kernel wrapper. Other batch sizes retain the parent path.

The fixed-memory worker started at the existing 6,524 MiB total GPU grant. Both capacities ran across 12 held-out single-request prefixes. After an unrelated request filled the entire graph, replaying each shorter prefix preserved its logits and every exported cache tensor exactly. Eight subsequent teacher-forced decode steps yielded mean BF16-to-candidate KL of 0.22578 flat and 0.50332 agent on this small stress set. The hardware-packed parent scored 0.21532 and 0.61998 on the same steps. The largest individual candidate step on this set was 7.018. [Request ownership, dirty-tail replay and step-by-step KL](results/recurrent-vtile-replay.json)

Nine alternating timing trials against the same hardware-packed parent measured +4.65% short/b1 and +8.41% long/b1 prefill throughput. Batch-four prefill measured −1.72% short and +0.07% long on the existing route. On the standard BF16 matrix, prefill ranged from 3.174× to 3.879× and decode from 5.222× to 6.310×. In 110.99 seconds the uncached full-vocabulary check reproduced the parent's per-record KL on all 512 records, with bank means of 0.11604 flat and 0.48054 agent. The cached singleton check above exercises the changed path. [Interleaved timings](results/recurrent-vtile-direct.json) · [Standard BF16 matrix](results/recurrent-vtile-official.json) · [Full-vocabulary bank](results/recurrent-vtile-exact.json) · [Grouped bank](results/recurrent-vtile-independent.json)

An independent warm MuxRT run measured 3.888×, 3.258×, 3.672× and 4.013× prefill in short/b1, short/b4, long/b1 and long/b4 order. Decode ratios were 6.402×, 5.604×, 6.067× and 5.266×. The 32-record-per-bank cached singleton check returned mean KL 0.21432 flat and 0.20803 agent. A fresh MuxRT installation verified all 56 files and reproduced the nine recorded token IDs. The artifact is retained under fingerprint `a983f480072d07dd7f93c46b82605361ddc3b5445106535f8e8d1c89a42f3714`. [Warm BF16 matrix](results/recurrent-vtile-sealed.json) · [Batch-four generation](results/recurrent-vtile-b4.json) · [Portable package](results/recurrent-vtile-portable.json)

```sh
"$WORKER_PYTHON" -Bm evidence.fivefold.recurrent_vtiles "$RUN" "$PACKAGE" recurrent.json
python -Bm evidence.fivefold.recurrent_catalog "$PARENT_CATALOG" "$PACKAGE" \
  recurrent.json recurrent-catalog.json --parent "$PARENT"
```

### Normalization and rotary fusion for full-attention prefill

A Triton operator takes the existing BF16 query/gate, key and value projections. It normalizes Q and K per head, rotates the configured channels, and writes head-major queries plus decode-ready K/V. The gate stays in its original projection. The operator preserves the two BF16 multiply roundings before the rotary sum. Tests captured the first and last full-attention layers with real model activations on short and long prompts at batches one and four.

One row and four warps per program reproduced every reference Q, K and V element in all eight cases. Relative to separate normalization, rotation and cache copies it was 3.17–4.29× faster. On long/b4 the first measured layer took 0.142 ms versus 0.490 ms. Larger tiles sometimes changed the reduction result. These timings cover preparation of projected inputs. The retained recurrence package and its full-model speed table use the preceding attention implementation. Run `python -m evidence.fivefold.prefill_rotary RUN PACKAGE OUTPUT` in the measured GPU environment. [Timings, tile configurations and mismatch counts](results/prefill-rotary.json)

The deployable variant accepts runtime sequence lengths. A second sweep added 256-token crops and tested its launch configuration at twelve layer/input combinations. The one-row/four-warp kernel reproduced every Q, K and V element and measured 2.97–3.97× faster for the preparation step. The final compiler stage verifies the two upstream forward sources and installs the kernel in the ordinary prefill and captured prefix paths. It uses the existing RoPE tables and writes directly into the graph's cache export buffers. The search-only schedule covers lengths 256–1,024 at batches one and four. Small-row decode and unsupported layouts follow the existing operators. [Dynamic-length kernel timings](results/prefill-rotary-dynamic.json)

The stage bound all six full-attention layers in MuxRT. Nine interleaved comparisons against the retained singleton recurrence package measured prefill speedups of 1.043×, 1.042×, 1.040× and 1.035× on short/b1, short/b4, long/b1 and long/b4. Standard BF16 speedups for the full model were 3.784× prefill and 5.812× decode. Complete full-vocabulary bank means remained 0.11604 flat and 0.48054 agent, with identical KL for every corresponding record of the parent. [Interleaved trials](results/prefill-rotary-direct.json) · [Standard matrix](results/prefill-rotary-official.json) · [Exact KL](results/prefill-rotary-exact.json) · [Grouped KL](results/prefill-rotary-independent.json)

The independent warm BF16 comparison measured 4.057×, 3.341×, 3.844× and 4.168× prefill in short/b1, short/b4, long/b1 and long/b4 order. Decode reached 6.411×, 5.695×, 6.298× and 5.234×. At widths 100, 302 and 1,024 with batches one and four, each of the 48 exported cache tensors and every vocabulary logit at all nine steps matched the parent element for element. An intervening request preserved the original request's cache. An empty-cache install verified all 57 files and reproduced nine reference tokens. The archive fingerprint is `e5b4b2bdfff55de2c0fa23375ddd9f980ff7d010491d772c93566b94f67aa29f`. [Warm BF16 matrix](results/prefill-rotary-sealed.json) · [Cache and logit replay](results/prefill-rotary-replay.json) · [Batch-four cached KL](results/prefill-rotary-b4.json) · [Installation receipt](results/prefill-rotary-portable.json)

```sh
"$WORKER_PYTHON" -Bm evidence.fivefold.prefill_rotary "$RUN" "$PACKAGE" rotary-timing.json
python -Bm evidence.fivefold.rotary_catalog "$PARENT_CATALOG" "$PACKAGE" \
  rotary-timing.json rotary-catalog.json --parent "$PARENT"
```

### Expanding precision coverage

Seven alternating warm worker measurements per role compared wider four-bit input projections with BF16. These prefill timings exclude compilation and use the generation path before attaching any head adjustment. Independent validation within the search bank measured the actual quantized network, followed by the rank-128 correction trained on different episodes.

| Four-bit MLP / DeltaNet input pairs | Short b1 | Short b4 | Long b1 | Long b4 | Search KL, flat / agent after correction |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12 / 12 | 3.50× | 3.82× | 3.36× | 3.94× | 0.0751 / 0.3705 |
| 24 / 18 | 3.49× | 3.43× | 3.51× | 4.14× | 0.1216 / 0.5294 |

The full-coverage option missed both the prefill threshold and the search trajectory KL threshold. Expanding coverage over these two projection families alone did not achieve fivefold throughput on this device. [12/12 samples and timings](results/precision-frontier-12-12.json) · [24/18 samples and timings](results/precision-frontier-24-18.json)

Signed Hadamard rotations in groups of 16 and 64 were also applied to both sides of each calibrated MLP gate/up product. On the earlier native FP8 reference with 24 compensated gates, the two rotations returned agent search KL 0.684 and 0.679 respectively. Neither passed the trajectory threshold. The experiment preserved the model dimensions and measured the final vocabulary distributions. [16-channel results](results/svd-hadamard16.json) · [64-channel results](results/svd-hadamard64.json)

A separate study fitted 512-dimensional output subspaces to 42 MLP down and recurrent output projections in the full-width six/six model. The fit uses real quantized-model outputs and ranks layers by discarded calibration energy. Two FP8 matmuls implement each selected projection. A representative MLP down projection took 0.136 ms at 4,096 rows, compared with 0.180 ms for the original FP8 projection. On held-out complete vocabulary distributions, applying the four lowest-loss substitutions raised flat/agent KL from 0.0278/0.3212 to 0.0938/0.4786. Twelve substitutions exceeded 0.5 on the agent bank, and substituting all 42 exceeded 1.0 in both banks. No production recipe includes this approximation. [Layer choices, timings and full-model scores](results/output-subspace-512.json)

## Retained candidate with fused BF16 gates and calibrated FP8 outputs and inputs

On Qwen3.5-0.8B and SM120, the full-depth package achieved **3.424× prefill and 5.909× decode** in the standard MuxRT run. Independent warm replay reached **3.311× and 5.828×**. All four decode shapes exceed 5×. Prefill still needs a 31.5% aggregate time reduction at the measured BF16 rate. The release selector kept BF16. [Standard timing](results/fused-gates-official.json) · [Sealed warm replay](results/fused-gates-sealed.json)

| Prompt | Batch | Standard prefill | Standard decode | Warm prefill | Warm decode | Prefill vs. preceding six/six | Isolated gate fusion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Short | 1 | 3.436× | 6.469× | 3.465× | 6.220× | +5.9% | +5.9% |
| Short | 4 | 3.350× | 5.764× | 2.821× | 5.604× | +6.8% | +18.5% |
| Long | 1 | 3.225× | 6.332× | 3.225× | 6.239× | +2.5% | +2.5% |
| Long | 4 | 3.701× | 5.163× | 3.812× | 5.304× | +1.2% | +1.1% |

Phase aggregates are geometric means over the four shapes. In the separate warm BF16 comparison, short/b4 ran in 16.12 and 16.20 ms on two measured repeats and in 25.85 and 24.91 ms on the other two. That panel's aggregate prefill ratio dropped from the preceding package's 3.381× to 3.311×. Both packages are retained for comparison. [Per-repeat timings](results/fused-gates-sealed.json)

The final two columns use nine alternating repetitions on matching held-out inputs. The isolation control retains all calibrated weights and rebuilds the convolution binding with separate BF16 gate operations. The shared kernel computes two 16-head projections, their BF16 rounding, sigmoid and log decay. Its layer-zero outputs matched both reference arrays exactly at five tested row counts. Across 18 recurrent layers, admission prepares three gate tile variants. The optimized worker loaded in 17.16 s, versus 5.24 s for BF16. [Head-to-head timing](results/fused-gates-direct.json) · [Identical-weight control](results/fused-gates-isolated.json) · [Kernel sweep](results/prefill-gate-products.json)

Exact forward KL on **all 248,320 logits at each of 498,433 positions** averaged **0.06135 flat and 0.43641 agent**. Per-record KL exceeded 0.5 for 9 of 320 flat records and 66 of 192 agent records. Exact scoring took 110.4 s and the independent grouped service pass took 94.3 s. On mixed batch-four requests for a separate 32 records per bank, the first prediction averaged 0.0000700 and 0.0000236 respectively. The next eight cached steps averaged 0.16613 and 0.10857. [Exact KL](results/fused-gates-exact.json) · [Grouped KL](results/fused-gates-independent.json) · [Batch-four generation](results/fused-gates-b4.json)

The long/b4 warm trace spans 53.67 ms, including 21.69 ms exclusively in native FP8 GEMMs and 2.79 ms exclusively in the fused four-bit GEMMs. Its BF16 trace implies a 39.66 ms fivefold budget. Trace durations represent one warmed service window per shape. [Device intervals](results/fused-gates-activity.json)

The alternative FlashInfer B12x tile sweep also used the deployed per-projection scale in its FP32 epilogue, before rounding to BF16. At 320 rows the fastest tile beat cuBLASLt by 24.7% for gate/up and 16.4% for QKV. At 4,096 rows those ratios fell to 0.960× and 0.932×. A single switch to the short-prompt backend would therefore slow these two long products. This is a captured operator benchmark, run separately from the service measurements above. [All legal tiles, measured errors and scale values](results/scaled-b12x-tactics.json)

The candidate retains all 24 layers, all heads and every FFN channel. Six MLPs and six DeltaNet blocks use the fitted four-bit projections during prefill. Its 84 frozen-scale FP8 refits change prefill weights after the small-row decode weights have been packed. MuxRT installed the standalone 49-file package from an empty cache and reproduced all 9 expected token IDs. Artifact fingerprint `e5803c4d5e1207a513f79cdba6b2c4da3526f97340d29d9fa7b477c1d04e99db`. [Installation and calibration fingerprints](results/fused-gates-portable.json)

**Reproduction.** Use the six/six calibration instructions below to produce the MLP and DeltaNet files. Fit the FP8 output overlay on that six/six package, then build the eight/nine control described below using the fitted output file. Fit its remaining attention inputs to produce the combined 84-projection calibration. For a different checkpoint, its projection names, shapes, weights, input samples and target-device kernels must be checked again.

```sh
"$WORKER_PYTHON" -m evidence.fivefold.fp8_error_feedback "$SIX_RUN" "$SIX_ID" \
  output-search.json --export "$OUTPUT_FIT"
"$WORKER_PYTHON" -m evidence.fivefold.fp8_error_feedback "$EIGHT_NINE_RUN" "$EIGHT_NINE_ID" \
  input-search.json --scope attention-input --export "$AXONMILL_FP8_FEEDBACK"
"$WORKER_PYTHON" -m evidence.fivefold.svd_catalog profiles/full-depth-cuda.json \
  "$AXONMILL_SVD_CALIBRATION" gate-catalog.json --parent fused-prefill-gate-stack --counts 6
"$WORKER_PYTHON" -m evidence.fivefold.svd_catalog gate-catalog.json \
  "$AXONMILL_SVD_GDN_CALIBRATION" pair-catalog.json --parent compensated-gate-6 --counts 6
python -m evidence.fivefold.feedback_catalog pair-catalog.json "$AXONMILL_FP8_FEEDBACK" \
  "$CATALOG" --parent compensated-gdn-6
```

Run strategy `compensated-gdn-6-fp8-feedback` and verify it with `archive --measure-independent`, `exact_bank`, and `probe --sealed --stage confirm`. To retain the package, supply those exact and sealed reports to `python -m evidence.fivefold.retain --help`. It checks the calibration digests, both bank means, the timing package hashes and a fresh service replay. [Archive command](retain.py)

## Preceding six-gate, six-DeltaNet candidate

The full 24-layer model with joint compensated FP4 QKV/Z in six DeltaNet blocks reaches **3.278× prefill and 5.799× decode** against BF16 on the standard panel. Independent warm timing gives **3.381× and 5.889×**. All four decode cases cross 5×. Standard prefill still needs a 34.4% reduction in aggregate elapsed time at the measured BF16 rate. The release selector kept BF16. [Standard measurements](results/gdn-pair-six-official.json) · [Sealed independent replay](results/gdn-pair-six-sealed.json)

| Prompt | Batch | Standard prefill | Standard decode | Warm prefill | Warm decode | Prefill vs. preceding six-gate package |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Short | 1 | 3.222× | 6.136× | 3.475× | 6.269× | +1.2% |
| Short | 4 | 3.131× | 5.739× | 3.167× | 5.754× | +8.1% |
| Long | 1 | 3.144× | 6.288× | 3.145× | 6.323× | +1.6% |
| Long | 4 | 3.641× | 5.107× | 3.777× | 5.273× | +1.7% |

The last column compares both optimized packages directly on the same held-out prompts over nine repeats. Decode ratios ranged from 0.9977 to 1.0035. The joint projection alone took 0.295 ms for 4,096 rows, down from 0.459 ms for separate FP8 products. The two downstream kernels read strided QKV and Z views directly. Both eager prefill and the singleton CUDA graph use these weights. The optimization retains all layers, heads and intermediate channels. [Direct package comparison](results/gdn-pair-six-direct.json) · [Layer timing and calibration](results/gdn-fp4-pair.json)

Exact forward KL averaged **0.07349 flat and 0.47584 agent** over 498,433 real positions and 248,320 vocabulary entries. Individual record means exceeded 0.5 for 11 of 320 flat records and 74 of 192 agent records. The full-vocabulary replay took 110.3 s; the separate top-127-plus-tail service pass took 94.0 s. In mixed batch-four generation on 32 additional records per bank, the first prediction averaged 0.0000696 flat and 0.0000140 agent, and the next eight cached positions averaged 0.17268 and 0.11448. [Exact scores](results/gdn-pair-six-exact.json) · [Grouped service scores](results/gdn-pair-six-independent.json) · [Mixed batch-four replay](results/gdn-pair-six-b4.json)

The retained MuxRT artifact is `13d10a7a7fd46d8abd02271b0e23317ab37bd9ee92a964183594abc0407d44d5`. A new service cache installed the standalone package and reproduced all nine token IDs recorded for a 290-token prompt. To rebuild, start from the preceding six-gate package and catalog below. Set `GATE_RUN` and `GATE_ID` to that run and recipe. Supply its original MLP calibration via `AXONMILL_SVD_CALIBRATION`. Choose a new file for `AXONMILL_SVD_GDN_CALIBRATION`. The following commands fit and export the recurrent factors and extend that catalog. Run the resulting strategy `compensated-gdn-6` with the original settings. Recalibrate on the target checkpoint and repeat independent timing and fidelity checks on its deployment hardware. [Fresh installation replay](results/gdn-pair-six-portable.json)

```sh
"$WORKER_PYTHON" -m evidence.fivefold.gdn_fp4_pair "$GATE_RUN" "$GATE_ID" \
  recurrent-search.json --export "$AXONMILL_SVD_GDN_CALIBRATION"
"$WORKER_PYTHON" -m evidence.fivefold.svd_catalog "$GATE_CATALOG" \
  "$AXONMILL_SVD_GDN_CALIBRATION" "$CATALOG" --parent compensated-gate-6 --counts 6
```

Two separate experiments inform the next round. Error compensation across adjacent 16-channel weight blocks reduced agent search KL from 0.44191 to 0.42216 for twelve converted MLPs. Converting all 24 still reached 0.65530. These calibration results used 12 held-out search episodes per bank and the first 2,048 positions. The retained package above uses its original MLP factors. A separate cuSPARSELt 2:4 FP8 test removed half the coefficients in each group of four and measured pre-encoded operands. At 4,096 rows the four measured projections gained only 3.4–9.5% over dense FP8 using the searched algorithm with default split-K. The retained package keeps dense coefficients. [Correlated FP4 fit](results/svd-correlated-model.json) · [Previous fit](results/svd-regression-model.json) · [Sparse and dense products](results/sparse-fp8-products.json)

### Frozen-scale FP8 weight fitting and the rejected eight/nine package

Calibration fitted the 24 MLP down projections, 18 DeltaNet output projections and six attention output projections. Each group of 16 input columns was rounded to E4M3 at the original tensor scale. The remaining columns absorbed its reconstruction error using the covariance of the actual quantized inputs. On the six/six package, two 12-episode search checks gave 0.02830 flat and 0.33670 agent, down from 0.03424 and 0.37387. Adding an explicit regression for the original input's quantization error raised the respective means to 0.03810 and 0.36122. All three measurements used the same kernel and scale. The deployment overlay changes prefill codes in place after decode has packed its weights. [Per-record comparison](results/fp8-output-feedback.json) · [Fitting script](fp8_error_feedback.py)

With the output fit, eight compensated MLPs and nine compensated DeltaNet inputs reached **3.300× prefill and 5.818× decode** on the standard screen. The warm panel gave **3.240× and 5.832×**. On 512 independent records, grouped agent KL of 0.48743 passed the nominal threshold, but full-vocabulary agent KL was **0.51441**. Exact flat KL was 0.07012. This disqualified the package. Against the six/six package, measured short/b4 prefill throughput also fell 16.3% across nine alternating repeats. [Standard](results/feedback-98-official.json) · [Sealed timing](results/feedback-98-sealed.json) · [Grouped KL](results/feedback-98-independent.json) · [Exact KL](results/feedback-98-exact.json) · [Mixed batch-four logits](results/feedback-98-b4.json) · [Direct comparison](results/feedback-98-direct.json)

Fitting the remaining 36 FP8 attention inputs on this eight/nine control lowered search agent KL from 0.40885 to 0.38213 while flat KL rose from 0.03138 to 0.03880. The combined calibration carries forward the 48 fitted outputs and adds the 36 disjoint Q/K/V and DeltaNet input projections. [Attention-input search](results/fp8-attention-feedback.json)

### FP4 input layouts and sequential fitting

The input-layout study replayed the same 12 unseen search episodes per bank, scoring each prefix through position 2,048. It tested power-of-two channel equalization, ordering channels by their RMS before forming 16-element scale groups, and both changes together. With twelve compensated MLPs, agent mean KL was 0.43478, 0.43362 and 0.42160 respectively, compared with 0.42216 in the original layout. No tested layout brought the 24-MLP variant under 0.5. No layout change was deployed. [Equalized](results/svd-channel-balanced.json) · [Reordered](results/svd-channel-ordered.json) · [Both](results/svd-channel-balanced-ordered.json)

A separate forward sweep collected the input actually reaching each MLP after fitting all preceding MLPs. It fitted the BF16 correction to the student's local projection target, to the aligned BF16 teacher target, or to a 50/50 blend. With twelve selected MLPs the agent means were 0.40284, 0.50485 and 0.42139 respectively. With all 24 they were 0.65595, 0.64190 and 0.62204. All three search sweeps used the same fit and check episode IDs as the layout controls. To reproduce, pass `--fit-method correlated-residual` and either `--input-layout` or `--teacher-mix` to `evidence.fivefold.svd_model`. [Student targets](results/svd-sequential-0.json) · [Teacher targets](results/svd-sequential-1.json) · [50/50 blend](results/svd-sequential-0.5.json)

## Preceding six-gate candidate with admission-prepared DeltaNet kernels

This candidate retains the complete model and six compensated FP4 gate/up projections. It reaches **3.260× prefill and 5.835× decode** in standard MuxRT testing. An independent alternating warm replay gives **3.348× and 5.867×**. Every decode case passes 5×. Prefill needs another 34.8% reduction in aggregate time at the same BF16 throughput. The release selector kept BF16. [Standard token rates](results/normalized-gdn-ready-official.json) · [Sealed timing and package hashes](results/normalized-gdn-ready-sealed.json)

| Prompt | Batch | Standard prefill | Standard decode | Warm prefill | Warm decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short | 1 | 3.189× | 6.221× | 3.341× | 6.204× |
| Short | 4 | 3.202× | 5.738× | 3.276× | 5.792× |
| Long | 1 | 3.099× | 6.280× | 3.109× | 6.140× |
| Long | 4 | 3.568× | 5.170× | 3.692× | 5.369× |

The worker prepares nine fused convolution variants across 18 DeltaNet layers. It also prepares the two singleton text graphs. Load took 18.87 s versus 5.21 s for BF16. First long/b4 prefill took 52.27 ms, down from 209.84 ms on the unprepared fusion; the second standard round took 50.8 ms. The cold-cache protocol started with no fused convolution binaries and retained the other operators' installed caches. [Admission, artifact IDs and first requests](results/normalized-gdn-ready-admission.json) · [Isolated cold compilation](results/gdn-conv-admission.json)

Exact KL is **0.05993 flat and 0.44009 agent** across all 498,433 positions in 512 records. Exactly 9 of 320 flat records and 61 of 192 agent records exceed 0.5 individually. The independent grouped MuxRT pass took 94.4 s and the full-vocabulary pass took 110.5 s. Each of the 512 exact per-record means equaled the previous six-gate result. On 32 separate records per bank in mixed batch-four requests, the first prediction averaged 0.0000263 flat and 0.0000151 agent. The next eight cached positions averaged 0.17245 and 0.10757. [Independent scoring](results/normalized-gdn-ready-independent.json) · [Exact scores and package fingerprints](results/normalized-gdn-ready-exact.json) · [Batch-four service logits](results/normalized-gdn-ready-b4.json)

On long/b4 the warmed candidate spans 54.13 ms of GPU activity and gaps, versus a 39.72 ms fivefold budget in the matched BF16 trace. Native FP8 GEMMs occupy 24.30 ms exclusively. Halving those intervals alone would leave 41.98 ms. The fused convolution accounts for 4.39 ms and the recurrent kernel for 4.58 ms. The unfused FP8 reference previously spent 4.43 ms in convolution plus 2.89 ms in separate Q/K normalization. The trace uses one warmed request per shape. [Current CUPTI traces](results/normalized-gdn-ready-activity.json) · [Prepared FP8 traces](results/prepared-native-activity.json)

To reproduce, run the residual-regression calibration below, then generate the six-gate catalog with the normalized DeltaNet parent. The model package embeds the selected weights, corrections, operators, architecture, tokenizer and chat template. Its measured MuxRT artifact fingerprint is `11f046283c12dc7d0d77750089403f442643d19314f0afb63eb269f1116af6ec`. A fresh MuxRT cache installed the retained 45-file package from a separate directory and reproduced all nine generated tokens for a 290-token prompt. For another checkpoint, fit its own weights and activations and regenerate the projection ranking. [Exported package replay](results/normalized-gdn-ready-portable.json)

```sh
"$WORKER_PYTHON" -m evidence.fivefold.svd_catalog profiles/full-depth-cuda.json \
  "$CALIBRATION" "$CATALOG" --counts 6 --parent normalized-gdn-stack
```

## Fusing DeltaNet convolution and Q/K normalization

FlashInfer 0.7.3 materializes normalized Q and K in a separate CUDA kernel on SM120. The opt-in `normalized-gdn-stack` computes four-tap causal convolution, SiLU and per-head Q/K normalization in one pass over the projected QKV rows. The V plane receives the original SiLU output. The operator preserves the two BF16 rounding points and supplies the original projected history to the convolution cache. Cached decode keeps its own normalization. On first-layer checkpoint activations, all three chosen output planes matched the separate kernels element for element on all four measured shapes. Long/b4 took 0.263 ms versus 0.442 ms per layer. A separate context-parallel DeltaNet trial was slower than serial recurrence across all four shapes. [Operator timings and accuracy](results/gdn-conv-norm.json) · [Context-parallel output, state and timing](results/gdn-context-parallel.json)

Adding the fusion to the retained six-gate package increased warm prefill throughput by 2.7%, 2.3%, 2.9% and 5.6% on short/b1, short/b4, long/b1 and long/b4 in a direct nine-repeat comparison. The first implementation reached **3.393× prefill and 5.917× decode** against original BF16 on the held-out warm panel. The standard screen, which includes the first request, reached only 2.593× prefill. Its first long/b4 round took 209.8 ms and its second took 50.6 ms. All 512 independent per-record exact KL means matched the six-gate package. [Direct comparison](results/normalized-gdn-matched.json) · [Standard run](results/normalized-gdn-official.json) · [Sealed replay](results/normalized-gdn-sealed.json) · [Grouped KL](results/normalized-gdn-independent.json) · [Exact KL](results/normalized-gdn-exact.json) · [Batch-four service quality](results/normalized-gdn-b4.json)

The admission implementation prepares each supported convolution specialization once per layer geometry, with the sequence length passed at runtime. In an empty Triton cache, nine variants took 1.672 s to prepare for batches 1–4 and context 4,096. Eight first calls at different lengths and batches loaded zero additional variants. [Cold-cache replay](results/gdn-conv-admission.json) · [Reproduction script](gdn_admission.py)

## Residual-regression FP4 gate projections

Before the DeltaNet fusion, standard prefill reached **3.168×** for the six-gate package `35856ecd9bb73569`. It keeps all 24 layers, heads and feed-forward channels. Six MLPs use NVFP4 gate/up weights with rank-32 BF16 corrections for wide prefill. Decode uses the same W4A8 operators as the prepared FP8 package. Both FP4 variants below passed the independent bank-mean KL policy. All four standard prefill cases remain below 5×, so the release selector kept BF16.

| Compensated MLPs | Standard prefill / decode | Sealed warm prefill / decode | Full-vocabulary KL, flat / agent | Records above 0.5 |
| ---: | ---: | ---: | ---: | ---: |
| 6 | 3.168× / 5.762× | 3.274× / 5.924× | 0.05993 / 0.44009 | 9 / 320 flat, 61 / 192 agent |
| 8 | 3.165× / 5.843× | 3.260× / 5.924× | 0.06488 / 0.46216 | 9 / 320 flat, 70 / 192 agent |

The independent timing alternated the two packages on held-out prompts. Six-gate prefill speedups were 3.411× (short/b1), 3.186× (short/b4), 3.014× (long/b1) and 3.506× (long/b4). The slowest warm decode case reached 5.363×. Each exact quality pass evaluated 498,433 positions over the entire 248,320-token vocabulary in 111 seconds. On 32 separate records per bank with batch-four cached generation, six-gate first-prediction KL was 0.0000263 flat and 0.0000151 agent. The following cached steps averaged 0.17245 and 0.10757. [Six-gate standard](results/svd-regression-6-official.json) · [Sealed timing](results/svd-regression-6-sealed.json) · [Independent grouped KL](results/svd-regression-6-independent.json) · [Exact KL](results/svd-regression-6-exact.json) · [Batch-four cached logits](results/svd-regression-6-b4.json)

The eight-gate package `ea574dcfbff0153a` has a 35.5 MiB overlay, versus 26.6 MiB for six gates. The extra two conversions raised both bank means and gave no measured aggregate prefill advantage. The prepared FP8 package below remains the lower-KL option. [Eight-gate standard](results/svd-regression-8-official.json) · [Sealed timing](results/svd-regression-8-sealed.json) · [Independent grouped KL](results/svd-regression-8-independent.json) · [Exact KL](results/svd-regression-8-exact.json)

## Prepared singleton graphs with native FP8 prefill

The retained full-depth package is `7c5ff3d5f719a727`, strategy `prepared-native-text-stack`. This package prepares two singleton prefill graphs at worker admission (320 and 1,024 tokens), routes direct GEMM outputs to native MXFP8 from 192 rows and tiles long feed-forward products in 1,024-row blocks. It retains all 24 layers, attention heads and FFN channels. Standard MuxRT throughput was **3.113× prefill and 5.842× decode** relative to original BF16. A separate alternating replay of the sealed package gave **3.231× and 5.905×** on warm requests. Every measured decode shape passed 5×. Every prefill shape fell short and the release gate retained BF16. [Standard token rates](results/prepared-native-official.json) · [Paired sealed timing and package hashes](results/prepared-native-sealed.json)

| Prompt | Batch | Standard prefill | Standard decode | Sealed warm prefill | Sealed warm decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short | 1 | 3.063× | 6.365× | 3.359× | 6.269× |
| Short | 4 | 3.139× | 5.729× | 3.163× | 5.796× |
| Long | 1 | 2.948× | 6.248× | 2.955× | 6.305× |
| Long | 4 | 3.312× | 5.112× | 3.470× | 5.307× |

The first measured short singleton prefill after admission took **6.86 ms**, versus **36.19 ms** for BF16. Worker load took **16.96 s** versus **5.20 s** for BF16. Preparing the two graph capacities accounted for **5.16 s** of optimized worker startup. [Worker admission and allocation](results/prepared-native-admission.json)

Exact forward KL over 248,320 vocabulary entries at each of 498,433 real positions averaged **0.05038** on 320 flat records and **0.41397** on 192 agent records. Each record contributes its mean over real positions, and each record has equal weight within its bank. Nine flat records and 52 agent records individually exceeded 0.5. Collapsing the complement of the teacher's top 127 tokens into one bucket gave 0.04687 and 0.39389. The independent exact scorer replayed both package models in one process and its grouped control differed from the paired MuxRT scorer by less than 0.0000006 per record. The exact replay took 111 s on this GPU. [Full-distribution replay](results/prepared-native-exact.json) · [Independent MuxRT scoring](results/prepared-native-independent.json)

Separate service-path checks ran different prefix lengths in the same batch, and scored the first prediction after prefill separately from subsequent cached positions. At batch one, first-prediction mean KL was 0.0000190 flat and 0.0000178 agent. Subsequent cached means were 0.16903 and 0.10768. At batch four, first-prediction means were 0.0000301 and 0.0000159. Subsequent means were 0.16985 and 0.11349. Each test selected 32 records per bank. [Batch one](results/prepared-native-b1.json) · [Batch four](results/prepared-native-b4.json)

On long/b4 the candidate's native FP8 GEMMs accounted for 26.40 ms of the 57.89 ms GPU kernel span. Halving these intervals with everything else held constant would leave 44.69 ms, versus a 39.66 ms budget for 5× the corresponding BF16 trace. Thus this shape also needs savings outside these GEMMs or greater GEMM acceleration. The short/b1 candidate span was 7.42 ms with 0.69 ms between kernels. [CUPTI traces by phase and shape](results/prepared-native-activity.json)

Use `--only prepared-native-text-stack` in the catalog build below. Run the independent archive before exact replay. The exact scorer checks the package and panel hashes against that archive. Reusing the approach on another checkpoint requires separately validating its operator geometry, quantization errors and warmed shapes on the deployment device.

```sh
"$WORKER_PYTHON" -m evidence.fivefold.archive "$RUN" prepared-native-text-stack "$RECEIPTS" --measure-independent
"$WORKER_PYTHON" -m evidence.fivefold.probe "$SOURCE" "$RUN" profiles/full-depth-cuda.json \
  prepared-native-text-stack "$FRESH_OUTPUT" --sealed --stage confirm --samples-per-bank 32
"$WORKER_PYTHON" -m evidence.fivefold.exact_bank "$RUN" 7c5ff3d5f719a727 "$EXACT_OUTPUT_JSON"
```

### Fused graph inputs and interleaved cache checks

The opt-in `fused-prefix-norm-stack` writes FP8 codes directly from RMS normalization. Recurrent gate projections also receive the rounded BF16 activation. For intermediate MLP inputs, the same kernel first writes the rounded residual back into graph-owned hidden storage. Nine alternating timing repetitions against the retained package gave singleton prefill ratios of 1.010× short and 1.011× long. The batch-four paths were unchanged. The rebuilt BF16 comparison measured 3.195× prefill and 5.880× decode. [Head-to-head timing](results/fused-prefix-norm-ab.json) · [Rebuilt BF16 comparison](results/fused-prefix-norm-screen.json)

We replayed ten independent agent prefixes of length 191 to 1,025, including graph fallbacks. Each run interleaved another request and then teacher-forced eight cached steps. Comparing the retained and newly fused paths found zero full-vocabulary KL at all 90 positions. Comparison to BF16 exposed large errors on particular records. At a 301-token OpenHands prefix, the retained graph gave 5.838 KL at prefill and a peak of 14.243 over eight cached steps. The ordinary entry using the same quantized weights reached 4.765 and 17.013. These positions were deliberately selected to exercise cache boundaries and are separate from the bank means. [Original BF16, ordinary, retained and fused logits](results/prefix-reference-attribution.json) · [Graph-versus-ordinary routing](results/fused-prefix-norm-parity.json)

### Calibrated four-bit down projections

A hardware-compatible block fit propagated weight error using the covariance of quantized SwiGLU activations from 12 calibration episodes per bank. On six other search episodes per bank, agent relative output RMS fell from 0.109 to 0.090 at layer 0, from 0.121 to 0.103 at layer 9, and from 0.125 to 0.103 at layer 21. Flat RMS rose from 0.109 to 0.116 at layer 0 and moved by less than 0.003 at the other two layers. Adding an explicit ridge correction for activation quantization increased flat error at all three layers. These measurements describe individual down projections. The retained package uses FP8 for them during prefill. [Experiment and sample IDs](results/activation-fit-down.json) · [Replay script](activation_fit.py)

A separate test used 24 development episodes per bank for fitting and 12 more per bank to check three layers. Moving channels with similar RMS or co-activation into the same 16-channel FP4 block increased held-out output error at all three layers in both banks relative to the original order. At 1,208 rows the original fitted FP4 SwiGLU/down path took about 0.068 ms against 0.081–0.082 ms for deployed FP8, while explicitly permuting the input raised FP4 time above 0.17 ms. [Channel layouts, sample identities and native timings](results/down-channel-groups.json)

### Correcting selected output channels in one native FP4 GEMM

For each high-error 16-channel block, append two groups to the down projection: the original quantized SwiGLU values and the quantized difference from BF16. An offline ridge fit absorbs both errors into the extra columns of the same weight matrix. The runtime launches one fused SwiGLU/packing kernel and one expanded FP4 GEMM. The decoder and hidden widths stay fixed. The encoder reads selected blocks directly from the existing SwiGLU pair. After fitting 24 distinct episodes per bank, a 256-channel correction reduced held-out agent relative output RMS from 0.091 to 0.075, 0.102 to 0.084, and 0.105 to 0.079 at layers 0, 9 and 21. At 4,096 rows the corresponding operator took 0.290–0.295 ms versus 0.363–0.364 ms for FP8; FP8 had lower output error. These are per-operator results. [Per-layer inputs, errors and timing](results/down-residual-columns.json)

The first packaged selection enabled 256 correction channels at layers 20, 18 and 17, based on a previous down-projection sensitivity ranking. MuxRT's fixed-memory startup initially failed while capturing temporary FP4 allocations. Allocating the activation codes, block scales and GEMM output during graph warmup fixed startup. The four-shape screen gave 3.522× prefill and 5.837× decode versus BF16. The full 512-record comparison measured exact forward KL of 0.11895 flat and 0.49246 agent across 498,433 positions and 248,320 classes in 111.0 s. Nine flat and 68 agent records exceeded 0.5 individually. [Standard matrix](results/residual-down3-official.json) · [Complete grouped replay](results/residual-down3-independent.json) · [Exact KL](results/residual-down3-exact.json)

Independent warm comparison gave 3.553× prefill and 5.785× decode. In nine interleaved trials against the hardware-packed parent, throughput changes for short/b1, long/b1 and long/b4 were +0.40%, +0.15% and +0.24% prefill. Short/b4 was 15.38% slower in aggregate, with several long trials; the median of paired throughput ratios was 0.950. The added stages consume part of the agent KL margin. The earlier hardware-packed candidate retains more KL margin and remains faster in the independent four-shape comparison. The new package is archived for reproducing the output projection trade-off. A clean MuxRT installation verified 58 files and reproduced nine generation tokens. [Direct parent comparison](results/residual-down3-direct.json) · [Warm BF16 comparison](results/residual-down3-sealed.json) · [Batched generation check](results/residual-down3-b4.json) · [Verified package](results/residual-down3-portable.json)

To repeat the model-level experiment on a compatible gated MLP, collect an independent development panel, rank down projections, and generate a catalog referencing a fingerprinted calibration. The last decoder is excluded because generation selects its last row. The additional columns preserve the activation and weight contracts at the MLP boundary. The ordinary, graph and tiled routes share one packed projection.

```sh
"$WORKER_PYTHON" -Bm evidence.fivefold.residual_down_catalog "$RUN" "$CANDIDATE" \
  "$DEVELOPMENT" "$DOWN_RANKING" "$PARENT_CATALOG" "$FACTORS" fit.json \
  --parent "$PARENT" --counts 3 6 --extra 256
export AXONMILL_DOWN_COLUMNS="$FACTORS"
```

### Fitted FP4 residual with a BF16 subspace

For gate/up, calibrate an output subspace on balanced flat and agent activations, retain its two factors in BF16 and pack the residual in NVFP4. On layer zero at 4,096 input rows, the complete FP8 projection took 0.395 ms. Uncompensated FP4 took 0.227 ms and FP4 with a fused 32-rank correction took 0.270 ms. Computing the same correction with separate BF16 matrix products took 0.828 ms. The fused 32-rank path reduced held-out agent relative projection RMS from 0.1048 to 0.0961. FP8 gave 0.0303. For this comparison both NVFP4 implementations consumed the same torchao activation packing; the fused path used FlashInfer 0.7.3, CuTe DSL 4.8.1 and an isolated CUDA 13.0 toolkit on SM120. [Fused products](results/svd-gate-products-fused.json) · [Separate correction](results/svd-gate-products.json)

An end-to-end precision sweep kept all 24 decoder layers and applied compensated FP4 to progressively more MLPs, in the order previously estimated from gate sensitivity. Twelve search episodes per bank calibrated the factors. Another twelve per bank supplied the test prefixes, scored over all vocabulary entries at every position up to 2,048 tokens. Mean flat/agent KL was **0.0169/0.3133** for the FP8 control, **0.0300/0.3422** for six compensated gates, **0.0431/0.4548** for twelve and **0.0731/0.7201** for all 24. These are calibration-panel comparisons, independent of the sealed 512-record verification above. [Per-episode scores and layer order](results/svd-model.json)

The first sealed twelve-gate package (`e74fb460eeffb475`) reached 3.164× prefill and 5.838× decode on the standard MuxRT screen, with four-bit residuals baked into a 54 MiB overlay. It failed the agent fidelity gate. Across the independent 512 records, grouped KL was 0.07934 flat and 0.53823 agent. Exact full-vocabulary KL was **0.08538 flat and 0.56695 agent**. The difference between calibration and confirmation changed the admission decision. [Standard speed and quality](results/svd12-official.json) · [Complete grouped scores](results/svd12-independent.json) · [Complete exact scores](results/svd12-exact.json)

The alternative `--fit-method residual-regression` refits both BF16 factors against the output that remains after applying the actual activation and weight quantizers. The covariance ridge centers the fit on the original subspace in poorly sampled directions. This keeps the same rank, tensor shapes and inference kernels. On the same twelve evaluation episodes per bank it reduced twelve-gate KL to 0.03682 flat and 0.44191 agent. With all gates converted, the agent result remained 0.69692. [Calibration sweep](results/svd-regression-model.json)

To build a measured selection on the recorded model, calibrate the factors against the frozen search panel and set the artifact path only for the offline catalog build. The sealed package contains the selected factors. The worker needs the SM120 FlashInfer, torchao and CuTe DSL versions recorded by the operator binding. The fused kernel ran with an isolated CUDA 13.0 toolchain. The prepared FP8 recipe uses the original environment. [Toolchain wheel versions and hashes](results/sm120-cuda13-toolkit.json)

```sh
"$WORKER_PYTHON" -m evidence.fivefold.svd_model "$RUN" 7c5ff3d5f719a727 \
  evidence/fivefold/results/kl-layer-sensitivity.json "$SWEEP_JSON" --fit-method residual-regression --export "$CALIBRATION"
export AXONMILL_SVD_CALIBRATION="$CALIBRATION"
"$WORKER_PYTHON" -m evidence.fivefold.svd_catalog profiles/full-depth-cuda.json "$CALIBRATION" "$CATALOG" --counts 6 8
```

Select `--catalog "$CATALOG" --only compensated-gate-6 --only compensated-gate-8` in the catalog build. The builder checks the calibration fingerprint against the source and FP8 overlay. The runtime uses the compensated gate during ordinary prefill, long tiled MLPs and captured singleton prefill, and preserves the small-row decode path. Select layers independently for another checkpoint and regenerate the calibration artifact and catalog.

On a separate BF16 fake-quantization control covering six search episodes per bank, no measured projection input exceeded the deployed FP8 clamp of ±112. Reducing the encoding gain from 4 to 0.125 changed mean agent KL from 0.2892 to 0.3890. The sample used up to 96 evenly spaced positions per prefix. It does not establish that clipping is absent on other inputs. [Activation peaks and precision ablations](results/precision-attribution.json)

The FlashInfer b12x FP8 backend also ran on real layer-zero weights. At 320 rows its pre-encoded gate/up GEMM took 0.0329 ms versus 0.0411 ms for cuBLASLt. At 4,096 rows it took 0.4028 ms versus 0.3821 ms. Both kernels received identical block exponents and unit alpha. Integrating a new backend requires accounting for output scaling and the complete graph. [All 16 measured products](results/b12x-products.json)

## Shared prefill encoding with cached text decode

The retained `encoded-text-stack` package (`dcbf6eff6318aeb2`) encodes the DeltaNet QKV/Z input once and writes gated RMS output directly in the FP8 input format for the output projection. All 24 layers, heads and channels are present. The standard screen reached **2.837× prefill and 5.823× decode**. Independent alternating replay on the sealed package reached **2.955× and 5.899×**. The release gate kept BF16 because prefill missed 5× in all four cases. [Standard run](results/encoded-text-official.json) · [Independent timing, discarded first wave and package hashes](results/encoded-text-sealed.json)

| Confirmation prompt | Batch | Prefill | Decode |
| --- | ---: | ---: | ---: |
| Short | 1 | 2.498× | 6.362× |
| Short | 4 | 3.174× | 5.706× |
| Long | 1 | 2.816× | 6.239× |
| Long | 4 | 3.414× | 5.347× |

Over 320 flat and 192 agent records, mean all-position KL was 0.04686 and 0.39465 respectively. Fifty-six individual records exceeded 0.5. Cached full-vocabulary KL at batch one was 0.17052 and 0.12642. Batch four gave 0.19017 and 0.11658. [All-position receipt](results/encoded-text-independent.json) · [Cached batch-four receipt](results/encoded-text-b4.json)

The sealed candidate's first short singleton took 10.536 s for prefill versus 0.051 s for BF16. The table measures subsequent requests. Disabling short prefill capture and enabling native block-scaled FP8 from 17 rows reduced the first prefill to 5.021 s in a separate rebuilt screen, but warm short singleton speed fell to 1.396×. [Uncaptured experiment](results/uncaptured-encoded-confirm.json)

The CUPTI trace of the sealed long/b4 prefill contained 126 FP8 GEMMs. They occupied 25.53 ms exclusively out of a 58.40 ms kernel span. Halving those exclusive intervals with all other work fixed would leave 45.64 ms. This is a projection from one instrumented request. The short/b1 trace had 8.47 ms of gaps between kernels in a 15.97 ms span. [Per-shape trace and interval accounting](results/encoded-text-activity.json)

To repeat the sealed-package and independent-bank checks below, select `encoded-text-stack` in both the build and replay commands. Retargeting the fusion requires checking the supplied architecture's gate rounding, normalization and FP8 activation scale against its original operators.

### Single graph for short singleton prompts

The `single-launch-text-stack` strategy puts both BF16 gate projections, the recurrence and the feed-forward block of each linear-attention layer into one bounded graph. Its device-side length excludes the padded suffix from the recurrent state. This keeps all 24 model layers. The standard screen reached **2.948× prefill and 5.812× decode**. A separate rebuilt confirmation reached **3.006× and 5.965×**, with short/b1 prefill at 2.622×. The projections use the bucket's physical row count. Changing that count can change rounding. [Standard receipt](results/single-launch-official.json) · [Confirmation timing and cached KL](results/single-launch-confirm.json) · [Independent all-position scores](results/single-launch-independent.json)

### Whole-prefix graphs and long feed-forward tiles

The whole-prefix variant captures the 24-layer singleton prefill, the last requested logits and the cache writes. A device scalar gives the valid length within the bucket. Norms, activation encoding and recurrent kernels use buffers allocated before capture. Fresh generation requests receive their own KV, convolution and recurrent tensors. Grouping these tensors by shape lets the worker copy four banks for this checkpoint. The singleton graph falls back to the ordinary text entry outside its capacity policy. On six graph-eligible prefixes and four fallbacks, alternating another request before eight cached steps gave a maximum graph-versus-ordinary KL of 0.000118 at prefill and 0.001894 at a cached step. [Whole-prefix confirmation](results/whole-prefix-confirm.json) · [Grouped export timing](results/grouped-prefix-confirm.json) · [Live request and width checks](results/grouped-prefix-parity.json)

For long prefill, the 4,096-row gate/up → SwiGLU → down chain needed 70 MiB of temporary FP8/BF16 workspace when evaluated as one product. Tiling 1,024 rows at a time used 17.5 MiB and reduced captured device time from 0.748 ms to 0.673 ms. The normalized RMS difference on the tested layer was 0.00000750. At 1,208 rows splitting slowed the chain, so the runtime uses tiling only above the three-tile threshold. All weights and channels remain present. The rebuilt `tiled-prefix-text-stack` reported 3.089× prefill and 5.821× decode. [Real-weight products and scratch sizes](results/tiled-mlp-products.json) · [End-to-end confirmation](results/tiled-prefix-confirm.json)

Moving the MXFP8 threshold from 512 to 192 rows for all projections raised short/b1 prefill to 3.140× in a rebuilt check. Short/b4 measured 2.710× in the same run. A separate residual → RMS → FP8 fusion retained both BF16 rounding boundaries. Its initial warm screen was 2.943× prefill and 5.851× decode. [Global threshold experiment](results/native-prefix-confirm.json) · [Residual fusion pilot](results/residual-text-confirm.json)

The experimental batch-four graph produced a cached position KL of 10.753 against the same package's ordinary path when a 297-token batch used a 320-token physical bucket. Per-layer inspection showed the discrepancy accumulated before the terminal block. In the current batch-four implementation, a shape-changing request takes the ordinary entry. Checks covered both dense and left-padded batches at all five exact capacities (256, 320, 512, 768 and 1,024) and three fallback lengths. The maximum next-token KL was 0.00241 and every tested cached-step KL was zero. These comparisons include an intervening request before eight more decode steps. The selected tiled singleton strategy uses ordinary batch-four prefill for all lengths. [Original divergence](results/batch-prefix-parity.json) · [256 and 512](results/exact-batch-256-512.json) · [320 and 1,024](results/exact-batch-320-1024.json) · [768](results/exact-batch-768.json)

The sealed tiled package (`74d8fb0fbfe5c30a`) scored **2.360× prefill and 5.813× decode** on the standard screen. Its first measured long/b1 trial included creation of the 1,024-token graph and took 251 ms over four requests. The second took 59 ms. Independent alternating warm replay measured **2.983× and 5.858×**, with long/b4 prefill at 3.462×. Across the independent 512 records the all-position KL means were 0.04687 flat and 0.39389 agent. [Standard and raw timings](results/tiled-prefix-official.json) · [Sealed warm replay](results/tiled-prefix-sealed.json) · [All-position scores](results/tiled-prefix-independent.json)

## Cached text decode and prefill controls

All measurements in this section keep the original layer count and channel dimensions. The reference remains the unmodified BF16 checkpoint. Changes to a decode-only operator require a cached-logits check because the independent all-position pass scores a full forward with no KV cache.

| Package | Measurement | Prefill | Decode |
| --- | --- | ---: | ---: |
| Terminal query only | Standard 96-record screen | 2.829× | 4.532× |
| Terminal query and compact DeltaNet gates | Standard screen | 2.783× | 5.073× |
| Add fused Q/K normalization, partial RoPE and KV append | Standard screen | 2.794× | 5.265× |
| Add direct cached text entry | Rebuilt package, separate confirmation prompts | 2.737× | 5.875× |

The terminal layer still fills K/V for the entire prefix. Comparing selective and full queries covered equal and left-padded batches at lengths 63, 64, 297 and 1,024. All final-layer KV tensors matched. The largest first-step full-vocabulary KL was 0.00231, and all five subsequent teacher-forced steps had zero KL. [Terminal query timings](results/last-query-official.json) · [Final queries, cache and later logits](results/last-query-parity.json)

The compact graph uses a fused beta and decay projection. The grouped QKV/Z matvec writes into a stable buffer that the convolution and gated RMS read using their actual row strides. Rotary fusion in the full-attention layers preserves both BF16 multiplication boundaries and writes K and V to the current request's storage. The compact package scored 0.04686 flat and 0.39472 agent over all 498,433 independent positions. At long/b4 its official decode speed was 4.521×. Adding rotary fusion raised this to 4.685× on its own official screen. [Compact screen](results/compact-terminal-official.json) · [Independent compact scores](results/compact-terminal-independent.json) · [Rotary screen](results/rotary-terminal-official.json)

The direct text entry reuses the model's default positional tables and accepts single-token generation from a text cache initialized by the same model instance. On separate confirmation prompts, short/b1, short/b4, long/b1 and long/b4 decode measured 6.267×, 5.639×, 6.285× and 5.362×. A separate comparison interleaved two caches at each of 12 prefix and padding configurations, including the 2,048-token storage transition. All 96 direct decoder calls produced logits identical to the usual model entry with the same operators and weights. [Paired timing and cached KL](results/text-step-confirm.json) · [Full-logit parity](results/text-step-parity.json)

The sealed `text-step-stack` package is `packages/1ebda018ee9de394`. Its standard screen measured **2.741× prefill and 5.838× decode**. Independent replay of those exact weight and operator files measured **2.832× and 5.914×**. Decode cleared 5× at every shape in both runs. Prefill remains below target at every shape, so the release gate retains BF16. [Standard timings](results/text-step-official.json) · [Sealed paired timings, hashes and sample selection](results/text-step-sealed.json)

| Frozen confirmation case | Prefill | Decode |
| --- | ---: | ---: |
| Short, batch 1 | 2.541× | 6.430× |
| Short, batch 4 | 3.000× | 5.748× |
| Long, batch 1 | 2.511× | 6.253× |
| Long, batch 4 | 3.359× | 5.293× |

Across the 512 independent records, grouped all-position KL was 0.04686 flat and 0.39472 agent. Fifty-six records individually exceeded 0.5, with a maximum of 1.47713. Full-vocabulary cached KL against BF16 was 0.17052 flat and 0.12642 agent at batch one, and 0.19017 and 0.11658 at batch four. [Independent all-position scores](results/text-step-independent.json) · [Sealed batch-four cached KL](results/text-step-b4.json)

A direct five-repeat comparison on the same service grant used the previous `live-stack-decode` package as the control. The new package improved decode throughput by 1.25–1.36× across the four shapes. Prefill varied between 0.972× and 1.042×. This comparison isolates the incremental change from variation between BF16 runs. [Matched timings](results/text-step-matched.json)

### Prefill experiments and startup cost

- Three calibrated NVFP4 down projections kept the independent means at 0.05276 flat and 0.40745 agent. The standard timing was 2.805× prefill and 4.562× decode. Applying the overlay to all 24 layers pushed agent search KL to 0.757. Select precision on full-position data before transferring a layer list. [Layer calibration](results/fused-down-calibration.json) · [Three-layer screen](results/calibrated-down-official.json) · [Independent scores](results/calibrated-down-independent.json)
- An offline search over 13 adjacent representable E4M3 scales per weight block keeps the same native NVFP4 storage format. With all 24 down projections enabled, the fitted scales reduced agent search KL from 0.757 to 0.730. This still exceeds the 0.5 budget. The fitted package measured 2.784× prefill. [Fitted-scale screen](results/fitted-down-official.json)
- Separate graph capacities for every 16 GEMM rows reproduced the eager logits at every checked short boundary. Unprepared captures took 11.5 seconds for the first short/b1 wave. Preparing 15 lengths at admission cost 86.57 seconds and restored standard throughput to 2.843× prefill and 4.513× decode. These settings are opt-in. [Boundary comparison](results/aligned-native-boundaries.json) · [Cold timing](results/aligned-terminal-cold.json) · [Admission receipt](results/prepared-terminal-admission.json) · [Prepared timing](results/prepared-terminal-official.json)
- Row-scaled INT8 cut the synthetic 1,024-row gate/up projection error from 0.03768 to 0.01161 relative RMS against BF16. Complete latency nearly doubled from 0.105 ms to 0.206 ms. A separate FP8 GEMM that writes encoded SwiGLU output matched the existing encoded values at all tested shapes. Its fastest tested scalar tile reached just 0.37× the deployed path's throughput at 1,024 rows. These results are operator measurements. [INT8 checkpoint products](results/rowwise-int8-products.json) · [Fused FP8 tiles](results/fused-scalar-products.json) · [Block-scale lowering](results/fused-block-products.json)
- An activation-weighted low-rank study fitted covariances on 12 flat prompts and 12 independent agent episodes, then evaluated 6 new records per bank. Rank 384 used 42–43% of the original multiply-adds in the studied projections. The agent projection RMS error ranged from 0.119 to 0.244 across six groups. Whole-model KL and runtime must be measured before packaging a factorization. [Held-out rank curves and input IDs](results/prefill-rank.json)

To repeat a depth-preserving build, select the named strategy in the catalog runner. Use the fresh run directory and its frozen panels for the independent passes.

```sh
"$WORKER_PYTHON" -m evidence.fivefold.archive "$RUN" text-step-stack "$RECEIPTS" --measure-independent
"$WORKER_PYTHON" -m evidence.fivefold.probe "$SOURCE" "$RUN" profiles/full-depth-cuda.json \
  text-step-stack "$FRESH_OUTPUT" --sealed --stage confirm --samples-per-bank 32
PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync "$WORKER_PYTHON" -m evidence.fivefold.text_step_parity \
  "$CANDIDATE_PACKAGE" "$RUN/fidelity-panels/confirm-agent.jsonl" "$FRESH_RESULT_JSON"
```

## Whole-stack decode on SM120

The `live-stack-decode` recipe keeps all 24 layers. MuxRT runs one CUDA graph through the hybrid decoder after the model computes the causal mask and rotary embeddings. The graph reads request-owned convolution, recurrent and KV state via device address slots. The live sequence length bounds each attention read. Padded and equal-length batches share a graph, with the mask reset for every dense batch. The compiler checks the supplied decoder source contract. Reusing this approach on another architecture requires validating its attention layout, cache updates and residual equations.

The sealed package reached **2.566× prefill and 4.383× decode** against the original BF16 model in five alternating paired waves per case. The standard screen reached **2.831× and 4.503×** and kept BF16 as the release. The optimized candidate is under `packages/12082f89a251642b` in that run. [Standard measurements](results/live-stack-official.json) · [Sealed paired measurements](results/live-stack-sealed.json)

| Frozen confirmation shape | Prefill | Decode |
| --- | ---: | ---: |
| Short, batch 1 | 2.406× | 4.699× |
| Short, batch 4 | 2.992× | 4.030× |
| Long, batch 1 | 1.866× | 4.897× |
| Long, batch 4 | 3.227× | 3.979× |

Across all 498,433 positions on 320 flat and 192 agent records, the grouped KL means were **0.04686 and 0.39472**. Fifty-six individual records exceeded 0.5 and P95 was 0.73383. The independent evaluation and the formal screen used the same package hashes. [All-position scores](results/live-stack-independent.json)

Full-vocabulary teacher-forced cached KL averaged 0.17052 flat and 0.12642 agent at batch one, and 0.18549 and 0.11658 at batch four. A separate cache isolation check alternated two live requests on the same model at batch 1 and 4, with initial widths 255, 510 and 2,046. It covered masked/dense switches and KV growth past 2,048 tokens. All 96 interleaved batched outputs matched the corresponding uninterrupted graph outputs byte-for-byte. The graph changes floating-point reduction order relative to the layer-by-layer implementation. In that separate comparison the largest single-position KL was 0.67243. [Batch-four cached KL](results/live-stack-b4.json) · [Cache isolation and per-layer comparison](results/live-stack-isolation.json)

The unfused stack measured 3.709× decode in paired timing. RMS and gated normalization fusion raised the paired rate to 4.492×. With separate graphs for dense and padded batch-four inputs, the initial formal long/b4 test spent 205 ms decoding in its first wave and 27 ms in its second wave. Sharing the mask-capable graph brought the final standard long/b4 result to 3.954×. For prefill, a 16-shape cuBLASLt sweep found only 1.00–1.10× gains among kernels with identical output on the test tensors. This sweep used synthetic operands and measured individual GEMMs. [Unfused timings](results/whole-stack-confirm.json) · [Device profile](results/whole-stack-activity.json) · [Fused paired timings](results/fused-stack-confirm.json) · [First-use timing](results/fused-stack-official.json) · [Prefill algorithm sweep](results/mxfp8-algorithms.json)

To reproduce the cache isolation test, run the following command with the sealed optimized package and the frozen agent confirmation panel.

```sh
PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync "$WORKER_PYTHON" -m evidence.fivefold.stack_isolation \
  "$CANDIDATE_PACKAGE" "$PANEL_ROOT/fidelity-panels/confirm-agent.jsonl" "$FRESH_RESULT_JSON"
```

### Prefill tile selection

The tile sweep used the same convolution inputs and SwiGLU input pairs for every variant and required bit-identical outputs. For the 1,024-token singleton, the fastest convolution and SwiGLU launches were 1.78× and 1.44× faster in isolation. On the actual model, five paired trials per shape with `live-stack-decode` as the control gave prefill ratios of 1.002× (short/b1), 1.010× (short/b4), 1.001× (long/b1) and 0.999× (long/b4). The tile configuration remains an optional experiment. The verified package above uses the original launch geometry. [Kernel sweep](results/prefill-tiles.json) · [Matched end-to-end trials](results/tuned-prefill-live-paired.json) · [Rebuilt candidate against BF16](results/tuned-prefill-live-confirm.json)

## Previous full-depth package

`tiled-direct-states` (recipe `183e7605ce976e8d`) combines bounded short-prefill graphs, packed grouped-query prefill, wide MXFP8 projections, grouped W4A8 decode, and request-local KV, convolution and recurrent state. The captured convolution updates its request's BF16 state through a stable address slot. Channel-major and tap-major layouts are both supported. The graph key excludes the unused outer stride for a singleton batch. An early version captured over 30 singleton graphs during one replay because that stride varied with the prefix length. After the correction the same protocol captured two singleton layouts and one batch-four layout.

The standard search screen measured **2.846× prefill and 3.639× decode**. The smallest per-shape ratio was **2.568×**. Independent all-position grouped KL was **0.04686 flat and 0.39472 agent** over 320 flat records and 192 agent snapshots (498,433 positions, 96.7 s). Nine flat and 47 agent records individually exceeded 0.5. The maximum sample KL was 1.47713. Independent batch-four cached full-vocabulary KL was **0.18539 and 0.11663** in both the rebuilt replay and the original sealed package. [Standard timings](results/tiled-direct-official.json) · [Independent all-position scores](results/tiled-direct-independent.json) · [Rebuilt paired timings](results/tiled-direct-confirm.json) · [Batch-four cached replay](results/tiled-direct-b4.json) · [Sealed batch-four scores and package identity](results/tiled-direct-sealed-b4.json)

Independent timing of the **sealed package** gave **2.758× prefill and 3.379× decode**. Across the four shapes its slowest individual case was short/b1 prefill at 2.384×. Full-vocabulary batch-one cached KL was 0.17107 flat and 0.12766 agent. Its 4,096-token grant excluded one prefix per bank (4,251 and 6,062 tokens required); each was replaced by the next eligible frozen record to maintain 32 records per bank. The all-position bank evaluation above used all 512 records. [Sealed timings, hashes and per-sample scores](results/tiled-direct-sealed.json)

A separate Python call profile recorded 7,551 calls in one warmed short/b1 decode step. Triton dispatch used 0.32 ms in its launch function, rotary embedding used 0.21 ms in its own Python frame, and token transfer via `tolist` took 0.31 ms including waiting for the device. Long/b4 prefill recorded 40,588 calls. The final token transfer waited 35.63 ms for completion. These profiler times include instrumentation and blocking waits. To reproduce, run the device activity command below with `--host`, using the exact package pair. [Host profiles across all 16 role, length, batch and phase combinations](results/tiled-direct-host.json)

| Standard search shape | Observed prefill ms/wave | Prefill budget for 5× | Observed decode ms/step | Decode budget for 5× |
| --- | ---: | ---: | ---: | ---: |
| Short, batch 1 | 8.252 | 4.239 | 3.485 | 2.588 |
| Short, batch 4 | 18.382 | 11.225 | 3.818 | 2.787 |
| Long, batch 1 | 16.416 | 8.731 | 3.506 | 2.596 |
| Long, batch 4 | 58.428 | 36.779 | 3.918 | 2.741 |

Each budget is the original BF16 phase time divided by five for the same prompt set and batch. A decode step advances every lane by one token. For another checkpoint, regenerate packages and panels with that checkpoint's weights and tokenizer, and measure quality and both phases again. To replay this checkpoint, use `tiled-direct-states` as the strategy name in the build and sealed replay commands below.

## Retained full-depth package

`grouped-kv-mxfp8` keeps all 24 layers, every head and the original FFN width. On this RTX 5060 Ti its official MuxRT package (recipe `e37f8265499fac10`) reached **2.763× prefill and 3.522× decode**, measured against original BF16. Every individual case remains below the requested 5×. The independent timing run replayed the emitted weight files and operators with a benchmark entrypoint and the original 4,096-token service grant.

| Protocol | Prefill | Decode | Flat mean KL | Agent mean KL |
| --- | ---: | ---: | ---: | ---: |
| Standard screen, 96 records | 2.763× | 3.522× | 0.05487 | 0.36625 |
| Independent timing and batch-one cached full-vocabulary scoring | 2.631× | 3.538× | 0.17107 | 0.12766 |
| Independent grouped all-position scoring, 512 records | — | — | 0.04686 | 0.39472 |
| Independent batch-four cached full-vocabulary scoring | — | — | 0.19069 | 0.10269 |

On independent prompts the short/b1, short/b4, long/b1 and long/b4 prefill ratios were 2.352×, 2.882×, 2.534× and 2.790×. The corresponding decode ratios were 3.679×, 3.455×, 3.681× and 3.348×. The cached batch-one check used 32 records per bank. One flat prefix and one agent prefix exceeded the service context and were replaced by the next eligible records in frozen panel order. The separate all-position pass covered all 498,433 positions, including those longer records, in 97.2 seconds. [Standard screen](results/grouped-kv-official.json) · [Sealed replay and sample selection](results/grouped-kv-sealed-confirm.json) · [All-position scores](results/grouped-kv-independent.json) · [Batch-four cached scores](results/grouped-kv-b4.json)

The package uses native MXFP8 on wide projections, a bounded FlashInfer prefill graph for short single-request contexts, and grouped W4A8 matvecs during decode. Q/K/V and DeltaNet QKV/Z reuse one input quantization and one kernel per group. Their weight/scales are views into the grouped allocation. In isolation, grouping produced zero cached KL against separate calls on both batch-four banks. The request-local dynamic KV cache reserves 128-token blocks and appends new K/V without concatenating the full prefix at every step. [Grouped projection comparison](results/grouped-decode-equivalence.json) · [Grouping alone](results/grouped-decode-confirm.json) · [Reserved KV alone](results/reserved-kv-confirm.json)

To reproduce, build once with the catalog command in the Replay section using `--only grouped-kv-mxfp8 --screen-only`. Set `RUN` to its printed workspace. Each command below reads the original package pair.

```sh
"$WORKER_PYTHON" -m evidence.fivefold.archive "$RUN" grouped-kv-mxfp8 "$RECEIPTS" --measure-independent
"$WORKER_PYTHON" -m evidence.fivefold.probe "$SOURCE" "$RUN" profiles/full-depth-cuda.json \
  grouped-kv-mxfp8 "$FRESH_OUTPUT" --sealed --stage confirm --samples-per-bank 32
```

For another model, first verify the decoder, normalization, rotary and cache contracts and compile against the target GPU. Use its own tokenizer and chat template to regenerate both banks. Remeasure the native/scalar projection crossover, the prefill graph width and the KV block size on that device. The timings and the 512-record fidelity result above qualify only this model/device pair against the stated quality thresholds.

### Packed prefill alternative

`packed-prefill-grouped-kv` routes valid tokens in left-padded prompt batches through grouped-query FlashAttention and keeps the same small-row quantization and KV reservation. Its standard screen reached **2.801× prefill and 3.562× decode**. Its independently timed sealed package measured **2.751× and 3.318×** on the same prompts and service context as the preceding package. The long/b4 prefill ratio was 3.232×. All-position KL was **0.04686 flat and 0.39472 agent**, and cached batch-four KL was **0.18539 and 0.11663** in a separately rebuilt replay. The sealed batch-one replay measured 0.17107 and 0.12766. These are two distinct packages with complete separate timing records. [Standard](results/packed-grouped-official.json) · [Sealed confirmation](results/packed-grouped-sealed.json) · [All-position KL](results/packed-grouped-independent.json) · [Batch-four KL](results/packed-grouped-b4.json)

The `tiled-prefill-grouped-kv` experiment bounds short-request graphs at 256, 320 and 384 rows and dispatches the smallest fitting graph within the tested 192–384 interval. Each capacity is captured on first use. Its independent rebuilt-package timing measured **2.812× prefill and 3.471× decode**, including **2.534×** short/b1 prefill. Capture can increase first-use latency and resident workspace. Twelve distinct prefix lengths per bank exercised every transition and both outer bounds. The entire graph-on/off comparison had zero full-vocabulary KL at the first prediction and all eight cached steps, and the repeated request was identical. [Paired wave timing](results/tiled-prefill-confirm.json) · [All transition checks](results/tiled-prefill-boundaries.json)

### Remaining time on the retained package

CUPTI measured 8.17 ms of device activity and 2.37 ms between activities on short/b1 prefill. Long/b4 prefill spent 69.51 ms active, including 13.64 ms in PyTorch memory-efficient attention. Short/b1 decode spent 2.75 ms active and 2.50 ms between activities. Long/b4 decode spent 3.66 ms active and 2.14 ms between activities. The measurements identify device and launch costs under instrumentation. The paired timings above determine end-to-end throughput. [Full trace summary](results/grouped-kv-activity.json)

A matched synthetic decode projection sweep included activation quantization and output conversion. At batch one the 7,168 × 1,024 gate/up product took **0.0087 ms with W4A8** and **0.0485 ms with native NVFP4**. The vocabulary product took 0.342 and 0.354 ms. At batch four its NVFP4 time was 0.357 ms versus 0.364 ms with W4A8, with greater relative L2 error against BF16. This result supports keeping W4A8 for small rows on this device. Run `python -m evidence.fivefold.decode_products "$CONFIG" "$CANDIDATE_PACKAGE/libint8_decode.so" "$FRESH_OUTPUT"` to repeat the projection test. [All shapes and errors](results/decode-products.json)

## Native MXFP8 control

On the original 24-layer checkpoint, `native-mxfp8-w4` measured **2.551× prefill and 3.479× decode** in the standard search screen. Five alternating paired waves per shape on the independent prompts measured **2.442× and 3.321×**. Both runs use the original BF16 package as reference.

| Independent fidelity protocol | Flat mean KL | Agent mean KL |
| --- | ---: | ---: |
| Grouped KL at all 498,433 positions across 512 records | 0.04686 | 0.39472 |
| Full-vocabulary cached decode, batch 1 | 0.17806 | 0.12692 |
| Full-vocabulary cached decode, batch 4 | 0.18656 | 0.10732 |

The grouped confirmation took 96.9 seconds. Its sample-level P95 was 0.73383 and its maximum was 1.47713. The 0.5 policy applies separately to the two bank means. The catalog release gate still rejects the candidate on speed. Use `--only native-mxfp8-w4` with the replay commands below to rebuild it. [Standard timings](results/native-mxfp8-official.json) · [Independent timings and cached KL](results/native-mxfp8-confirm.json) · [512-record confirmation](results/native-mxfp8-independent.json) · [Batch-four cached KL](results/native-mxfp8-b4.json)

## Capturing short prefill without changing the recurrent state

The first recurrence graph used a custom gated RMS kernel and dispatched native MXFP8 at all row counts. The search screen reached 2.758× prefill. A same-package graph-on/off replay exposed 0.793 mean agent prefill KL around the shape boundaries, with one cached position at 4.958. Even the segmented MXFP8 control changed outputs when its 384-row graph replaced smaller GEMMs. [First timing](results/prefix-recurrence-search.json) · [Failed boundary test](results/prefix-recurrence-boundaries.json) · [MXFP8 control](results/native-mxfp8-boundaries.json)

The corrected graph keeps scalar-scaled FP8 below 512 physical rows, evaluates the small BF16 gate projections at the true length, runs the original FLA gated RMS kernel, and passes the exact sequence end to FlashInfer through device memory. The recurrence uses fixed-capacity buffers. Only real prefix positions enter the request cache. On twelve independent cases at 191–193 and 383–385 tokens, graph-on/off full-vocabulary KL was zero at the first prediction and each of eight cached steps. Repeating each bank's first request after the other lengths reproduced its logits digest. [Boundary replay](results/captured-recurrence-boundaries.json)

Combined with split single-query attention, this package reached **2.745× prefill and 3.398× decode** on the standard screen. On independent inputs it scored **0.04686 flat and 0.39472 agent** across all positions and **0.19069 / 0.10269** on the batch-four full-vocabulary cached check. [Timings](results/captured-recurrence-official.json) · [All-position quality](results/captured-recurrence-independent.json) · [Batch-four quality](results/captured-recurrence-b4.json)

## Previous FP8 graph control

`graph-prefill-decoder-w4` preserves the full 24-layer model. Wide prefill uses FP8, paired gate/up projections and fused SwiGLU-to-FP8 conversion. Short unmasked single-request prefill replays two graph regions around the real-length convolution, recurrence, BF16 gate projections and native gated normalization. Cached decode uses groupwise four-bit weights, INT8 activations and a graph for the full linear-attention decoder layer. The complete 5× target remains open.

| Protocol | Prefill | Decode | Flat KL | Agent KL |
| --- | ---: | ---: | ---: | ---: |
| Standard screen, 96 records, grouped all-position KL | 2.219× | 3.393× | 0.05480 | 0.36677 |
| Independent paired waves and full-vocabulary batch-one cached replay | 2.080× | 3.091× | 0.16822 | 0.13835 |
| Independent all-position grouped KL, 512 records | — | — | 0.04709 | 0.39444 |
| Independent full-vocabulary batch-four cached replay | — | — | 0.18762 | 0.10813 |

In the standard run the short/b1, short/b4, long/b1 and long/b4 prefill ratios were **1.824, 2.372, 2.239 and 2.504**. The corresponding decode ratios were **3.771, 3.011, 3.801 and 3.072**. The independent all-position pass scored 498,433 positions in 99.2 seconds. Its P95 sample KL was 0.75627 and its maximum was 1.49248. Both bank means satisfy the 0.5 ceiling. Cold worker load and initial graph capture are outside the warm throughput figures. [Standard timings](results/exact-graph-official.json) · [Independent paired waves](results/exact-graph-confirm.json) · [All-position scores](results/exact-graph-independent-quality.json) · [Batch-four scores](results/exact-graph-batch4.json)

A separate isolation test ran one package twice and disabled only the prefill graph binding in the reference copy. The twelve flat/agent prefixes covered lengths 191, 192, 193, 383, 384 and 385. Full-vocabulary graph-on/off KL was zero at prefill and the next eight teacher-forced steps in every case. Each bank's first request was repeated after the other five and reproduced the exact logits digest. These comparisons isolate the effect of graph capture. The table above compares the entire package to BF16. [Corrected boundary replay](results/exact-gates-boundaries.json)

## Selecting NVFP4 layers by output fidelity

The calibration worker tested each gate/up projection against the same teacher on eight flat and eight agent search records. It scored every position, ranked by the worst bank's change in mean KL and measured the resulting combinations together. The three-layer combination (20, 22, 21) scored 0.495 agent KL on calibration. Six layers reached 0.539. The accepted combination subsequently measured **2.226× prefill and 3.358× decode** on the standard screen. On the separate 512-record panel it scored **0.05323 flat and 0.40653 agent**. Its throughput is close to the FP8 control. A signed 16-channel Hadamard rotation with all 24 gate/up projections in NVFP4 still measured 0.903 agent KL on the standard screen. [Layer and combination scores](results/kl-layer-sensitivity.json) · [Three-layer timings](results/kl-selected-official.json) · [Independent scores](results/kl-selected-independent.json) · [Rotation control](results/rotated-nvfp4-official.json)

To repeat selection on another checkpoint, build the full overlay from that checkpoint, run the sweep on its search split and use the generated catalog. It pins the selected projections to the digest of their source FP8 tensors. Keep the confirmation split independent.

```sh
"$WORKER_PYTHON" -m evidence.fivefold.layer_sensitivity "$ALL_OVERLAY_RUN" \
  native-nvfp4-prefill profiles/full-depth-cuda.json "$CALIBRATION_OUTPUT"
```

## Native block-scaled FP8 and request-local recurrent updates

The native MXFP8 comparison holds E4M3 operand bytes fixed and uses unit block scales. At 4,096 input rows, the gate/up projection dropped from 0.602 to 0.382 ms and the down projection from 0.317 to 0.182 ms. The opt-in `native-mxfp8-w4` recipe uses a shared device scale buffer, a bounded cuBLASLt plan cache and the original tensor scales in the output epilogue. The standard screen measured **2.551× prefill and 3.479× decode** with **0.05487 flat and 0.36625 agent KL**. Short/b1, short/b4, long/b1 and long/b4 prefill ratios were 1.776×, 2.911×, 2.611× and 3.138×. [Matched-operand microbenchmarks](results/mxfp8-products.json) · [Standard timings and KL](results/native-mxfp8-official.json)

For decode the captured DeltaNet kernel reads a request's state address from a stable device slot and updates that state directly. The standalone change measured **3.506× decode and 2.212× prefill**. Two-request graph replay tests exercise BF16 and FP32 cache storage and verify that the inactive request remains bit-identical. Batch-four full-vocabulary replay against the original model measured 0.18782 flat and 0.10774 agent KL. A separate packed causal attention prefill experiment measured 2.189× prefill and 3.327× decode on the small search panel. [Direct-state timings](results/direct-state-official.json) · [Cached batch-four KL](results/direct-state-batch4.json) · [Packed attention timings](results/packed-attention-search.json) · [Packed attention batch-four KL](results/packed-attention-batch4.json)

Two other decode experiments used the same independent prompts. Capturing the shape-stable projections on both sides of full attention produced **2.351× / 3.142×** prefill/decode. Splitting one-query attention over 32-token KV tiles produced **2.415× / 3.427×**. The split reduction directly supports broadcast Boolean and additive masks, and independently tests empty masked rows, GQA and uneven tile lengths. Batch-four full-vocabulary KL was 0.19069 flat and 0.10269 agent. [Segmented attention graph](results/hybrid-graphs-confirm.json) · [Segmented graph batch-four](results/hybrid-graphs-b4.json) · [Split reduction](results/split-decode-confirm.json) · [Split reduction batch-four](results/split-decode-b4.json)

## Remaining costs on the tested device

On the corrected candidate, CUPTI reported 8.21 ms active and 6.46 ms between GPU activities during short batch-one prefill. Long batch-four prefill spent 85.15 ms active and 1.31 ms between activities. A separate warmed synthetic probe used the panel dimensions and measured the complete projection and its prequantized GEMM. At 1,208 × 7,168 × 1,024, the NVFP4 gate/up GEMM took 0.067 ms versus 0.186 ms for FP8. Starting from BF16 activations and returning the scaled output took 0.291 ms for NVFP4 versus 0.190 ms for FP8. Integrating block quantization and the global output scale is a higher priority than changing the stored weight format alone. Reproduce with `python -m evidence.fivefold.prefill_products "$SOURCE/checkpoint/config.json" "$PANEL_ROOT/panels" "$OUTPUT_JSON"`. [Device intervals](results/exact-graph-activity.json) · [Projection timings](results/prefill-products.json)

The native NVFP4 overlay folds the global weight scale into cuBLASLt's alpha, using CUDA 12 E2M1 operands and UE4M3 block-scale descriptors. It keeps one library handle and one 16 MiB workspace per worker and bounds its shape-plan cache. A packed gate/up overlay applied to all 24 MLPs from 512 input rows measured 2.404× prefill and 3.378× decode. Independent all-position means rose to **0.13680 flat and 0.92308 agent**. The agent quality gate rejected it. The overlay stores additional weights alongside FP8 so short requests can continue selecting the verified precision. [Standard results](results/nvfp4-overlay-official.json) · [512-sample fidelity](results/nvfp4-overlay-independent.json)

Selecting only the six packed MLPs with smallest relative weight reconstruction error also missed the agent gate: 2.247× prefill, 3.347× decode, mean KL 0.08614 flat and 0.53987 agent on the standard 96-sample screen. The selected layers were 15, 23, 12, 6, 14 and 16. A weight-only ranking did not adequately predict the end-to-end trajectory score on this checkpoint. [Six-layer selection and measured rates](results/selective-nvfp4-official.json)

A separate cached-step control fused depthwise convolution, SiLU and Q/K/V layout writes, and fused gated RMS normalization. Its provisional result was 2.185× prefill and 3.333× decode. The corrected decoder graph without this extra transform measured 2.192× and 3.385× in its provisional run. [Control](results/fused-step-w4.json) · [Matched configuration](results/exact-gates-search.json)

## Initial short-prefill graph experiment

The first graph variant passed the fixed-bank means but had a fidelity regression on shorter agent prefixes. With every other part of the candidate held fixed, capturing its 16-output BF16 decay and mixing projections at 384 rows changed logits on requests with 192 and 193 real tokens. Forward KL for the first token reached 6.258 and cached KL reached 6.405. Repeating the first request after unrelated requests reproduced its exact logits. At 191 and 385 tokens the fallback matched. This timing result describes that specific build. [Same-package, graph-on/off comparison](results/graph-original-boundaries.json)

The `graph-prefill-w4-decode` recipe pairs FP8 prefill with groupwise W4A8 decode. It combines the two feed-forward input projections, fuses SiLU, multiplication and FP8 conversion before the down projection, and reuses an encoded input for the DeltaNet QKV and gate-output projections. For a fresh, unmasked batch-one prompt of 192–384 tokens, two CUDA graphs per linear-attention decoder layer cover projections, normalization and residuals. Convolution and recurrence receive only the true prompt length. Other shapes use the corresponding unbucketed implementation. This preserves all 24 layers.

| Standard RSI case | BF16 prefill tok/s | Candidate prefill tok/s | BF16 decode tok/s | Candidate decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| Short, batch 1 | 14,259 | 30,401 | 78 | 236 |
| Short, batch 4 | 21,063 | 49,535 | 286 | 852 |
| Long, batch 1 | 23,482 | 52,465 | 77 | 236 |
| Long, batch 4 | 22,260 | 55,188 | 292 | 891 |

The geometric means were **2.296× prefill and 3.032× decode**, with a 2.132× minimum across all tested shapes and phases. The independent paired replay measured **2.272× and 2.855×**. These are warm engine timings. The graph build incurs a first-use cost. The package remains an experimental candidate under the 5× policy. [Standard per-shape timings](results/graph-prefill-official.json) · [Held-out paired waves](results/prefill-graph-confirm.json)

Independent all-position grouped KL averaged **0.04709 flat and 0.39444 agent** across 512 records and 498,433 positions. P95 was 0.75627 and the maximum was 1.49248. Scoring took 102.9 s for both models together. Independent full-vocabulary cached replay at batch one measured **0.16734 / 0.14146** (32 records per bank) and at batch four **0.18662 / 0.10813** (16 per bank). This separates the grouped full-sequence test from quality on the actual cache and short-row kernels. [512 records](results/graph-prefill-independent-quality.json) · [Cached batch one](results/prefill-graph-confirm.json) · [Cached batch four](results/prefill-graph-batch4.json)

When porting the recipe, remeasure input lengths, batch mix, graph memory grants and the crossover between FP8 GEMM and integer GEMV. The captured region is gated by verified decoder and normalization contracts, an available packed FP8 MLP and a compatible DeltaNet layout. A model with a different contract needs its own adapter and state-equivalence check. The phase policy and paired measurement procedure can be reused directly.

## Full-depth four-bit decode

The `w4a8-layout` package retains 24 layers. It uses groupwise signed four-bit weights (64 weights per scale), eight-bit per-row activations and native DP4A for one and four input rows, including the vocabulary head. Long matrix multiplications use FP8. The 96-sample standard screen measured **1.929× prefill and 3.019× decode**. The independent cached replay measured 1.903× and 2.895×. Cached KL at batch one was **0.16700 flat / 0.13533 agent** (32 records per bank, 491 positions). On 16 different-prefix lanes per bank at batch four, the means were **0.21201 / 0.09714**. [Standard results and per-shape token rates](results/w4-official.json) · [Independent paired waves and batch-one KL](results/w4-confirm.json) · [Batch-four replay](results/w4-batch4-kl.json)

| Standard shape | Prefill | Decode |
| --- | ---: | ---: |
| Short, batch 1 | 1.203× | 3.046× |
| Short, batch 4 | 2.29× | 2.92× |
| Long, batch 1 | 2.18× | 3.09× |
| Long, batch 4 | 2.31× | 3.02× |

Independent grouped KL covered every input position in the fixed bank (498,433 positions across 512 records). The means were 0.04777 flat and 0.38805 agent. The 95th percentile was 0.73140 and the maximum was 1.46142. This pass took 103.7 seconds. [All sample scores](results/w4-independent-quality.json)

The alternate NVFP4-prefill, INT8-decode recipe measured 1.662× and 2.603× on the provisional panel. The W4A8 candidate keeps the faster FP8 prefill path. [NVFP4 control](results/nvfp4-prefill-int8-decode.json)

## Full-depth INT8 decode

Adding signed DP4A kernels for the large projections and vocabulary output raised the standard screen to **1.928× prefill and 2.744× decode**. The slowest case was 1.234×. Both numbers are relative to the same BF16 reference. Quantization is per input row for activations and per output channel for weights. The path runs for one or four input rows. The wide FP8 tensor-core path serves prefill. The original layer count, heads and intermediate width are preserved. [Standard screen](results/head-official.json) · [Projections without the vocabulary head](results/int8-official.json)

On the independent panel the INT8 candidate scored **0.04777 flat and 0.38805 agent** across 320 flat samples and 192 agent snapshots (498,433 scored positions, 103.0 seconds for fidelity). P95 was 0.73140 and the maximum was 1.46142. The 0.5 threshold applies separately to the mean of each bank. Most grouped positions exercise long-input projections. In a separate full-vocabulary replay of actual cached decode at batch four, KL was **0.04143 flat and 0.02096 agent**. [All 512 samples](results/head-independent-quality.json) · [Batch-four cached decode](results/head-batch4-kl.json)

The independent batch-one cached replay gave 0.02804 flat and 0.03810 agent over 491 positions. The corresponding paired speeds were 1.871× and 2.597×. The CUPTI trace found 11.82 ms between device activities on short single-request prefill, compared with 7.72 ms active. Long batch-four prefill spent 91.59 ms active and 1.47 ms between events. These cases have different optimization priorities. [Batch-one replay](results/head-confirm.json) · [Device traces](results/head-activity.json)

## Fused convolution baseline

The `wide-fp8-layout-graph` recipe writes the SiLU-activated convolution directly into three contiguous Q/K/V planes for the prefill recurrence. Each CUDA thread block covers multiple adjacent tokens and channels. This preserves the original request-state update and the cached decode graph. Compared with wide FP8 plus native FlashInfer on the same held-out panel, prefill rose from 1.393× to **1.839×** and decode measured **2.036×**, relative to BF16. Per-shape prefill ratios were 1.166×, 2.241×, 2.066× and 2.119× at short/b1, short/b4, long/b1 and long/b4. The sampled full-vocabulary flat and agent KL values were 0.01752 and 0.02935. [Search](results/wide-fp8-layout-graph.json) · [Held-out pairs](results/layout-confirm.json)

The standard RSI screen measured **1.876× prefill and 2.100× decode** for the layout-fused package. Its grouped forward KL was 0.05644 flat and 0.36352 agent. Independent scoring of all 498,433 positions reproduced 0.04777 flat and 0.38805 agent. These values match the preceding FlashInfer candidate on the same inputs. [Standard throughput and search KL](results/layout-official-search.json) · [Independent scores](results/layout-independent-quality.json)

A separate batch-four test left-padded four different prefixes per wave and teacher-forced their next tokens in parallel. On 16 flat and 16 agent holdout records with target starts at or below 1,024 tokens, sample-weighted full-vocabulary KL was 0.02493 and 0.01581. Run `python -m evidence.fivefold.batch_replay "$BASE_PACKAGE" "$CANDIDATE_PACKAGE" "$PANEL_ROOT" "$FRESH_OUTPUT"` to reproduce the protocol. [Per-lane results](results/layout-batch4-kl.json)

## Measurements

Ratios are baseline time divided by candidate time. Each phase uses the geometric mean across short/long prompts at batches one and four. KL is a sample-weighted mean against teacher-forced cached decode logits over the entire vocabulary. The following rows trace the steps preceding the fused convolution. The first three rows use the search panel. The fourth uses different prompts, sample IDs and agent episodes.

| Configuration | Prefill | Decode | Flat KL | Agent KL |
| --- | ---: | ---: | ---: | ---: |
| BF16 packed MLP, fused RMS, input-side DeltaNet graph | 1.047× | 1.485× | 0.00112 | 0.00054 |
| Same recipe with full DeltaNet block capture | 1.042× | 2.123× | 0.00114 | 0.00057 |
| Wide FP8, block graphs and native FlashInfer GDN prefill | 1.400× | 2.066× | 0.02062 | 0.03227 |
| Same FP8 recipe, held-out panel | 1.393× | 1.986× | 0.01752 | 0.02935 |

The last row covers 32 flat samples (242 positions) and 32 agent snapshots (249 positions). Each sample contributes at most eight teacher-forced tokens. Flat and agent scores are evaluated separately. The timing cases use five alternating pairs per shape, 17 generated tokens per sequence, one discarded warmup pair and the median of the other four. Prefill includes producing the first token. Decode covers the subsequent sixteen. The worker reports both timings inside MuxRT. The raw files retain individual pairs, per-sample scores, fixture hashes, package hashes and the MuxRT binary digest. [Held-out measurements](results/wide-fi-confirm.json)

| Held-out case | Prefill | Decode |
| --- | ---: | ---: |
| Short, batch 1 | 1.130× | 2.074× |
| Short, batch 4 | 1.547× | 1.941× |
| Long, batch 1 | 1.455× | 2.205× |
| Long, batch 4 | 1.480× | 1.752× |

The standard 96-sample RSI screen (64 flat, 32 agent) measured **1.409× prefill and 2.096× decode** for the FlashInfer recipe. Its all-position, teacher-aligned 127-token-plus-tail KL was 0.05644 flat and 0.36352 agent. The P95 sample KL was 0.56023 and the maximum was 1.43947. These figures measure a different distribution of token positions from the short cached replay above. The fivefold policy rejected throughput and did not run full-bank release qualification. [Official screen](results/official-search.json)

The same package also completed an independent all-position fidelity run. It scored all 320 flat records (209,711 positions) and all 192 agent records (288,722 positions) with bank means of **0.04777** and **0.38805**. P95 was 0.73140, maximum 1.46142. The two-phase throughput target remains open. [Independent per-sample scores](results/independent-quality.json)

## Device activity

A CUPTI trace of one warmed third cached decode step on the short batch-one input found that the BF16 reference spent 5.42 ms in device activities and 9.68 ms between them. With FP8, FlashInfer prefill and the block graphs, those times were 5.23 ms and 1.35 ms. On long batch-four prefill the optimized worker spent 133.26 ms active and 1.19 ms between activities. Its depthwise convolution kernel accounted for 20.57 ms. Device-active time is the union of kernel, memcpy and memset intervals. CUPTI perturbs launch timing; these traces locate costs while uninstrumented paired trials determine throughput. [Trace summaries](results/activity.json)

Use the CUPTI library built from [the existing trace probe](../bonsai_ternary/trace_activity.cpp). Run the command below with a catalog run's ordinary base and candidate packages and its frozen panels. It warms both roles before tracing each case.

```sh
"$WORKER_PYTHON" -m evidence.fivefold.activity "$BASE_PACKAGE" "$CANDIDATE_PACKAGE" \
  "$PANEL_ROOT" "$ACTIVITY_LIB" "$FRESH_TRACE_OUTPUT"
```

## Sharing weights across two prefill streams

On the retained hardware-packed package, two batch-two streams produced identical logits and cache tensors to serial execution of the same halves across six four-request batches, including eight subsequent decode steps. Concurrent halves took 15.10 ms at width 302 and 49.26 ms at width 1024. A single batch-four graph took 14.73 and 48.53 ms, respectively, and used less device memory. These times include exporting an independent cache and retrieving the greedy token. Use the [raw timings and checks](results/prefill-microbatches.json) with `python -m evidence.fivefold.prefill_microbatches RUN CANDIDATE OUTPUT` to repeat the comparison on another device.

## What to transfer

- Package FP8 versions of the large MLP, attention and DeltaNet projections. Above 16 input rows the candidate uses FP8 activations and a scaled GEMM. For small row counts it keeps a BF16 expansion of the quantized weights, built once at worker load. This choice trades extra device memory for lower short-row dispatch cost. Profile the memory grant and both row ranges on each device.
- Capture cached hybrid-attention blocks with stable kernel arguments. This package keeps the FLA recurrent kernel, stages its inputs outside capture and copies each request's convolution and recurrent state through the graph. The fallback handles prefill, unsupported shapes and masked calls. The verified block uses equal key/value head counts. Recheck the architecture fingerprint, cache layout and kernel ABI before extending coverage.
- Select the prefill recurrence independently. The SM120 FlashInfer adapter supplies packed sequence offsets, log-domain decay and FP32 beta. It translates the returned value-major state to the key-major cache consumed by decode. MuxRT still owns model loading, scheduling and resource limits. This experiment used Torch 2.8.0+cu128, Triton 3.4.0, FLA 0.5.2, FlashInfer 0.7.3 and its CuTe DSL dependency. The worker interpreter must be able to import both cutlass and flashinfer.gdn_prefill.
- Benchmark changes separately. Quantizing only the MLP down projection slowed decode to 0.919×. Replacing prefill convolution in the wide FP8 run reduced prefill from 1.280× to 1.130×. A standalone packed INT4 output projection raised KL without increasing decode speed over the wide FP8 run. These controls and the historical pruning results are in the [raw receipts](results/). Retaining 22 of 24 layers already exceeded 0.5 on both small cached-decode banks with uniform layer selection.

## Replay

Use the environment and frozen RSI panels from the [catalog workflow](../../docs/catalog.md). The original Hub revision was 2fc06364715b967f1860aea9cf38778875588b17. The catalog runner creates a run directory containing panels/ and fidelity-panels/. Use that directory as PANEL_ROOT. Select a fresh output directory for each probe.

```sh
"$WORKER_PYTHON" -m axonmill run "$CHECKPOINT" --prepared "$SOURCE" \
  --hub Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17 \
  --catalog profiles/full-depth-cuda.json --only graph-prefill-decoder-w4 \
  --settings profiles/cuda-text-5x.json --runs "$RUNS"

"$WORKER_PYTHON" -m evidence.fivefold.probe "$SOURCE" "$PANEL_ROOT" \
  profiles/full-depth-cuda.json graph-prefill-decoder-w4 "$FRESH_OUTPUT" \
  --stage confirm --samples-per-bank 32
```

The first command applies the fivefold gate and only promotes an eligible candidate through release qualification. The second is an exploratory paired screen. Release qualification requires the complete eligible throughput matrix and flat/agent banks. The cached decode checks provide an additional fidelity measurement on the path actually used for generation.

To isolate graph effects using the same candidate weights in both roles and export verified receipts from a completed catalog run:

```sh
"$WORKER_PYTHON" -m evidence.fivefold.batch_replay "$CANDIDATE_PACKAGE" "$CANDIDATE_PACKAGE" \
  "$PANEL_ROOT" "$FRESH_BOUNDARY_OUTPUT" --isolate-graph-width 384
"$WORKER_PYTHON" -m evidence.fivefold.archive "$RUN" graph-prefill-decoder-w4 "$RECEIPTS"
```

The [family transfer pilot](transfer/README.md) compares both prefill recipes against native Qwen3.5-4B BF16 and documents the model type and tensor compatibility checks.
