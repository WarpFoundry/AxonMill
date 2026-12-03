# EAGLE3 on Qwen3-4B

MuxRT loads the published AngelSlim EAGLE3 head as an optional Python package profile. Ordinary deployment loads the local Qwen3 weights on their own. Both models remain in one isolated MuxRT worker for speculative requests. The draft consumes three target features, predicts in its trained 32,000-token vocabulary and maps proposals to the target vocabulary. A target verification step accepts the matching prefix and corrects a rejected draft. The draft and target caches retain only confirmed inputs. The selected top-1 configuration is a linear tree of three proposals and four verification positions.

The target is Qwen/Qwen3-4B at revision `1cfa9a7208912126459214e8b04321603b3df60c`. The draft is AngelSlim/Qwen3-4B_eagle3 at `fd331e59626c8e95c392381a16ee59d518727fbb`. Its safetensors digest is `58ac5bbfdd71047ebaa5d5535b895c2af37004eb820ca2dda55bd7666658853e`. The independently implemented head uses shared target embeddings, its trained bottleneck, one auxiliary attention/MLP layer and the original learned output projection. [Target release](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c) · [Draft release](https://huggingface.co/AngelSlim/Qwen3-4B_eagle3/tree/fd331e59626c8e95c392381a16ee59d518727fbb) · [Reference model structure](https://github.com/sgl-project/sglang/blob/v0.5.10/python/sglang/srt/models/llama_eagle3.py)

## Resident-service results

Each service ran alone on the RTX 5060 Ti at batch one. All arms used identical prompt IDs, greedy decoding, a 64-token budget and five timed repeats after warming each of eight prompts. MMLU-Pro, MBPP, CMRC2018 and CrossWOZ each provide two examples. Rates include service request and result transfer. The MuxRT draft and target used CUDA graphs, a 512-token capacity and packed BF16 projections. The SGLang server used its native EAGLE3 algorithm, matching depth and top-k, Triton attention, a maximum graph batch of one, and disabled prefix reuse. [Frozen prompts](mixed-panel.jsonl)

| Service | Tokens/s | Speed vs its ordinary decoder | Exactly matches its ordinary output |
|---|---:|---:|---:|
| MuxRT ordinary BF16 | 41.71 | 1.00× | 40/40 |
| MuxRT EAGLE3 | 51.86 | 1.24× | 25/40 |
| SGLang 0.5.10 ordinary BF16 | 47.25 | 1.00× | 40/40 |
| SGLang 0.5.10 EAGLE3 | 63.67 | 1.35× | 30/40 |

The two EAGLE3 services produced identical tokens in 25 of 40 requests. MuxRT reached 81.45% of SGLang's EAGLE3 throughput. The two ordinary services themselves agreed on 15 of 40 requests. Repeated runs of the same eight prompts characterize timing variability. Sequence equality is a numerical fidelity measure and this panel has no task-level accuracy score. [RSI report](first-comparison.json) · [MuxRT ordinary](muxrt-ar.jsonl.gz) · [MuxRT EAGLE3](muxrt-eagle3.jsonl.gz) · [SGLang ordinary](sglang-ar.jsonl.gz) · [SGLang EAGLE3](sglang-eagle3.jsonl.gz)

## Shorter graph capacity and fused RMS normalization

The same frozen inputs fit a 256-token graph. Enabling graph-staged fused RMS normalization in the Qwen3 target and auxiliary Llama layer at that capacity raised end-to-end throughput from 51.86 to **56.94 tokens/s**. This configuration matched all 40 sequences from the 512-token MuxRT EAGLE3 profile and accepted the same 910 draft tokens. Its throughput reached 89.43% of SGLang EAGLE3 and 1.37× the ordinary MuxRT configuration. Both changes were enabled together. Select a separate package and pass `--packed --capacity 256 --rms fused` to reproduce. [All 40 timings and outputs](muxrt-eagle3-fused256.jsonl.gz) · [Paired RSI report](fused-rms-comparison.json)

## Reproduction

Run `python evidence/eagle3/benchmark.py --help` for the MuxRT package and service arguments. Select `--profile ar` and `--profile eagle3 --packed` in independent runs on the same staged package. Pass a new package path when changing the configuration. Regenerate the frozen panel with `evidence/mtp/holdout.py` using the RSI sample corpus and the specified target tokenizer.

SGLang 0.5.10 registers this checkpoint layout as `LlamaForCausalLMEagle3`. Use `sglang_draft.py SOURCE DEST` to expose the publisher's identical tensors under that architecture name. The following commands show the reference settings. For the ordinary service, omit the four speculative options.

```sh
python -m sglang.launch_server --model-path /models/Qwen3-4B \
  --host 127.0.0.1 --port 8080 --context-length 512 --max-running-requests 1 \
  --mem-fraction-static 0.8 --chunked-prefill-size 256 --cuda-graph-max-bs 1 \
  --attention-backend triton --disable-radix-cache --speculative-algorithm EAGLE3 \
  --speculative-draft-model-path /models/sglang-eagle3 --speculative-num-steps 3 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 4
python evidence/mtp/sglang.py http://127.0.0.1:8080 evidence/eagle3/mixed-panel.jsonl \
  /tmp/eagle3.jsonl --warm-panel --tokens 64 --repeats 5
```

## Where EAGLE3 spends time

On the 256-token fused-RMS profile, CUDA stream events measured 326 verification rounds across the eight warmed prompts. The four-position target pass averaged **22.88 ms**, equivalent to 351.6 GB/s if each pass reads the 8.045 GB BF16 parameter set once. The three-proposal draft graph averaged **3.30 ms** per replay. Target verification accounted for 87.0% of the inclusive 8.57 s decode time. The mean CPU time to submit a target pass was 0.024 ms. Select `--profile-rounds --repeats 1` on a fresh package to collect the same diagnostics. Use the uninstrumented runs for end-to-end throughput. [Phase totals](round-profile.json) · [Instrumented requests](round-profile-trials.jsonl.gz)

The original fixed-budget comparison performed 1,630 target verifications in MuxRT and 1,505 in SGLang. Of the 125 extra verifications, 120 came from one CMRC2018 question across five repeats. Both services answered that the two characters began dating in kindergarten and first emitted the stop token at output position 17. The fixed 64-token protocol then continued to generate tokens. SGLang repeatedly emitted the stop token, while MuxRT generated another question. Across all eight prompts, the services' outputs agreed through the first stop token or length limit for seven. These counts explain the sensitivity of this throughput panel to small numerical differences. [Prompt-by-prompt counts](round-profile.json)

## Fused residual arithmetic

Passing `--fused-residual` on the packed, fused-RMS 256-token profile routes Qwen3 through the optional FlashInfer RMSNorm and fused add/RMSNorm operators. The latter rounds the stored residual to BF16 while feeding the higher-precision sum into normalization. This matches the residual convention used by the SGLang reference. The model weights, trained EAGLE3 vocabulary and verification width stay fixed.

This change increased throughput on the original panel from 56.94 to **60.41 tokens/s**, which was 94.88% of the 63.67 tokens/s reference run. It reduced the total target passes from 1,630 to 1,540. For the CMRC2018 question identified above, the new profile matched the entire SGLang output and required 28 passes versus SGLang's 25. Across the full panel it matched SGLang on 25/40 complete outputs and 30/40 through the first stop or length limit. This experimental profile changes BF16 rounding, and it matched only 15/40 complete outputs of the ordinary Hugging Face MuxRT target. [RSI report](residual-comparison.json) · [Request traces](muxrt-eagle3-residual256.jsonl.gz)

## Optional proposal precision

To test a lower-bandwidth draft while retaining the BF16 target, compile the existing native operator for the deployment GPU and quantize the trained EAGLE3 draft checkpoint. The pack preserves every matrix row and all 32,000 proposal vocabulary entries. It covers the feature projection, packed QKV, attention output, packed gate/up, down projection and the trained draft vocabulary head. Its resident grant includes the INT8 codes, scales and activation scratch. The loader checks both the GPU ISA and the original draft checkpoint's digest.

```sh
nvcc -O3 -arch=sm_120 -shared -Xcompiler -fPIC \
  axonmill/compilers/int8_decode.cu -o /tmp/libint8_decode.so
python evidence/eagle3/prepare_int8.py /models/eagle3/model.safetensors \
  /tmp/libint8_decode.so /tmp/eagle3-int8 --architecture sm_120
```

Pass `--packed --int8-pack /tmp/eagle3-int8` and a new package path. The operator accelerates one- and four-row draft calls. Larger proposal seeds and other row counts use the original BF16 projection. Compare this profile separately with the original BF16 draft. The optional `--fused-residual --native-ops` target variant additionally uses FlashInfer cached FP32 rotary embeddings and fused SiLU/product. Its worker needs the FlashInfer extension binaries or the local CUDA toolkit, a C++ linker and Ninja to build them on first use.

The native RoPE and fused activation ablation reached 59.07 tokens/s, used 1,550 verifier passes and matched 20/40 complete SGLang outputs. The residual-only BF16 profile was faster on this panel and was selected for the larger confirmation run. [Native-operator comparison](native-ops-comparison.json) · [All requests](muxrt-eagle3-native-ops.jsonl.gz)

## Confirmation on sixteen mixed prompts

The selected residual-only BF16 profile used the same three proposals and four verification positions with a 288-token graph. Each of 16 prompts from four datasets was warmed and then timed three times. Fifteen prompts were absent from the original eight. The services ran sequentially. An unrelated container-image import used host CPU and storage during part of the SGLang reference run. [Rendered token fixture](../panels/qwen3-4b-mixed16.jsonl)

| Panel | MuxRT tokens/s | SGLang tokens/s | MuxRT / SGLang | Exact output through 64 tokens |
|---|---:|---:|---:|---:|
| All 16 prompts | 57.73 | 59.14 | 97.61% | 30/48 |
| 15 previously unseen prompts | 58.60 | 60.01 | 97.64% | 27/45 |

MuxRT used 1,908 verifier passes across the 48 requests and SGLang used 1,923. Matching or slightly improving the number of verification passes was insufficient to match end-to-end reference speed. Outputs agreed through the first stop or length cap on 33/48 requests. [Paired measurements](confirmation16.json) · [MuxRT traces](muxrt-eagle3-confirm16.jsonl.gz) · [SGLang traces](sglang-eagle3-confirm16.jsonl.gz)

## Draft-only INT8 service results

On the original eight-prompt panel, the W8A8 draft with the residual-only BF16 target reached **64.20 tokens/s**. Its BF16-draft counterpart reached 60.41 tokens/s and SGLang's unmodified BF16 EAGLE3 reached 63.67 tokens/s. The MuxRT INT8 and BF16 draft profiles agreed on all 40 complete outputs. The INT8 arm used 1,520 target passes, compared with 1,540 for the MuxRT BF16 draft. The fixed device grant increased by 210 MiB to 12,128 MiB. The 0.83% measured throughput advantage over SGLang applies to this separate draft-precision experiment. It matched SGLang's full token sequence in 25/40 requests, so the strict cross-engine exact-output acceptance criterion did not pass. [Paired report](draft-int8-comparison.json) · [Raw requests](muxrt-eagle3-draft-int8.jsonl.gz)

The 16-prompt W8A8 run reached 60.69 tokens/s versus 57.73 for the matching MuxRT BF16 draft. They produced identical outputs on all 48 requests and both used 1,908 target passes. The INT8 profile also accepted ordinary `chat` requests through the checkpoint's own template. Its recorded example answered “Beijing” and reached EOS after eight verification rounds. [Confirmation timings](draft-int8-confirmation.json) · [All INT8 requests](muxrt-eagle3-int8-confirm16.jsonl.gz) · [Chat request and response](draft-int8-chat.json)

After the unrelated host import finished, a fresh official SGLang process reran both panels. On 16 prompts it reached **59.45 tokens/s** against MuxRT's **60.69** with the W8A8 draft (+2.09%) and **57.73** with the BF16 draft (−2.90%). On the 15 previously unseen prompts, W8A8 reached 61.50 against 60.32 (+1.96%). The clean reference reproduced all 48 of its earlier outputs. On the original eight prompts the fresh reference reached 63.40 against 64.20 for W8A8 (+1.27%). The MuxRT W8A8 and BF16 drafts matched each other on 40/40 and 48/48 complete outputs. MuxRT and the official reference agreed on 25/40 and 30/48. These paired runs establish a throughput advantage for the draft-only quantized profile on these fixtures; exact cross-engine token parity remains incomplete. [Clean comparison](draft-int8-confirmation.json) · [16-prompt reference](sglang-eagle3-confirm16-clean.jsonl.gz) · [8-prompt reference](sglang-eagle3-pilot-clean.jsonl.gz)
