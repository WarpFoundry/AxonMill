# Full-vocabulary INT8 proposals

The optional MTP draft head scores every vocabulary token with an independent INT8 copy of the shared output matrix. All target computations, weights and vocabulary logits retain their configured precision. The native AxonMill kernel quantizes each BF16 proposal activation to INT8, projects it with per-row weight scales and returns BF16 logits. Draft weights are prepared offline. Their resident memory and scratch must be added to the device grant.

For the Qwen3.5-0.8B target, the draft copy has 248,320 rows of width 1,024. Codes, scales and scratch use 255,277,072 bytes on the GPU. The measured graph includes the complete projection and greedy argmax. Seven alternating trials of 60 replays on an RTX 5060 Ti measured 1.204 ms median for BF16 and 0.627 ms for INT8. The two proposal heads agreed on 31 of 32 fixed-seed random hidden states. This stage-level result characterizes the proposal operator. Generation acceptance and end-to-end speed use a separate MuxRT profile. [Raw GPU trials](draft-vocab-int8-kernel.json)

Build the native library for the intended GPU and package the exact tensor declared by the checkpoint. The example below targets SM 120.

```sh
nvcc -O3 -arch=sm_120 -shared -Xcompiler -fPIC axonmill/compilers/int8_decode.cu -o /tmp/libint8_decode.so
python evidence/mtp/prepare_draft_vocab.py /models/Qwen3.5-0.8B \
  model.language_model.embed_tokens.weight /tmp/libint8_decode.so /tmp/mtp-int8
python evidence/mtp/benchmark_draft_vocab.py /models/Qwen3.5-0.8B \
  model.language_model.embed_tokens.weight /tmp/mtp-int8 /tmp/vocabulary-timings.json
```

The offline packer also accepts `--bits 4`. It retains every vocabulary row
and stores one float scale per group of 64 weights. Pass the resulting
directory to the MuxRT benchmark with `--draft-int4 PATH`. The target
continues to verify proposals with the original output weights.
