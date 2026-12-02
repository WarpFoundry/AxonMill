# Vocabulary precision at shared DSpark prefixes

This diagnostic compares ordinary greedy Qwen3-4B decoding with official DSpark block verification at the first token where their original BF16 outputs differ. Both runs use the same target, the DSpark-Qwen3-4B-block7 draft, an RTX 5060 Ti, temperature zero and the 64-token protocol.

The seven original divergences span five GSM8K prompts, one MBPP prompt and one MT-Bench prompt. Six of the seven token choices agree after projecting the original BF16 hidden states and head weights to FP32 outputs. On MBPP item 1 at generated token 13, ordinary decoding still chooses the first candidate (37.2571 vs 37.2046) and block verification the second (37.0688 vs 37.1524).

The probe reproduces both original BF16 trajectories, captures the actual input to each vocabulary head and recomputes the entire projection with its original row count. Each row in `first-divergence.json` records the two token IDs, both sets of logits, the full-vocabulary argmax and the position within the verification block. The source trace SHA-256 digests are included. This measures agreement at the original shared prefixes. Full-generation parity and throughput require running all arms with the precision option enabled.

Run this command in the AxonMill checkout with the pinned DeepSpec evaluator and AxonMill on the Python path:

```sh
python evidence/speculative-precision/first_divergence.py \
  /path/to/Qwen3-4B /path/to/DSpark-Qwen3-4B-block7 \
  /path/to/ar.jsonl /path/to/official.jsonl result.json
```
