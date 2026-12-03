# Answer-level spot checks

This diagnostic reuses timed transcripts. It reads the source answer after generation and truncates the model response at its first EOS. For the MMLU-Pro multiple-choice items it compares a clearly indicated final letter, or a leading answer letter, with the gold choice. An unparsed response uses one place in the denominator and earns no credit. For CMRC2018 it requires equality with the single stored reference after Unicode NFKC normalization, case folding and removal of whitespace and punctuation. Paraphrases can fail that check. Each question counts once. If different repeats score differently, the report labels that question separately.

The short panel has four items per scored source. The long panel has eight. Counts apply only to the frozen prompts and generation budgets. The source fixtures include development and training examples. These spot checks measure a narrower property than official dataset scores. MBPP and CrossWOZ contribute to timing and token agreement. This diagnostic supplies no score for either of them.

Run `score.py CHECKPOINT RSI_SAMPLES_JSONL OUTPUT NAME=TRACE ...` with the model's tokenizer installed. Use inputs from the same panel in each invocation. Each report stores the full reference file hash, per-question outcomes, and counts by source and runtime.

For MBPP, run `mbpp.py CHECKPOINT PARQUET_DIRECTORY RSI_DIRECTORY OUTPUT NAME=TRACE ...`
with Transformers, PyArrow and a local Python container image. The evaluator checks
the source file hashes against the frozen RSI manifest and executes every upstream
`test_list` assertion for each question. It runs the reference solution first.
Candidate code comes from the first complete Python fence or the entire decoded
response. Each distinct completion runs in a read-only, network-disabled container
with a five-second execution limit. Two assertions may already appear in the
prompt. The result reports how many unique questions passed every supplied test.
