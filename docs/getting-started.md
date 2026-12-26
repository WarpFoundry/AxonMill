# Prepare a checkpoint

Use Python 3.12 on a trusted Linux x86_64 build machine. Start with the
original BF16 Qwen3.5-0.8B directory under `$HOME/models`. Keep the original
weights and allow free disk space for two additional copies during export.

## Install the build tools

```sh
git clone https://github.com/WarpFoundry/AxonMill.git
cd AxonMill
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install '.[graph]'
axonmill --version
```

## Build and inspect the result

```sh
axonmill hybrid-bundle "$HOME/models/Qwen3.5-0.8B" verified --capacity 1024 > build.json
ls verified
```

Wait for exit code zero. The output directory contains `config.json`,
`tokenizer.json` and `model.safetensors`. The separate report records the
graph and output digests. If you have jq, verify the files before transfer.

```sh
jq -r '.checkpoint | to_entries[] | "\(.value)  verified/\(.key)"' build.json | sha256sum -c -
```

Copy the entire `verified/` directory to the device. In the
[MuxRT runtime](https://github.com/WarpFoundry/MuxRT/blob/main/docs/getting-started.md),
run `bin/muxrt chat /path/to/verified "What is the capital of France?" 16`.
The answer should mention Paris. This tests the handoff. For accuracy
and speed, use the [comparison protocol](benchmarks.md).

## If verification fails

| Symptom | Next step |
|---|---|
| Missing ONNX or Torch | Activate the build environment and run `python -m pip install '.[graph]'` in the source root. Check `python -m pip check`. |
| Destination exists | Choose a fresh output name. Keep previous builds intact for comparison. |
| Layout or plan mismatch | Check the [supported checkpoints](supported-models.md) and inspect the [two graph representations](hybrid.md#separate-exports). Keep the error log and do not deploy a partial result. |
