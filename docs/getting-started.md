# Prepare a checkpoint

Use the [installation and export commands](../README.md#quick-start) from
the source root. Choose a [verified model](supported-models.md). Keep the
source weights, output directory and report separate. The build reads trusted
model files and may temporarily need twice the model size in free space.

1. Check the installed version with `axonmill --version`. If graph dependencies are missing, install the graph extra in the same environment.
2. Run `hybrid-bundle` with a fresh destination. Wait for a successful exit before copying anything. Keep `build.json` with your build records.
3. Transfer the entire output directory to the device. Use [MuxRT chat](https://github.com/WarpFoundry/MuxRT/blob/main/docs/graph-runtime.md#run-a-verified-hybrid-checkpoint) to test it.

If verification fails, keep the diagnostic output and compare the two
[frontend plans](hybrid.md) before retrying. A partially written directory
is unsuitable for deployment.
