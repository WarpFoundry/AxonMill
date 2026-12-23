# Build an autoregressive deployment

This guide covers assembling a native decoder. For a verified checkpoint without worker assembly, see [hybrid export](https://github.com/WarpFoundry/AxonMill/blob/main/docs/hybrid.md).

AxonMill owns graph import, device planning and offline checks. Use the same environment as the optimizer for Torch Export and ONNX. Use a fresh build prefix for each version. Only transfer the completed decoder directory to a serving host.

From the AxonMill root, set VERSION, DIST and CHECKPOINT to the MuxRT version, directory containing both native decoder archives with checksums, and local checkpoint directory.

```sh
python3 -B -m unittest discover -s builders/graph -t .
python3 axonmill/compilers/build_optimizer.py "$PWD/optimizer" --decoder-only
builders/tools/build-decoder-bundle.sh "$VERSION" "$DIST" "$PWD/optimizer" "$CHECKPOINT" "$PWD/decoder"
decoder/bin/muxrt generate decoder "The capital of France is" 12
```

For paired verification append `--from-graphs model.onnx model.pt2` to the bundle command. Use exports of the same model. For legacy custom calls see `python3 -m axonmill.compilers.upgrade_torch --help`.

## Use the frontends independently

Extract matching MuxRT runtime and worker archives into a clean build prefix. Run the following from AxonMill. Only the offline tool reads raw exports. The host and the worker retain their original executable identity.

```sh
builders/tools/install.sh "$PREFIX"
"$PREFIX/bin/axonmill-graph" --muxrt "$PREFIX/bin/muxrt" model.onnx onnx-package
"$PREFIX/bin/axonmill-graph" --muxrt "$PREFIX/bin/muxrt" model.pt2 torch-package
python3 -B -m builders.graph.check_runtime "$PREFIX"
```

The check exports a BF16 reference graph in both formats, deletes the temporary build installation, then verifies every output value using the native run and stream interfaces. The optimizer uses the importer beside the supplied host. Do not install the build tools on a serving machine.
