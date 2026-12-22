# Build an autoregressive deployment

AxonMill owns graph import, device planning and offline checks. Use the same environment as the optimizer for Torch Export and ONNX. Use a fresh build prefix for each version. Only transfer the completed decoder directory to a serving host.

From the AxonMill root, set VERSION, DIST and CHECKPOINT to the MuxRT version, directory containing both native decoder archives with checksums, and local checkpoint directory.

```sh
python3 -B -m unittest discover -s builders/graph -t .
python3 axonmill/compilers/build_optimizer.py "$PWD/optimizer" --decoder-only
builders/tools/build-decoder-bundle.sh "$VERSION" "$DIST" "$PWD/optimizer" "$CHECKPOINT" "$PWD/decoder"
decoder/bin/muxrt generate decoder "The capital of France is" 12
```

For paired verification append `--from-graphs model.onnx model.pt2` to the bundle command. Use exports of the same model. For legacy custom calls see `python3 -m axonmill.compilers.upgrade_torch --help`.

For an existing extracted build prefix run `builders/tools/install.sh "$PREFIX"` once. It installs the external importer in libexec/muxrt-graph/import and the bundle helper in bin. Then use `"$PREFIX/bin/muxrt" import --graph model.onnx new-deployment`. The runtime and native worker come from MuxRT. Never overlay these offline tools on a production deployment.
