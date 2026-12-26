# Development

**First contribution idea** · Try both graph frontends on a supported checkpoint. Include the model revision, AxonMill commit, dependency versions and the first failing operation. A small synthetic reproducer is more useful than a full model upload.

Use Python 3.12 in the source root. The gpu-tests extra adds TorchAO for CUDA tests.

```sh
python -m pip install '.[graph,gpu-tests]'
python -m unittest discover -s tests -t .
python -m unittest discover -s builders/graph -t .
```

Record which GPU checks were skipped. For a portable planner change, also exercise the
installed wheel from outside the checkout in a fresh Python 3.12 environment.

```sh
python -m pip install build
python -m build
envdir=$(mktemp -d)
python -m venv "$envdir"
"$envdir"/bin/pip install --no-deps dist/axonmill-0.1.0-py3-none-any.whl
(cd "$envdir" && bin/axonmill --version)
```

Use a clean checkout and an unused environment path. The build creates the
wheel from the source distribution. Verify the packaged profiles and license
when changing packaging.

## Contributing

For a new strategy,
describe the graph contract, target hardware and fallback when the strategy
does not apply. Include a small test that works without downloading weights.

When reporting a performance change, include the baseline revision, device,
precision, workload and command. Report rejected candidates and correctness
failures alongside timing results. Keep weights, build caches and local paths
out of patches. See [third-party notices](../THIRD-PARTY-NOTICES.md).
