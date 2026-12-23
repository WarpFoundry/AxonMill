# Development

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
when changing packaging. See [contributing](../CONTRIBUTING.md).
