# Contributing to AxonMill

Start with the [development guide](docs/development.md). For a new strategy,
describe the graph contract, target hardware and fallback when the strategy
does not apply. Include a small test that works without downloading weights.

When reporting a performance change, include the baseline revision, device,
precision, workload and command. Report rejected candidates and correctness
failures alongside timing results. Keep weights, build caches and local paths
out of patches. See [third-party notices](THIRD-PARTY-NOTICES.md).
