# Offline optimization strategies

Proposal generation, inspection and selection have separate owners. A trusted
optimizer can use rules, a search algorithm or a remote service behind its own
Python function. AxonMill runs these functions offline. MuxRT receives the
same versioned plan or deployment policy regardless of how it was chosen.

[Python contracts](../axonmill/compilers/strategies.py) use the standard library.

* A prefix proposer receives a private copy of the seed plan, the normalized
  base directory, batch size and optional session budget. Treat files as read
  only. Yield unique names and complete plans. Multiple providers can participate
  in one run. They may read the base graph and construct a plan independently.
  They must preserve the graph and weight digests and use the supported plan ABI.
* AxonMill checks identity and asks the installed importer to inspect every
  proposal. It filters by total reserved session MiB before selection. Invalid
  plans abort the run. The final import must reproduce the inspected workspace.
* A selector receives an immutable tuple of eligible candidates and returns a
  name. Prefix candidates expose workspace bytes per slot. Batch candidates
  expose measured speedup relative to serial execution. A missing measurement
  is represented by None. Eligibility, coverage and budget checks belong to
  the caller. A selector cannot reintroduce a filtered name.
* Callbacks run as trusted local code with the caller's privileges. Only use
  explicit CLI arguments or Python callables from reviewed sources. There is
  no automatic module discovery from plans, checkpoints or reports.

## Example

Save these functions in a trusted importable module named `site_policy.py`.

```python
def original(request):
    yield "original", request.plan

def smaller(request):
    from axonmill.compilers.prefix import compile_plan
    yield "smaller", compile_plan(request.base, greedy=True, prefill_rows=8)

def prefer_original(rows):
    return next(row.name for row in rows if row.name == "original")
```

Use a greedy decoder graph in either input format. Supply an unused output
directory. The default selector minimizes the inspected workspace. Add
`--selector site_policy:prefer_original` to require the original plan.
Use `--fit-history` to include the existing history candidates.

```sh
python3 -m axonmill.compilers.prefix "$GRAPH" "$OUT" --muxrt "$HOST" --greedy \
  --proposer site_policy:original --proposer site_policy:smaller --max-session-mib 64
cat "$OUT/plan-choice.json"
```

The Python API accepts `build_deployment(..., providers=[original, smaller],
selector=prefer_original)`. A plain import still compiles a single plan.
An existing history-only run retains its history-choice.json receipt.

For a paired decoder or denoiser batch report, the same selector API operates
on eligible measured widths. The default maximizes worst-panel speedup.
The memory selector minimizes total reservation, retaining the first tie.
Denoiser plans with fixed session counts may reserve identical amounts.

```sh
python3 -m axonmill.compilers.select_batch "$REPORT" --max-session-mib 64 \
  --selector axonmill.compilers.strategies:memory > policy.json
```

The prefix proposer interface currently targets prefix plans. Other plan
schemas need their own inspection adapter. Batch selection accepts both
forward and diffusion reports. Neither interface changes the online runtime.
