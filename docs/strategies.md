# Offline optimization strategies

[Extension boundaries](#extension-boundaries) · [Adaptive search](#adaptive-search) · [Custom operators](#one-registry-for-torch-and-onnx) · [Runtime handoff](#runtime-handoff)

Proposal generation, inspection and selection have separate owners. A trusted
optimizer can use rules, a search algorithm or a remote service behind its own
Python function. AxonMill runs these functions offline. MuxRT receives the
same versioned plan or deployment policy regardless of how it was chosen.

[Python contracts](../axonmill/compilers/strategies.py) use the standard library.

* A proposer receives a private copy of the seed plan, the normalized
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

## Extension boundaries

| Extension | Input and output | Owner |
| --- | --- | --- |
| Proposer | Seed to zero or more named plans | Independent offline method |
| Search | Seed and prior observations to one plan or stop | Independent offline method |
| Inspection | Named plan to a checked Candidate | Workload adapter |
| Selector | Eligible observations to a winning name | Deployment policy |
| Publication | Re-import and verify the selected plan | Workload adapter |

The shared evaluate function accepts an inspection callback. New workload
adapters can reuse the loop while supplying their own import checks and
publication logic. Only reviewed adapters supply measurements. A search
cannot supply its own reservation or bypass source identity checks.
A new plan representation or a change to the graph or weights needs an
adapter and a matching runtime contract. The current graph interfaces
preserve input identity. No optimizer is loaded in the serving process.

## Composing independent methods

A route can combine several tools without requiring one tool to know about
the others. Use `pipeline("joint", layout, schedule)` as a proposer, or pass
`--pipeline joint team.layout:apply team.schedule:apply` after the positional
arguments in either Python deployment command. Each Transform receives a
Request containing the previous step's plan and returns a plan. Returning
None skips the whole route. An exception or changed source digest stops the run.

The standalone decoder and denoiser also accept repeatable executable routes.

```sh
"$OPT" decoder-v1 --muxrt "$HOST" --graph "$GRAPH" --output "$OUT" \
  --propose-with ./control --pipeline-with joint ./layout ./schedule \
  --pipeline-with alternative ./other --select-with ./choose
```

Each route starts with its own seed copy. Intermediate plans stay offline.
AxonMill checks source identity after every step and submits only completed
routes to the workload importer. The importer measures the reservation before
selection. Include a control explicitly if every route might skip. A skipped
route produces no observation. With no eligible candidate deployment fails.
Use separate proposers or search when intermediate plans need measurement.
These transforms preserve the original graph and weights. A method that
produces new weights needs a separate artifact contract and quality checks.

## Compare external and built-in decoder plans together

For measured decoders, pass `--include-default-plans` to evaluate external
methods alongside the built-in rewrites and history layouts on both imports.

```sh
"$OPT" decoder-v1 --muxrt "$HOST" --checkpoint "$CHECKPOINT" --output "$OUT" \
  --auto-tune --max-session-mib 128 --capacity 640 --include-default-plans \
  --propose-with ./propose --pipeline-with joint ./layout ./schedule \
  --search-with ./search
```

Use unique names across all methods. The original plan enters once.
Built-in candidates precede external proposals, so an equivalent plan
retains its built-in name. Adaptive searches observe the inspected workspace
of both groups. All candidates share the same budget, correctness checks
and measurement panels. Without this flag, explicit external proposals
or searches retain their own candidate set alongside the original.
The option requires `--auto-tune` or `--measure-plans`.

### Reuse a set of strategies with an installed builder

Pass `--auto-tune --max-session-mib 128 --strategy-file strategies.json`
to `decoder-v1`, or append `--auto-tune 128 --strategy-file strategies.json`
to the installed `muxrt-build-decoder` command. Pass the same file to
MuxRT's `replays.benchmarks.graph_suite` with fresh builds to qualify
multiple checkpoints. Only AxonMill reads the descriptor.

The [session example](session-trials.json) needs no external programs.
Its `trials.reserve_session` enables the same comparison as `--reserve-session`.
The optional `trials.shared_prefill_min_rows` sets the shared cuBLAS prefill
provider and its row threshold (integer ≥ 2). Omit the linear flags when
using this field. The file can request either trial or both. Without
external strategies, the candidate set matches the equivalent CLI flags.

### Limit additional prefill weight storage

The [bounded example](bounded-prefill.json) adds `trials.prefill_weight_mib`
to the shared prefill strategy. This is a positive integer in MiB. Set it
from the space available **after** native weights, session storage and
runtime overhead. It limits extra BF16 layouts in the generated prefill
alternatives. The session budget and whole-process peak checks still apply.
External proposals own their own storage decisions.

AxonMill reserves space for the largest eligible matrix and fits the
smallest matrices first into private copies, breaking ties by weight ID.
This maximizes the count of private copies while keeping every eligible
matrix available. A single remaining matrix can use the reserved space
directly. Otherwise the remaining matrices reuse one buffer when the row
threshold is reached. Individual matrices exceeding the budget stay
native. No additional candidate is proposed when none fits.

MuxRT receives ordinary per-weight bindings and checks the sum of private
bytes plus the largest shared matrix against worker inspection. No budget
setting or optimizer is needed at inference time. In `competition/trials.json`
look for `bounded_prefill` in candidate names. A fast build without
measurement does not apply this strategy.

### Include external programs

To add external programs, include any of the following sections. These
programs run alongside built-in plans.

```json
{
  "schema": "decoder-strategies-v1",
  "propose": ["./methods/propose"],
  "pipelines": {"joint": ["./methods/layout", "./methods/schedule"]},
  "search": ["./methods/search"]
}
```

Each path names a trusted executable using the strategy v1 JSON protocol.
Relative paths start at the resolved configuration file's directory.
A named pipeline runs its transforms in order on a private copy of the seed.
Search sees inspected candidates. The configuration cannot supply scores,
change the selector or override the memory budget. Duplicate physical plans
are measured only once. As with explicit command-line callbacks, review
the configuration and its programs before use. They run with the build
user's privileges and are never discovered from a checkpoint.

## Single-session memory policy

Use `decoder-v1 --reserve-session` for a fixed fast build with
`combined_graph_reserved`. This requires a base import advertising
`reserved_session: true` and an eligible replay plan. The optimizer adds
one physical plan field and verifies that the importer preserves it.
The CUDA worker owns the allocation and lifetime. The same option on
`muxrt-build-decoder` also requests a weight audit and standalone runtime.
With `--auto-tune --max-session-mib 128 --reserve-session` compare the
seed and combined structures on both graph imports. For each eligible
structure compare ordinary execution, contiguous history, replay using
the same contiguous layout and replay with a reserved arena. The focused
search has up to eight distinct plans including the original before
provider expansion. With an already contiguous seed it preserves that
layout. The full default search supplies the direct controls itself.
Add `--linear-provider cublas-prefill-shared --linear-min-rows 128` to also
test shared prompt storage for each eligible layout. This uses the existing
provider expansion and keeps native decode. Each trial has its own physical
plan digest and retains its measured peak. Pass `--protect-graph` with the
previous physical digest to guard that plan or `--include-default-plans`
to include the wider graph search. Reserved session trials require fusion
and multiple stream turns. Add `--event-trials` to measure fixed
single-row schedules with both storage policies. Live CUPTI collection
requires a separate build. The selected
plan may use dynamic storage. Only the fixed build requires the reserved
plan to win.

## Adaptive search

Both deployment commands accept repeatable `--search module:function`
arguments or `searches=[...]` in Python. Static proposals run first.
Search functions run in order, each until it returns None. Every call gets
a fresh seed and a tuple of all previous checked candidates, including
over-budget ones. Each function must implement its own stopping condition.
Names are unique across the run. Invalid trials abort publication.
Only eligible candidates reach the selector. A search can run alone.

For example, save this policy as `budget.py` to try a bounded prefix
only when the original exceeds the total reservation limit.

```python
def fit(request, rows):
    from axonmill.compilers.prefix import history_candidates
    choices = list(history_candidates(request.plan))
    if not rows:
        return choices[0]
    if (len(rows) == 1 and len(choices) > 1 and request.max_session_mib is not None
            and rows[0].session_mib > request.max_session_mib):
        return choices[1]
    return None
```

```sh
python3 -m axonmill.compilers.prefix "$GRAPH" "$OUT" --muxrt "$HOST" \
  --ring-history --compact-scores --search budget:fit --max-session-mib 64
```

## Retain a control when exploring alternatives

Use `--proposer axonmill.compilers.strategies:incumbent` with an existing
deployable seed to include it in the measured set. With the default memory
selector it wins exact ties if listed first. A denoiser seed must include
its original planning options, including any matching observations.
The search receives those results alongside other prior trials. Every
inspected candidate, including static and composed proposals, gets its plan
file SHA-256 under trial_sha256 in plan-choice.json or history-choice.json. This covers the prepared plan that the importer inspects.
The prefix importer must support `--inspect-plan` for individual trials and
`--inspect-plans` for independent alternatives. The prefix planner groups up
to eight static proposals per round by default. The Python helper
`strategies.evaluate_groups` accepts a different width. This limits the
number of simultaneous inspection reports without limiting the search.
Each adaptive step receives all previous observations before proposing its
next trial. Scratch packing uses two rounds, first for bounds and then for
the prepared plans. Each round checks all individual proposals against the
returned graph, state layout and workspace. The winner gets a separate
publication check. Other planners can still inspect one proposal at a time.

To exercise the installed protocol on matching unplanned ONNX and Torch
decoder base packages, run the following from this repository. Use a
greedy-compatible graph with at least 32 positions supporting batch size
two and the fixed token prompt [1, 8, 15].

```sh
python3 -Bm tests.check_plan_groups "$HOST" "$ONNX_BASE" "$TORCH_BASE"
```

The replay compares full reports across both launch orders, rejects an
invalid middle proposal, then combines four packed alternatives with a
feedback trial. It compares native generated IDs with the default plan on
each import. Timers cover only the five inspection requests or their grouped
equivalent, including process startup and JSON I/O.

## Compare a transform across existing candidates

Use `strategies.variants(provider, "direct", transform)` as a proposer.
For each plan named P it emits P unchanged, then P_direct if the transform
applies. The transform receives a private copy of that plan and must keep
the original graph and weights. Return None for an unsupported layout.
The decoder uses this to evaluate contiguous history on each graph rewrite.
The existing budget, deduplication and timing checks still decide admission.

### Combine independent proposers

Use `strategies.expand(providers, alternatives)` when a second strategy
can produce several choices per plan. Pass the returned proposer to
`compete_plans.explore`, which already includes the original seed.
The proposer applies `alternatives` to the seed and each static proposal,
keeps the unmodified proposals, and names each child `parent_suffix`.
It skips expansion for adaptive search results so each search observes
the actual inspected static set before requesting its next trial.

With P static proposals and up to A alternatives per plan, allow for
up to (P + 1) × (A + 1) inspections including the seed. Identical plans
share one trial. Use a smaller provider set to limit the comparison.
The [paired decoder replay](../evidence/decoder-expansion/README.md)
demonstrates this with graph rewrites, history layout and backend choices.

## Compare one pipeline with the original plan

Use `--pipeline EXECUTABLE [EXECUTABLE ...]` on decoder-v1 or denoiser-v1
to pair an ordered chain with the original seed. This comparison fixes the
selector to the smallest reservation, breaking decoder ties by workspace
bytes and exact ties in favor of the original. For multiple independent
routes, custom ranking or adaptive search use `--pipeline-with` instead.

For the installed mixed-service comparison, supply the same ordered list
to the MuxRT graph suite and to verify-v1. The verifier reads each file
without executing it. It checks ordered executable digests across workloads,
two distinct candidate plan digests per frontend and task, measured costs
and the deployed winner. Pass `--control fixed.json` to compare the original
plan digest, inputs, outputs and resident usage to a separate fixed run.
A skipped or unchanged pipeline cannot count as a two-plan comparison.
This check does not validate the speed or accuracy of a serving engine.

## Portable optimizer executable

On Linux with GNU env and Python 3.11 or newer, build from the AxonMill
root. Set OPTIMIZER to a new absolute path on an executable filesystem.

```sh
python3 -B -S -m axonmill.compilers.build_optimizer "$OPTIMIZER"
"$OPTIMIZER" --help
```

For the current autoregressive milestone, build the optimizer alongside
MuxRT's decoder builder and decoder runtime with the same scope.

```sh
python3 -B -S -m axonmill.compilers.build_optimizer --decoder-only "$OPTIMIZER"
```

Choose one build command per output path. The decoder package keeps Torch
and ONNX import planning, external strategies, hardware measurements and
dual-reference verification. The standalone decoder verifier owns graph
identity, prefix replay and streaming checks. The full build reuses those
checks and adds the denoiser planner, runtime archive inspection and
mixed-service verification. The decoder archive excludes the mixed-service
module entirely.
Keep the exact executable used for paired measurements with the results,
since a different package has a different planner digest.

The output is an executable Python zip archive. It runs in isolated mode
with the standard library. Only the named offline modules are bundled.
The MuxRT importer separately needs the source framework on its Python
path. The optimizer is never installed in the native serving process.
Rebuild after changing a bundled strategy. The report identifies the whole file
by SHA-256. Use the original executable for verify-v1. Reproducibility
across Python or zlib versions is not guaranteed.

For a decoder-only report from MuxRT's graph_release, run the same executable
with `verify-decoder-v1 smoke.json --require-prefix-replay`. This requires
both frontends to record the result of replaying the prompt plus each
generated prefix as a fresh one-token request. The step index starts at
one for the second generated token. The verifier rejects missing, extra,
reordered or mismatched replies. Omit the flag for historical reports
without these records. If either frontend includes records, both are
checked even without the flag. Repeat the original strategy option
(`--feedback`, `--strategy FILE` or `--pipeline FILE ...`) when applicable.
This command checks the two imports, deployed weight identity, repeated
outputs, both streaming boundaries and any selected plan. Use a prompt and
generation of at least two tokens each. Plans and manifests can differ between
frontends. The report must describe those differences accurately. The check
covers the same serialized weight layout and does not establish numerical
equivalence across repacked weights. Use verify-v1 for mixed service reports.

```sh
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --graph "$GRAPH" --output "$OUT" --feedback
"$OPTIMIZER" denoiser-v1 --muxrt "$HOST" --graph "$DENOISER" --output "$IMAGE_OUT" \
  --base "$BASE" --checkpoint "$CHECKPOINT" --observations "$TRACE" --feedback
```

These commands expose a fixed and an adaptive integration profile.
To replace individual steps, use the [external protocol](#external-strategy-protocol)
or Python callbacks. The graph and checkpoint cannot choose an executable.

The [decoder search](../axonmill/compilers/feedback.py) and the full build’s
[optional commands](../axonmill/compilers/mixed_commands.py) exercise the
public API. They are integration fixtures. Other searchers may use their
own candidate sets and selectors. In the MuxRT checkout run the same
installed graph suite twice with matching archives and standard exports.

```sh
suite=.github/scripts/smoke-graph-suite.sh
"$suite" "$VERSION" "$DIST" "$OPTIMIZER" "$EXPORTS" "$CHECKPOINT" > fixed.json
"$suite" "$VERSION" "$DIST" "$OPTIMIZER" "$EXPORTS" "$CHECKPOINT" --feedback > adaptive.json
"$OPTIMIZER" verify-v1 adaptive.json --control fixed.json
```

For graph-only builds, add `--graph-only` before the version in both
invocations. Only the runtime and builder archives are used. The verifier
requires the import and serving host digests to match for this archive pair.
The builder installation contains the checkpoint providers. A separate
runtime installation executes the generated packages.

To test a separate graph runtime, add `--graph-runtime` before the
version in **both** suite invocations. The full MuxRT package and graph
builder prepare the deployments. The graph runtime runs the isolated
controls, decoder continuations and mixed CUDA service. The suite
requires all three matching archives and checksum files.

```sh
runtime="$DIST/muxrt-graph-runtime-$VERSION-linux-x86_64.tar.gz"
"$OPTIMIZER" verify-v1 adaptive.json --control fixed.json --runtime-archive "$runtime"
```

The verifier checks that the decoder, isolated diffusion and mixed
service records identify the same runtime host and CUDA probe, and
that the import host is distinct in the three-archive mode. Both arms must use the same import
host, runtime, probe and archives. Supplying the trusted runtime archive
also checks its digest and the actual binary contents without extracting
or running them. Without the archive the check only compares the recorded
identities. Existing single-host reports are still accepted without the
archive argument. These checks establish consistency of the supplied
records, not independent attestation of a remote machine.

The control check verifies the two named alternatives for each workload,
the winning plan digest, the measured incumbent, native streaming and
mixed outputs and the resident memory of the worker pair. Both arms now use the same checked deployment writer. Earlier fixed
reports retain a separate canonical digest for the pretty-printed plan.
On 2026-12-21 both ONNX and Torch passed on one RTX 5060 Ti with the
MuxRT 0fc3891b archives. The decoder workspace dropped from 4,136,704 to
2,447,104 bytes per slot. The original denoiser retained its reservation.
Both worker pairs used 1,378 MiB. An earlier search omitting that incumbent
used 1,410 MiB. This regression check makes no throughput or accuracy claim
beyond the replayed requests.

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

## Denoising graphs

The [denoiser planner](denoiser.md) uses the same proposer and selector
contracts. The base directory is a normalized deployment. Without planning
flags the seed contains the source identities and an empty list of choices.
Supply complete plans from trusted providers. Each candidate goes through
an actual import with the original checkpoint and graph. AxonMill verifies
the imported files, choices and phase contract, reads the reservation and
removes that trial before starting another. The winning deployment must
reproduce the full inspected manifest before publication.

For example, save the following as an importable module named `experiment.py`.

```python
from axonmill.compilers.denoiser_plan import compile_plan

def first(request):
    yield "combined", compile_plan(request.base, views=True, nearest=True)

def second(request):
    yield "single", compile_plan(request.base, views=True)

def last(rows):
    return rows[-1].name
```

```sh
"$HOST" import "$CHECKPOINT" "$BASE" --graph "$GRAPH"
python3 -m axonmill.compilers.denoiser_plan "$BASE" "$OUT" \
  --muxrt "$HOST" --checkpoint "$CHECKPOINT" --graph "$GRAPH" \
  --proposer experiment:first --proposer experiment:second --max-session-mib 512
```

The memory selector compares per-slot MiB multiplied by the admission
limit. This may differ from the batch width. Ties retain the first eligible
plan. Denoiser imports provide no byte-level workspace measurement. Add
`--selector experiment:last` to select the last eligible proposal. Compare
`plan-choice.json` and `denoiser-plan.json` across runs in separate output
directories. This checks deployment consistency only. Use a separate
quality and performance replay before promotion.

## External strategy protocol

Both portable deployment commands accept trusted executable paths. This
allows independent rule engines, measured search, or a client for an agent
to evolve separately from AxonMill and MuxRT. The goal is to compare methods
under the same importer, memory limit and release tests. The built-in
heuristics are examples. Add new methods without changing the serving ABI.

```sh
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --graph "$GRAPH" --output "$OUT" \
  --propose-with "$RULES" --search-with "$SEARCH" --select-with "$POLICY" \
  --max-session-mib 512
```

Proposers and searches are independently repeatable. External generators
replace built-in generation and cannot accompany --feedback. A selector alone
can customize --feedback. The default selector minimizes reservation. External
denoiser generators can omit --observations to start from a neutral plan.
Scratch proposals still require a trace. The decoder uses a greedy seed.
Generators can ignore seed choices and read the normalized base directly.
All plans must fit the existing workload ABI and preserve source digests.

Each call starts a process with no arguments and a 300 second timeout.
Read one UTF-8 JSON object from stdin. Return one JSON object on stdout,
send diagnostics to stderr and exit zero. The request contains version 1,
role, and candidates (an array of Candidate fields, missing metrics are null).
Propose, transform and search also receive request with absolute base, plan, batch_size
and max_session_mib. Treat files as read-only.

| Role | Candidates | Response result |
| --- | --- | --- |
| propose | Empty | Array of objects with name and plan |
| transform | Empty | Next plan object or null to skip this route |
| search | All inspected trials | One such object or null to stop |
| select | Only eligible trials | Winning name |

For example, an executable proposer retaining the seed can be written as

```python
#!/usr/bin/env python3
import json, sys
message = json.load(sys.stdin)
assert message["version"] == 1 and message["role"] == "propose"
trial = dict(name="seed", plan=message["request"]["plan"])
print(json.dumps(dict(version=1, result=[trial])))
```

Searchers must terminate. Processes run with operator privileges and are
not sandboxed. Record executable digests and configuration alongside the
experiment. The zip archive digest covers only bundled code. An external
method cannot submit its own timing or reservation as a trial. Inspection
and re-import remain mandatory. Publication alone gives no performance or
quality guarantee.

See the [installed two-frontend smoke check](../evidence/external-strategies/README.md) for a complete three-role executable and verified selection receipts.

### Mixed service qualification

Use the [standalone example](../evidence/external-mixed/strategy.py) with
the installed MuxRT graph suite. This fixture proposes a seed and evaluates
up to two more candidates per workload. It ranks by session reservation
then workspace. It is not a recommended deployment policy.

```sh
strategy="$PWD/evidence/external-mixed/strategy.py"
cd "$MUXRT"
suite=.github/scripts/smoke-graph-suite.sh
"$suite" "$VERSION" "$DIST" "$OPTIMIZER" "$EXPORTS" "$CHECKPOINT" > "$OUT/fixed.json"
"$suite" "$VERSION" "$DIST" "$OPTIMIZER" "$EXPORTS" "$CHECKPOINT" --strategy "$strategy" > "$OUT/external.json"
"$OPTIMIZER" verify-v1 "$OUT/external.json" --strategy "$strategy" --control "$OUT/fixed.json"
```

For this comparison one executable handles all three roles. The verifier
hashes it without executing it. The external comparison requires at least
two distinct plans per workload, including the fixed control identified
by digest. It checks the selected plan against the deployment, validates
streaming and mixed outputs, and rejects an increase in resident memory.
It does not assume a specific ranking objective or reproduce the policy.
Built-in feedback regression tests separately check their expected trial
names and minimum-cost selection. Archive any external dependencies and
configuration separately. Executable hashes do not cover them.

## Promotion after measurement

Use `promote-decoder-v2` for a BF16 decoder release with two external
references. Use the same unmodified checkpoint and native deployment
for both comparisons. Pass frozen answers followed by raw ABBA timing
reports for vLLM and then SGLang. Each capture must measure both process
orders. The tool recomputes quality, peak device memory, first-token
latency and decode latency. A regression against either engine disqualifies
the candidate before an external selector sees it.

```sh
"$OPTIMIZER" promote-decoder-v2 --labels "$LABELS" \
  --candidate trial "$VLLM_ANSWERS" "$VLLM_PERF" "$SGLANG_ANSWERS" "$SGLANG_PERF" \
  --deployment trial "$DEPLOYMENT" --output "$NEW_RELEASE"
```

The answers and timing reports can be raw JSON or gzip-compressed JSON.
Both promotion versions and the standalone qualification module read them
directly. Evidence digests cover the uncompressed report bytes, so changing
compression leaves the decision unchanged. The frozen labels file still uses
its original gzip digest.

Pass `--details` to include all reference checks in each trial. The checks
contain per-subject scores, changes in correctness, both launch orders at
each prompt length and process-group memory. This uses the same calculation
as the gate. It works with the portable executable, including when the
candidate fails. Exit code 1 with a JSON report means no candidate qualified.
Invalid inputs produce a command error. Omit both `--deployment` and
`--output` to replay archived evidence without any model files.

Repeat the candidate and deployment arguments to compare several plans.
For a shared graph manifest, distinct `direct_stream` settings are separate
candidates when both device and physical plan digests are present. Bind
turns and CPU placement at build time. Keep the launcher CPU mask fixed.
The active subset may vary with placement. For the same manifest, the
optimizer requires identical exports, mappings, physical plan, answers
and generated sequences across policies. It rejects duplicate profiles.
The multi-profile decision records the settings per candidate and only
publishes the measured winner. Legacy unbound captures retain their
original placement checks.

The v2 command binds the two captures to the same native artifact,
export and mapping digests, placement, generated sequences, quality
answers and prompt panel. Each external engine has its own reference
settings and must reproduce its own outputs. Each candidate's reported
speedup is the minimum across both engines, prompt sizes and orders,
including pooled measurements. A valid comparison with no eligible
candidate returns 1 without creating an output. Invalid evidence returns
2. Neither success nor failure modifies a running deployment.

For a detailed independent audit, run
`python -m axonmill.compilers.qualify_decoder LABELS VLLM_ANSWERS VLLM_PERF --second SGLANG_ANSWERS SGLANG_PERF --require-pass`.
The bundled optimizer and these checks operate on local trusted evidence.

### Check a release on the serving host

New timing and quality captures include a CUDA device identifier digest
and a normalized physical plan digest. They must agree across both
references, both frontends and all captures of that candidate. Older
reports can still be audited without an output directory. A new release
requires both identities. Recollect measurements when they are absent.

On successful publication, the optimizer writes `policy.json` alongside
`deploy.json` and records its SHA-256 in the promotion report. Check the
policy on the intended host before serving, using the actual available
session budget in MiB.

```sh
"$(dirname "$HOST")/axonmill-graph" --muxrt "$HOST" --select "$NEW_RELEASE/policy.json" "$NEW_RELEASE" \
  --max-session-mib "$SESSION_MIB"
```

Selection checks the physical GPU, driver, host, package and reservation.
It returns the verified deployment path. It does not configure launch
settings. Reproduce the recorded `measured_runtime` placement and stream
turn count separately. This check assumes trusted reports and policies.

### Single-reference experiments

Use decoder-v1 to prepare trial directories. For a single-session BF16
decoder, measure each independently with MuxRT graph_quality --frontends
and graph_baseline --capture-lengths. Use trusted raw reports and the
same frozen labels. The installed optimizer can then screen all candidates
without importing a framework or loading model code.

```sh
"$OPTIMIZER" promote-decoder-v1 --labels "$LABELS" \
  --candidate fixed "$FIXED/answers.json" "$FIXED/perf.json" \
  --candidate proposed "$ALT/answers.json" "$ALT/perf.json" \
  --deployment fixed "$FIXED/onnx" --deployment proposed "$ALT/onnx" \
  --output "$NEW_RELEASE" > decision.json
```

Omit both --deployment and --output to audit archived reports only.
Exit 0 means a winner, 1 means no qualified candidate, and 2 indicates
invalid input. Always check the exit status. Use a new output path.
A failed comparison never replaces the running deployment. The output
contains the native package, deployment file and measured policy. The optimizer
rechecks the staged worker, weights and manifest against the measured
digests before publishing. Reports are local evidence, not signatures.

Each candidate must pass the dual-frontend quality and answer retention
checks, peak memory limit and first-token and decode thresholds for
every length, both orders and pooled samples. An optional --max-session-mib
adds an admission constraint. Comparisons hold the device, runtime,
worker, weights, workload, placement and reference results fixed. Trials
must have distinct manifest identities.

The default ranking maximizes the lowest observed speed ratio, breaking
ties by lower session MiB. Use --select-with EXECUTABLE to change ranking.
The existing select protocol receives eligible candidates only, with
speedup, first_speedup and decode_speedup as worst ratios, peak_mib as
measured native peak, and correct and questions as labelled counts.
No selector runs if all trials fail. The decision includes the evidence
and optional selector digests. Re-measure on each target system.

## Custom Torch operators before planning

A trusted Python provider may decompose pure custom calls before the graph
reaches the importer. Supply the qualified name, argument schema, reference
function and implementation in exportable Torch operations. The schema
must match the source default overload and return one fresh tensor.
For example, put this provider in a module named my_rules.

```python
import torch

def register(add):
    add("demo::square", "Tensor x", torch.square, lambda x: x * x)
```

```sh
python3 -m axonmill.compilers.upgrade_torch input.pt2 standard.pt2 --provider my_rules:register
axonmill-graph --muxrt "$HOST" standard.pt2 deployment
```

Repeat --provider for independent libraries. The tool rejects duplicate
registrations and compares the reloaded output against the supplied
reference on the saved example with zero tolerances before publishing.
The reference must faithfully implement the original operator. The check
does not independently establish that fact or cover other inputs. Only
use trusted code and captures. Static migration requires a single immutable output. For a symbolic row
axis, use the bounded migration procedure below. It does not copy native kernels into the graph.
The resulting ATen operations must still fit the target importer subset.
No Python providers are loaded during serving.

## One registry for Torch and ONNX

The offline [operator registry](../axonmill/compilers/operators.py) accepts
explicit providers. A provider can register either frontend or both.
Existing Torch providers can call the registry directly. New providers can
use its torch and onnx methods. This source tool runs before planning.
The portable planner and serving process do not import the registry.

For ONNX, bind an exact custom domain, operation name and imported
domain version to a reference function and a builder. The reference receives
arrays and node attributes and returns one array. The builder receives
the graph's standard opset version and returns an ONNX FunctionProto using
only that opset. Use pure functions and trusted input files. For example,
save the following in a module named my_rules.

```python
def register(registry):
    import numpy as np
    from onnx import helper as h

    def body(version):
        return h.make_function("demo", "Square", ["a"], ["b"],
            [h.make_node("Mul", ["a", "a"], ["b"])],
            [h.make_opsetid("", version)])

    registry.onnx("demo", "Square", 1, np.square, body)
```

Each example directory contains serialized ONNX TensorProto files named
input_0.pb, input_1.pb and so on in graph input order. Supply representative
examples from the original workload. ONNX processing itself requires no Torch.

```sh
python3 -m axonmill.compilers.upgrade_onnx input.onnx standard.onnx \
  --provider my_rules:register --example sample0 --example sample1
axonmill-graph --muxrt "$HOST" standard.onnx deployment
```

The converter compares the reference and expanded values at every custom
call and graph output for every example, including dtype and shape. It
publishes a new file only after checking the reloaded graph. References are
supplied by the provider. These examples cannot prove equivalence on unseen
inputs. The initial scope covers flat, self-contained inference graphs with
static or bounded matrix inputs, one output per custom call, no overloads or local
functions, and operations supported by the ONNX reference evaluator.
External initializer files and nested graphs are excluded. MuxRT still
requires its own supported subset after expansion.

Run `python3 -B -m tests.check_operator_import "$HOST"` from the AxonMill
root with the installed MuxRT graph builder on a CUDA machine. This
[shared provider](../tests/check_operator_import.py) checks two calls,
nonempty BF16 weights, identical native package files and three inputs
through both run and stream. Private kernel binaries are not carried over.

## Native CUDA regions

A provider with an existing kernel can replace one or more regions after
normalization. The [offline adapter](../axonmill/compilers/native_regions.py)
uses an installed MuxRT graph builder. Supply a trusted base from the same
installation, a trusted shared object built against operator_abi.h, regions
and a nonempty array of forward request inputs. Both the importer and the
worker execute library code. Only use reviewed binaries.

```sh
python3 -B -m axonmill.compilers.native_regions --muxrt "$HOST" --base "$BASE" \
  --library "$LIB" --regions regions.json --examples examples.json --output "$OUT"
```

The regions file lists normalized nodes in topological order. The last
node supplies the single output, including its shape. List every distinct
external operand once in the order the kernel expects, including any
weights. Intermediate results must have no outside consumers. For example,
the first region in the [paired test](../tests/check_native_regions.py) is

```json
[{"operation":"demo.square","nodes":["n1","n2"],"inputs":["n0"]}]
```

The adapter binds the offer to the graph, weights and library. It checks
that the candidate uses the same worker and weights, replays original and
candidate with stream --reuse, and requires identical final outputs on
the supplied inputs before publishing. native-check.json records the
examples and output digests. A passing example check does not guarantee
intermediate equality, general accuracy or speed. Keep the original
deployment for broader comparisons.

The initial ABI accepts one static BF16 matrix forward request per session
with one session, canonical dense operands and no private workspace.
The caller supplies an equivalent reference region. The tool cannot
infer kernel semantics or import an unknown custom domain on its own.

## Select measured native regions

Use the MuxRT graph_variants benchmark for a normalized static BF16
control and one or more native deployments built from it. Supply at least
three distinct request inputs per panel. Keep confirmation inputs separate
from development and screening inputs. Run on the deployment GPU.

```sh
python3 -B -m axonmill.compilers.select_regions first.json --repeat second.json \
  --max-session-mib 64 > policy.json
axonmill-graph --muxrt "$HOST" --select policy.json "$BASE" "$ONE" "$TWO" --max-session-mib 64
```

The selector checks both launch orders, at least seven timings per input
after at least 150 ms of resident warmup, exact result digests and the
observed process-group memory peak. The control is always an option if
within budget. The experiment requires a candidate to improve every
per-input median by a factor of at least 1.03 without increasing the
session reservation or sampled peak. This conservative threshold is a
choice for replacing an existing implementation, separate from the joint
release requirement of parity with a general-purpose engine.

The default selector maximizes the worst screening speed ratio. A trusted
--select-with executable receives only eligible screening results through
the select protocol. If the chosen deployment fails confirmation, the
original wins if within budget. No second choice is fitted on holdout.
Repeat --repeat to require all runs to agree on the registered device,
runtime, artifacts, inputs and controls. Repetitions contribute their worst
ratios and any failures. Exact duplicate runs are rejected.

The resulting graph-static-v1 policy names a measured artifact. The
installed MuxRT builder checks local hardware, host, worker, manifest,
weights, optional shared library and session budget before returning its
deploy.json path. Policies and raw measurements must come from trusted
sources. A device or binary change requires new measurements.

## Tune a direct stream without rewriting the graph

Use the portable optimizer with a local single-session matrix or decoder
package. The control uses the deployed turn limit and CPU placement.
A package without an explicit profile defaults to one turn and inherited
placement. Both imports must agree on that profile and any text settings.
Choose distinct alternatives. The selected package keeps the checked
tokenizer and EOS IDs for native generation. See the [text deployment
run](../evidence/decoder-stream-text/README.md) for a profiled control.
The candidates
only change direct stream settings. The optimizer stages one private
package per import, links its files across profiles, runs the installed
measurement and validates the chosen deployment on the holdout.

```sh
"$OPTIMIZER" compete-streams-v1 --muxrt "$HOST" \
  --base "$ONNX" --base "$TORCH" --output "$DEST" \
  --profile grouped 16 inherit --profile pair 16 pair \
  --screen screen.json --holdout holdout.json --max-session-mib 128
"$HOST" stream "$DEST/deploy.json" --reuse < requests.jsonl
```

Use absolute paths. Unset MUXRT_CPU_PLACEMENT for the competition.
Use --decoder for incremental generation. Supply JSON arrays of at least
three distinct inputs per panel, with disjoint inputs between panels.
Matrix entries contain values and an iteration count for iterative graphs.
Decoder entries contain only token_ids with matching length profiles.
The profile command defaults to parity and accepts --min-speedup and
--select-with. The selector only sees eligible profiles. A single import
is measured twice. Publication keeps the control if confirmation fails.
The competition directory contains the raw runs and the replayable
policy. Pass --min-speedup 1 to select-graph-v1 to replay the parity default.
Direct stream settings also travel with a promoted decoder when its
external measurements include CPU placement. This competition only compares
internal settings and does not authorize a general-purpose engine release.

Each new stream trial must report the launcher and active CPU masks.
For pair placement, the two entries in runtime.topology follow the active
CPU order and contain Linux physical package and core IDs. They must share
a socket and belong to different cores. The optimizer checks these records
offline and requires the same launcher mask across imports. Old reports
without runtime records remain replayable separately. They cannot be mixed
with new records or used for a new stream competition. Publishing a decoder
with pair placement requires physical core evidence.

## Offline replacement threshold

The graph competitions and select-graph-v1 accept `--min-speedup FACTOR`.
The default 1.03 retains the earlier offline replacement policy. Use 1 for
parity, for example to prefer a smaller reservation at equal speed. The
default ranking breaks equal speed ties by smaller session reservation.
An external selector receives only eligible screening candidates.
The factor must be finite and at least 1. It applies after aggregating
both orders and all repeats. For decoding the same phase must meet it
in screening and holdout, with no slowdown allowed in either phase.
Output, memory and burst tail checks still apply. Nondefault thresholds
are recorded in the policy. Pass the same value to --verify-policy.
A comparison between internal plans cannot qualify an external engine
baseline.

## Select incremental decoder deployments

The same select_regions CLI accepts decoder-replay-v1 reports from the
MuxRT graph_variants benchmark with --decoder. Supply a single-session
control and distinct plans using the same BF16 graph, weights and worker.
The benchmark compares a first-token request followed by a continuation
of 16 tokens on each prompt. Screening and holdout prompts must differ
while their ordered length profiles match.

For a stricter check, pass `--require-top-scores` when comparing decoder
plans, prefill blocks or single-session decoder stream profiles. Use the
same flag with `select-graph-v1` during replay. It requires decoder-replay-v2
from every run and records the requirement in the policy. Existing v1
reports remain replayable without the flag.

MuxRT runs an extra untimed generation after measurement. For each prompt
it reports the first prediction and all 16 continuation predictions.
The selector checks the vocabulary, ranked IDs and finite scores at each
position, reconstructs the greedy output digest and checks control
agreement across runs. A candidate must exactly match the control's top
eight entries (or the whole vocabulary if smaller) on both panels.
A difference disqualifies the candidate with `prefill_scores` or
`decode_scores` even when the greedy sequence is unchanged. This check
does not cover the remaining logits or establish task accuracy.

The selector recomputes separate first-token and next-16 speed ratios
from the per-input median times, using the worst ratios across both
launch orders and any repeated runs. Each phase must at least match the
control. By default one consistent phase must reach 1.03 in both panels. The geometric mean ranks candidates only after
the individual phase checks. Output digests must agree, and neither
sampled peak memory nor session reservation may grow. External selectors
receive first_speedup and decode_speedup for eligible screening results.

A graph-decoder-v1 policy binds the complete manifest as well as the
physical plan, GPU, host, worker and weights. Resolve it using the same
installed --select command as for static policies. A budget below the
selected reservation requires a new decision. Prompt block selection
does not qualify a model against a general-purpose serving baseline.

## Select grouped decoder requests

Use MuxRT graph_variants with --bursts round-robin to compare deployments
of one greedy graph at different session widths. Include a width-one control.
Pass two independently measured reports to the offline selector.

```sh
python3 -m axonmill.compilers.select_regions onnx.json --repeat pt2.json \
  --max-session-mib 16 > policy.json
```

For burst-replay-v1 the budget covers all slots (width times MiB per slot).
For each prompt mix and launch order, require matching generated IDs,
a median full-burst speedup of at least 1.03, and no regression in
nearest-rank P95 request completion time or sampled GPU peak. Sampling
can miss transient allocations. Separate traces must show at least one
call at the requested width in each of prefill and decode for each mix.
The holdout checks the screen winner. Keep the selected scheduler in
the environment for both deployment validation and serving. This policy
does not establish performance for other arrival patterns.

## Discover native regions on normalized graphs

A trusted offline provider accepts a graph dictionary and yields zero or
more ABI 1 region dictionaries. Use the same provider for normalized
Torch and ONNX deployments. The provider can implement its own search or
use the optional single-output DAG matcher in axonmill.compilers.regions.

```python
from axonmill.compilers.regions import Pattern

square = Pattern("demo.square", ("x",), (
    ("product", "mul", ("x", "x"), {}),
    ("result", "relu", ("product",), {}),
))
```

Each step declares a result label, opcode, ordered arguments and operator
attributes. Repeated labels require the same operand. Distinct labels
require distinct values. The input tuple defines ABI argument order.
Shape constraints can be supplied through accepts(graph, bindings).
The matcher skips regions whose intermediate values have outside readers.
It checks structural suitability only. Use the library inspector for
shape support and differential replay for actual outputs.

```sh
python3 -m axonmill.compilers.native_regions --muxrt "$HOST" --base "$BASE" \
  --output "$OUT" --library "$LIB" --examples "$SAMPLES" \
  --provider tests.check_native_regions:square
```

SAMPLES is a JSON array of graph inputs. Repeat --provider for ordered
priority within one library. The first offer wins overlaps. Each provider
receives its own copy of the graph. No match fails without publication.
Alternatively use --regions with an explicit JSON list. For performance
competition run separate builds and compare them with the original using
graph_variants. A matching pattern alone never proves a speedup or
general numerical equivalence. Providers run only offline and must be
chosen explicitly by the caller.

## Compare independent implementations and publish one graph

Run axonmill.compilers.compete_regions with repeated
`--candidate NAME LIBRARY MODULE:PROVIDER` arguments. Each candidate
has its own library and graph discovery pass. Providers targeting the
same nodes compete independently here. Within a single plan,
native_regions still resolves overlaps by priority.

Pass one --base per equivalent capture. A single base triggers two
measurement runs. Multiple bases must yield identical deployments.
To override installed measurement, supply a trusted --measure module:function with signature
(host, folders, panels, repeats) returning static-replay-v1. The default
ranking uses the worst measured ratio. An optional --selector
module:function can rank eligible candidates. All imports are explicit
and run only in the offline process.

The screen panel checks candidate outputs before measurement. An invalid
proposal, failed inspection, replay mismatch or duplicate implementation
is excluded. If none survive, the tool fails without creating an output
directory. The existing base remains usable. A successful measurement
can still select the original graph. The same correctness, peak memory,
speed, budget and holdout gates apply as in select_regions.

The final output contains one deployment plus competition/policy.json,
rejected.json and the measurement reports inside competition/. MuxRT
checks the staged artifact against the measured policy. A final holdout
replay must match the control before publication. Temporary candidates
are removed on success and failure. Use a new output directory outside
all bases. Budget for simultaneous candidate copies during measurement.

## Publish a measured incremental decoder

compete_decoder uses the same measurement and publication code as
compete_regions. Supply normalized base directories for equivalent exports.
A single base triggers a second measurement. Choose one protocol per run.

* --blocks 32 16 8 compares single-session physical plans. The first block
  is the control. Each prompt generates one ID then resumes for 16.
* --widths 1 2 4 --scheduler round-robin --prefill-rows 32 compares grouped
  requests under a fixed scheduler. The first width must be one. The
  session cap applies to the aggregate and peak sampling remains separate.

The optional --measure override accepts a trusted callable taking host, folders, panels,
repeats and keyword arguments decoder and scheduler. The report schema
must match the requested mode. The optional --builder module:function
receives host, base, output and keyword arguments batch_size, greedy and
prefill_rows. It can use independent prefix strategies or its own build
process. It must produce a compatible MuxRT deployment in the supplied
directory. Different physical plans must remain comparable under the
measurement adapter. Invalid builds or incomparable measurements abort
publication. The optional --selector ranks eligible screen candidates.

After the host validates the selected deployment, an independent stream
generates the complete response to each holdout prompt without a resume
or simultaneous peers. The ordered token IDs must match the measured
control including request attribution within each group. Only then does
the temporary deployment move to the requested output. For grouped
deployments use the measured scheduler at selection and serving time.
Use separate output paths for different traffic patterns.

### Scheduler binding for grouped deployments

Use a MuxRT host and graph builder supporting the top-level scheduler
field. Before timing, compete_decoder writes the chosen scheduler into
every grouped deploy.json. A builder that supplies a conflicting scheduler
is rejected. The measurement adapter must report deployment_sha256
for every grouped candidate. This digest covers the complete file.
The final selection runs without MUXRT_POLICY or EDGE_POLICY to verify
that the deployment carries its own binding. The native run and serve
commands use that binding without importing AxonMill. An explicit
conflicting scheduler prevents service startup. Older hosts and builders
must be upgraded before building these deployments.

## Bounded row counts in native regions

A normalized matrix graph can carry row_range with inclusive lower
and upper limits. The stored shapes describe capacity. Providers must
support every row count in the interval. The MuxRT worker checks the
native descriptor for every permitted size and passes the live size to
the library for each call. Constant operands retain their declared shapes.

For a bounded graph, native_regions requires examples at both endpoints
and at least one interior size if one exists. The checked_rows field in
native-check.json lists the sizes actually replayed. The descriptor check
does not certify numerical behavior on unsampled inputs. For competition
include these examples in the screen panel and use disjoint inputs in
the holdout. Use a MuxRT builder and worker with row-range support.

```sh
python3 -Bm tests.check_dynamic_rows "$HOST" "$LIBRARY"
```

The fixture covers both export formats, changing lengths within one
resident process, a native replacement and an unchanged projection.
It exercises shape handling for forward graphs only.

## Compare concurrent matrix requests

Use compete_matrices for standard BF16 exports with a bounded symbolic
leading dimension. Give --source once per equivalent export, --row-range
MIN MAX, and --widths beginning with one. The builder callback takes
host, source, folder and keyword arguments bounds and width. The
measurement callback receives scheduler and matrix=True. Each case is
a JSON object with a matrices array of flattened inputs. Keep inputs
disjoint between panels. Exercise both row limits and an interior size
when available, with at least two distinct mixtures of lengths.

A matrix-replay-v1 measurement must demonstrate the offered width on a
forward operator for each mix. The same memory, output, latency and P95
checks as for decoder bursts apply. Only one deployment survives. Before
publication the tool runs each holdout matrix individually and compares
its output and shape by request ID to the timed control. The published
graph-matrix-v1 policy binds the scheduler and deployment digest.
The default measurement adapter compares graphs without external
libraries. For native replacement on an already grouped base,
native_regions preserves the width, row limits and scheduler and checks
outputs on a reused stream. Use tests.check_matrix_batch with the
MuxRT graph_operator fixture to verify mixed execution on CUDA.

### Iterated forward graphs

Use `compete_matrices --max-iterations N` when the deployment explicitly feeds
its only BF16 output back to the same input for a bounded number of steps.
For each panel group, supply an `iterations` array aligned with `matrices`.
Both panels must cover one and multiple steps with identical profiles and
disjoint data. The builder receives the optional keyword `max_iterations`
only for this mode. Builders can vary execution strategy within these bounds.
Selection checks the iteration limit and compares full request times, including
all steps. Individual replay checks the grouped outputs before publication.

A region provider may replace a closed subgraph inside a step. It need not
implement iteration or batching. The native verifier checks the state layout,
iteration limit and single-step and multi-step outputs. The receipt records
`checked_iterations` and `checked_stream_turns`. For iterative deployments
the verifier first checks both serial outputs. It then runs the control and
candidate again with a window of up to 16 turns, capped at the largest
example. Both must match the serial control before the staged package is
published. A window is a requested upper bound. The host may stop earlier.
Run `python -m tests.check_iterations HOST LIBRARY`
with the MuxRT graph operator fixture to exercise both export formats.
This fixture starts from a recognized graph and inserts a trusted region.
An unknown source operator still needs a frontend mapping or decomposition.

### Bounded migration of custom matrix calls

Both upgrade tools accept `--row-range MIN MAX` for a BF16 input and
output sharing one symbolic leading dimension. Each has a fixed column
count. Provide examples at both endpoints and one interior size when
available. The returned `checked_rows` lists the actual sample sizes.
The checks cover the supplied references and inputs only.

For Torch, the saved positional example counts toward coverage and must
be within the requested interval. Additional examples are individual
tensors saved with torch.save. The tool checks the reference against
the decomposition at the call boundary before export and checks the
reloaded program's final outputs. It rejects bounds wider than the
original export. For ONNX, provide a directory per example as above.
The standard ONNX model carries a metadata entry `muxrt.graph.row_range`
whose value is a JSON array of two inclusive integer bounds. The MuxRT
matrix builder accepts the same interval or a narrower one. Other readers
may ignore this metadata. Avoid stripping it before import.

For the fixture with a saved three-row Torch example, run the following
from AxonMill. Replace the fixture provider with trusted rules for your
source when adapting these commands.

```sh
python -m axonmill.compilers.upgrade_torch input.pt2 standard.pt2 \
  --provider tests.check_operator_import:register --row-range 1 8 \
  --example 1/x.pt --example 8/x.pt
python -m axonmill.compilers.upgrade_onnx input.onnx standard.onnx \
  --provider tests.check_operator_import:register --row-range 1 8 \
  --example 1 --example 3 --example 8
axonmill-graph --muxrt "$HOST" standard.pt2 torch-deploy --row-range 1 8
axonmill-graph --muxrt "$HOST" standard.onnx onnx-deploy --row-range 1 8
```

Run `python -Bm tests.check_dynamic_operator HOST LIBRARY` to generate
the fixture in a temporary directory, migrate both graphs, reject wider
imports, apply a separate native region provider and compare both CUDA
implementations against PyTorch across repeated requests.

## Custom operations and strategy boundaries

A custom call can constrain a region without constraining the whole graph.
For example, an importer may optimize independent branches while preserving
the order of a stateful call. Any opaque call still needs a compatible
execution backend. Never assume a call is pure from its input shapes alone.

The current [operator registry](../axonmill/compilers/operators.py) accepts
explicit Torch and ONNX rules with a reference and a decomposition.
Check the decomposition on representative inputs and preserve shape bounds.
The expanded region can subsequently be selected for native replacement.
Such a replacement needs its own correctness and performance checks.
An opaque library alone supplies neither a decomposition nor permission to
move operations across it. The direct path below uses a separate API. Vendor-specific fusion rules
remain a possible extension.

### Direct native bindings without decomposition

A trusted provider receives the export suffix (`.pt2` or `.onnx`) and returns
an iterable of explicit bindings. Multiple providers can supply disjoint
operations. See [a dual-format provider](../tests/check_direct_calls.py).
The operator need not have a framework kernel, decomposition or Python
implementation. The caller supplies independent whole-graph input and
expected-output JSON arrays, in matching order.

```sh
python3 -Bm axonmill.compilers.direct_calls "$HOST" "$SOURCE" "$DEST" "$LIBRARY" \
  cases.json expected.json --provider my_package.rules:bindings \
  --row-range 1 8 --max-iterations 3
```

Omit row and iteration flags for a static single-step export. MuxRT validates
the source and library digests and the operator ABI. AxonMill checks the
deployment receipt, bounds, example coverage and exact outputs in staging.
A mismatch leaves the destination absent. This correctness screen does not
qualify speed or establish correctness beyond the supplied inputs.

The contract is limited to side-effect-free positional BF16 matrices of
identical shape, with one freshly written result. Choose the decomposition
path for graph rewrites inside a call. A direct binding preserves the call
and the surrounding supported graph. Do not use it for state updates,
aliases, untrusted code, or external ONNX weights.

## Direct stream measurements

When evaluating a decoder with the MuxRT CLI, pass the same explicit
`--turns N` to the performance and quality probes for both frontends and
both reference comparisons. Missing values mean one turn. The qualifier
rejects mixed limits, and promotion reports non-default limits. This is
a client launch setting for direct streams. It does not change the model,
the serving scheduler or the deployment manifest.

### Optimize regions around a retained call

A matrix deployment produced by `direct_calls` can be the control for
`native_regions` and `compete_regions`. Existing native nodes are protected.
A region may consume their outputs or feed their inputs. Discovery skips
offers that include protected nodes. Explicit plans that include them fail.
The optimizer preserves the ordered library digests for every existing
call. A region provider may reuse any library in that list or append one
new library per pass, up to 16 in a deployment. Only use trusted input
deployments and trusted candidate libraries. Both are executed in screening.
The selector verifies ordered identities and keeps all measured libraries
when falling back to the original. The [mixed export fixture](../tests/check_mixed_regions.py)
puts two independently replaceable standard regions around one custom call.
The provider sees normalized graph data only. The runtime receives no
search logic or framework code.

### Direct bindings with multiple libraries

Pass the first library as the positional argument to `direct_calls`, then
repeat `--extra-library PATH` in order. Providers return the same entries
as in the single-library form with a required integer `slot` per call.
Slot 0 denotes the first library. Use every listed library and avoid
duplicate binaries. [The paired fixture](../tests/check_library_slots.py)
binds two distinct operation names in both frontend formats. A repeated
call shares the loaded library. Every library implements operator ABI 1.
Multi-library packages require a builder and worker supporting format 2.

### Compare worker revisions under the same launch policy

To separate a runtime change from reduced client communication, run the
MuxRT graph baseline twice with `--screen-worker CONTROL --turns 16`,
once per export. CONTROL is a trusted deployment with the same manifest,
weights, tokenizer and plan and a different worker executable. Keep both
candidates on the same host. Use `--screen-turns 16` separately to isolate
the launch setting on a single worker.

```sh
python3 -Bm axonmill.compilers.compare_stream_workers onnx-vs.json pt2-vs.json
```

For an ABBA run on ONNX and a BAAB run on Torch, exchange the two
deployment arguments for the Torch capture and add `--reverse-second`
to the comparison command. Each report must match its declared order.
Both results use the ONNX report's control as the numerator for latency
ratios and report peak memory as candidate minus control.

The offline comparison checks the two worker identities, order, CPU
affinity, turn limits, cases and generated IDs. It reports control time
divided by candidate time in each order. Values above one favor the
candidate. Inspect first token, subsequent tokens, worst observed decode
time and peak memory separately. This diagnostic cannot authorize release.
Use the paired external quality and performance checks for that decision.

## Compare graph plans on the target device

Run with AxonMill on PYTHONPATH and the matching MuxRT graph builder
and CUDA probe installed alongside the host. The MuxRT checkout is
unnecessary. The four competition commands (compete_regions,
compete_decoder, compete_matrices and compete_plans) invoke
`axonmill-graph --muxrt "$HOST" --measure` by default. The host reads the two
temporary panels, checks deployment identities, runs the candidates
in both orders and returns a JSON report. AxonMill validates the
measurements, chooses a plan and asks that host to check the winner.
The host receives no optimizer module names. For an older installation
set `--measure` to a trusted local callback explicitly.

Both exports must describe the same
checkpoint. Each source may also be an unplanned import directory.

```sh
python3 -Bm axonmill.compilers.compete_plans \
  --muxrt "$HOST" --source "$MODEL/decoder.onnx" --source "$MODEL/decoder.pt2" \
  --proposer axonmill.compilers.compete_plans:cross_node \
  --max-session-mib 128 --repeats 7 --screen screen.json --holdout holdout.json \
  --output "$MODEL/final"
```

During plan comparison each candidate is imported and verified separately.
On filesystems with hard links, AxonMill keeps one private copy of each
verified weight digest per frontend when publishing two deployments.
Trials for a single output can pool verified weights across frontends.
It never links to the input deployment. Measurement callbacks must treat
candidate files as read-only. The temporary directory owns all links until
publication and cleanup leaves the winner with its own file. If links are
unsupported the comparison keeps independent copies.

For each import group, the optimizer hashes each distinct weight file once
and compares the digest with every plan. It starts a fresh pass after each
measurement callback. Separate copies are always read independently, even
when the proposals claim identical content. A file change observed during
a pass invalidates the comparison.

For example, six candidates with identical 269,070,976-byte weights used
one weight file at measurement time in a dual-frontend BF16 run. This saves
1,345,354,880 bytes of retained candidate data. Budget separately for the
source exports, normalized inputs and a fresh copy during each import.
This optimization does not reduce import writes or GPU memory.

The built-in proposer combines projection and normalization transforms.
Replace it with trusted local proposers, pipelines or adaptive search.
Only the optimizer imports these callbacks. It inspects proposals against
the first source in groups and rejects duplicates and plans over budget
before staging deployments. The budget covers worker session workspace.
Physical device memory and end-to-end performance require separate checks.

Compare surviving plans with the greedy control in both launch orders on
each source. Keep screen and holdout prompts disjoint. The selected plan
must also reproduce uninterrupted holdout outputs. Inspect
`competition/trials.json` for the plan definitions and workspace estimates
and `competition/policy.json` for the selection. This comparison only
ranks MuxRT plans. Run external qualification before release.

### Replay selection with the standalone optimizer

Build once from the AxonMill root. Use an unused executable path. Copy
the executable and reports to a machine with Python 3.11 or newer.
This command reads only the supplied files and the Python standard
library when using the default selector.

```sh
python3 -Bm axonmill.compilers.build_optimizer "$OPTIMIZER"
"$OPTIMIZER" select-graph-v1 "$EVIDENCE/run-0.json.gz" \
  --repeat "$EVIDENCE/run-1.json.gz" --max-session-mib 128 \
  --verify-policy "$EVIDENCE/policy.json"
```

Pass the original session budget and repeat order. Raw JSON and gzip
reports can be mixed. Digests bind the exact decompressed bytes.
The optional verification step compares the full policy byte for byte
before writing to stdout. A changed report or policy fails verification.
For a custom selector, also supply the original trusted executable via
`--select-with`. No code is loaded from the reports. Replay cannot prove
the authenticity of the supplied measurements or remeasure the GPU.

Native plans bind every graph_ops*.so slot. Qualification checks the
package file set and hashes before publication. Decoder, burst and
matrix reports must omit native library fields.

### Compare lazy pages and contiguous history

Use the `compete_plans` command above with
`--pipeline direct axonmill.compilers.compete_plans:contiguous_history`
in place of the cross-node proposer to isolate layout effects. It can
also follow a compatible transform in an ordered pipeline. The transform
only proposes incremental greedy plans. The installed builder must
confirm support before measurement.

For full histories MuxRT takes the entire reserved extent on first use.
This trades lazy allocation for stable addresses and eliminates directory
updates. Histories with a bounded window retain their page policy.
Logical state and the conservative session limit stay unchanged. A large
contiguous allocation can fail in a fragmented arena. Compare both first
token and decode on the intended workload before choosing this layout.

## Runtime handoff

For bundled previews and qualified deployments AxonMill invokes the installed
AxonMill helper `libexec/axonmill/stage-runtime-v1` with the private stage
and the SHA-256 of the host used at import. AxonMill checks the returned
`decoder-runtime-v1` receipt and hashes the staged host before publishing.
A missing or failed helper aborts publication. Bundling requires the builder package with
`stage-runtime-v1`. The builder owns runtime file selection and smoke generation.
Previously bundled deployments can still run independently.

### Compare independent and combined decode branches

Use [independent-branches.json](independent-branches.json) with
`decoder-v1 --auto-tune --strategy-file docs/independent-branches.json`.
The optional `trials.independent_branches` flag adds a sibling to each
eligible static replay plan. The sibling keeps the same graph, weights,
history, session policy and residual rewrites. Separate projections allow
the CUDA scheduler to overlap work whenever input and output buffers
permit it. The original combined plan remains eligible.

MuxRT must advertise unpaired replay for the same graph and weights.
AxonMill expands these proposals before assigning prefill providers and
scratch slots. Plans already bound to providers, scratch or calibrated
dispatch are skipped. Both imports must pass the usual output and resource
checks. Use `--decode-first` to rank qualified plans by decode latency.

### Keep measured plans outside the deployment

For a measured `decoder-v1 --bundle-runtime` build, add
`--save-trials ./reports` to retain the raw selection inputs and
`sources.json` in a new, separate directory. The default discards
intermediate reports. The files contain plan metadata and sampled
outputs. They do not contain the model weights or graph exports.
Recheck the exact runs for a decode-first build with this command.

```sh
axonmill select-graph-v1 reports/run-0.json --repeat reports/run-1.json \
  --require-top-scores --decode-first --min-speedup 1 --max-session-mib 128 \
  --verify-policy reports/policy.json
```

Use the original budget and ranking. For protected builds also supply
`--protect-graph` with the protected physical graph digest.

### Evaluate small timing differences together

The [joint dispatch example](joint-dispatch.json) needs
`--auto-tune --event-trials`. It adds a whole-graph candidate using
the lowest measured median at each eligible decode shape. Ties keep
the default when possible. The usual conservative proposal and the
unmodified graph remain available. When both proposals agree, the
optimizer skips the duplicate measurement. The extra schedule can
also apply to matching reserved-session and native-decode plans.

These measurements only nominate a candidate. MuxRT must accept every
binding and reproduce the workspace. Selection checks both imported
graphs on independent prompt panels, including scores, first token,
decode and memory. Save the reports to inspect
`trials.json` under `event_trials.joint`. A joint proposal with no
distinct bindings produces no extra plan.

### Restore a measured pair for external qualification

A preview build can discard both exports after installation. Keep its
`--save-trials` directory, the exact planner executable, the matching
MuxRT installation, the checkpoint and its export environment. The
decoder optimizer can recover both deployment directories without
repeating the candidate search.

```sh
"$VERIFIER" restore-decoder-v1 --muxrt "$HOST" --optimizer "$ORIGINAL_PLANNER" \
  --checkpoint "$CHECKPOINT" --capacity 640 --trials "$REPORTS" --output "$PAIR"
```

Use the original capacity. VERIFIER can be a newer AxonMill build.
The saved directory contains sources.json, policy.json, trials.json
and both run-0.json and run-1.json. A single gzip copy of any of these
files is accepted in place of the plain file. Use a new output path.

The verifier replays the recorded ranking with the original workspace
budget and protected graph. It requires ranked predictions and checks
the host and planner digests before exporting. Both graph files must
reproduce the recorded digests. MuxRT imports each independently with
the winning plan. The verifier checks the original deployment files,
both packages, and the parameters against the checkpoint. A change
to export bytes, selected plan, worker or weights requires a fresh
measured build. Keep the reports for reproducibility. The restored
pair and exports are temporary inputs to the external comparison.

## Captured forward regions

Use `axonmill.compilers.captured_regions.propose` to evaluate an ordered
list of trusted rewrites before lowering. A rule supplies a unique name, an
FX start target, a matcher, and a replacement callable. The matcher returns
None to pass the same start to the next strategy. A successful match returns
the contiguous nodes and the positional inputs. Each rule owns its semantic
checks, including aliasing, mutation and rounding. The planner checks the
boundary, allows multiple readers of the final value and rejects escaping
intermediate results. It applies disjoint regions in reverse order so a
later replacement always consumes the chosen producer.

```python
from axonmill.compilers.captured_regions import propose
from axonmill.compilers.chunk_scan import scan_rule

alternative, selections = propose(program, [scan_rule()])
```

The callable is for offline evaluation. A successful match does not qualify
numerics, establish backend support or publish an artifact. For the blocked
scan regression run the commands in evidence/blocked-scan/README.md.
