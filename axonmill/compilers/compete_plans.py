"""Measure complete incremental plans from independent offline providers."""
import argparse
from collections import Counter
from copy import deepcopy
from functools import partial
import errno
import json
import math
import os
import stat
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace

from .prefix import graph_command
from . import prefix, strategies
from .artifacts import WeightDigests
from .select_regions import DEFAULT_SPEEDUP, score_argument
from .competition import measurement, measurement_argument, publish, save
from .compete_decoder import confirm
from .prefix import graph_digest, inspected_cost, verify_import


def contiguous_history(request):
    """Trade lazy page allocation for direct addressing of full histories."""
    plan = request.plan
    if plan.get("generation") != "greedy" or plan.get("fallback") is not None or plan.get("contiguous_history"):
        return None
    return dict(plan, contiguous_history=True)


def bounded_prefill(weights, constants, budget_mib, *, min_rows, limit):
    """Spend the extra BF16 layout budget on the most private matrices that fit."""
    if type(budget_mib) is not int or budget_mib < 1:
        raise ValueError("expected a positive prefill weight budget in MiB")
    budget = budget_mib << 20
    sizes = sorted((2 * math.prod(constants[w]["shape"]), w) for w in weights)
    # A matrix larger than the entire staging area retains its native reader.
    eligible = [(size, w) for size, w in sizes if size <= budget]
    if not eligible:
        return {}
    # One shared buffer covers the largest remaining matrix. Assign the
    # smallest first to avoid as many per-prompt unpack operations as possible.
    private = []
    remaining = budget - eligible[-1][0]
    for size, w in eligible[:-1]:
        if size > remaining:
            break
        private.append(w)
        remaining -= size
    if len(private) == len(eligible) - 1:
        private.append(eligible[-1][1])
    shared = [w for _, w in eligible[len(private):]]
    return {**prefix.provider_bindings(private, "cublas-prefill-packed"),
            **prefix.provider_bindings(shared, "cublas-prefill-shared", min_rows=min_rows, limit=limit)}


def linear_backends(request, *, mode="cublas", linear_min_rows=None, prefill_weight_mib=None):
    """Compare whole-graph and terminal-only bindings against the unmodified seed."""
    graph = prefix.planning_graph(request.base)
    plan = request.plan
    if graph_digest(graph) != plan["graph_sha256"]:
        raise ValueError("base graph changed since analysis")
    groups = prefix.linear_weights(graph["nodes"], plan)
    if mode in ("cublas-prefill-packed", "cublas-prefill-shared"):
        mapping = prefix.planning_mapping(request.base)
        prefix.verify_mapping(mapping, plan["graph_sha256"], plan["weights_sha256"], base=True)
        if plan.get("decode_graph") and (mapping.get("decode_graph") is not True
                                         or mapping.get("graph_prefill") is not True):
            return
        weights = prefix.packed_prefill_weights(groups, plan, mapping, graph["constants"])
        if prefill_weight_mib is not None:
            bindings = bounded_prefill(weights, graph["constants"], prefill_weight_mib,
                                       min_rows=linear_min_rows, limit=plan.get("prefill_rows"))
            if bindings:
                yield "bounded_prefill", dict(plan, linear_providers=bindings)
        elif weights:
            bindings = prefix.provider_bindings(weights, mode, min_rows=linear_min_rows,
                                                limit=plan.get("prefill_rows"))
            yield mode, dict(plan, linear_providers=bindings)
        return
    if plan.get("decode_graph"):
        return
    tail = set(plan.get("last_rows", ())) | {plan.get("last_logits")}
    terminal = {weight for weight, users in groups.items() if users <= tail}
    for name, weights in (("cublas", set(groups)), ("cublas_terminal", terminal),
                          ("cublas_body", set(groups) - terminal)):
        if weights:
            yield name.replace("cublas", mode), dict(plan, linear_providers=prefix.provider_bindings(weights, mode))


def blocked_prefill(plan, nodes, longest):
    """Try two prompt blocks with the existing KV proof and terminal row contract."""
    if "last_logits" not in plan or "history_windows" in plan:
        return None
    # Bound the search to one smaller page-aligned alternative. Both panels
    # must actually exercise a nonterminal block before it can be promoted.
    limit = min(plan["prefill_rows"], longest)
    capacity = nodes[0]["shape"][0]
    for candidate in prefix.prefill_candidates(plan, capacity, False):
        width = candidate["prefill_rows"]
        if width < 16 or width % 16 or width > limit // 2:
            continue
        candidate["skip_prompt_logits"] = True
        if start := prefix.prompt_tail(nodes, plan["history"]):
            candidate["prompt_tail"] = start
        return candidate
    return None


def terminal_variant(graph, proof, plan, packed, *, terminal_query=False, query_dag=False):
    """Rebuild fusions against the extended final-row dependency boundary."""
    if "last_logits" not in plan or proof.fallback is not None:
        return None
    suffix = prefix.terminal_rows(graph, proof, projections=True, terminal_query=terminal_query,
                                  query_dag=query_dag)
    if len(suffix) <= len(plan.get("last_rows", ())):
        return None
    trial = dict(plan, last_rows=suffix)
    # Pairing two outputs or exposing a residual across this boundary
    # would mix one-row outputs with full prompt buffers.
    trial.pop("parallel_linear", None)
    trial.pop("residual_rms", None)
    if pairs := prefix.parallel_linears(graph, proof, trial, packed):
        trial["parallel_linear"] = pairs
    if residuals := prefix.find_residual_rms(graph, proof, trial):
        trial["residual_rms"] = residuals
    return trial


def decode_graph(plan, mapping):
    """Keep the direct sibling and require an explicit worker capability."""
    if "parallel_linear" in plan:
        if not plan["parallel_linear"]:
            return None
    elif mapping.get("unpaired_decode_graph") is not True:
        return None
    if (mapping.get("decode_graph") is True
            and plan.get("prefill_rows") and plan.get("generation") == "greedy"
            and plan.get("fallback") is None and "history_windows" not in plan
            and "linear_providers" not in plan):
        return dict(plan, contiguous_history=True, decode_graph=True)


def independent_branches(request):
    """Measure scheduling independent replay branches before assigning scratch or providers."""
    plan = request.plan
    if (plan.get("decode_graph") is not True or not plan.get("parallel_linear")
            or "scratch_slots" in plan or "linear_dispatch" in plan):
        return
    mapping = prefix.planning_mapping(request.base)
    prefix.verify_mapping(mapping, plan["graph_sha256"], plan["weights_sha256"], base=True)
    trial = plan.copy()
    del trial["parallel_linear"]
    if replay := decode_graph(trial, mapping):
        yield "independent", replay


def seed_graph(request):
    """Isolate replay from cross-node rewrites on capable workers."""
    mapping = prefix.planning_mapping(request.base)
    plan = request.plan
    prefix.verify_mapping(mapping, plan["graph_sha256"], plan["weights_sha256"], base=True)
    return decode_graph(plan, mapping)


def cross_node(request, *, timed_prompt=None, allow_replay=False):
    """Discover legal projection and normalization combinations from the base graph."""
    # Reuse the seed's dependency proof. Neither alternative reads weight data.
    path = request.base
    data = prefix.planning_graph(path)
    plan = request.plan
    if graph_digest(data) != plan["graph_sha256"]:
        raise ValueError("base graph changed since analysis")
    mapping = prefix.planning_mapping(path)
    prefix.verify_mapping(mapping, plan["graph_sha256"], plan["weights_sha256"], base=True)
    shapes = {name: entry["shape"] for name, entry in data["constants"].items()}
    graph = SimpleNamespace(nodes=data["nodes"], constants=data["constants"], shapes=shapes)
    proof = prefix.Prefix(plan["axes"], set(plan["history"]), plan["fallback"], {}, {})
    packed = prefix.pairing_weights(mapping, graph.constants)
    paired = dict(plan)
    if rotations := prefix.find_rms_rotary(graph, proof):
        paired["rms_rotary"] = rotations
    if gates := prefix.paired_gates(graph, proof, plan.get("silu_mul", {}), packed):
        paired["paired_gates"] = gates
    yield "paired", paired
    combined = dict(paired)
    if pairs := prefix.parallel_linears(graph, proof, paired, packed):
        combined["parallel_linear"] = pairs
    if residuals := prefix.find_residual_rms(graph, proof, combined):
        combined["residual_rms"] = residuals
    if timed_prompt == "auto":
        panels = calibration_panels(data)
        timed_prompt = min(max(len(p["token_ids"]) for p in rows) for rows in panels.values())
    for name, layout in prefill_variants(graph, proof, combined, packed, mapping, timed_prompt):
        yield name, layout
        # Recheck the rewritten layout. A narrowed suffix can change the
        # available projection pairs, and a shorter block changes scratch.
        if allow_replay and (replay := decode_graph(layout, mapping)):
            yield name + "_graph", replay


def prefill_variants(graph, proof, combined, packed, mapping, timed_prompt):
    """Keep prompt planning independent of the decoder execution backend."""
    yield "combined", combined
    if timed_prompt is None:
        return
    if trial := terminal_variant(graph, proof, combined, packed):
        yield "terminal", trial
    if mapping.get("terminal_query") is True:
        # Retain the ordinary terminal plan for independent numerical
        # and timing checks on both graph imports.
        if narrowed := terminal_variant(graph, proof, trial or combined, packed, terminal_query=True):
            yield "terminal_query", narrowed
            if mapping.get("terminal_query_dag") is True:
                extended = terminal_variant(graph, proof, narrowed, packed, terminal_query=True, query_dag=True)
                if extended:
                    yield "terminal_query_dag", extended
    if trial := blocked_prefill(combined, graph.nodes, timed_prompt):
        yield "blocked", trial


def fast_decode(request):
    """Use the same combined plan as tuning, without claiming measured selection."""
    for name, plan in cross_node(request, allow_replay=True):
        if name == "combined_graph":
            yield name, plan
            return
    yield "original", request.plan


def reserved_decode(request):
    """Require replay with a load-time session arena. Never downgrade silently."""
    mapping = prefix.planning_mapping(request.base)
    if mapping.get("reserved_session") is not True:
        raise ValueError("worker does not offer a reserved session")
    for name, plan in fast_decode(request):
        if plan.get("decode_graph") is not True:
            raise ValueError("reserved session requires a replayable decoder")
        yield name + "_reserved", dict(plan, reserved_session=True)


def reserved_trials(request):
    """Cross storage policy with the seed and combined plans independently."""
    if prefix.planning_mapping(request.base).get("reserved_session") is not True:
        raise ValueError("worker does not offer a reserved session")
    offered = False
    if seed := seed_graph(request):
        yield "seed_graph_reserved", dict(seed, reserved_session=True)
        offered = True
    for name, plan in fast_decode(request):
        if plan.get("decode_graph") is True:
            yield name + "_reserved", dict(plan, reserved_session=True)
            offered = True
    if not offered:
        raise ValueError("reserved session requires a replayable decoder")


def session_trials(request):
    """Isolate layout, replay and reservation on each eligible structure."""
    for name, reserved in reserved_trials(request):
        dynamic = reserved.copy()
        del dynamic["reserved_session"]
        replay = name.removesuffix("_reserved")
        direct = dynamic.copy()
        del direct["decode_graph"]
        if replay == "combined_graph":
            if "contiguous_history" not in request.plan:
                paged = direct.copy()
                del paged["contiguous_history"]
                yield "combined", paged
            yield "combined_contiguous", direct
        else:
            yield "contiguous", direct
        yield replay, dynamic
        yield name, reserved


def inspect_group(host, base, plans, root):
    reports = prefix.inspect_candidates(host, base, plans, root, timeout=300, stdout=subprocess.DEVNULL)
    return [inspected_cost(report, plan, 1) for report, plan in zip(reports, plans, strict=True)]


def explore(request, providers, searches, inspect, *, prepare=None):
    """Group independent proposals, then let adaptive strategies observe workspace costs."""
    choices, seen, rejected, costs = {}, {}, {}, {}
    observations = []

    def check(items):
        pending = {}
        if prepare:
            rows = list(items)
            if not rows:
                return
            plans = prepare([plan for _, plan in rows])
            items = zip((name for name, _ in rows), plans, strict=True)
        for name, plan in items:
            if name in choices or name in rejected:
                raise ValueError("duplicate trial name")
            if plan.get("generation") != "greedy" or plan.get("fallback") is not None:
                raise ValueError("expected an incremental greedy plan")
            key = graph_digest(plan)
            if key in seen:
                rejected[name] = "duplicate of "+seen[key]
                continue
            seen[key] = name
            pending[name] = plan
            choices[name] = plan
        if not pending:
            return
        sizes = inspect(list(pending.values()))
        for name, size in zip(pending, sizes, strict=True):
            reservation = (size+(1 << 20)-1) >> 20
            costs[name] = size
            observations.append(strategies.Candidate(name, reservation, size))
            if reservation > request.max_session_mib:
                if name == "original":
                    raise ValueError("control exceeds session budget")
                rejected[name] = "session budget"
                del choices[name]

    check(strategies.proposals(request, (strategies.incumbent, *providers)))
    for search in searches:
        while True:
            trial = search(deepcopy(request), tuple(observations))
            if trial is None:
                break
            before = len(observations)
            check(strategies.proposals(request, [lambda _: [trial]]))
            if len(observations) == before:
                break  # No new information for this search.
    if len(choices) == 1:
        raise ValueError(f"no distinct eligible alternative: {rejected}")
    return choices, rejected, costs


def share_verified_weights(pool, folder, digest):
    share_group(pool, [(folder, digest)])


def share_group(pool, entries):
    """Only pool verified files whose links all belong to this trial group."""
    files = [(folder/"package/weights.bin", digest) for folder, digest in entries]
    stats = [path.lstat() for path, _ in files]
    counts = Counter((f.st_dev, f.st_ino) for f in stats)
    if any(not stat.S_ISREG(f.st_mode) or f.st_nlink != counts[f.st_dev, f.st_ino] for f in stats):
        raise ValueError("expected private candidate weights")
    for path, digest in files:
        _share(pool, path, digest)


def _share(pool, path, digest):
    if digest not in pool:
        pool[digest] = path
        return
    if path.samefile(pool[digest]):
        return
    link = path.with_suffix(".shared")
    try:
        os.link(pool[digest], link)
    except OSError as error:
        if error.errno in (errno.EXDEV, errno.EMLINK, errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS):
            return  # Filesystem cannot share files. Keep the verified copy.
        raise
    link.replace(path)


def qualify(host, bases, candidates, screen, work, *, plans, costs, rejected, budget,
            direct_stream=None, private_bases=(), independent=False):
    groups = []
    pool = {}
    names = ["original", *(row[0] for row in candidates)]
    path = work/"plans.json"
    save(path, [plans[name] for name in names])
    for i, base in enumerate(bases):
        root = work/str(i)
        subprocess.run([*graph_command(host), base, root, "--plan", path, "--stage-plans"],
                       check=True, timeout=300*len(names), stdout=subprocess.DEVNULL)
        group = {name: root/str(j) for j, name in enumerate(names)}
        # Only aliases within this trial group may enter the private pool.
        weight_hash = WeightDigests()
        for name, folder in group.items():
            verify_import(folder, plans[name], 1, budget, weight_hash=weight_hash)
            if json.loads((folder/"mapping.json").read_bytes())["workspace_bytes"] != costs[name]:
                raise ValueError("workspace changed since inspection")
            prefix.bind_stream(folder, direct_stream)
        # Separate published frontends must never share writable weights.
        share_group({} if independent else pool,
                    [(folder, plans[name]["weights_sha256"]) for name, folder in group.items()])
        if base in private_bases:
            # No strategy or measurement callback needs the temporary source
            # after every trial has been independently verified.
            (base/("weights.bin" if (base/"graph.json").exists() else "package/weights.bin")).unlink()
        groups.append(group)
    return groups, rejected


def calibration_panels(graph):
    """Produce disjoint, reproducible timing prompts within the decoder limits."""
    capacity, vocab = graph["nodes"][-1]["shape"]
    limit = min(512, capacity - 16)
    if limit < 3 or vocab < 2:
        raise ValueError("automatic calibration requires capacity >= 19 and at least two tokens")
    lengths = (min(16, limit // 3), min(128, 2 * limit // 3), limit)
    return {name: [dict(token_ids=[(i + offset) % vocab for i in range(n)]) for n in lengths]
            for name, offset in (("screen", 1), ("holdout", 1 + vocab // 2))}


def calibration_parent(plans, reports):
    """Profile the shortest native decode schedule, before any timed selection."""
    candidates = {}
    for (name, plan), report in zip(plans.items(), reports, strict=True):
        if "linear_providers" in plan or "linear_dispatch" in plan:
            continue
        phases = report["manifest"]["targets"]["cuda"]["execution_plan"]["tasks"]["forward"]["phases"]
        candidates[name] = (len(phases["decode"]["nodes"]), -plan["prefill_rows"],
                            not plan.get("contiguous_history", False))
    if not candidates:
        raise ValueError("calibration requires a native decoder plan")
    return min(candidates, key=candidates.get)


def collect_calibration(command):
    """Retry an ambiguous trace once. Never derive dispatch from overlapping events."""
    from . import graph_profile
    for attempt in range(2):
        try:
            report = graph_profile.collect(command)
        except graph_profile.OverlappingKernels:
            continue
        return dict(report, attempts=attempt+1)
    return dict(qualification=dict(accepted=False, reason="overlapping kernel intervals"), attempts=2)


def event_proposals(trace):
    """Read worker-owned dispatch keys. Timings nominate trials, never qualify them."""
    observed = {}
    sm = None
    for step in trace:
        for op in step["resources"]["operators"]:
            if "selection" not in op or op["rows"] != 1:
                continue
            if op["selection"] == "miss":
                return None
            if op["selection"] != "restored" or "dispatch_key" not in op:
                raise ValueError("event trials require worker dispatch keys")
            key = op["dispatch_key"]
            shape = json.loads(key)
            count, times, index = op["multiprocessors"], op["medians_ms"], op["candidate"]
            if (not isinstance(shape, list) or len(shape) != 5 or shape[1] != 1
                    or type(count) is not int or count <= 0 or sm not in (None, count)
                    or not isinstance(times, list) or len(times) not in (2, 3)
                    or any(type(t) not in (float, int) or not math.isfinite(t) or t <= 0 for t in times)
                    or type(index) is not int or not 0 <= index < len(times)):
                raise ValueError("invalid decoder event record")
            sm = count
            record = dict(medians_ms=times, candidate=index)
            if observed.setdefault(key, record) != record:
                raise ValueError("inconsistent decoder event records")
    choices = {key: r["candidate"] for key, r in observed.items()
               if r["candidate"] and r["medians_ms"][r["candidate"]] < 0.95*r["medians_ms"][0]}
    return dict(multiprocessors=sm, observed=observed, choices=choices)


def collect_events(host, folder, cache, rows):
    from . import graph_profile
    env = dict(os.environ, MUXRT_CACHE=str(cache.resolve()))
    for key in ("PYTHONPATH", "MUXRT_MEASURE_WORKER_STEPS", "CUDA_INJECTION64_PATH",
                "AXONMILL_ACTIVITY", "MUXRT_GRAPH_TUNING_SCOPE", "MUXRT_TURN_TRACE"):
        env.pop(key, None)
    job = dict(model="graph", task="forward", input=dict(token_ids=list(range(rows)), max_new_tokens=16))
    return graph_profile.calibrate([host, "run", folder/"deploy.json"], env, job, observe=event_proposals)


def calibrate_native(host, base, stream, plans, inspect, collector, root, budget):
    name = calibration_parent(plans, inspect(list(plans.values())))
    plan = plans[name]
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)/"profile"
        path = Path(tmp)/"plan.json"
        save(path, plan)
        subprocess.run([*graph_command(host), base, folder, "--plan", path],
                       check=True, stdout=subprocess.DEVNULL, timeout=300)
        verify_import(folder, plan, 1, budget)
        prefix.bind_stream(folder, stream)
        graph = json.loads((folder/"package/muxrt_model.json").read_bytes())["targets"]["cuda"]["worker_options"]["graph"]
        embedding = graph["nodes"][0]
        vocabulary = graph["constants"][embedding["args"][0]]["shape"][0]
        rows = min(plan["prefill_rows"], embedding["shape"][0] - 15, vocabulary)
        if collector is None:
            return name, collect_events(host, folder, Path(tmp)/"cache", rows)
        report = collect_calibration([str(host), str(folder), str(collector), "--prompt-tokens", str(rows),
                                        "--decode-steps", "15", "--calibrate-projections", str(Path(tmp)/"cache"),
                                        "--filter-regressions"])
    return name, report


def decode_signature(plan):
    """Keep the graph, proof, weight packing and projection fusions identical."""
    # These fields change row counts, residual lifetimes or KV addressing.
    # None changes the packed single-row projection key. Unknown fields
    # remain in the signature, so new strategies have to opt in explicitly.
    independent = {"last_rows", "residual_rms", "scratch_slots", "diagnostic_rows",
                   "contiguous_history", "prefill_rows", "skip_prompt_logits", "prompt_tail",
                   "decode_graph", "reserved_session"}
    return {key: value for key, value in plan.items() if key not in independent}


def dispatch_trials(plans, parent, policy):
    """Propose compatible single-row choices for independent whole-graph trials."""
    seed = plans[parent]
    yield "calibrated", parent, dict(seed, linear_dispatch=policy)
    single = {key: value for key, value in policy["choices"].items() if json.loads(key)[1] == 1}
    if not single or "linear_providers" in seed:
        return
    signature = decode_signature(seed)
    for name, plan in plans.items():
        if name == parent or "linear_dispatch" in plan:
            continue
        if "linear_providers" in plan:
            bindings = plan["linear_providers"]
            # A reserved arena changes ownership, not packed decode bindings.
            native = {k: v for k, v in plan.items() if k != "linear_providers"}
            expected = seed.copy()
            if native.get("decode_graph") is True and seed.get("decode_graph") is True:
                native.pop("reserved_session", None)
                expected.pop("reserved_session", None)
            if (not bindings or native != expected
                    or any(not isinstance(b, dict) or b.get("decode_layout") != "packed"
                           or b.get("decode") != "native" or b.get("prefill") != "cublas"
                           for b in bindings.values())):
                continue
        elif decode_signature(plan) != signature:
            continue
        yield "calibrated_" + name, name, dict(plan, linear_dispatch=dict(policy, choices=single))


def add_dispatch(profile, host, base, stream, plans, costs, inspect):
    from . import graph_profile
    policy = graph_profile.dispatch_policy(profile)
    if policy is None:
        return dict(qualified=False)
    if (profile["hardware"] != graph_profile.hardware() or profile.get("direct_stream") != stream
            or profile["host_sha256"] != graph_profile.file_sha(host)
            or profile["worker_sha256"] != graph_profile.file_sha(
                Path(host).resolve().parent.parent/"libexec/muxrt-graph/worker"
                if (base/"graph.json").exists() else base/"package/worker")
            or profile["weights_sha256"] != plans["original"]["weights_sha256"]):
        raise ValueError("dispatch profile does not match deployment")
    reports = inspect(list(plans.values()))
    for name, report in zip(plans, reports, strict=True):
        graph = report["manifest"]["targets"]["cuda"]["worker_options"]["graph"]
        if graph_digest(graph) == profile["graph_sha256"]:
            break
    else:
        raise ValueError("dispatch profile does not match any candidate graph")
    return inspect_dispatch(plans, name, policy, costs, inspect,
                            dict(qualified=True, parent=name, hardware=profile["hardware"]))


def joint_choices(events):
    """Nominate one complete schedule from raw medians, including small wins."""
    choices = {}
    for key, record in events["observed"].items():
        times = record["medians_ms"]
        # Index zero wins ties. A local timing is never a deployment decision.
        best = min(range(len(times)), key=times.__getitem__)
        if best:
            choices[key] = best
    return choices


def inspect_dispatch(plans, name, policy, costs, inspect, result, *, label="calibrated"):
    trials = [(label + key.removeprefix("calibrated"), parent, candidate)
              for key, parent, candidate in dispatch_trials(plans, name, policy)]
    if any(key in plans for key, _, _ in trials):
        raise ValueError("duplicate calibrated plan")
    reports = inspect([candidate for _, _, candidate in trials])
    for (_, parent, candidate), report in zip(trials, reports, strict=True):
        if inspected_cost(report, candidate, 1) != costs[parent]:
            raise ValueError("dispatch changed workspace")
    for key, parent, candidate in trials:
        plans[key] = candidate
        costs[key] = costs[parent]
    if len(trials) > 1:
        result["combined"] = {key: parent for key, parent, _ in trials[1:]}
    return result


def compete(host, sources, output, panels, measure, budget, repeats, *, providers=(), searches=(),
            selector=None, prefill_rows=128, min_speedup=DEFAULT_SPEEDUP, require_top_scores=False,
            direct_stream=None, check_prompts=None, pack_scratch=False, compact_diagnostics=False,
            dispatch_profile=None, collector=None, event_trials=False, paired_output=None, protect_graph=None,
            release_budget=False, joint_dispatch=False, **plan_options):
    if joint_dispatch and not event_trials:
        raise ValueError("joint_dispatch requires native event trials")
    if not sources or not (providers or searches) or type(budget) is not int or budget <= 0:
        raise ValueError("expected sources, strategies and positive session budget")
    if paired_output is not None:
        if (len(sources) != 2 or not all(path.is_file() for path in sources)
                or paired_output.parent != output.parent or paired_output == output):
            raise ValueError("expected two exports and private sibling destinations")
        if paired_output.exists() or paired_output.is_symlink():
            raise FileExistsError(paired_output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp)
        bases, private_bases = [], set()
        direct_exports = False
        for i, source in enumerate(sources):
            if source.is_dir() or direct_exports:
                bases.append(source)
            else:
                folder = root/str(i)
                prefix.prepare_base(host, source, folder, timeout=300, stdout=subprocess.DEVNULL)
                bases.append(folder)
                private_bases.add(folder)
                if i == 0:
                    mapping = prefix.planning_mapping(folder)
                    direct_exports = mapping.get("stage_exports") is True
        inspect = partial(prefix.inspect_candidates, host, bases[0], root=root,
                          timeout=300, stdout=subprocess.DEVNULL)
        prepare = None
        if pack_scratch or compact_diagnostics:
            prepare = partial(prefix.prepare_memory, inspect=inspect, batch_size=1,
                              pack_scratch=pack_scratch, compact_diagnostics=compact_diagnostics)
        options = dict(plan_options, greedy=True, prefill_rows=prefill_rows)
        seed, sizing = prefix.seed_plan(bases[0], options, inspect, prepare, budget)
        automatic = panels == "auto"
        generated = 16 if automatic or release_budget else 17
        if automatic:
            panels = calibration_panels(prefix.planning_graph(bases[0]))
        request = strategies.Request(bases[0], seed, 1, budget)
        plans, rejected, costs = explore(request, providers, searches,
                                         partial(inspect_group, host, bases[0], root=root), prepare=prepare)
        dispatch = events = None
        if event_trials:
            if not automatic or dispatch_profile is not None or collector is not None:
                raise ValueError("event trials require automatic panels without another calibration")
            parent, events = calibrate_native(host, bases[0], direct_stream, plans, inspect, None, root, budget)
            events["parent"] = parent
            if events["choices"]:
                policy = dict(version=1, multiprocessors=events["multiprocessors"], choices=events["choices"])
                inspect_dispatch(plans, parent, policy, costs, inspect, events)
            if joint_dispatch:
                choices = joint_choices(events)
                joint = events["joint"] = dict(choices=choices)
                if choices and choices != events["choices"]:
                    policy = dict(version=1, multiprocessors=events["multiprocessors"], choices=choices)
                    inspect_dispatch(plans, parent, policy, costs, inspect, joint, label="joint")
            require_top_scores = True
        if collector is not None:
            if not automatic or dispatch_profile is not None:
                raise ValueError("live calibration requires automatic panels without a saved profile")
            parent, dispatch_profile = calibrate_native(host, bases[0], direct_stream, plans, inspect,
                                                        collector, root, budget)
        if dispatch_profile is not None:
            dispatch = add_dispatch(dispatch_profile, host, bases[0], direct_stream, plans, costs, inspect)
            require_top_scores = True
        candidates = [(name, plan) for name, plan in plans.items() if name != "original"]
        trials = dict(plans=plans, workspace_bytes=costs)
        if events is not None:
            trials["event_trials"] = events
        if dispatch:
            trials["dispatch_profile"] = dispatch
        if automatic:
            trials["calibration_panels"] = panels
        if collector is not None:
            trials["calibration"] = dict(parent=parent, report=dispatch_profile)
        if sizing:
            trials["prefill_budget"] = sizing
        def retain_peer(repeats):
            # The trial groups own independent weight files. Temporary
            # aliases disappear when the private competition tree is removed.
            peer, = repeats
            peer.rename(paired_output)

        return publish(host, bases, candidates, output, panels, partial(measure, decoder=True),
                       budget, repeats, selector or strategies.speed,
                       retain_repeats=retain_peer if paired_output is not None else None,
                       min_speedup=min_speedup,
                       qualify=partial(qualify, plans=plans, costs=costs, rejected=rejected, budget=budget,
                                       direct_stream=direct_stream, private_bases=private_bases,
                                       independent=paired_output is not None),
                       confirm=partial(confirm, scheduler=None, generated=generated), generated=generated,
                       schema="decoder-replay-v1", require_top_scores=require_top_scores, check_prompts=check_prompts,
                       plan_trials=trials, protect_graph=protect_graph)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("muxrt", "screen", "holdout", "output"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--source", type=Path, action="append", required=True)
    measurement_argument(parser)
    parser.add_argument("--max-session-mib", type=int, required=True)
    parser.add_argument("--prefill-rows", type=int, default=128)
    score_argument(parser)
    parser.add_argument("--repeats", type=int, default=15)
    strategies.arguments(parser)
    args = parser.parse_args()
    panels = {k: json.loads(getattr(args, k).read_bytes()) for k in ("screen", "holdout")}
    print(json.dumps(compete(args.muxrt, args.source, args.output, panels, measurement(args.measure),
                             args.max_session_mib, args.repeats, prefill_rows=args.prefill_rows,
                             min_speedup=args.min_speedup, require_top_scores=args.require_top_scores,
                             **strategies.callbacks(args))))
