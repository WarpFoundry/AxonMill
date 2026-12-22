"""Verify a batch recommendation against local deployment packages."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from .libraries import check_slots, filenames, identities
from .device import CudaDevice, hardware


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def plan_digest(manifest):
    """Batch admission has its own identity and is checked separately."""
    target = manifest["targets"]["cuda"].copy()
    for key in ("max_sessions", "step_batch", "open_batch"):
        target.pop(key, None)
    return digest(dict(manifest, targets=dict(manifest["targets"], cuda=target)))


def placement_state(pid, placement, turns=1):
    launcher = sorted(os.sched_getaffinity(0))
    active = sorted(os.sched_getaffinity(pid))
    if (not set(active).issubset(launcher) or
            len(active) != {"compact": 1, "pair": 2, "inherit": len(launcher)}[placement]):
        raise ValueError("requested stream CPU placement was not applied")
    settings = dict(cpu_placement=placement, launcher=launcher, active=active)
    if placement == "pair":
        # A two-thread cpuset can leave the host on its inherited mask
        # when it cannot find two physical cores on the same socket.
        topology = []
        for cpu in active:
            root = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
            topology.append([int((root/name).read_text()) for name in ("physical_package_id", "core_id")])
        (socket, first), (other, second) = topology
        if min(socket, first, other, second) < 0 or socket != other or first == second:
            raise ValueError("pair requires distinct physical cores on one socket")
        settings["topology"] = topology
    if turns != 1:
        settings["stream_turns"] = turns
    return settings


def stream_binding(deployment):
    if "direct_stream" not in deployment:
        return {}
    profile = deployment.pop("direct_stream")
    if (not isinstance(profile, dict) or set(profile) != {"turns", "cpu_placement"}
            or type(profile["turns"]) is not int or not 1 <= profile["turns"] <= 16
            or profile["cpu_placement"] not in ("inherit", "compact", "pair")):
        raise ValueError("invalid direct stream profile")
    if os.environ.get("MUXRT_CPU_PLACEMENT", profile["cpu_placement"]) != profile["cpu_placement"]:
        raise ValueError("CPU placement overrides measured profile")
    return dict(direct_stream=profile)


def _inspect(folder, requested=None, *, scheduler=None, direct=False, fixed_sessions=None, weight_hash=sha):
    package = folder/"package"
    desc = json.loads((package/"muxrt_model.json").read_bytes())
    target = desc["targets"]["cuda"]
    sessions = target["max_sessions"]
    width = target.get("step_batch", {}).get("forward", 1)
    if type(sessions) is not int or not 1 <= sessions <= 64:
        raise ValueError("invalid admission limit")
    if fixed_sessions is not None:
        graph = target["worker_options"]["graph"]
        if (type(fixed_sessions) is not int or sessions != fixed_sessions
                or graph.get("generation") != "greedy" or graph.get("dtype") != "bf16"
                or graph["prefix"]["fallback"] is not None):
            raise ValueError("expected incremental BF16 decoder at fixed session capacity")
    elif sessions != width:
        raise ValueError("independent admission requires a fixed-session batch policy")
    if type(width) is not int or not 1 <= width <= min(8, sessions):
        raise ValueError("invalid batch width")
    if requested is not None and width != requested:
        return width, None, desc
    if target["native_worker"] != "worker" or desc["files"] != ["weights.bin", "worker"]:
        raise ValueError("unexpected graph artifacts")
    check_slots(package, ())
    memory = target["session_mib"]["$device"]
    if type(memory) is not int or memory < 1:
        raise ValueError("invalid session reservation")
    if width == 1:
        if "step_batch" in target or "open_batch" in target:
            raise ValueError("unexpected serial batch settings")
    else:
        if target["open_batch"] != ["forward"] or digest(target["step_batch"]) != digest({"forward": width}):
            raise ValueError("inconsistent batch policy")
    raw = (folder/"deploy.json").read_bytes()
    deployment = json.loads(raw)
    binding = stream_binding(deployment) if direct else {}
    if fixed_sessions is not None:
        binding["max_sessions"] = sessions
    if scheduler is not None and "scheduler" in deployment:
        if deployment.pop("scheduler") != scheduler:
            raise ValueError("deployment scheduler differs from measured scheduler")
        binding["deployment_sha256"] = hashlib.sha256(raw).hexdigest()
    if deployment != dict(models=[dict(device="gpu", path="package", prewarm=False)]):
        raise ValueError("expected local graph deployment")
    return width, dict(graph_sha256=plan_digest(desc), worker_sha256=sha(package/"worker"),
                       weights_sha256=weight_hash(package/"weights.bin"),
                       session_mib=memory, **binding), desc


def inspect(folder, *, requested=None, fixed_sessions=None):
    width, info, _ = _inspect(folder, requested, fixed_sessions=fixed_sessions)
    return width, info


def inspect_decoder(folder, max_length, *, direct=False, weight_hash=sha):
    width, info, manifest = _inspect(folder, direct=direct, weight_hash=weight_hash)
    graph = manifest["targets"]["cuda"]["worker_options"]["graph"]
    if (graph["dtype"] != "bf16" or graph["generation"] != "greedy"
            or graph["prefix"]["fallback"] is not None or max_length+16 > graph["nodes"][0]["shape"][0]):
        raise ValueError("expected incremental BF16 decoder with sufficient capacity")
    return width, info, manifest


def decoder_pair(folders, max_length):
    return inspect_pair(folders, max_length)[0]


def _compare_history(target, graph):
    """Use the equivalent paged extent only in the independent trial comparison copy."""
    prefix = graph["prefix"]
    if prefix.get("contiguous_history") is not True:
        return
    groups = target["state_spec"]["groups"]
    if not any(g["format"].startswith("direct-rows-") for g in groups):
        return  # Earlier workers used padded reservations for both layouts.
    for name, state in target["execution_plan"]["states"].items():
        if name in prefix.get("history_windows", {}):
            continue
        group = groups[state["group"]]
        if name == "sample":
            rows, stride = graph["nodes"][0]["shape"][0], 4
        else:
            if not name.startswith("n") or not name[1:].isascii() or not name[1:].isdigit():
                raise ValueError("invalid history producer")
            index = int(name[1:])
            if name != f"n{index}" or index >= len(graph["nodes"]):
                raise ValueError("invalid history producer")
            rows, features = graph["nodes"][index]["shape"]
            if prefix["axes"][index] == "keys":
                rows, features = features, rows
            stride = 2 * features
        if (group["format"] != f"direct-rows-v1-16-{name}"
                or type(group["bytes_per_seq"]) is not int or group["bytes_per_seq"] != rows * stride):
            raise ValueError("incorrect direct history reservation")
        group.update(format=f"paged-rows-v1-16-{name}", bytes_per_seq=((rows + 15) // 16) * (16 * stride + 8))


def inspect_pair(folders, max_length, *, direct=False, weight_hash=sha):
    """Keep the exact manifests checked against the policy for route assembly."""
    manifests = []
    plans, reservations, identities, counts = [], [], [], []
    resources = {}
    for folder in folders:
        width, info, manifest = inspect_decoder(folder, max_length, direct=direct, weight_hash=weight_hash)
        manifests.append(manifest)
        manifest = deepcopy(manifest)
        plans.append(info.pop("graph_sha256"))
        reservations.append(info.pop("session_mib"))
        target = manifest["targets"]["cuda"]
        del target["session_mib"]["$device"]
        graph = target["worker_options"]["graph"]
        prefix = graph["prefix"]
        if direct:
            _compare_history(target, graph)
            if "reserved_session" in prefix:
                if (prefix["reserved_session"] is not True or prefix.get("decode_graph") is not True
                        or prefix.get("contiguous_history") is not True or width != 1):
                    raise ValueError("invalid reserved session trial")
                # The real manifest and the identity above still bind storage policy.
                del prefix["reserved_session"]
            prefix.pop("decode_graph", None)
        if not direct or "linear_providers" in prefix:
            from .ir import prefill_weight_bytes, resident_device_mib
            size = (folder/"package/weights.bin").stat().st_size
            resident = resident_device_mib(size + prefill_weight_bytes(graph))
            if direct:
                # Independent trials can use different conversion buffers.
                if target["resident_mib"]["$device"] != resident:
                    raise ValueError("incorrect decoder resident reservation")
                target["resident_mib"]["$device"] = resident_device_mib(size)
            else:
                # Logical identity below requires equal grants for both profiles.
                if (target.get("resident_mib") != {"$device": resident, "cpu:0": 256}
                        or target.get("work_mib") != {"$device": 16}):
                    raise ValueError("incorrect decoder device reservation")
                resources["device_reservation"] = dict(resident_mib=resident, work_mib=16)
        for key in ("linear_providers", "linear_dispatch", "silu_mul", "paired_gates", "parallel_linear", "rms_rotary", "residual_rms", "scratch_slots", "last_logits", "skip_prompt_logits", "prompt_tail", "last_rows",
                    "diagnostic_rows", "prefill_rows", "score_windows", "contiguous_history"):
            prefix.pop(key, None)
        phases = target["execution_plan"]["tasks"]["forward"]["phases"]
        counts.append({phase: len(phases[phase].pop("nodes")) for phase in ("prefill", "decode")})
        identities.append((info, digest(manifest)))
    if len(plans) != 2 or identities[0] != identities[1] or plans[0] == plans[1]:
        raise ValueError("expected different physical plans for the same decoder and worker")
    info, logical = identities[0]
    files = {"worker": info["worker_sha256"], "weights.bin": info["weights_sha256"]}
    return dict(**resources, batch_size=width, logical_sha256=logical, files_sha256=files,
                plans_sha256=plans, session_mib=reservations, physical_nodes=counts), manifests


def static_identity(folder):
    """Bind a static graph choice to the exact files used by stream --reuse."""
    package = folder/"package"
    raw = (package/"muxrt_model.json").read_bytes()
    manifest = json.loads(raw)
    target = manifest["targets"]["cuda"]
    options = target["worker_options"]
    graph = options["graph"]
    session = target["session_mib"]["$device"]
    native = any(n["op"] == "native" for n in graph["nodes"])
    files = ["weights.bin", "worker"] + filenames(graph)
    libraries = identities(package, graph)
    deploy = json.loads((folder/"deploy.json").read_bytes())
    binding = stream_binding(deploy)
    if (digest(deploy) != digest(dict(models=[dict(device="gpu", path="package", prewarm=False)]))
            or manifest["model"] != "graph" or manifest["tasks"] != ["forward"]
            or set(manifest["targets"]) != {"cuda"} or sorted(manifest["files"]) != sorted(files)
            or target["native_worker"] != "worker" or target["max_sessions"] != 1
            or set(options) != ({"graph", "operator_abi"} if native else {"graph"})
            or (native and options["operator_abi"] != (2 if len(libraries) > 1 else 1))
            or graph["dtype"] != "bf16" or graph["nodes"][0]["op"] != "input"
            or "prefix" in graph or "generation" in graph or type(session) is not int or session < 1):
        raise ValueError("expected single-session static BF16 deployment")
    return dict(manifest_sha256=hashlib.sha256(raw).hexdigest(), worker_sha256=sha(package/"worker"),
                weights_sha256=sha(package/"weights.bin"), session_mib=session,
                library_sha256=libraries[0] if native else None, **binding,
                **({"extra_library_sha256": libraries[1:]} if len(libraries) > 1 else {}))


def decoder_identity(folder, max_length=1, *, weight_hash=sha):
    width, info, manifest = inspect_decoder(folder, max_length, direct=True, weight_hash=weight_hash)
    target = manifest["targets"]["cuda"]
    graph = target["worker_options"]["graph"]
    if (width != 1 or set(target["worker_options"]) != {"graph"}
            or graph["nodes"][0]["op"] != "embedding"
            or manifest["model"] != "graph" or manifest["tasks"] != ["forward"]
            or set(manifest["targets"]) != {"cuda"}):
        raise ValueError("expected single-session incremental decoder")
    info["manifest_sha256"] = sha(folder/"package/muxrt_model.json")
    return info


def burst_identity(folder, required=1, *, scheduler=None, matrix=False):
    width, info, manifest = _inspect(folder, scheduler=scheduler)
    options = manifest["targets"]["cuda"]["worker_options"]
    graph = options["graph"]
    first = graph["nodes"][0]
    if (manifest["model"] != "graph" or manifest["tasks"] != ["forward"]
            or set(manifest["targets"]) != {"cuda"} or set(options) != {"graph"}
            or graph["dtype"] != "bf16"):
        raise ValueError("expected a BF16 forward deployment")
    if matrix:
        bounds = graph.get("row_range")
        if (first["op"] != "input" or "generation" in graph or "prefix" in graph
                or not isinstance(bounds, list) or len(bounds) != 2
                or any(type(n) is not int for n in bounds)
                or not 1 <= bounds[0] < bounds[1] == first["shape"][0]
                or bounds[1] < required or "deployment_sha256" not in info):
            raise ValueError("expected scheduler-bound dynamic matrix")
        info["row_range"] = bounds
        if "max_iterations" in graph:
            limit = graph["max_iterations"]
            if type(limit) is not int or not 2 <= limit < 2**32:
                raise ValueError("invalid matrix iteration limit")
            info["max_iterations"] = limit
    elif (graph.get("generation") != "greedy" or graph["prefix"]["fallback"] is not None
          or first["op"] != "embedding" or first["shape"][0] < required):
        raise ValueError("expected incremental BF16 decoder with sufficient capacity")
    slot = info.pop("session_mib")
    return dict(info, width=width, slot_mib=slot, session_mib=width*slot,
                manifest_sha256=sha(folder/"package/muxrt_model.json"))


def current_scheduler(default="interactive"):
    scheduler = os.environ.get("MUXRT_POLICY", os.environ.get("EDGE_POLICY", default))
    if scheduler not in ("interactive", "interactive-resident", "interactive-measured", "round-robin"):
        raise ValueError("unknown scheduler")
    return scheduler


def select_bound(policy, host, folders, budget):
    device = CudaDevice(host)
    if (policy["host_sha256"] != sha(host) or policy["hardware"] != device.hardware
            or policy["device_sha256"] != hashlib.sha256(device.queue.encode()).hexdigest()):
        raise ValueError("different host or CUDA device")
    options = {}
    if policy["schema"] in ("graph-burst-v1", "graph-matrix-v1"):
        default = policy["scheduler"] if "deployment_sha256" in policy["artifact"] else "interactive"
        scheduler = current_scheduler(default)
        if scheduler != policy["scheduler"]:
            raise ValueError("scheduler differs from the measured batch policy")
        options.update(scheduler=scheduler, matrix=policy["schema"] == "graph-matrix-v1")
    identity = policy["artifact"]
    if (type(budget) is not int or type(policy["max_session_mib"]) is not int
            or type(identity["session_mib"]) is not int
            or not 1 <= identity["session_mib"] <= min(budget, policy["max_session_mib"])):
        raise ValueError("invalid measured graph session budget")
    inspect_files = {"graph-decoder-v1": decoder_identity, "graph-static-v1": static_identity,
                     "graph-burst-v1": burst_identity, "graph-matrix-v1": burst_identity}[policy["schema"]]
    matches = [folder/"deploy.json" for folder in folders
               if digest(inspect_files(folder, **options)) == digest(identity)]
    if len(matches) != 1:
        raise ValueError("expected one measured graph deployment")
    return matches[0]


def select(policy, host, folders, budget):
    """Return a measured deployment only after checking local constraints."""
    if isinstance(policy, dict) and policy.get("schema") in ("graph-static-v1", "graph-decoder-v1", "graph-burst-v1", "graph-matrix-v1"):
        return select_bound(policy, host, folders, budget)
    schema = policy.get("schema") if isinstance(policy, dict) else None
    if schema in ("graph-batch-fixed-v1", "graph-routed-plan-v1", "graph-batch-v1", "graph-plan-v1"):
        return select_width(policy, host, folders, budget, inspect,
                            by_plan=schema in ("graph-routed-plan-v1", "graph-plan-v1"), decoder=True)
    from .policies import EXTRA_POLICIES
    if isinstance(schema, str) and schema in EXTRA_POLICIES:
        return EXTRA_POLICIES[schema](policy, host, folders, budget)
    raise ValueError("unsupported batch policy")


def select_width(policy, host, folders, budget, read_package, *, by_plan, decoder):
    width = policy["batch_size"]
    total = policy["total_session_mib"]
    ceiling = policy["max_session_mib"]
    if (any(type(x) is not int or x < 1 for x in (width, total, ceiling, budget))
            or width > 8 or total > min(ceiling, budget)):
        raise ValueError("invalid batch size or session budget")
    if policy["host_sha256"] != sha(host) or policy["hardware"] != hardware(host):
        raise ValueError("host or device differs from replay")
    if policy["schema"] == "graph-routed-plan-v1" and width < 2:
        raise ValueError("expected a multi-session decoder")
    if policy["schema"] == "graph-plan-v1" and width != 1:
        raise ValueError("decoder plan requires a single session")
    fixed = policy["schema"] == "graph-batch-fixed-v1"
    if fixed:
        if policy["scheduler"] != current_scheduler():
            raise ValueError("scheduler differs from the measured batch policy")
        if policy["device_sha256"] != hashlib.sha256(CudaDevice(host).queue.encode()).hexdigest():
            raise ValueError("different CUDA device")
    if decoder and not fixed and "max_sessions" in policy:
        raise ValueError("unexpected admission limit in legacy policy")
    sessions = policy["max_sessions"] if not decoder or fixed else width
    if type(sessions) is not int or not width <= sessions <= 64:
        raise ValueError("invalid admission limit")
    if "required_shared" in policy or "operator_widths" in policy:
        required = policy.get("required_shared")
        peaks = policy.get("operator_widths")
        if (not isinstance(required, list) or not required
                or any(not isinstance(k, str) or not k for k in required)
                or not isinstance(peaks, dict)
                or (decoder and any(not k.startswith(("prefill.", "decode.")) or not k.partition(".")[2]
                                          for k in peaks))
                or any(type(v) is not int or not (v == 0 or 2 <= v <= width) for v in peaks.values())
                or any(peaks.get(k) != (width if width > 1 else 0) for k in required)):
            raise ValueError("inconsistent operator coverage")
    chosen = None
    for folder in folders:
        if fixed:
            actual, identity = read_package(folder, requested=width, fixed_sessions=sessions)
        else:
            actual, identity = read_package(folder, requested=width)
        if width != actual:
            continue
        if by_plan and identity["graph_sha256"] != policy["graph_sha256"]:
            continue
        if chosen is not None:
            raise ValueError("duplicate selected plan" if by_plan else "duplicate batch width")
        if identity.pop("session_mib")*sessions != total:
            raise ValueError("session reservation differs from replay")
        if any(policy[k] != value for k, value in identity.items()):
            raise ValueError("graph, worker or weights differ from replay")
        chosen = folder/"deploy.json"
    if chosen is None:
        raise ValueError("selected plan unavailable" if by_plan else "selected width unavailable")
    return chosen


def main(argv=None, *, host=None):
    prog = "axonmill-graph --muxrt HOST --select" if host else None
    parser = argparse.ArgumentParser(prog=prog, description=__doc__, allow_abbrev=False)
    parser.add_argument("policy", type=Path)
    if host is None:
        parser.add_argument("host", type=Path)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--max-session-mib", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        print(select(json.loads(args.policy.read_bytes()), host or args.host, args.folders, args.max_session_mib))
    except (KeyError, ValueError, TypeError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
