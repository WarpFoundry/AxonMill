"""Check an installed decoder and denoiser sharing one MuxRT CUDA service."""
import argparse
import hashlib
import tarfile
import json
from pathlib import Path

from .select_batch import digest


def positive(n):
    if type(n) is not int or n < 1:
        raise ValueError("expected a positive integer")
    return n


def check_pair(pair, ids, rgb, last):
    if set(pair) != {"text", "image"}:
        raise ValueError("expected a text and image pair")
    schedules = []
    for name, expected, count in (("image", rgb, 7), ("text", ids, len(ids))):
        item = pair[name]
        turns = item["turns"]
        if (item["output"] != expected or len(turns) != count or turns != sorted(turns)
                or any(positive(t) <= last for t in turns)):
            raise ValueError("changed output or invalid turn sequence")
        if name == "text" and any(type(i) is not int for i in item["output"]):
            raise ValueError("invalid token")
        schedules.append(turns)
    image, text = schedules
    if (len(set(image+text)) != len(image)+len(text)
            or image[-1] < text[0] or text[-1] < image[0]):
        raise ValueError("duplicate turns or serial execution")
    return max(image[-1], text[-1])


def check_trials(choice, metric, names, deployed):
    costs = choice[metric]
    plans = choice["trial_sha256"]
    if (choice["version"] != 1 or set(costs) != set(names) or set(plans) != set(names)
            or len({digest(plans[name]) for name in names}) != len(names)):
        raise ValueError("missing or repeated feedback trial")
    winner = min(names, key=lambda name: positive(costs[name]))
    if choice["selected"] != winner or plans[winner] != digest(deployed):
        raise ValueError("wrong feedback selection or deployed plan")
    return winner


def external_trial(choice, metric, deployed):
    """Check a caller-selected plan without imposing a particular ranking rule."""
    costs, plans = choice[metric], choice["trial_sha256"]
    winner = choice["selected"]
    if (type(choice["version"]) is not int or choice["version"] != 1
            or len(plans) < 2 or set(costs) != set(plans)
            or any(not name.strip() for name in plans)
            or len({digest(d) for d in plans.values()}) != len(plans)
            or winner not in plans or plans[winner] != digest(deployed)):
        raise ValueError("invalid external trials or deployed plan")
    for value in costs.values():
        positive(value)
    return winner


def selection(choice, metric, deployed, alternative, *, pipeline, external):
    if external:
        return external_trial(choice, metric, deployed)
    return check_trials(choice, metric, ("original", "pipeline" if pipeline else alternative), deployed)


def verify_decoder(decoder, *, require_stream=False, feedback=False, require_prefix_replay=False):
    imports = decoder["imports"]
    if set(imports) != {"onnx", "pt2"}:
        raise ValueError("missing graph frontend")
    keys = ("weights_sha256", "plan_sha256", "manifest_sha256")
    matches = {key: digest(imports["pt2"].get(key)) == digest(imports["onnx"].get(key)) for key in keys}
    if (not matches["weights_sha256"] or decoder.get("matching_artifacts") != matches
            or any(type(v) is not bool for v in decoder["matching_artifacts"].values())):
        raise ValueError("different weights or inconsistent artifact comparison")
    replay = require_prefix_replay or any("prefix_replay" in r for r in imports.values())
    check_stream = replay or require_stream or any("stream" in r for r in imports.values())
    reference = None
    selected = {}
    for fmt, row in imports.items():
        digest(row["source_sha256"])
        if "choice" in row and row["choice"].get("weights_sha256") != row["weights_sha256"]:
            raise ValueError("choice does not match deployed weights")
        if feedback:
            selected[fmt] = selection(row["choice"], "workspace_bytes", row["plan_sha256"], "smaller",
                                      pipeline="pipeline_sha256" in decoder, external="strategy_sha256" in decoder)
        elif "choice" in row:
            raise ValueError("specify the decoder strategy")
        ids = row["outputs"]["first"]
        identity = (digest(row["worker_sha256"]), ids)
        if reference is not None and reference != identity:
            raise ValueError("mismatched worker or isolated decoder result")
        reference = identity
        if (not isinstance(ids, list) or len(ids) != positive(decoder["inputs"]["first"]["max_new_tokens"])
                or any(type(i) is not int or i < 0 for i in ids)
                or json.dumps(ids) != json.dumps(row["outputs"]["repeat"])
                or json.dumps(decoder["inputs"]["first"], sort_keys=True)
                != json.dumps(decoder["inputs"]["repeat"], sort_keys=True)):
            raise ValueError("unexpected control or input")
        if check_stream:
            prompt = decoder["inputs"]["first"]["token_ids"]
            if (not isinstance(prompt, list) or not prompt or any(type(x) is not int or x < 0 for x in prompt)
                    or (require_stream and min(len(ids), len(prompt)) < 2)):
                raise ValueError("incomplete streaming panel")
            if replay:
                steps = [dict(step=i, reply=dict(ok=dict(token_ids=[ids[i]]))) for i in range(1, len(ids))]
                if ((require_prefix_replay and not steps)
                        or json.dumps(row.get("prefix_replay"), sort_keys=True) != json.dumps(steps, sort_keys=True)):
                    raise ValueError("missing or inconsistent prefix replay")
            final = dict(ok=dict(token_ids=ids))
            expected = []
            if len(ids) > 1:
                expected.extend([dict(partial=dict(position=len(prompt), token_ids=ids[:1])), final])
            if len(prompt) > 1:
                expected.extend([dict(partial=dict(accepted_tokens=1)), final])
            expected.append(final)
            if json.dumps(row.get("stream"), sort_keys=True) != json.dumps(expected, sort_keys=True):
                raise ValueError("unexpected stream boundary, output or order")
    return dict(token_ids=ids, weights_sha256=imports["onnx"]["weights_sha256"], selected=selected)


def runtime_identity(report):
    """Check both isolated controls and both mixed services against the same runtime."""
    decoder = report["decoder"]
    archives = report.get("archives", {})
    names = [name for name in archives if name.startswith("muxrt-graph-runtime-")]
    if not names and "import_host_sha256" not in decoder and "probe_sha256" not in decoder:
        return None
    name = f"muxrt-graph-runtime-{report['version']}-linux-x86_64.tar.gz"
    if names != [name]:
        raise ValueError("missing or ambiguous runtime archive")
    digest(archives[name])
    identity = {key: digest(decoder.get(key)) for key in ("host_sha256", "probe_sha256")}
    builder = f"muxrt-graph-builder-{report['version']}-linux-x86_64.tar.gz"
    same_host = digest(decoder.get("import_host_sha256")) == identity["host_sha256"]
    if set(archives) == {name, builder}:
        digest(archives[builder])
        if not same_host:
            raise ValueError("graph-only import must use the runtime host")
    elif same_host:
        raise ValueError("expected separate import and runtime hosts")
    for task in [report["diffusion"], *(row["mixed"] for row in decoder["imports"].values())]:
        if any(task.get(k) != value for k, value in identity.items()):
            raise ValueError("mixed runtime host or probe")
    return name, identity


def verify_runtime_archive(report, path):
    """Compare the trusted native archive without extracting or executing it."""
    binding = runtime_identity(report)
    if binding is None:
        raise ValueError("report does not identify a separate runtime")
    name, identity = binding
    root = f"muxrt-{report['version']}-linux-x86_64/bin/"
    expected = {root+"muxrt": identity["host_sha256"], root+"muxrt-cuda-probe": identity["probe_sha256"]}
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != report["archives"][name]:
            raise ValueError("runtime archive digest mismatch")
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r:gz") as archive:
            for item in archive:
                if not item.name.startswith(root):
                    continue
                if item.name not in expected or not item.isfile() or not item.mode & 0o111:
                    raise ValueError("unexpected runtime binary")
                with archive.extractfile(item) as data:
                    if hashlib.file_digest(data, "sha256").hexdigest() != expected.pop(item.name):
                        raise ValueError("runtime binary digest mismatch")
    if expected:
        raise ValueError("missing runtime binary")


def verify(report, *, require_stream=False, require_feedback=False):
    runtime_identity(report)
    decoder, diffusion = report["decoder"], report["diffusion"]
    images = [digest(x) for x in diffusion["rgb_sha256"]]
    if len(images) != 5 or len(set(images)) != 4 or images[0] != images[-1]:
        raise ValueError("invalid isolated diffusion controls")
    external = "strategy_sha256" in report
    if external or "strategy_sha256" in decoder or "strategy_sha256" in diffusion:
        strategy = digest(report.get("strategy_sha256"))
        if ("optimizer_sha256" not in report or decoder.get("strategy_sha256") != strategy
                or diffusion.get("strategy_sha256") != strategy):
            raise ValueError("mixed external strategies")
    pipeline = report.get("pipeline_sha256")
    if any("pipeline_sha256" in part for part in (report, decoder, diffusion)):
        if (external or "optimizer_sha256" not in report or type(pipeline) is not list or not pipeline
                or decoder.get("pipeline_sha256") != pipeline or diffusion.get("pipeline_sha256") != pipeline):
            raise ValueError("mixed or missing pipeline executables")
        for value in pipeline:
            digest(value)
    feedback = bool(pipeline) or external or require_feedback or "choices" in diffusion or any(
        "choice" in row for row in decoder["imports"].values())
    if "optimizer_sha256" in report:
        identity = digest(report["optimizer_sha256"])
        if decoder["planner_sha256"] != identity or diffusion["planner_sha256"] != identity:
            raise ValueError("mixed optimizer executables")
    elif feedback:
        digest(diffusion["feedback_sha256"])
        digest(diffusion["strategies_sha256"])
    if feedback:
        if set(diffusion["choices"]) != {"onnx", "pt2"}:
            raise ValueError("missing denoiser trials")
    text = verify_decoder(decoder, require_stream=require_stream, feedback=feedback)
    ids = text["token_ids"]
    hardware = None
    result = {}
    for fmt, row in decoder["imports"].items():
        mixed = row["mixed"]
        identity = (digest(mixed["device_sha256"]), mixed["hardware"])
        if not identity[1] or (hardware is not None and identity != hardware):
            raise ValueError("mismatched device")
        hardware = identity
        if (digest(mixed["decoder_manifest_sha256"]) != row["manifest_sha256"]
                or digest(mixed["diffusion_manifest_sha256"]) != digest(diffusion["manifests"][fmt])
                or mixed["image_input"] != dict(seed=123, steps=7)):
            raise ValueError("unexpected package or input")
        workers = mixed["workers"]
        if (mixed["released"] is not True or len(workers) != 2
                or any(positive(w["after_mib"]) > positive(w["before_mib"]) for w in workers)):
            raise ValueError("worker memory grew or release was not observed")
        if len(mixed["pairs"]) != 4:
            raise ValueError("incomplete mixed panel")
        last = 0
        for pair in mixed["pairs"]:
            last = check_pair(pair, ids, images[0], last)
        result[fmt] = dict(interleaved_pairs=len(mixed["pairs"]),
                           resident_mib=sum(w["after_mib"] for w in workers))
        if feedback:
            image = selection(diffusion["choices"][fmt], "total_session_mib", diffusion["plan_sha256"],
                              "combined", pipeline=pipeline, external=external)
            result[fmt].update(decoder=text["selected"][fmt], denoiser=image)
    return result


def compare_control(report, control):
    """Check the measured incumbent, input identity, outputs and resident footprint."""
    if report.get("optimizer_sha256") != control.get("optimizer_sha256"):
        raise ValueError("different optimizer executable")
    if "pipeline_sha256" in control or "strategy_sha256" in control or "choices" in control["diffusion"]:
        raise ValueError("expected a fixed control")
    for key in ("import_host_sha256", "probe_sha256"):
        if control["decoder"].get(key) != report["decoder"].get(key):
            raise ValueError("different import hosts or CUDA probes")
    base = verify(control, require_stream=True)
    actual = verify(report, require_stream=True, require_feedback=True)
    for left, right, keys in (
        (control, report, ("archives", "version")),
        (control["decoder"], report["decoder"], ("host_sha256", "inputs", "planner_sha256")),
        (control["diffusion"], report["diffusion"], ("sources", "rgb_sha256", "planner_sha256")),
    ):
        if any(left[k] != right[k] for k in keys):
            raise ValueError("changed archive, input, planner or image output")
    for fmt in actual:
        old = control["decoder"]["imports"][fmt]
        new = report["decoder"]["imports"][fmt]
        choice = new["choice"]
        image = report["diffusion"]["choices"][fmt]
        def includes_seed(receipt, expected):
            plans = receipt["trial_sha256"]
            if "strategy_sha256" in report:
                return digest(expected) in plans.values()
            return plans["original"] == digest(expected)

        if (any(old[k] != new[k] for k in ("source_sha256", "weights_sha256", "worker_sha256", "outputs"))
                or old["mixed"]["device_sha256"] != new["mixed"]["device_sha256"]
                or old["mixed"]["hardware"] != new["mixed"]["hardware"]
                or choice["weights_sha256"] != new["weights_sha256"]
                or not includes_seed(choice, old["plan_sha256"])
                or not includes_seed(image, control["diffusion"]["canonical_plan_sha256"])):
            raise ValueError("wrong incumbent, device, decoder input or output")
        if actual[fmt]["resident_mib"] > base[fmt]["resident_mib"]:
            raise ValueError("mixed resident memory exceeds fixed control")
    return actual


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--require-stream", action="store_true", help="require both resume paths and reuse")
    parser.add_argument("--require-feedback", action="store_true")
    parser.add_argument("--control", type=Path, help="require feedback parity with the fixed graph replay")
    args = parser.parse_args()
    try:
        report = json.loads(args.report.read_bytes())
        result = (compare_control(report, json.loads(args.control.read_bytes())) if args.control else
                  verify(report, require_stream=args.require_stream, require_feedback=args.require_feedback))
        print(json.dumps(result, indent=2))
    except (KeyError, TypeError, ValueError, IndexError, OSError) as exc:
        parser.error(f"invalid mixed service report: {exc}")
