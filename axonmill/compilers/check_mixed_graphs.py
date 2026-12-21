"""Check an installed decoder and denoiser sharing one MuxRT CUDA service."""
import argparse
import hashlib
import tarfile
import json
from pathlib import Path

from .check_decoder import positive, selection, verify_decoder
from .select_batch import digest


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
