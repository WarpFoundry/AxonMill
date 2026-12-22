"""Recover independent graph imports from a measured text preview without retuning."""
import json
import subprocess
from tempfile import TemporaryDirectory

from .prefix import graph_command
from . import decoder_pair, prefix, select_regions, strategies
from .artifacts import sha
from .competition import save


def read(root, name):
    path = root/(name + ".json")
    compressed = path.with_suffix(".json.gz")
    if path.exists() and compressed.exists():
        raise ValueError(f"ambiguous report {name}")
    return select_regions.read_report(compressed if compressed.exists() else path)


class Selection:
    def __init__(self, root, host, planner):
        receipt = self.receipt = json.loads(read(root, "sources"))
        self.attention = receipt.get("capture_attention", "eager")
        if self.attention not in ("eager", "sdpa"):
            raise ValueError("invalid preview capture attention")
        if (receipt["schema"] != "decoder-sources-v1" or receipt["planned_from"] != "onnx"
                or receipt["host_sha256"] != sha(host) or receipt["planner_sha256"] != sha(planner)):
            raise ValueError("expected the original checkpoint builder and planner")
        self.records = {key: read(root, key) for key in ("run-0", "run-1", "policy", "trials")}
        policy = json.loads(self.records["policy"])
        self.budget = policy["max_session_mib"]
        ranking = select_regions.decode_first if policy.get("ranking") == "decode-first" else strategies.speed
        replay = select_regions.replay_policy(self.records["run-0"], [self.records["run-1"]],
                    self.budget, selector=ranking, min_speedup=1., require_top_scores=True,
                    protect_graph=policy.get("protected_graph_sha256"))
        if (json.dumps(replay, indent=2, allow_nan=False)+"\n").encode() != self.records["policy"]:
            raise ValueError("selection differs from the recorded runs")
        self.plan = json.loads(self.records["trials"])["plans"][policy["selected"]]
        self.artifact = policy["artifact"]
        tuning = receipt["tuning"]
        if (policy["host_sha256"] != receipt["host_sha256"] or tuning["selected"] != policy["selected"]
                or tuning.get("check_cases_sha256") != policy.get("check_cases_sha256")
                or tuning["graph_sha256"] != self.artifact["graph_sha256"]
                or receipt.get("physical_plan_sha256", tuning["graph_sha256"]) != tuning["graph_sha256"]
                or receipt["checked"] != decoder_pair._source_identity(root/"decoder.pt2", self.plan)):
            raise ValueError("selection differs from the preview receipt")

    def stage(self, host, source, first, digests):
        if self.receipt["sources"] != digests:
            raise ValueError("re-exported graphs differ from the preview")
        with TemporaryDirectory(dir=first.parent.parent) as tmp:
            from pathlib import Path
            path = Path(tmp)/"plan.json"
            if save(path, self.plan) != self.receipt["files"]["prefix-plan.json"]:
                raise ValueError("selected plan differs from the preview")
            subprocess.run([*graph_command(host), source, first, "--plan", path], check=True)
            path.rename(first/"prefix-plan.json")
        prefix.verify_import(first, self.plan, 1, self.budget)
        prefix.bind_stream(first, self.artifact.get("direct_stream"))
        folder = first/"competition"
        folder.mkdir()
        for key, data in self.records.items():
            (folder/(key+".json")).write_bytes(data)

    def check(self, files, mappings):
        if dict(files, **{"mapping.json": mappings["onnx"]}) != self.receipt["files"]:
            raise ValueError("restored files differ from the measured preview")
        for key, name in (("weights", "weights.bin"), ("worker", "worker"), ("manifest", "muxrt_model.json")):
            if self.artifact[key+"_sha256"] != files["package/"+name]:
                raise ValueError("restored package differs from the selection")


def restore(args):
    selection = Selection(args.trials, args.muxrt, args.optimizer)
    decoder_pair.from_checkpoint(args.muxrt, args.checkpoint, args.output, planner=args.optimizer,
        capacity=args.capacity, attention=selection.attention, keep_exports=True, text=True, audit_weights=True, restore=selection,
        max_session_mib=selection.budget, direct_stream=selection.artifact.get("direct_stream"))
