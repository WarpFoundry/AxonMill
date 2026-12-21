"""Verify dual graph imports, offline selection, stream boundaries and prefix replay."""
import json

from .select_batch import digest


def positive(n):
    if type(n) is not int or n < 1:
        raise ValueError("expected a positive integer")
    return n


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
