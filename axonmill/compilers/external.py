"""Explicit trusted executable adapters for the offline strategy interfaces."""
from dataclasses import asdict
import json
from pathlib import Path
import subprocess


def invoke(program, role, request=None, rows=()):
    message = dict(version=1, role=role, candidates=[asdict(row) for row in rows])
    if request is not None:
        message["request"] = dict(asdict(request), base=str(request.base.resolve(strict=True)))
        if message["request"].get("max_sessions") is None:
            message["request"].pop("max_sessions", None)
    try:
        proc = subprocess.run([str(program.resolve(strict=True))],
                              input=json.dumps(message, allow_nan=False).encode(),
                              stdout=subprocess.PIPE, timeout=300, check=True)
    except subprocess.SubprocessError as exc:
        raise ValueError(f"{role} failed: {exc}") from exc
    response = json.loads(proc.stdout)
    if (type(response) is not dict or set(response) != {"version", "result"}
            or type(response["version"]) is not int or response["version"] != 1):
        raise ValueError("expected strategy v1 response")
    return response["result"]


def unpack(trial):
    if type(trial) is not dict or set(trial) != {"name", "plan"}:
        raise ValueError("expected named plan")
    return trial["name"], trial["plan"]


def proposer(path):
    def generate(request):
        trials = invoke(path, "propose", request)
        if type(trials) is not list:
            raise ValueError("expected proposal array")
        return map(unpack, trials)
    return generate


def transform(path):
    return lambda request: invoke(path, "transform", request)


def search(path):
    def advance(request, rows):
        trial = invoke(path, "search", request, rows)
        return None if trial is None else unpack(trial)
    return advance


def selector(path):
    return lambda eligible: invoke(path, "select", rows=eligible)


def arguments(parser):
    for role in ("propose", "search", "select"):
        parser.add_argument(f"--{role}-with", type=Path, metavar="EXECUTABLE",
                            action="store" if role == "select" else "append",
                            help="trusted offline strategy executable (JSON v1)")
    parser.add_argument("--pipeline-with", action="append", nargs="+", default=[], metavar="ITEM",
                        help="NAME EXECUTABLE [EXECUTABLE ...], repeatable")
    parser.add_argument("--max-session-mib", type=int)


def callbacks(args):
    from .strategies import pipeline
    routes = [pipeline(name, *(transform(Path(p)) for p in paths))
              for name, *paths in args.pipeline_with]
    return dict(providers=[proposer(p) for p in args.propose_with or ()] + routes,
                searches=[search(p) for p in args.search_with or ()],
                selector=selector(args.select_with) if args.select_with else None,
                max_session_mib=args.max_session_mib)


def decoder_strategies(path):
    """Resolve explicitly trusted strategy executables relative to one descriptor."""
    from .strategies import pipeline

    path = path.resolve(strict=True)
    config = json.loads(path.read_bytes())
    if (not isinstance(config, dict) or config.get("schema") != "decoder-strategies-v1"
            or config.keys() - {"schema", "propose", "search", "pipelines", "trials"}):
        raise ValueError("expected decoder-strategies-v1")

    def programs(items):
        if not isinstance(items, list):
            raise ValueError("expected an array of strategy executables")
        for item in items:
            if not isinstance(item, str) or not item:
                raise ValueError("expected a strategy executable path")
            program = (path.parent / item).resolve(strict=True)
            if not program.is_file():
                raise ValueError("expected a strategy executable file")
            yield program

    providers = [proposer(p) for p in programs(config.get("propose", []))]
    searches = [search(p) for p in programs(config.get("search", []))]
    routes = config.get("pipelines", {})
    if not isinstance(routes, dict):
        raise ValueError("expected named pipelines")
    for name, items in routes.items():
        if not name or not items:
            raise ValueError("expected a named nonempty pipeline")
        providers.append(pipeline(name, *map(transform, programs(items))))
    trials = config.get("trials", {})
    if not isinstance(trials, dict) or trials.keys() - {"reserve_session", "shared_prefill_min_rows", "prefill_weight_mib", "independent_branches"}:
        raise ValueError("unknown decoder trials")
    if "independent_branches" in trials and trials["independent_branches"] is not True:
        raise ValueError("independent_branches must be true")
    if "reserve_session" in trials and trials["reserve_session"] is not True:
        raise ValueError("reserve_session must be true")
    if "shared_prefill_min_rows" in trials:
        rows = trials["shared_prefill_min_rows"]
        if type(rows) is not int or rows < 2:
            raise ValueError("shared_prefill_min_rows must be an integer of at least two")
    if "prefill_weight_mib" in trials:
        budget = trials["prefill_weight_mib"]
        if type(budget) is not int or budget < 1 or "shared_prefill_min_rows" not in trials:
            raise ValueError("prefill_weight_mib requires positive MiB and shared_prefill_min_rows")
    if not (providers or searches or trials):
        raise ValueError("empty decoder strategy configuration")
    return providers, searches, trials
