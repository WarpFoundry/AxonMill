"""Offline extension points. Only the operator can explicitly load trusted Python code."""
import json
from copy import deepcopy
from dataclasses import dataclass, replace
from importlib import import_module
from itertools import islice
from pathlib import Path
from typing import Iterable, Protocol


@dataclass(frozen=True)
class Request:
    base: Path
    plan: dict
    batch_size: int
    max_session_mib: int | None
    max_sessions: int | None = None


class Proposer(Protocol):
    def __call__(self, request: Request, /) -> Iterable[tuple[str, dict]]: ...


@dataclass(frozen=True)
class Candidate:
    name: str
    session_mib: int  # total across all sessions
    workspace_bytes: int | None = None  # per session, before rounding
    speedup: float | None = None  # worst paired panel


class Search(Protocol):
    """Propose one more trial from prior inspections, or return None to stop."""
    def __call__(self, request: Request, observations: tuple[Candidate, ...],
                 /) -> tuple[str, dict] | None: ...


class Selector(Protocol):
    def __call__(self, candidates: tuple[Candidate, ...], /) -> str: ...


def incumbent(request):
    """Keep the existing seed in competition with independent alternatives."""
    yield "original", request.plan


def memory(candidates):
    return min(candidates, key=lambda c: (c.session_mib, c.workspace_bytes or 0)).name


def speed(candidates):
    if any(c.speedup is None for c in candidates):
        raise ValueError("speed selection requires paired measurements")
    return max(candidates, key=lambda c: (c.speedup, -c.session_mib)).name


def load(spec):
    """No autodiscovery or imports from graph metadata."""
    module, _, name = spec.partition(":")
    if not name.isidentifier() or not all(s.isidentifier() for s in module.split(".")):
        raise ValueError("expected trusted module:function")
    fn = getattr(import_module(module), name)
    if not callable(fn):
        raise ValueError("strategy is not callable")
    return fn


def choose(rows, selector: Selector, budget):
    allowed = {}
    for row in rows:
        if row.name in allowed:
            raise ValueError("duplicate candidate")
        allowed[row.name] = row
    eligible = tuple(c for c in allowed.values() if budget is None or c.session_mib <= budget)
    if not eligible:
        raise ValueError("no candidates or every reservation exceeds budget")
    winner = selector(eligible)
    if type(winner) is not str or winner not in {c.name for c in eligible}:
        raise ValueError("selector returned an ineligible candidate")
    return winner


class Transform(Protocol):
    """Return the next plan, or None if this route does not apply."""
    def __call__(self, request: Request, /) -> dict | None: ...


def _checked_plan(request, plan):
    if not isinstance(plan, dict) or any(plan.get(k) != request.plan[k]
                                         for k in ("graph_sha256", "weights_sha256")):
        raise ValueError("proposal changed source identity")
    return deepcopy(plan)


def pipeline(name: str, *steps: Transform) -> Proposer:
    """Compose independent offline transforms into one competing proposal."""
    if type(name) is not str or not name.strip() or not steps or not all(map(callable, steps)):
        raise ValueError("expected a named pipeline with at least one transform")

    def generate(request):
        current = deepcopy(request)
        for step in steps:
            plan = step(current)
            if plan is None:
                return
            current = replace(request, plan=_checked_plan(request, plan))
        yield name, current.plan

    return generate


def variants(provider: Proposer, suffix: str, transform: Transform) -> Proposer:
    """Keep each input proposal and offer one independently transformed sibling."""
    if not callable(provider) or type(suffix) is not str or not suffix.strip() or not callable(transform):
        raise ValueError("expected a proposer and a named transform")

    def generate(request):
        for name, plan in proposals(request, [provider]):
            branch = replace(request, plan=deepcopy(plan))
            yield name, plan
            changed = transform(branch)
            if changed is not None:
                yield name + "_" + suffix, _checked_plan(request, changed)

    return generate


def expand(providers, alternatives: Proposer) -> Proposer:
    """Keep static proposals and derive alternatives from each, including the seed.

    The measured competition already admits the original independently.
    """
    providers = tuple(providers)

    def generate(request):
        yield from proposals(request, [alternatives])
        for name, plan in proposals(request, providers):
            branch = replace(request, plan=deepcopy(plan))
            yield name, plan
            for suffix, trial in proposals(branch, [alternatives]):
                yield name + "_" + suffix, trial

    return generate


def proposals(request, providers):
    """Isolate mutable plan data between producers and preserve source identity."""
    seen = set()
    for provider in providers:
        for name, plan in provider(deepcopy(request)):
            if type(name) is not str or not name.strip() or name in seen:
                raise ValueError("missing or duplicate proposal name")
            seen.add(name)
            yield name, _checked_plan(request, plan)


def evaluate(request, providers, searches, inspect, selector=None):
    """Share checked trials across static and feedback-driven strategies."""
    def single(items):
        return [inspect(*items[0])]
    return evaluate_groups(request, providers, searches, single, selector, width=1)


def evaluate_groups(request, providers, searches, inspect, selector=None, *, width=8):
    """Batch independent proposals while preserving sequential search feedback."""
    if type(width) is not int or width < 1:
        raise ValueError("expected positive inspection width")
    rows = []
    seen = set()

    def check(items):
        names = [name for name, _ in items]
        if seen.intersection(names):
            raise ValueError("duplicate proposal name")
        seen.update(names)
        results = tuple(inspect(items))
        if len(results) != len(items) or any(not isinstance(row, Candidate) or row.name != name
                                              for name, row in zip(names, results)):
            raise ValueError("inspection does not match proposal")
        rows.extend(results)

    static = proposals(request, providers)
    while group := tuple(islice(static, width)):
        check(group)
    for search in searches:
        while True:
            trial = search(deepcopy(request), tuple(rows))
            if trial is None:
                break
            check(tuple(proposals(request, [lambda _: [trial]])))
    winner = choose(rows, memory if selector is None else selector, request.max_session_mib)
    return winner, tuple(rows)


def arguments(parser):
    parser.add_argument("--proposer", action="append", default=[], metavar="MODULE:FUNCTION",
                        help="trusted offline candidate generator, repeatable")
    parser.add_argument("--pipeline", action="append", nargs="+", default=[], metavar="ITEM",
                        help="NAME MODULE:FUNCTION [MODULE:FUNCTION ...], repeatable")
    parser.add_argument("--search", action="append", default=[], metavar="MODULE:FUNCTION",
                        help="trusted adaptive trial function, repeatable")
    parser.add_argument("--selector", metavar="MODULE:FUNCTION", help="trusted offline choice function")


def callbacks(args):
    routes = [pipeline(name, *map(load, specs)) for name, *specs in args.pipeline]
    return dict(providers=[load(spec) for spec in args.proposer] + routes,
                searches=[load(spec) for spec in args.search],
                selector=load(args.selector) if args.selector else None)


def bind_scheduler(folder, scheduler):
    path = folder/"deploy.json"
    deployment = json.loads(path.read_bytes())
    if deployment.get("scheduler", scheduler) != scheduler:
        raise ValueError("builder requested a different scheduler")
    deployment["scheduler"] = scheduler
    path.write_text(json.dumps(deployment, sort_keys=True, allow_nan=False)+"\n")
