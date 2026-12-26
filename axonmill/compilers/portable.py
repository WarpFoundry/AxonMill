"""Offline deployment and independent replay checks for a standalone optimizer."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile

from . import decoder_pair, decoder_suite, stream_screen
from . import compete_streams, check_decoder, external, feedback, prefix, promotion, select_batch, select_regions, strategies


def deploy(args):
    options = external.callbacks(args)
    if getattr(args, "strategy_file", None):
        if not args.auto_tune:
            raise ValueError("--strategy-file requires --auto-tune")
        providers, searches, trials = external.decoder_strategies(args.strategy_file)
        if trials.get("joint_dispatch"):
            if not args.event_trials:
                raise ValueError("joint_dispatch requires --event-trials")
            options["joint_dispatch"] = True
        if trials.get("independent_branches"):
            options["independent_branches"] = True
        if trials.get("reserve_session"):
            args.reserve_session = True
        if "shared_prefill_min_rows" in trials:
            if args.linear_provider is not None or args.linear_min_rows is not None:
                raise ValueError("choose shared prefill in the strategy file or linear flags")
            args.linear_provider = "cublas-prefill-shared"
            args.linear_min_rows = trials["shared_prefill_min_rows"]
            if "prefill_weight_mib" in trials:
                options["prefill_weight_mib"] = trials["prefill_weight_mib"]
        options["providers"].extend(providers)
        options["searches"].extend(searches)
        if options["providers"] or options["searches"]:
            args.include_default_plans = True
    custom = bool(options["providers"] or options["searches"])
    if args.pipeline:
        if custom or args.feedback or args.select_with:
            raise ValueError("pipeline comparison requires an independent seed and default selector")
        route = strategies.pipeline("pipeline", *map(external.transform, args.pipeline))
        options.update(providers=[strategies.incumbent, route])
        custom = True
    if args.feedback:
        if custom:
            raise ValueError("choose built-in feedback or external generators")
        options.update(providers=[strategies.incumbent], searches=[args.search])
    args.propose(args, options, custom)


def build_decoder(args, options, custom):
    if args.reserve_session and args.auto_tune:
        from .compete_plans import reserved_trials, session_trials
        if (args.fast_decode or args.no_fusion or args.stream_turns == 1
                or args.calibrate_with or args.fit_history
                or args.window_history or args.ring_history
                or args.linear_provider not in (None, "cublas-prefill-packed", "cublas-prefill-shared")):
            raise ValueError("reserved session trials require native replay with fusion")
        # The default cross-node search already offers the dynamic sibling.
        options["providers"].append(reserved_trials if args.include_default_plans else session_trials)
    elif args.fast_decode or args.reserve_session:
        from .compete_plans import fast_decode, reserved_decode
        if (custom or args.select_with or args.auto_tune or args.measure_plans or args.measure_widths
                or args.batch_size != 1 or args.max_sessions not in (None, 1)
                or args.stream_turns == 1 or args.no_fusion or args.linear_provider
                or args.fit_history or args.window_history or args.ring_history
                or args.diagnostic_logits_bytes is not None or args.prefill_rows == "auto"):
            raise ValueError("--fast-decode requires a fixed single-session native decoder with fusion")
        options["providers"] = [reserved_decode if args.reserve_session else fast_decode]
        if args.prefill_rows is None:
            args.prefill_rows = 512
        if args.stream_turns is None:
            args.stream_turns = 16
        args.compact_diagnostics = True
    if args.protect_graph is not None:
        if not (args.auto_tune or args.measure_plans):
            raise ValueError("--protect-graph requires measured decoder plans")
        options.update(protect_graph=args.protect_graph, require_top_scores=True)
    if args.decode_first:
        if args.select_with or not (args.auto_tune or args.measure_plans):
            raise ValueError("--decode-first requires measured plans without --select-with")
        options["selector"] = select_regions.decode_first
    if args.include_default_plans:
        if not (args.auto_tune or args.measure_plans):
            raise ValueError("--include-default-plans requires --auto-tune or --measure-plans")
        options["include_default_plans"] = True
    if args.auto_tune:
        options["release_budget"] = True
        if args.measure_widths or args.fit_history:
            raise ValueError("--auto-tune already selects plans and session memory")
        if args.prefill_rows is None:
            args.prefill_rows = "auto"
        if args.stream_turns is None:
            args.stream_turns = 16
        if not args.pack_scratch and args.diagnostic_logits_bytes is None:
            args.compact_diagnostics = True
        options["require_top_scores"] = True
    if args.prefill_rows is None:
        args.prefill_rows = 128
    options.update(prefix.plan_options(args), greedy=True, batch_size=args.batch_size,
                   max_sessions=args.max_sessions, fit_history=args.fit_history,
                   pack_scratch=args.pack_scratch, compact_diagnostics=args.compact_diagnostics)
    if args.stream_turns is not None or args.cpu_placement is not None:
        options["direct_stream"] = dict(turns=1 if args.stream_turns is None else args.stream_turns,
                                        cpu_placement=args.cpu_placement or "inherit")
    if args.width_workloads is not None:
        if not args.measure_widths:
            raise ValueError("--width-workloads requires --measure-widths")
        options["width_workloads"] = json.loads(args.width_workloads.read_bytes())
        select_batch.validate_workloads(options["width_workloads"])
    if args.measure_widths:
        if not (args.checkpoint or args.peer_graph):
            raise ValueError("--measure-widths requires --checkpoint or --peer-graph")
        if args.measure_plans or args.batch_size != 1 or options.get("direct_stream"):
            raise ValueError("choose width measurement alone without a fixed batch or direct stream")
        decoder_pair.validate_widths(args.measure_widths, args.max_sessions, args.max_session_mib)
        options["measure_widths"] = args.measure_widths
    if args.event_trials:
        if not args.auto_tune:
            raise ValueError("--event-trials requires --auto-tune")
        options["event_trials"] = True
    if args.calibrate_with:
        if not args.auto_tune:
            raise ValueError("--calibrate-with requires --auto-tune")
        options["collector"] = args.calibrate_with
    if args.dispatch_profile:
        if not (args.measure_plans or args.auto_tune):
            raise ValueError("--dispatch-profile requires measured plans")
        options["dispatch_profile"] = json.loads(args.dispatch_profile.read_bytes())
    if args.check_texts:
        if not (args.checkpoint or args.text_assets) or not (args.measure_plans or args.auto_tune):
            raise ValueError("--check-texts requires a measured checkpoint or text assets")
        options["check_texts"] = json.loads(args.check_texts.read_bytes())
        if options["check_texts"] is None:
            raise ValueError("expected a text panel")
    if args.check_prompts:
        if not (args.measure_plans or args.auto_tune):
            raise ValueError("--check-prompts requires --measure-plans or --auto-tune")
        cases = json.loads(args.check_prompts.read_bytes())
        if not isinstance(cases, list) or not cases:
            raise ValueError("expected a nonempty array of check prompts")
        options["check_prompts"] = cases
    if args.measure_plans or args.auto_tune:
        if not (args.checkpoint or args.peer_graph or args.text_assets):
            raise ValueError("plan measurement requires --checkpoint or --peer-graph or --text-assets")
        if args.batch_size != 1 or args.max_sessions not in (None, 1) or not args.max_session_mib:
            raise ValueError("measured plans require a single session and --max-session-mib")
        if options.pop("fit_history"):
            raise ValueError("measured plans cannot use automatic history selection")
        options["measure_plans"] = "auto" if not args.measure_plans else {
            key: json.loads(path.read_bytes()) for key, path in
            zip(("screen", "holdout"), args.measure_plans, strict=True)}
    if args.save_trials is not None:
        if not args.bundle_runtime or "measure_plans" not in options:
            raise ValueError("--save-trials requires a measured runtime bundle")
        options["save_trials"] = args.save_trials
    if args.text_assets and not args.graph:
        raise ValueError("--text-assets requires --graph")
    if args.bundle_runtime and not (args.checkpoint or args.text_assets):
        raise ValueError("--bundle-runtime requires --checkpoint or --graph with --text-assets")
    if args.single_deployment and not (args.checkpoint or args.peer_graph):
        raise ValueError("--single-deployment requires --checkpoint or --peer-graph")
    if args.attention and not args.checkpoint:
        raise ValueError("--attention requires --checkpoint")
    if args.checkpoint:
        if args.peer_graph:
            raise ValueError("--peer-graph requires --graph")
        decoder_pair.from_checkpoint(args.muxrt, args.checkpoint, args.output,
                                     planner=Path(sys.argv[0]), capacity=args.capacity, attention=args.attention,
                                     keep_exports=args.keep_exports, text=args.text,
                                     bundle_runtime=args.bundle_runtime, single=args.single_deployment,
                                     audit_weights=args.audit_weights, **options)
    elif args.text_assets:
        if args.keep_exports or args.capacity is not None:
            raise ValueError("--keep-exports and --capacity are only for checkpoint export")
        decoder_pair.from_exports(args.muxrt, args.graph, args.peer_graph, args.text_assets, args.output,
                                  planner=Path(sys.argv[0]), single=args.single_deployment,
                                  bundle_runtime=args.bundle_runtime, audit_weights=args.audit_weights, **options)
    elif args.audit_weights or args.text or args.keep_exports or args.capacity is not None:
        raise ValueError("--audit-weights, --text, --keep-exports and --capacity require --checkpoint")
    elif args.peer_graph:
        decoder_pair.build(args.muxrt, args.graph, args.peer_graph, args.output,
                           planner=Path(sys.argv[0]), single=args.single_deployment, **options)
    else:
        prefix.build_deployment(args.muxrt, args.graph, args.output, **options)


def check_report(args, report):
    select_batch.digest(report["host_sha256"])
    result = check_decoder.verify_decoder(
        report, require_stream=True, require_prefix_replay=args.require_prefix_replay,
        feedback=bool(args.strategy or args.feedback or args.pipeline))
    if args.require_pair or "paired_import" in report:
        decoder_pair.verify_receipt(report)
    return result


def verify(args):
    report = json.loads(args.report.read_bytes())
    if args.pipeline:
        hashes = []
        for path in args.pipeline:
            with path.open("rb") as stream:
                hashes.append(hashlib.file_digest(stream, "sha256").hexdigest())
        if report.get("pipeline_sha256") != hashes:
            raise ValueError("different pipeline executables or order")
    elif "pipeline_sha256" in report:
        raise ValueError("pipeline report requires --pipeline")
    if args.strategy:
        with args.strategy.open("rb") as stream:
            strategy = hashlib.file_digest(stream, "sha256").hexdigest()
        if report.get("strategy_sha256") != strategy:
            raise ValueError("report did not use this external strategy")
    elif "strategy_sha256" in report:
        raise ValueError("external report requires --strategy")
    result = args.check(args, report)
    with Path(sys.argv[0]).open("rb") as stream:
        identity = hashlib.file_digest(stream, "sha256").hexdigest()
    if report.get(args.identity_field) != identity:
        raise ValueError("report did not use this optimizer executable")
    print(json.dumps(result, indent=2))


def select_width(args):
    report = json.loads(args.report.read_bytes())
    if report.get("task") != "forward" or "max_sessions" not in report:
        raise ValueError("expected a fixed-capacity decoder batch report")
    policy = select_batch.screen(report, args.max_session_mib, require_shared=args.require_shared)
    print(json.dumps(policy, indent=2, allow_nan=False))


def deployment(commands, name, propose, search):
    cmd = commands.add_parser(name+"-v1", allow_abbrev=False)
    cmd.set_defaults(run=deploy, propose=propose, search=search)
    external.arguments(cmd)
    cmd.add_argument("--pipeline", nargs="+", type=Path, metavar="EXECUTABLE",
                     help="compare the seed with one ordered chain of transforms")
    for key in ("muxrt", "output"):
        cmd.add_argument("--"+key, type=Path, required=True)
    cmd.add_argument("--feedback", action="store_true")
    return cmd


def verification(commands, name, check, identity_field):
    cmd = commands.add_parser(name, allow_abbrev=False)
    cmd.set_defaults(run=verify, check=check, identity_field=identity_field)
    cmd.add_argument("report", type=Path)
    mode = cmd.add_mutually_exclusive_group()
    mode.add_argument("--feedback", action="store_true")
    mode.add_argument("--strategy", type=Path)
    mode.add_argument("--pipeline", nargs="+", type=Path)
    return cmd


def main(*, register_extra=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.epilog = ("The installed AxonMill CLI also provides hybrid-screen and native-profiles. "
                     "The graph extra enables hybrid-bundle, hybrid-export and hybrid-plan. "
                     "These commands run outside the standalone planner.")
    commands = parser.add_subparsers(dest="command", required=True)
    from .restore_decoder import restore
    cmd = commands.add_parser("restore-decoder-v1", allow_abbrev=False,
                              help="rebuild a measured preview as a verified dual-import pair")
    for name in ("muxrt", "optimizer", "checkpoint", "trials", "output"):
        cmd.add_argument("--"+name, type=Path, required=True)
    cmd.add_argument("--capacity", type=int, required=True)
    cmd.set_defaults(run=restore)
    cmd = commands.add_parser("audit-decoder-v1", allow_abbrev=False,
                              help="verify a tied BF16 deployment and optional peer against safetensors")
    cmd.add_argument("checkpoint", type=Path)
    cmd.add_argument("package", type=Path)
    cmd.add_argument("--peer", type=Path)
    cmd.set_defaults(run=lambda a: print(json.dumps(decoder_pair.audit(a.checkpoint, a.package, a.peer), indent=2)))
    cmd = commands.add_parser("check-decoder-suite-v1", allow_abbrev=False,
                              help="check two references per checkpoint and report shared failures")
    decoder_suite.arguments(cmd)
    cmd.set_defaults(run=decoder_suite.run)
    decoder_suite.register_promotion(commands)
    promotion.register(commands)
    compete_streams.register(commands)
    stream_screen.register(commands)
    cmd = commands.add_parser("plan-ir-v1", allow_abbrev=False,
                              help="derive an incremental plan from BF16 graph data without a runtime")
    cmd.add_argument("source", type=Path)
    cmd.add_argument("output", type=Path)
    cmd.add_argument("--greedy", action="store_true")
    cmd.add_argument("--prefill-rows", type=int, default=128)
    cmd.add_argument("--no-fusion", action="store_true")
    cmd.set_defaults(run=prefix.plan_ir)
    cmd = commands.add_parser("select-decoder-width-v1", allow_abbrev=False)
    cmd.add_argument("report", type=Path)
    cmd.add_argument("--max-session-mib", required=True, type=int)
    cmd.add_argument("--require-shared", nargs="+", default=[])
    cmd.set_defaults(run=select_width)
    cmd = commands.add_parser("select-graph-v1", allow_abbrev=False)
    select_regions.arguments(cmd)
    cmd.set_defaults(run=select_regions.replay)
    cmd = deployment(commands, "decoder", build_decoder, feedback.decoder)
    source = cmd.add_mutually_exclusive_group(required=True)
    source.add_argument("--graph", type=Path)
    source.add_argument("--checkpoint", type=Path, help="export a local BF16 decoder to both formats")
    cmd.add_argument("--text-assets", type=Path,
                     help="attach tokenizer and config from this directory to one graph or a graph pair")
    cmd.add_argument("--attention", choices=("eager", "sdpa"), help="checkpoint capture backend")
    cmd.add_argument("--capacity", type=int, help="total token capacity for checkpoint export")
    cmd.add_argument("--audit-weights", action="store_true",
                     help="check tied BF16 parameters against safetensors before publication")
    cmd.add_argument("--bundle-runtime", action="store_true",
                     help="deliver a tested native text directory with the installed MuxRT runtime")
    cmd.add_argument("--text", action="store_true", help="include tokenizer and EOS IDs for native text completion")
    cmd.add_argument("--save-trials", type=Path, metavar="DIRECTORY",
                     help="save measured plans, runs and selection separately from the runtime bundle")
    cmd.add_argument("--keep-exports", action="store_true", help="retain exports for independent replay")
    prefix.plan_arguments(cmd)
    cmd.set_defaults(prefill_rows=None)
    select_regions.ranking_option(cmd)
    calibration = cmd.add_mutually_exclusive_group()
    calibration.add_argument("--event-trials", action="store_true",
                             help="propose decode plans from native event timings without a CUPTI collector")
    calibration.add_argument("--calibrate-with", type=Path, metavar="COLLECTOR",
                             help="profile a native plan with a trusted CUPTI collector before auto-tuning")
    calibration.add_argument("--dispatch-profile", type=Path,
                     help="replay a qualified hardware calibration against ordinary plans")
    cmd.add_argument("--strategy-file", type=Path,
                     help="compare trusted decoder-strategies-v1 programs and built-in trials")
    cmd.add_argument("--include-default-plans", action="store_true",
                     help="measure built-in plans alongside external proposals and searches")
    cmd.add_argument("--reserve-session", action="store_true",
                     help="reserve a replay workspace at load, or compare both storage policies with --auto-tune")
    cmd.add_argument("--fast-decode", action="store_true",
                     help="prefer a fixed combined graph on capable workers without timing trials")
    cmd.add_argument("--auto-tune", action="store_true",
                     help="size workspace and measure paired plans on generated prompts with --max-session-mib")
    cmd.add_argument("--width-workloads", type=Path,
                     help="measure decoder widths with decoder-width-workloads-v1 JSON")
    cmd.add_argument("--measure-widths", type=int, nargs="+", metavar="WIDTH",
                     help="compare against width one at fixed --max-sessions on the deployment GPU")
    checks = cmd.add_mutually_exclusive_group()
    checks.add_argument("--check-texts", type=Path,
                        help="check independent prompts using the checkpoint tokenizer and optional check_steps")
    checks.add_argument("--check-prompts", type=Path,
                     help="require equal generated IDs on a separate unlabeled panel")
    cmd.add_argument("--measure-plans", type=Path, nargs=2, metavar=("SCREEN", "HOLDOUT"),
                     help="measure complete decoder plans on both imports before selecting one")
    cmd.add_argument("--stream-turns", type=int, help="publish a direct SDK turn limit (1..16)")
    cmd.add_argument("--cpu-placement", choices=("inherit", "compact", "pair"))
    cmd.add_argument("--single-deployment", action="store_true",
                     help="check both normalized sources and publish only the primary deployment")
    cmd.add_argument("--peer-graph", type=Path,
                     help="independently import the other frontend under the selected plan")
    cmd.add_argument("--batch-size", type=int, default=1)
    cmd.add_argument("--max-sessions", type=int)
    cmd = verification(commands, "verify-decoder-v1", check_report, "planner_sha256")
    cmd.add_argument("--require-prefix-replay", action="store_true")
    cmd.add_argument("--require-pair", action="store_true")
    if register_extra is not None:
        register_extra(commands)
    args = parser.parse_args()
    try:
        args.run(args)
    except (subprocess.SubprocessError, tarfile.TarError, EOFError, KeyError, ValueError, TypeError, OSError, IndexError) as exc:
        parser.error(str(exc))
