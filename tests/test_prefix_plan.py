import hashlib
import json
from unittest.mock import patch
from axonmill.compilers import prefix
from pathlib import Path
import tempfile
import unittest

from axonmill.compilers.prefix import compile_plan


class PrefixPlanTest(unittest.TestCase):
    def test_prefill_budget(self):
        self.ir["nodes"] = [dict(op="embedding", args=["w0"], shape=[528, 2]),
                            dict(op="linear", args=["n0", "w0"], shape=[528, 2])]
        self.plan(greedy=True)
        options = dict(greedy=True, prefill_rows="auto")
        def prepare(plans):
            return [dict(plan, packed=True) for plan in plans]
        def inspect(plans):
            self.assertTrue(all(plan["packed"] for plan in plans))
            return [(1 << 20) + int(plan["prefill_rows"] > 128) for plan in plans]
        with patch.object(prefix, "inspected_cost", side_effect=lambda report, *a, **kw: report):
            seed, receipt = prefix.seed_plan(self.root, options, inspect, prepare, 5, max_sessions=3)
            self.assertEqual(seed["prefill_rows"], 128)
            self.assertNotIn("packed", seed)
            self.assertEqual(receipt["trials"][0]["total_mib"], 6)
            with self.assertRaisesRegex(ValueError, "no prefill block"):
                prefix.seed_plan(self.root, options, inspect, prepare, 2, max_sessions=3)
        with self.assertRaisesRegex(ValueError, "max-session-mib"):
            prefix.seed_plan(self.root, options, None, None, None)

    def test_prefill_candidate_bounds(self):
        seed = dict(prefill_rows=192, coalesce_rows=40, diagnostic_rows=80,
                    history_windows={"k": 16}, history_pages={"k": 99})
        plans = list(prefix.prefill_candidates(seed, 1024, True))
        self.assertEqual([p["prefill_rows"] for p in plans], [192, 128, 96, 64, 48, 40])
        self.assertEqual(plans[-1]["diagnostic_rows"], 40)
        self.assertEqual(plans[-1]["history_pages"], prefix.ring_pages(1024, 40, {"k": 16}))
        self.assertEqual(seed["history_pages"]["k"], 99)

    def test_direct_stream_policy(self):
        path = self.root/"deploy.json"
        models = [dict(device="gpu", prewarm=False, path="package")]
        path.write_text(json.dumps(dict(models=models)))
        profile = prefix.stream_profile(16, "inherit")
        prefix.bind_stream(self.root, profile)
        saved = path.read_bytes()
        self.assertEqual(json.loads(saved), dict(models=models, direct_stream=profile))
        with self.assertRaises(ValueError):
            prefix.bind_stream(self.root, prefix.stream_profile(1, "pair"))
        self.assertEqual(path.read_bytes(), saved)

    def test_invalid_stream_policy_fails_before_import(self):
        for turns, cpu in ((True, "compact"), (0, "inherit"), (17, "pair"), (1, "other")):
            with self.subTest(turns=turns, cpu=cpu), self.assertRaisesRegex(ValueError, "profile"):
                prefix.build_deployment(None, None, None, greedy=True,
                                        direct_stream=dict(turns=turns, cpu_placement=cpu))
        with self.assertRaisesRegex(ValueError, "greedy"):
            prefix.build_deployment(None, None, None, direct_stream=prefix.stream_profile(1, "pair"), greedy=False)

    def test_direct_sdk_limit_is_independent_of_admission(self):
        dest = self.root/"shared"
        profile = prefix.stream_profile(16, "inherit")
        def stage(cmd, check):
            self.assertEqual(cmd[-4:], ["--batch-size", "2", "--max-sessions", "3"])
            folder = Path(cmd[4])
            folder.mkdir()
            (folder/"deploy.json").write_text(json.dumps(dict(
                models=[dict(path="package", device="gpu", prewarm=False)])))
        with patch.object(prefix, "seed_plan", return_value=({}, None)), \
                patch.object(prefix.subprocess, "run", side_effect=stage), \
                patch.object(prefix, "verify_import") as verify:
            prefix.build_deployment(self.weights, self.root, dest, batch_size=2, max_sessions=3,
                                    greedy=True, direct_stream=profile)
        self.assertEqual(verify.call_args.kwargs["max_sessions"], 3)
        self.assertEqual(json.loads((dest/"deploy.json").read_bytes())["direct_stream"], profile)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        package = self.root / "package"
        package.mkdir()
        self.weights = package / "weights.bin"
        self.weights.write_bytes(bytes.fromhex("0000 80ff 0000 0000"))
        nodes = [("input", []), ("transpose", ["n0"]), ("matmul", ["n0", "n1"]),
                 ("add", ["w0", "n2"]), ("softmax", ["n3"]), ("matmul", ["n4", "n0"])]
        self.ir = dict(version=1, dtype="bf16", constants={"w0": dict(shape=[2, 2], offset=0)},
                       nodes=[dict(op=op, args=args, shape=[2, 2]) for op, args in nodes])

    def test_target_report_is_bound_to_worker_graph_and_weights(self):
        identity = dict(graph_sha256="a"*64, weights_sha256="b"*64)
        record = dict(schema="graph-target-v1", worker_sha256=hashlib.sha256(b"cuda").hexdigest(),
                      capabilities=dict(identity, decode_graph=True))
        worker = self.root/"worker"
        worker.write_bytes(b"cuda")
        (self.root/"target.json").write_text(json.dumps(record))
        self.assertTrue(prefix.target_report(self.root, identity, worker)["decode_graph"])
        for key in identity:
            with self.assertRaises(ValueError):
                prefix.target_report(self.root, dict(identity, **{key: "c"*64}), worker)
        for bad in (None, "cuda", "x"*64):
            (self.root/"target.json").write_text(json.dumps(dict(record, worker_sha256=bad)))
            with self.assertRaises(ValueError):
                prefix.target_report(self.root, identity)
        (self.root/"target.json").write_text(json.dumps(record))
        worker.write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "worker changed"):
            prefix.target_report(self.root, identity, worker)

    def test_graph_only_analysis_rejects_mutation_and_device_offers(self):
        folder = self.root/"ir"
        folder.mkdir()
        weights = folder/"weights.bin"
        weights.write_bytes(self.weights.read_bytes())
        record = dict(schema="bf16-graph-v1", graph=self.ir, sources={},
                      graph_sha256=prefix.graph_digest(self.ir),
                      weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
        (folder/"graph.json").write_text(json.dumps(record))
        with patch("subprocess.run", side_effect=AssertionError):
            self.assertEqual(compile_plan(folder)["weights_sha256"], record["weights_sha256"])
        (folder/"mapping.json").write_text("{}")
        with self.assertRaises(ValueError):
            compile_plan(folder)
        (folder/"mapping.json").unlink()
        weights.write_bytes(bytes(8))
        with self.assertRaises(ValueError):
            compile_plan(folder)

    def imported(self, dest, expected, width=1, mutate=None):
        (dest / "deploy.json").write_text("{}")
        (dest / "package").mkdir()
        (dest / "package/weights.bin").write_bytes(self.weights.read_bytes())
        proof = dict(axes=expected["axes"], key_views={"n1": "n0"}, fallback=None, page_rows=16)
        states = {k: dict(group=i, recovery="replay") for i, k in enumerate(("n0", "n5"))}
        groups = []
        for k in states:
            rows, cols = self.ir["nodes"][int(k[1:])]["shape"]
            groups.append(dict(dtype="bf16", format=f"paged-rows-v1-16-{k}", kind="recurrent", layers=1,
                               bytes_per_token=0, bytes_per_seq=((rows+15)//16)*(32*cols+8)))
        target = dict(worker_options=dict(graph=dict(self.ir, prefix=proof)),
                      execution_plan=dict(states=states), state_spec=dict(groups=groups),
                      max_sessions=width, session_mib={"$device": 5})
        if mutate:
            mutate(target)
        mapping = dict(graph_sha256=prefix.graph_digest(target["worker_options"]["graph"]),
                       weights_sha256=expected["weights_sha256"])
        (dest / "mapping.json").write_text(json.dumps(mapping))
        (dest / "package/muxrt_model.json").write_text(json.dumps(dict(targets=dict(cuda=target))))

    def test_direct_and_window_history_reservations(self):
        graph = dict(nodes=[dict(shape=[17, 3]), dict(shape=[5, 17])])
        plan = dict(history=["n0", "n1"], axes=["rows", "keys"], contiguous_history=True,
                    history_windows={"n1": 4}, generation="greedy")
        names = ["n0", "n1", "sample"]
        states = {key: dict(group=i, recovery="replay") for i, key in enumerate(names)}
        groups = [dict(format=f"{layout}-rows-v1-16-{key}", dtype="i32" if key == "sample" else "bf16",
                       kind="recurrent", layers=1, bytes_per_token=0, bytes_per_seq=size)
                  for key, layout, size in zip(names, ["direct", "paged", "direct"], [102, 336, 68])]
        target = dict(execution_plan=dict(states=states), state_spec=dict(groups=groups))
        prefix.verify_history(target, graph, plan)
        with self.assertRaisesRegex(ValueError, "unexpected direct"):
            prefix.verify_history(target, graph, dict(plan, contiguous_history=False))
        groups[0]["bytes_per_seq"] += 1
        with self.assertRaisesRegex(ValueError, "reservation"):
            prefix.verify_history(target, graph, plan)
        groups[0].update(format="paged-rows-v1-16-n0", bytes_per_seq=208)
        with self.assertRaisesRegex(ValueError, "inconsistent direct"):
            prefix.verify_history(target, graph, plan)
        groups[2].update(format="paged-rows-v1-16-sample", bytes_per_seq=144)
        prefix.verify_history(target, graph, plan)
        groups[1].update(format="direct-rows-v1-16-n1", bytes_per_seq=170)
        with self.assertRaisesRegex(ValueError, "unexpected direct"):
            prefix.verify_history(target, graph, plan)

    def test_batched_dual_output_phase_verification(self):
        for kind in ("parallel_linear", "residual_rms"):
            dest = self.root / kind
            dest.mkdir()
            plan = dict(self.plan(), **{kind: {"n3": "n2"}})
            def configure(target):
                target["worker_options"]["graph"]["prefix"][kind] = plan[kind]
                phases = {phase: dict(nodes=[dict(id="n3", op=kind+".3")])
                          for phase in ("prefill", "decode")}
                target["execution_plan"]["tasks"] = dict(forward=dict(phases=phases))
            self.imported(dest, plan, 2, configure)
            target = json.loads((dest/"package/muxrt_model.json").read_text())["targets"]["cuda"]
            prefix.verify_target(target, plan, 2)
            phases = target["execution_plan"]["tasks"]["forward"]["phases"]
            for phase in phases.values():
                phase["nodes"].append(dict(id="n2", op="add.2"))
                with self.assertRaisesRegex(ValueError, kind):
                    prefix.verify_target(target, plan, 2)
                phase["nodes"].pop()

    def test_imported_policy_and_budget(self):
        expected = self.plan()
        dest = self.root / "candidate"
        def run(argv, check):
            path = Path(argv[4])
            path.mkdir()
            self.imported(path, expected, 2, mutate)
        with patch.object(prefix.subprocess, "run", side_effect=run):
            for mutate, reason in (
                    (lambda t: t["worker_options"]["graph"]["prefix"].pop("key_views"), "prefix policy"),
                    (lambda t: t["execution_plan"]["states"].pop("n0"), "state ownership"),
                    (lambda t: t["execution_plan"]["states"]["n5"].update(group=0), "page group"),
                    (lambda t: t["state_spec"]["groups"][0].update(dtype="i32"), "page layout"),
                    (lambda t: t["execution_plan"]["states"]["n0"].update(recovery="copy"), "page reservation"),
                    (lambda t: t["state_spec"]["groups"][0].update(bytes_per_seq=64), "page reservation"),
                    (lambda t: t["state_spec"]["groups"][1].update(layers=True), "page layout"),
                    (lambda t: t.update(max_sessions=1), "session reservation"),
                    (None, "10 MiB exceeds budget 9 MiB")):
                with self.assertRaisesRegex(ValueError, reason):
                    prefix.build_deployment(self.weights, self.root, dest, 2, max_session_mib=9)
                self.assertFalse(dest.exists())
            prefix.build_deployment(self.weights, self.root, dest, 2, max_session_mib=10)
            self.assertTrue(dest.exists())
            (dest / "package/weights.bin").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed weights"):
                prefix.verify_import(dest, expected, 2)

    def test_history_selection_and_reinspection(self):
        self.weights.write_bytes(bytes.fromhex("0000 80ff 80ff 0000"))
        original = self.plan()
        mib = 1 << 20

        def run(argv, check):
            proposal = json.loads(Path(argv[argv.index("--plan")+1]).read_bytes())
            dest = Path(argv[4])
            if "--inspect-plans" in argv:
                self.assertEqual(len(proposal), 2)
                reports = [simulate(item, dest, True) for item in proposal]
                dest.write_text(json.dumps(reports))
            elif "--inspect-plan" in argv:
                dest.write_text(json.dumps(simulate(proposal, dest, True)))
            else:
                simulate(proposal, dest, False)

        def simulate(proposal, dest, inspect):
            bounded = "history_windows" in proposal
            size = costs[int(bounded)] + (0 if inspect else drift)
            root = dest.parent/"probe" if inspect else dest
            def mutate(target):
                target["session_mib"]["$device"] = (size + mib - 1)//mib
                if bounded:
                    target["worker_options"]["graph"]["prefix"].update(
                        history_windows={"n0": 1}, score_windows={"n2": 1})
            root.mkdir(exist_ok=True)
            self.imported(root, original, mutate=mutate)
            mapping = json.loads((root/"mapping.json").read_bytes())
            mapping["workspace_bytes"] = size
            (root/"mapping.json").write_text(json.dumps(mapping))
            if inspect:
                manifest = json.loads((root/"package/muxrt_model.json").read_bytes())
                (root/"package").rename(root/("probe-"+str(bounded)))
                return dict(version=1, manifest=manifest, mapping=mapping)

        with patch.object(prefix.subprocess, "run", side_effect=run) as calls:
            drift = 0
            for index, (costs, winner) in enumerate([((mib+1, mib), "bounded"),
                                                      ((mib, mib), "full"), ((mib, mib+1), "full")]):
                dest = self.root/str(index)
                prefix.build_deployment(self.weights, self.root, dest, fit_history=True, max_session_mib=1)
                self.assertEqual(calls.call_count, 2*(index+1))
                self.assertIn("--inspect-plans", calls.call_args_list[-2].args[0])
                decision = json.loads((dest/"history-choice.json").read_bytes())
                self.assertEqual(decision["selected"], winner)
                self.assertEqual(decision["workspace_bytes"], dict(zip(("full", "bounded"), costs)))
            def search(req, rows):
                if not rows:
                    return next(prefix.history_candidates(req.plan))
                if len(rows) == 1 and rows[0].workspace_bytes > mib:
                    return "bounded", req.plan
            costs = (mib+1, mib)
            dest = self.root/"adaptive"
            prefix.build_deployment(self.weights, self.root, dest, searches=[search],
                                    ring_history=True, compact_scores=True, max_session_mib=1)
            self.assertEqual(json.loads((dest/"plan-choice.json").read_bytes())["selected"], "bounded")
            dest = self.root/"invalid"
            drift = 1
            with self.assertRaisesRegex(ValueError, "workspace changed"):
                prefix.build_deployment(self.weights, self.root, dest, fit_history=True)
            self.assertFalse(dest.exists())
            costs = (mib+1, mib+2)
            with self.assertRaisesRegex(ValueError, "exceeds budget"):
                prefix.build_deployment(self.weights, self.root, dest, fit_history=True, max_session_mib=1)
            self.assertFalse(dest.exists())

    def test_failed_external_proposal_cannot_publish(self):
        self.plan()
        dest = self.root/"rejected"

        def wrong_source(request):
            yield "alternate", dict(request.plan, weights_sha256="f"*64)

        with patch.object(prefix.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "identity"):
                prefix.build_deployment(self.weights, self.root, dest, providers=[wrong_source])
            with self.assertRaisesRegex(ValueError, "requires"):
                prefix.build_deployment(self.weights, self.root, dest, selector=lambda _: "missing")
            run.assert_not_called()
        self.assertFalse(dest.exists())

    def test_history_no_bounds_and_conflicts(self):
        plan = self.plan(forced=True)
        self.assertEqual(list(prefix.history_candidates(plan)), [("full", plan)])
        with self.assertRaisesRegex(ValueError, "conflicts"):
            prefix.build_deployment(self.weights, self.root, self.root/"bad", fit_history=True, ring_history=True)

    def test_mapping_identity_without_pairing(self):
        plan = self.plan()
        path = self.root / "mapping.json"
        path.write_text(json.dumps({k: plan[k] for k in ("graph_sha256", "weights_sha256")}))
        self.assertEqual(compile_plan(self.root), plan)
        for mapping in ({}, {"sources": {}}, {"graph_sha256": plan["graph_sha256"]}, {"projection_layouts": {}},
                        dict(graph_sha256=plan["graph_sha256"], weights_sha256="stale")):
            path.write_text(json.dumps(mapping))
            with self.assertRaisesRegex(ValueError, "do not match"):
                compile_plan(self.root, force_replay=True)

    def test_wrong_final_mapping_prevents_publication(self):
        expected = self.plan()
        output = self.root / "candidate"

        def run(argv, check):
            dest = Path(argv[4])
            dest.mkdir()
            self.imported(dest, expected)
            # The base digest cannot stand in for the planned graph digest.
            (dest / "mapping.json").write_text(json.dumps(expected))

        with patch.object(prefix.subprocess, "run", side_effect=run):
            with self.assertRaisesRegex(ValueError, "inspection does not match"):
                prefix.build_deployment(self.weights, self.root, output)
        self.assertFalse(output.exists())

    def test_installed_importer(self):
        import shutil
        expected = self.plan()
        output = self.root / "deployment"

        def run(argv, check):
            self.assertTrue(check)
            self.assertEqual(argv[:3], [str(self.weights.with_name("axonmill-graph")), "--muxrt", str(self.weights)])
            dest = Path(argv[4])
            if len(argv) == 5:
                self.assertEqual(argv[3], str(self.weights))
                shutil.copytree(self.root / "package", dest / "package")
            else:
                self.assertEqual(Path(argv[3]), dest.parent / "base")
                self.assertEqual(argv[5::2], ["--plan", "--batch-size"])
                self.assertEqual(argv[-1], "1")
                self.assertEqual(json.loads(Path(argv[6]).read_text()), expected)
                dest.mkdir()
                self.imported(dest, expected)

        with patch.object(prefix.subprocess, "run", side_effect=run) as importer:
            prefix.build_deployment(self.weights, self.weights, output)
            with self.assertRaises(FileExistsError):
                prefix.build_deployment(self.weights, self.weights, output)
            self.assertEqual(importer.call_count, 2)
        self.assertEqual(json.loads((output / "prefix-plan.json").read_text()), expected)
        self.assertEqual(set(self.root.iterdir()), {self.root / "package", output})

    def test_existing_base_does_not_invoke_frontend(self):
        expected = self.plan()
        output = self.root / "candidate"

        def run(argv, check):
            self.assertEqual(Path(argv[3]), self.root)
            self.assertEqual(json.loads(Path(argv[6]).read_text()), expected)
            dest = Path(argv[4])
            dest.mkdir()
            self.imported(dest, expected)

        with patch.object(prefix.subprocess, "run", side_effect=run) as importer:
            prefix.build_deployment(self.weights, self.root, output)
            importer.assert_called_once()
        self.assertEqual(compile_plan(self.root), expected)

    def test_failed_final_import_leaves_no_output(self):
        import shutil
        self.plan()

        def run(argv, check):
            if "--plan" in argv:
                raise prefix.subprocess.CalledProcessError(1, argv)
            shutil.copytree(self.root / "package", Path(argv[4]) / "package")

        with patch.object(prefix.subprocess, "run", side_effect=run):
            with self.assertRaises(prefix.subprocess.CalledProcessError):
                prefix.build_deployment(self.weights, self.weights, self.root / "out")
        self.assertEqual(list(self.root.iterdir()), [self.root / "package"])

    def plan(self, forced=False, greedy=False):
        manifest = dict(abi=1, targets=dict(cuda=dict(worker_options=dict(graph=self.ir))))
        (self.root / "package/muxrt_model.json").write_text(json.dumps(manifest))
        return compile_plan(self.root, forced, greedy=greedy)

    def test_matrix_reservation_and_prompt_cut(self):
        matrix = dict(op="gated_delta", args=["n0"]*5, shape=[128, 16], width=8)
        graph = dict(nodes=[dict(op="input", shape=[128, 16]), matrix,
                            dict(op="relu", args=["n1"]), dict(op="linear", args=["n2", "w0"])])
        self.assertEqual(prefix.prompt_tail(graph["nodes"], set()), 2)
        plan = dict(history=[], prefill_rows=16, fallback=None)
        state = dict(group=0, recovery="replay")
        group = dict(kind="recurrent", layers=1, dtype="f32", bytes_per_seq=1536,
                     bytes_per_token=0, format="delta-v1-matrix1")
        target = dict(execution_plan=dict(states={"matrix1": state}), state_spec=dict(groups=[group]))
        prefix.verify_history(target, graph, plan)
        for key, value in (("bytes_per_seq", 512), ("dtype", "bf16"), ("bytes_per_token", 1)):
            with self.subTest(key=key), patch.dict(group, {key: value}):
                with self.assertRaisesRegex(ValueError, "matrix reservation"):
                    prefix.verify_history(target, graph, plan)
        with self.assertRaisesRegex(ValueError, "ownership"):
            prefix.verify_history(target, graph, dict(plan, fallback="forced replay"))

    def test_filter_retains_longest_reader_and_unbounded_kv(self):
        self.ir["constants"] = dict(w0=dict(shape=[2, 2], offset=0), w1=dict(shape=[5, 2], offset=8))
        self.weights.write_bytes(bytes(28))
        nodes = self.ir["nodes"] = [dict(op=op, args=args, shape=[193, 2]) for op, args in [
            ("input", []), ("causal_filter", ["n0", "w1"]), ("causal_filter", ["n0", "w0"]),
            ("add", ["n1", "n2"])]]
        self.plan()
        self.assertEqual(compile_plan(self.root, ring_history=True)["history_windows"], {"n0": 5})
        nodes.append(dict(op="causal_gqa", args=["n3", "n0", "n0"], shape=[193, 2], width=2))
        self.plan()
        self.assertNotIn("history_windows", compile_plan(self.root, ring_history=True))

    def test_residual_rms(self):
        self.weights.write_bytes(bytes(40))
        self.ir["constants"] = dict(w0=dict(shape=[4, 4], offset=0), w1=dict(shape=[1, 4], offset=32))
        nodes = self.ir["nodes"] = [dict(op=op, args=args, shape=[2, 4]) for op, args in [
            ("embedding", ["w0"]), ("relu", ["n0"]), ("add", ["n0", "n1"]),
            ("rms", ["n2", "w1"]), ("add", ["n3", "n2"])]]
        self.assertNotIn("residual_rms", self.plan(greedy=True))
        def pairs():
            return compile_plan(self.root, greedy=True, fuse_residual_rms=True).get("residual_rms")
        self.assertEqual(pairs(), {"n3": "n2"})
        with self.assertRaisesRegex(ValueError, "greedy fusion"):
            compile_plan(self.root, fuse_residual_rms=True)
        for index, field, value in ((3, "width", 4), (4, "op", "mul"), (4, "args", ["n3", "n0"])):
            original = nodes[index].copy()
            nodes[index][field] = value
            self.plan(greedy=True)
            self.assertIsNone(pairs())
            nodes[index] = original

    def test_private_rms_rotary(self):
        for width in (32, 64, 128):
            self.weights.write_bytes(bytes(10*width))
            self.ir["constants"] = {f"w{i}": dict(shape=[rows, width], offset=offset*width)
                                    for i, (rows, offset) in enumerate(((1, 0), (2, 2), (2, 6)))}
            nodes = self.ir["nodes"] = [
                dict(op="input", args=[], shape=[2, 2*width]),
                dict(op="rms", args=["n0", "w0"], width=width, eps=1e-6, shape=[2, 2*width]),
                dict(op="rotary", args=["n1", "w1", "w2"], shape=[2, 2*width])]
            self.assertNotIn("rms_rotary", self.plan())
            self.assertEqual(compile_plan(self.root, fuse_rms_rotary=True).get("rms_rotary"),
                             {"n2": "n1"} if width != 32 else None)
            self.assertNotIn("rms_rotary", compile_plan(self.root, True, fuse_rms_rotary=True))
            nodes.append(dict(op="add", args=["n1", "n2"], shape=[2, 2*width]))
            self.plan()
            self.assertNotIn("rms_rotary", compile_plan(self.root, fuse_rms_rotary=True))

    def test_streamed_weights_with_mask_after_chunk_boundary(self):
        data = bytes((1 << 20)+2)+self.weights.read_bytes()
        self.weights.write_bytes(data)
        self.ir["constants"] = {"w0": dict(shape=[174763, 3], offset=0),
                                "w1": dict(shape=[2, 2], offset=len(data)-8)}
        self.ir["nodes"][3]["args"][0] = "w1"
        with patch.object(Path, "read_bytes", side_effect=AssertionError("whole-file read")):
            result = self.plan()
        self.assertIsNone(result["fallback"])
        self.assertEqual(result["weights_sha256"], hashlib.sha256(data).hexdigest())

    def test_single_pass_with_reversed_masks_and_trailing_weights(self):
        # Read order differs from graph order. Both masks fail on row zero.
        # Their unread tails and the final unrelated weight still count.
        import io
        data = bytes.fromhex("0000 0000 803f 0000 80ff 80ff 0000 0000 803f")
        self.weights.write_bytes(data)
        self.ir["constants"].update(w1=dict(shape=[2, 2], offset=8), w2=dict(shape=[1, 1], offset=16))
        self.ir["nodes"][3]["args"][0] = "w1"
        self.ir["nodes"].extend([dict(op="add", args=["n2", "w0"], shape=[2, 2]),
                                 dict(op="softmax", args=["n6"], shape=[2, 2]),
                                 dict(op="matmul", args=["n7", "n0"], shape=[2, 2])])
        self.plan()

        class Sequential(io.BytesIO):
            def seek(self, *args):
                raise AssertionError("re-reading weight bytes")

        original = Path.open
        with original(self.weights, "rb") as source:
            stream = Sequential(data)
            stream.fileno = source.fileno
            def open_file(path, *args, **kwargs):
                return stream if path == self.weights else original(path, *args, **kwargs)
            with patch.object(Path, "open", open_file):
                result = compile_plan(self.root)
        self.assertEqual(result["weights_sha256"], hashlib.sha256(data).hexdigest())
        self.assertTrue(result["fallback"].startswith("n3:"))

    def test_late_visible_or_invalid_value_in_blocked_prefix(self):
        n = 33
        self.ir["constants"]["w0"]["shape"] = [n, n]
        for node in self.ir["nodes"]:
            node["shape"] = [n, n]
        data = bytearray(bytes.fromhex("80ff")*(n*n))
        for i in range(n):
            start = 2*i*(n+1)
            data[start:start+2] = bytes(2)
        self.weights.write_bytes(data)
        self.plan()
        start = 2*((n-1)*n+1)
        data[start:start+2] = bytes(2)
        self.weights.write_bytes(data)
        self.assertEqual(compile_plan(self.root, window_history=True)["history_windows"], {"n0": 32})
        data[start:start+2] = bytes.fromhex("807f")
        self.weights.write_bytes(data)
        self.assertTrue(self.plan()["fallback"])

    def test_weights_cannot_grow_during_analysis(self):
        analyze = prefix.analyze
        def change(graph, forced):
            with self.weights.open("ab") as stream:
                stream.write(b"xx")
            return analyze(graph, forced)
        with patch.object(prefix, "analyze", side_effect=change):
            with self.assertRaisesRegex(ValueError, "changed during"):
                self.plan()

    def test_causal_and_forced_replay(self):
        plan = self.plan()
        self.assertEqual(plan["history"], ["n0", "n5"])
        self.assertEqual(plan["key_views"], {"n1": "n0"})
        self.assertIsNone(plan["fallback"])
        forced = self.plan(True)
        self.assertEqual(forced["history"], [])
        self.assertNotIn("key_views", forced)
        self.assertEqual(plan["graph_sha256"], forced["graph_sha256"])

    def test_sparse_causal_rows_and_invalid_masks(self):
        # The second row can attend only itself, only the past, or both.
        for row in ("80ff 0000", "803f 80ff", "803f 0000"):
            self.weights.write_bytes(bytes.fromhex("0000 80ff "+row))
            result = self.plan()
            self.assertIsNone(result["fallback"])
            self.assertEqual(result["history"], ["n0", "n5"])
        for row in ("80ff 80ff", "807f 0000", "c07f 0000", "0000 ffff"):
            self.weights.write_bytes(bytes.fromhex("0000 80ff "+row))
            result = self.plan()
            self.assertTrue(result["fallback"])
            self.assertEqual(result["history"], [])
            self.assertNotIn("key_views", result)

    def test_mask_cache_is_local_to_one_analysis_and_weight(self):
        self.ir["nodes"].extend(self.ir["nodes"][3:4])
        self.ir["nodes"].extend([dict(op="softmax", args=["n6"], shape=[2, 2]),
                                 dict(op="matmul", args=["n7", "n0"], shape=[2, 2])])
        with patch.object(prefix, "causal_bias", wraps=prefix.causal_bias) as verify:
            self.assertIsNone(self.plan()["fallback"])
            self.assertEqual(verify.call_count, 1)
            self.weights.write_bytes(self.weights.read_bytes()+bytes(8))
            self.ir["constants"]["w1"] = dict(shape=[2, 2], offset=8)
            self.ir["nodes"][6] = dict(op="add", args=["n2", "w1"], shape=[2, 2])
            self.assertTrue(self.plan()["fallback"])
            self.assertEqual(verify.call_count, 3)

    def test_weight_change_invalidates_proof(self):
        before = self.plan()
        self.weights.write_bytes(bytes(8))
        after = self.plan()
        self.assertNotEqual(before["weights_sha256"], after["weights_sha256"])
        self.assertTrue(after["fallback"])
        self.assertEqual(after["history"], [])

    def test_invalid_input(self):
        self.weights.write_bytes(bytes(6))
        with self.assertRaisesRegex(ValueError, "extent"):
            self.plan()
        self.ir["prefix"] = {}
        with self.assertRaisesRegex(ValueError, "unoptimized"):
            self.plan()

    def test_missing_rule(self):
        self.ir["nodes"][-1]["op"] = "unsupported"
        with self.assertRaisesRegex(ValueError, "n5"):
            self.plan()

    def test_feedback_replaces_logit_history(self):
        with self.assertRaisesRegex(ValueError, "embedding"):
            self.plan(greedy=True)
        self.ir["nodes"][0].update(op="embedding", args=["w0"])
        result = self.plan(greedy=True)
        self.assertEqual(result["generation"], "greedy")
        self.assertEqual(result["prefill_rows"], 2)
        self.assertNotIn("prefill_rows", self.plan(True, True))
        self.assertEqual(compile_plan(self.root, greedy=True, prefill_rows=1)["prefill_rows"], 1)
        with self.assertRaisesRegex(ValueError, "prefill_rows"):
            compile_plan(self.root, greedy=True, prefill_rows=513)
        self.assertEqual(result["history"], ["n0"])
        self.assertEqual(self.plan(True, True)["history"], [])
        self.ir["nodes"][-1]["shape"] = [2, 3]
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            self.plan(greedy=True)

    def test_ring_bound_covers_partial_blocks_and_avoids_expansion(self):
        # A 17-row block may require two pages and leave one skipped
        # slot. Its predecessor may still hold 17+16 rows at turnover.
        self.assertEqual(prefix.ring_pages(513, 17, {"n0": 17, "n1": 513}), {"n0": 6})
        self.assertEqual(prefix.ring_pages(513, 128, {"n0": 17}), {"n0": 24})
        self.assertEqual(prefix.ring_pages(48, 16, {"n0": 17}), {})
        self.assertEqual(prefix.ring_pages(49, 16, {"n0": 17}), {"n0": 3})
        self.assertEqual(prefix.ring_pages(49, 1, {"n0": 1}), {"n0": 2})

    def test_imported_ring_budget_and_recovery(self):
        n = 49
        self.ir["constants"]["w0"]["shape"] = [n, n]
        for node in self.ir["nodes"]:
            node["shape"] = [n, n]
        self.weights.write_bytes(b"".join(bytes.fromhex("0000" if i == j else "80ff")
                                          for i in range(n) for j in range(n)))
        self.assertNotIn("history_pages", self.plan())
        plan = compile_plan(self.root, ring_history=True)
        self.assertEqual(plan["history_pages"], {"n0": 2})
        self.assertNotIn("history_pages", compile_plan(self.root, True, ring_history=True))

        for i, (slots, recovery) in enumerate(((2, "replay"), (3, "replay"), (2, "snapshot"))):
            def configure(target):
                proof = target["worker_options"]["graph"]["prefix"]
                proof.update(history_pages={"n0": 2}, history_windows={"n0": 1})
                target["execution_plan"]["states"]["n0"]["recovery"] = recovery
                target["state_spec"]["groups"][0]["bytes_per_seq"] = slots*16*n*2 + 4*8

            dest = self.root / str(i)
            dest.mkdir()
            self.imported(dest, plan, mutate=configure)
            if i == 0:
                prefix.verify_import(dest, plan, 1)
                forged = dict(plan, history_pages={"n0": 3})
                target = json.loads((dest/"package/muxrt_model.json").read_text())["targets"]["cuda"]
                target["worker_options"]["graph"]["prefix"]["history_pages"]["n0"] = 3
                target["state_spec"]["groups"][0]["bytes_per_seq"] += 16*n*2
                with self.assertRaisesRegex(ValueError, "invalid ring reservation"):
                    prefix.verify_target(target, forged, 1)
            else:
                with self.assertRaisesRegex(ValueError, "ring reservation or recovery"):
                    prefix.verify_import(dest, plan, 1)

    def test_retention_joins_key_value_and_unrestricted_consumers(self):
        self.weights.write_bytes(bytes.fromhex("0000 80ff 80ff 0000"))
        self.assertNotIn("history_windows", self.plan())
        self.assertEqual(compile_plan(self.root, window_history=True)["history_windows"], {"n0": 1})
        self.assertNotIn("history_windows", compile_plan(self.root, True, window_history=True))
        # Both query branches use the same keys but different values. Only
        # the first branch masks out the oldest token.
        self.ir["constants"]["w1"] = dict(shape=[2, 2], offset=8)
        self.weights.write_bytes(self.weights.read_bytes()+bytes.fromhex("0000 80ff 0000 0000"))
        nodes = self.ir["nodes"]
        nodes.extend(dict(op=op, args=args, shape=[2, 2]) for op, args in [
            ("add", ["n2", "w1"]), ("softmax", ["n6"]), ("relu", ["n0"]),
            ("matmul", ["n7", "n8"]), ("add", ["n5", "n9"])])
        self.plan()
        self.assertNotIn("history_windows", compile_plan(self.root, window_history=True))
        self.assertNotIn("score_windows", compile_plan(self.root, compact_scores=True))
        nodes[6]["args"][1] = "w0"
        self.plan()
        self.assertEqual(compile_plan(self.root, window_history=True)["history_windows"], {"n0": 1, "n8": 1})
        nodes.append(dict(op="causal_gqa", args=["n10", "n0", "n0"], width=2, shape=[2, 2]))
        self.plan()
        self.assertEqual(compile_plan(self.root, window_history=True)["history_windows"], {"n8": 1})

        self.assertNotIn("score_windows", self.plan())
        self.assertNotIn("score_windows", compile_plan(self.root, True, compact_scores=True))
        compact = compile_plan(self.root, compact_scores=True)
        self.assertEqual(compact["score_windows"], {"n2": 1})
        self.assertNotIn("history_windows", compact)
        combined = compile_plan(self.root, compact_scores=True, window_history=True)
        self.assertEqual(combined["score_windows"], {"n2": 1})
        self.assertEqual(combined["history_windows"], {"n8": 1})

    def test_unrelated_equal_sized_values_keep_distinct_pages(self):
        self.ir["nodes"].insert(1, dict(op="relu", args=["n0"], shape=[2, 2]))
        for i, args in enumerate([["n1"], ["n0", "n2"], ["w0", "n3"], ["n4"], ["n5", "n0"]], 2):
            self.ir["nodes"][i]["args"] = args
        result = self.plan()
        self.assertEqual(result["key_views"], {"n2": "n1"})
        self.assertEqual(result["history"], ["n0", "n1", "n6"])

    def test_causal_grouped_query_tracks_both_producers(self):
        self.ir["nodes"] = [
            dict(op="input", args=[], shape=[2, 4]),
            dict(op="linear", args=["n0", "w0"], shape=[2, 2]),
            dict(op="silu", args=["n1"], shape=[2, 2]),
            dict(op="causal_gqa", args=["n0", "n1", "n2"], width=2, shape=[2, 4]),
        ]
        self.ir["constants"]["w0"]["shape"] = [2, 4]
        self.weights.write_bytes(bytes(16))
        eager = self.plan()
        self.assertEqual(eager["history"], ["n1", "n2", "n3"])
        self.ir["nodes"][-1]["op"] = "causal_sdpa"
        sdpa = self.plan()
        self.assertEqual(sdpa["history"], eager["history"])
        self.assertNotEqual(sdpa["graph_sha256"], eager["graph_sha256"])
        self.assertEqual(self.plan(True)["history"], [])

    def test_gate_requires_one_use_and_survives_operand_order(self):
        self.ir["nodes"] = [dict(op=op, args=args, shape=[2, 2]) for op, args in [
            ("input", []), ("silu", ["n0"]), ("relu", ["n0"]), ("mul", ["n2", "n1"])]]
        plan = self.plan()
        self.assertEqual(plan["silu_mul"], {"n3": "n1"})
        self.assertEqual(plan["history"], ["n3"])
        plain = compile_plan(self.root, fuse=False)
        self.assertNotIn("silu_mul", plain)
        self.assertEqual(plain["graph_sha256"], plan["graph_sha256"])
        self.ir["nodes"][-1]["args"].reverse()
        self.assertEqual(self.plan(True)["silu_mul"], {"n3": "n1"})
        self.ir["nodes"].append(dict(op="add", args=["n3", "n1"], shape=[2, 2]))
        self.assertNotIn("silu_mul", self.plan())

    def test_private_linear_gates(self):
        self.ir["constants"] = {f"w{i}": dict(shape=[16, 16], offset=512*i) for i in range(2)}
        self.weights.write_bytes(bytes(1024))
        self.ir["nodes"] = [dict(op=op, args=args, shape=[2, 16]) for op, args in [
            ("input", []), ("linear", ["n0", "w0"]), ("silu", ["n1"]),
            ("linear", ["n0", "w1"]), ("mul", ["n3", "n2"])]]
        self.assertNotIn("paired_gates", self.plan())
        mapping = self.root / "mapping.json"
        with self.assertWarnsRegex(UserWarning, "skipping projection pairing"):
            self.assertNotIn("paired_gates", compile_plan(self.root, pair_projections=True))

        def paired(available=("w0", "w1"), **kwargs):
            mapping.unlink(missing_ok=True)
            base = self.plan()
            weights = {key: dict(paired_gate=key in available) for key in self.ir["constants"]}
            mapping.write_text(json.dumps(dict(graph_sha256=base["graph_sha256"],
                weights_sha256=base["weights_sha256"], projection_layouts=dict(version=1, weights=weights))))
            return compile_plan(self.root, pair_projections=True, **kwargs)

        self.assertNotIn("paired_gates", paired(("w1",)))
        offer = json.loads(mapping.read_text())
        for field in ("graph_sha256", "weights_sha256"):
            mapping.write_text(json.dumps({**offer, field: "stale"}))
            with self.assertRaisesRegex(ValueError, "do not match"):
                compile_plan(self.root, pair_projections=True)
        offer["projection_layouts"]["weights"]["w0"]["paired_gate"] = 1
        mapping.write_text(json.dumps(offer))
        with self.assertRaisesRegex(ValueError, "invalid projection capability"):
            compile_plan(self.root, pair_projections=True)
        self.assertEqual(paired()["paired_gates"], ["n4"])
        self.assertNotIn("paired_gates", paired(force_replay=True))
        self.assertNotIn("paired_gates", paired(fuse=False))
        nodes = self.ir["nodes"]
        nodes[0].update(op="embedding", args=["w0"])
        self.assertEqual(paired()["paired_gates"], ["n4"])
        nodes[0].update(op="input", args=[])
        nodes[-1]["args"].reverse()
        self.assertEqual(paired()["paired_gates"], ["n4"])
        nodes.append(dict(op="add", args=["n4", "n1"], shape=[2, 16]))
        self.assertNotIn("paired_gates", paired())

    def test_terminal_projection_branches(self):
        nodes = [("embedding", ["w0"]), ("linear", ["n0", "w0"]), ("silu", ["n1"]),
                 ("linear", ["n0", "w0"]), ("mul", ["n3", "n2"]), ("linear", ["n4", "w0"]),
                 ("add", ["n5", "n0"]), ("linear", ["n6", "w0"])]
        self.ir["nodes"] = [dict(op=op, args=args, shape=[2, 2]) for op, args in nodes]
        self.assertEqual(self.plan(greedy=True)["last_rows"], ["n6"])
        for fuse in (True, False):
            plan = compile_plan(self.root, greedy=True, fuse=fuse, terminal_projections=True)
            self.assertEqual(plan["last_rows"], [f"n{i}" for i in range(1, 7)])
            self.assertEqual("silu_mul" in plan, fuse)
        self.ir["nodes"][4]["args"] = ["n3", "w0"]
        self.plan(greedy=True)
        self.assertEqual(compile_plan(self.root, greedy=True, terminal_projections=True)["last_rows"],
                         ["n5", "n6"])
        self.ir["nodes"][4]["args"] = ["n3", "n0"]
        self.plan(greedy=True)
        self.assertEqual(compile_plan(self.root, greedy=True, terminal_projections=True)["last_rows"],
                         ["n3", "n4", "n5", "n6"])

    def test_terminal_rows(self):
        self.ir["constants"]["w1"] = dict(shape=[1, 2], offset=8)
        self.weights.write_bytes(self.weights.read_bytes()+bytes(4))
        nodes = [("embedding", ["w0"]), ("add", ["n0", "w0"]), ("add", ["n0", "n1"]),
                 ("rms", ["n2", "w1"]), ("linear", ["n3", "w0"])]
        self.ir["nodes"] = [dict(op=op, args=args, shape=[2, 2]) for op, args in nodes]
        self.assertEqual(self.plan(greedy=True)["last_rows"], ["n2", "n3"])
        self.assertNotIn("last_rows", compile_plan(self.root, greedy=True, all_logits=True))
        self.assertNotIn("last_rows", compile_plan(self.root, greedy=True, prefill_rows=1))
        self.assertNotIn("last_rows", self.plan(True, True))
        self.assertNotIn("last_rows", self.plan())
        self.ir["nodes"][3]["args"][0] = "n1"
        self.assertEqual(self.plan(greedy=True)["last_rows"], ["n3"])

    def test_prompt_tail_starts_after_all_state_dependencies(self):
        nodes = [dict(op=op) for op in ("embedding", "linear", "linear", "causal_gqa", "add", "linear")]
        self.assertEqual(prefix.prompt_tail(nodes, {"n2", "n1"}), 3)
        self.assertEqual(prefix.prompt_tail(nodes, set()), 1)
        nodes[3]["op"] = "native"
        self.assertEqual(prefix.prompt_tail(nodes, {"n2"}), 4)
        self.assertIsNone(prefix.prompt_tail(nodes, {"n4"}))

    def test_prompt_block_ceiling_and_terminal_projection(self):
        self.ir["nodes"] = [dict(op="embedding", args=["w0"], shape=[528, 2]),
                            dict(op="linear", args=["n0", "w0"], shape=[528, 2])]
        result = self.plan(greedy=True)
        self.assertEqual(compile_plan(self.root, greedy=True, coalesce_rows=64),
                         dict(result, contiguous_history=True, coalesce_rows=64))
        for opts in (dict(coalesce_rows=1), dict(coalesce_rows=129), dict(coalesce_rows=True),
                     dict(coalesce_rows=16, force_replay=True)):
            with self.assertRaisesRegex(ValueError, "coalescing"):
                compile_plan(self.root, greedy=True, **opts)
        self.assertEqual(result["prefill_rows"], 128)
        self.assertEqual(result["last_logits"], "n1")
        self.assertEqual(compile_plan(self.root, greedy=True, skip_prompt_logits=True),
                         dict(result, skip_prompt_logits=True))
        for opts in (dict(all_logits=True), dict(prefill_rows=1), dict(force_replay=True)):
            with self.assertRaisesRegex(ValueError, "requires terminal narrowing"):
                compile_plan(self.root, greedy=True, skip_prompt_logits=True, **opts)
        self.assertEqual(compile_plan(self.root, greedy=True, prefill_rows=512)["prefill_rows"], 512)
        self.assertNotIn("last_logits", compile_plan(self.root, greedy=True, all_logits=True))
        self.assertNotIn("last_logits", self.plan(True, True))

    def test_bounded_diagnostic_logits(self):
        self.ir["nodes"] = [dict(op="embedding", args=["w0"], shape=[528, 2]),
                            dict(op="linear", args=["n0", "w0"], shape=[528, 2])]
        original = self.plan(greedy=True)
        self.assertNotIn("diagnostic_rows", original)
        for budget, rows in ((4, 1), (71, 17), (1024, 128)):
            plan = compile_plan(self.root, greedy=True, diagnostic_logits_bytes=budget)
            self.assertEqual(plan, dict(original, diagnostic_rows=rows))
        for budget in (0, 3, 16.0, True):
            with self.assertRaisesRegex(ValueError, "one row"):
                compile_plan(self.root, greedy=True, diagnostic_logits_bytes=budget)
        for opts in (dict(all_logits=True), dict(force_replay=True), dict(prefill_rows=1)):
            with self.assertRaisesRegex(ValueError, "terminal narrowing"):
                compile_plan(self.root, greedy=True, diagnostic_logits_bytes=16, **opts)
