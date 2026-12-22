import errno
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import unittest

from axonmill.compilers import compete_plans, prefix, strategies
from axonmill.compilers.compete_plans import contiguous_history, explore, share_verified_weights


class CalibrationTests(unittest.TestCase):
    def test_event_trials_deduplicate_and_filter_worker_keys(self):
        key = '["packed",1,512,768,true]'
        first = dict(rows=1, selection="restored", candidate=1, medians_ms=[1, .90],
                     dispatch_key=key, multiprocessors=36)
        other = dict(first, dispatch_key='["packed",1,512,768,false]', medians_ms=[1, .96])

        def observe(*ops):
            return compete_plans.event_proposals([dict(resources=dict(operators=ops))])

        result = observe({}, first, other, first, dict(rows=512, selection="miss"))
        self.assertEqual(result["choices"], {key: 1})
        self.assertEqual(len(result["observed"]), 2)
        self.assertIsNone(observe(first, dict(other, selection="miss")))
        self.assertEqual(observe(other)["choices"], {})
        self.assertEqual(observe({})["choices"], {})
        for invalid in (dict(candidate=2), dict(candidate=True), dict(medians_ms=[1, float("nan")]),
                        dict(selection="fixed"), dict(multiprocessors=99), dict(medians_ms=[1, .8]),
                        dict(dispatch_key='["packed",2,512,768,true]')):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                observe(first, dict(first, **invalid))

    def test_joint_schedule_preserves_conservative_and_untuned_controls(self):
        weak, strong, tied = [json.dumps(["packed", 1, 1024, n, False]) for n in (128, 256, 512)]
        observations = [dict(rows=1, selection="restored", candidate=i, medians_ms=times,
                             dispatch_key=key, multiprocessors=36)
                        for key, i, times in [(weak, 0, [1, .98, .97]), (strong, 1, [1, .9]),
                                              (tied, 0, [1, 1])]]
        events = compete_plans.event_proposals([dict(resources=dict(operators=observations))])
        choices = compete_plans.joint_choices(events)
        self.assertEqual(events["choices"], {strong: 1})
        self.assertEqual(choices, {strong: 1, weak: 2})
        plans = {"native": dict(decode_graph=True), "reserved": dict(decode_graph=True, reserved_session=True)}
        costs = dict(native=10, reserved=10)
        with patch.object(compete_plans, "inspected_cost", return_value=10):
            for name, selected in (("calibrated", events["choices"]), ("joint", choices)):
                policy = dict(multiprocessors=36, version=1, choices=selected)
                compete_plans.inspect_dispatch(plans, "native", policy, costs, list, {}, label=name)
                self.assertEqual(plans[name]["linear_dispatch"], policy)
                self.assertEqual(plans[name + "_reserved"]["linear_dispatch"], policy)
        self.assertEqual(len(plans), 6)
        self.assertNotIn("linear_dispatch", plans["native"])
        self.assertNotIn("linear_dispatch", plans["reserved"])

    def test_event_probe_rejects_changed_output(self):
        from axonmill.compilers import graph_profile
        replies = [json.dumps(dict(ok=dict(token_ids=[i]), trace=[])) for i in (1, 2)]
        with patch.object(graph_profile.subprocess, "check_output", side_effect=replies):
            with self.assertRaisesRegex(ValueError, "changed generation"):
                graph_profile.calibrate([], {}, {}, observe=compete_plans.event_proposals)

    def test_profile_only_shortest_native_schedule(self):
        def report(n):
            phases = dict(decode=dict(nodes=[{}]*n))
            target = dict(execution_plan=dict(tasks=dict(forward=dict(phases=phases))))
            return dict(manifest=dict(targets=dict(cuda=target)))
        seed = dict(prefill_rows=128)
        plans = dict(original=seed, combined=seed, blocked=dict(prefill_rows=64),
                     direct=dict(seed, contiguous_history=True), delegated=dict(seed, linear_providers={"w": "cublas"}))
        rows = list(map(report, [8, 5, 5, 5, 4]))
        self.assertEqual(compete_plans.calibration_parent(plans, rows), "direct")

    def test_overlapping_trace_is_discarded_and_other_errors_propagate(self):
        from axonmill.compilers import graph_profile
        overlap = graph_profile.OverlappingKernels("overlap")
        with patch.object(graph_profile, "collect", side_effect=[overlap, dict(ok=True)]):
            self.assertEqual(compete_plans.collect_calibration([]), dict(ok=True, attempts=2))
        with patch.object(graph_profile, "collect", side_effect=overlap) as collect:
            result = compete_plans.collect_calibration([])
            self.assertFalse(result["qualification"]["accepted"])
            self.assertEqual(collect.call_count, 2)
        with patch.object(graph_profile, "collect", side_effect=ValueError("wrong tokens")):
            with self.assertRaisesRegex(ValueError, "wrong tokens"):
                compete_plans.collect_calibration([])

    def test_prompts_cover_multiple_lengths_and_fit_graph(self):
        for capacity, vocab, lengths in [(19, 2, [1, 2, 3]), (528, 512, [16, 128, 512]), (640, 512, [16, 128, 512])]:
            graph = dict(nodes=[dict(shape=[capacity, vocab])])
            panels = compete_plans.calibration_panels(graph)
            self.assertEqual(panels, compete_plans.calibration_panels(graph))
            seen = set()
            for key in ("screen", "holdout"):
                prompts = [tuple(row["token_ids"]) for row in panels[key]]
                self.assertEqual(list(map(len, prompts)), lengths)
                for ids in prompts:
                    self.assertTrue(all(0 <= token < vocab for token in ids))
                    self.assertLessEqual(len(ids) + 16, capacity)
                    self.assertNotIn(ids, seen)
                    seen.add(ids)

    def test_terminal_query_stops_at_the_attention_and_keeps_both_histories(self):
        def node(op, *args):
            return dict(op=op, args=list(args), shape=[64, 512])
        graph = SimpleNamespace(constants={"w": {}}, shapes={"w": [512, 512]}, nodes=[
            node("embedding"), node("linear", "n0", "w"), node("linear", "n0", "w"),
            node("linear", "n0", "w"), node("causal_gqa", "n3", "n1", "n2"),
            node("add", "n0", "n4"), node("linear", "n5", "w")])
        seed = dict(last_logits="n6", last_rows=["n5"])
        def trial(history, enabled=True):
            proof = prefix.Prefix(["rows"]*7, history, None, {}, {})
            return compete_plans.terminal_variant(graph, proof, seed, set(), terminal_query=enabled)
        history = {"n1", "n2"}
        self.assertIsNone(trial(history, False))
        self.assertEqual(trial(history), dict(seed, last_rows=["n4", "n5"]))
        self.assertIsNone(trial(history | {"n4"}))
        self.assertIsNone(trial({"n1"}))
        graph.nodes[5]["args"] = ["n0", "n3"]
        self.assertIsNone(trial(history))
        with self.assertRaisesRegex(ValueError, "mapping digests"):
            prefix.verify_mapping({"terminal_query": True}, "graph", "weights", base=True)

    def test_terminal_query_dag_preserves_shared_history_and_barriers(self):
        def node(op, *args):
            return dict(op=op, args=list(args), shape=[64, 64])
        graph = SimpleNamespace(constants={"w": {}}, nodes=[
            node("embedding", "w"), node("linear", "n0", "w"), node("linear", "n0", "w"),
            node("causal_gqa", "n0", "n1", "n2"), node("linear", "n0", "w"),
            node("causal_sdpa", "n4", "n1", "n2"), node("add", "n3", "n5"),
            node("causal_gqa", "n6", "n1", "n2"), node("linear", "n7", "w")])
        proof = prefix.Prefix(["rows"]*9, {"n1", "n2"}, None, {}, {})
        def suffix():
            return prefix.terminal_rows(graph, proof, True, terminal_query=True, query_dag=True)
        self.assertEqual(suffix(), ["n3", "n4", "n5", "n6", "n7"])
        graph.nodes[5]["args"][2] = "n3"
        proof.history.add("n3")
        self.assertEqual(suffix(), ["n4", "n5", "n6", "n7"])
        graph.nodes[4]["op"] = "native"
        self.assertEqual(suffix(), ["n5", "n6", "n7"])
        proof.history.remove("n3")
        self.assertEqual(suffix(), ["n6", "n7"])
        graph.nodes[7]["args"][1] = "n6"
        self.assertEqual(suffix(), [])

    def test_prefill_choices_compose_with_checked_decoder_replay(self):
        def node(op, *args):
            return dict(op=op, args=list(args), shape=[640, 512])

        graph = dict(constants={"w": {"shape": [512, 512]}}, nodes=[
            node("embedding", "w"), node("linear", "n0", "w"), node("linear", "n0", "w"),
            node("linear", "n0", "w"), node("causal_gqa", "n3", "n1", "n2"),
            node("linear", "n4", "w"), node("add", "n0", "n5"), node("linear", "n6", "w")])
        ids = dict(graph_sha256=prefix.graph_digest(graph), weights_sha256="a"*64)
        seed = dict(ids, axes=["rows"]*8, history=["n1", "n2"], generation="greedy",
                    fallback=None, prefill_rows=512, last_logits="n7", last_rows=["n6"])
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base/"package").mkdir()
            manifest = dict(targets=dict(cuda=dict(worker_options=dict(graph=graph))))
            (base/"package/muxrt_model.json").write_text(json.dumps(manifest))
            request = strategies.Request(base, seed, 1, 128)

            def proposals(supported=True, allow=True, timed="auto", dag=False):
                mapping = dict(ids, projection_layouts=dict(version=1, weights={}), terminal_query=True,
                               decode_graph=True, unpaired_decode_graph=supported, terminal_query_dag=dag)
                (base/"mapping.json").write_text(json.dumps(mapping))
                return dict(compete_plans.cross_node(request, timed_prompt=timed, allow_replay=allow))

            controls = proposals(allow=False)
            self.assertEqual(controls, proposals(supported=False))
            choices = proposals()
            for name in ("combined", "terminal", "terminal_query", "blocked"):
                self.assertEqual(choices[name], controls[name])
                self.assertEqual(choices[name+"_graph"], dict(controls[name], contiguous_history=True,
                                                             decode_graph=True))
            self.assertEqual(choices["blocked_graph"]["prefill_rows"], 256)
            self.assertEqual(choices["terminal_query_graph"]["last_rows"][0], "n4")
            self.assertNotIn("terminal_query_dag", choices)
            self.assertEqual(proposals(dag=1), choices)
            enhanced = proposals(dag=True)
            self.assertEqual(enhanced["terminal_query"], choices["terminal_query"])
            self.assertEqual(enhanced["terminal_query_dag"]["last_rows"], ["n3", "n4", "n5", "n6"])
            self.assertEqual(enhanced["terminal_query_dag_graph"]["last_rows"][0], "n3")
            self.assertEqual(set(proposals(timed=None)), {"paired", "combined", "combined_graph"})
            self.assertNotIn("decode_graph", seed)

    def test_terminal_variant_rebuilds_fusions_and_keeps_history(self):
        def node(op, *args):
            return dict(op=op, args=list(args), shape=[640, 512])

        graph = SimpleNamespace(constants={"w": {}, "scale": {}}, shapes={"w": [512, 512]}, nodes=[
            node("embedding"), node("linear", "n0", "w"), node("add", "n0", "n1"),
            node("rms", "n2", "scale"), node("linear", "n3", "w"),
            node("add", "n2", "n4"), node("rms", "n5", "scale"), node("linear", "n6", "w")])
        proof = prefix.Prefix(["rows"]*8, {"n1"}, None, {}, {})
        seed = dict(last_logits="n7", last_rows=["n5", "n6"], residual_rms={"n3": "n2"})
        trial = compete_plans.terminal_variant(graph, proof, seed, set())
        self.assertEqual(trial, dict(last_logits="n7", last_rows=["n2", "n3", "n4", "n5", "n6"]))
        self.assertIn("residual_rms", seed)
        self.assertIsNone(compete_plans.terminal_variant(graph, proof, trial, set()))
        self.assertIsNone(compete_plans.terminal_variant(graph, proof, {}, set()))
        graph.nodes[3]["op"] = "native"
        self.assertEqual(compete_plans.terminal_variant(graph, proof, seed, set())["last_rows"],
                         ["n4", "n5", "n6"])
        proof = prefix.Prefix(proof.axes, proof.history, "replay", {}, {})
        self.assertIsNone(compete_plans.terminal_variant(graph, proof, seed, set()))

    def test_blocked_prefill_preserves_the_history_and_external_calls(self):
        nodes = [dict(op="embedding", shape=[640, 64]), dict(op="linear"),
                 dict(op="native"), dict(op="rms"), dict(op="linear")]
        plan = dict(history=["n1"], last_logits="n4", prefill_rows=512,
                    diagnostic_rows=400, parallel_linear={"n1": "n2"})
        trial = compete_plans.blocked_prefill(plan, nodes, 512)
        self.assertEqual(trial, dict(plan, prefill_rows=256, diagnostic_rows=256,
                                     skip_prompt_logits=True, prompt_tail=3))
        self.assertNotIn("skip_prompt_logits", plan)
        self.assertEqual(plan["prefill_rows"], 512)
        # A later state writer leaves only the final projection to omit.
        trial = compete_plans.blocked_prefill(dict(plan, history=["n3"]), nodes, 111)
        self.assertEqual(trial["prefill_rows"], 48)
        self.assertNotIn("prompt_tail", trial)

    def test_blocked_prefill_requires_a_measurable_and_legal_split(self):
        nodes = [dict(op="embedding", shape=[640, 64]), dict(op="linear")]
        seed = dict(prefill_rows=512, history=[])
        plan = dict(seed, last_logits="n1")
        for item, longest in [(seed, 512), (plan, 31), (dict(plan, coalesce_rows=384), 512),
                              (dict(plan, history_windows={"n0": 8}), 512)]:
            self.assertIsNone(compete_plans.blocked_prefill(item, nodes, longest))

    def test_invalid_graph_limits(self):
        for shape in ([18, 10], [20, 1]):
            with self.assertRaisesRegex(ValueError, "automatic calibration"):
                compete_plans.calibration_panels(dict(nodes=[dict(shape=shape)]))


class StagedWeights(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        self.pool = {}

    def stage(self, name, data):
        folder = self.work/name
        path = folder/"package/weights.bin"
        path.parent.mkdir(parents=True)
        path.write_bytes(data)
        share_verified_weights(self.pool, folder, hashlib.sha256(data).hexdigest())
        return path

    def test_weight_reads_are_scoped_to_one_pass_and_one_inode(self):
        first = self.stage("first", b"abc")
        other = self.stage("other", b"abc")
        copy = self.work/"copy"
        copy.write_bytes(b"abc")
        with patch("hashlib.file_digest", wraps=hashlib.file_digest) as read:
            inspect = compete_plans.WeightDigests()
            self.assertEqual(inspect(first), inspect(other))
            self.assertEqual(read.call_count, 1)
            self.assertEqual(inspect(copy), inspect(first))
            self.assertEqual(read.call_count, 2)
            self.assertEqual(compete_plans.WeightDigests()(other), inspect(first))
            self.assertEqual(read.call_count, 3)
            other.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed during verification"):
                inspect(first)

    def test_shared_trials_must_be_private_to_the_group(self):
        digest = hashlib.sha256(b"abc").hexdigest()
        entries = [(self.work/name, digest) for name in ("a", "b")]
        a, b = [folder/"package/weights.bin" for folder, _ in entries]
        for path in (a, b):
            path.parent.mkdir(parents=True)
        a.write_bytes(b"abc")
        b.hardlink_to(a)
        external = self.work/"external"
        external.hardlink_to(a)
        with self.assertRaisesRegex(ValueError, "private"):
            compete_plans.share_group(self.pool, entries)
        self.assertFalse(self.pool)
        external.unlink()
        compete_plans.share_group(self.pool, entries)
        self.assertEqual(self.pool[digest], a)
        self.assertTrue(b.samefile(a))

    def test_identical_candidates_share_until_cleanup(self):
        control = self.stage("control", b"abc")
        other = self.stage("other", b"abd")
        winner = self.stage("winner", b"abc")
        self.assertTrue(winner.samefile(control))
        self.assertFalse(winner.samefile(other))
        control.unlink()
        self.assertEqual(winner.stat().st_nlink, 1)
        self.assertEqual(winner.read_bytes(), b"abc")

    def test_link_limit_preserves_copy_and_io_errors_abort(self):
        first = self.stage("first", b"x")
        with patch("os.link", side_effect=OSError(errno.EMLINK, "limit")):
            second = self.stage("second", b"x")
        self.assertFalse(second.samefile(first))
        self.assertEqual(second.read_bytes(), b"x")
        with patch("os.link", side_effect=OSError(errno.EIO, "IO")):
            with self.assertRaises(OSError):
                self.stage("third", b"x")

    def test_corrupt_import_cannot_be_hidden_by_matching_plan_digest(self):
        proposal = {"weights_sha256": hashlib.sha256(b"abc").hexdigest()}
        plans = dict(original=proposal, alternative=proposal)

        def importer(command, **kwargs):
            self.assertIn("--stage-plans", command)
            for index in range(2):
                stage(command[4]/str(index))

        def stage(folder):
            (folder/"package").mkdir(parents=True)
            (folder/"mapping.json").write_text('{"workspace_bytes": 12}')
            data = b"abc" if folder.name == "0" else b"bad"
            (folder/"package/weights.bin").write_bytes(data)

        with patch.object(compete_plans.subprocess, "run", importer), patch.object(
                compete_plans, "verify_import", lambda f, p, *_, **kw: prefix.verify_weights(f, p, **kw)):
            with self.assertRaisesRegex(ValueError, "importer changed weights"):
                compete_plans.qualify("host", [self.work], [("alternative", proposal)], [],
                                      self.work, plans=plans, costs=dict.fromkeys(plans, 12),
                                      rejected={}, budget=16)

    def test_private_bases_released_before_peer_and_published_groups_independent(self):
        private, supplied = self.work/"private", self.work/"supplied"
        for folder in (private, supplied):
            (folder/"package").mkdir(parents=True)
            (folder/"package/weights.bin").write_bytes(b"abc")
        proposal = dict(weights_sha256=hashlib.sha256(b"abc").hexdigest())
        plans = dict(original=proposal, alternative=proposal)

        def importer(command, **kwargs):
            if command[3] == supplied:
                self.assertFalse((private/"package/weights.bin").exists())
            for index in range(2):
                stage = command[4]/str(index)
                (stage/"package").mkdir(parents=True)
                (stage/"package/weights.bin").write_bytes(b"abc")
                (stage/"mapping.json").write_text('{"workspace_bytes":12}')

        with patch.object(compete_plans.subprocess, "run", importer), patch.object(
                compete_plans, "verify_import", lambda f, p, *_, **kw: prefix.verify_weights(f, p, **kw)):
            groups, _ = compete_plans.qualify("host", [private, supplied], [("alternative", proposal)], [],
                self.work, plans=plans, costs=dict.fromkeys(plans, 12), rejected={}, budget=16,
                private_bases={private}, independent=True)
        a, b = [group["original"]/"package/weights.bin" for group in groups]
        self.assertFalse(a.samefile(b))
        self.assertTrue(a.samefile(groups[0]["alternative"]/"package/weights.bin"))
        self.assertEqual((supplied/"package/weights.bin").read_bytes(), b"abc")

    def test_external_aliases_cannot_seed_pool(self):
        source = self.work/"input"
        source.write_bytes(b"input")
        folder = self.work/"candidate"
        path = folder/"package/weights.bin"
        path.parent.mkdir(parents=True)
        for link in (path.symlink_to, path.hardlink_to):
            link(source)
            with self.assertRaisesRegex(ValueError, "private"):
                share_verified_weights(self.pool, folder, "digest")
            path.unlink()
        self.assertFalse(self.pool)


class MeasuredPlans(unittest.TestCase):
    def setUp(self):
        self.seed = dict(graph_sha256="a"*64, weights_sha256="b"*64, generation="greedy",
                         fallback=None, prefill_rows=64)
        self.request = strategies.Request(Path("."), self.seed, 1, 4)

    def test_linear_backends_keep_shared_and_fused_weights_consistent(self):
        def linear(weight):
            return dict(op="linear", args=["x", weight])
        graph = dict(nodes=[linear("gate"), dict(op="silu", args=["n0"]), linear("up"),
                            dict(op="mul", args=["n1", "n2"]), linear("gate"),
                            linear("q"), linear("k"), linear("body"), linear("head")])
        seed = dict(self.seed, graph_sha256=prefix.graph_digest(graph), parallel_linear={"n5": "n6"},
                    paired_gates=["n3"], silu_mul={"n3": "n1"}, last_logits="n8")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"package").mkdir()
            data = dict(targets=dict(cuda=dict(worker_options=dict(graph=graph))))
            (root/"package/muxrt_model.json").write_text(json.dumps(data))
            req = strategies.Request(root, seed, 1, 4)
            plans = dict(compete_plans.linear_backends(req))
            self.assertEqual(plans["cublas"]["linear_providers"], {"body": "cublas", "head": "cublas"})
            self.assertEqual(plans["cublas_body"]["linear_providers"], {"body": "cublas"})
            self.assertEqual(plans["cublas_terminal"]["linear_providers"], {"head": "cublas"})
            self.assertNotIn("linear_providers", seed)

    def test_replay_filters_unavailable_phase_combinations(self):
        graph = dict(nodes=[dict(op="linear", args=["x", "w"])], constants={"w": {}})
        seed = dict(self.seed, graph_sha256=prefix.graph_digest(graph), decode_graph=True)
        mapping = dict(graph_sha256=seed["graph_sha256"], weights_sha256=seed["weights_sha256"],
                       projection_layouts=dict(version=1, weights={"w": dict(paired_gate=True)}))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"package").mkdir()
            data = dict(targets=dict(cuda=dict(worker_options=dict(graph=graph))))
            (root/"package/muxrt_model.json").write_text(json.dumps(data))
            req = strategies.Request(root, seed, 1, 4)
            for mode in prefix.LINEAR_PROVIDERS:
                for capability in ({}, dict(decode_graph=True), dict(graph_prefill=True),
                                   dict(decode_graph=True, graph_prefill=True)):
                    (root/"mapping.json").write_text(json.dumps(dict(mapping, **capability)))
                    trials = dict(compete_plans.linear_backends(req, mode=mode))
                    if len(capability)==2 and mode in ("cublas-prefill-shared", "cublas-prefill-packed"):
                        self.assertTrue(trials[mode]["decode_graph"])
                        self.assertEqual(trials[mode]["linear_providers"]["w"], prefix.LINEAR_PROVIDERS[mode])
                    else:
                        self.assertFalse(trials)

    def test_prefill_budget_counts_every_private_copy_and_one_shared_buffer(self):
        # Width 512 makes each 1024 rows one MiB in BF16.
        sizes = {"a": 1, "b": 1, "c": 2, "d": 3, "e": 8}
        constants = {w: {"shape": [1024*n, 512]} for w, n in sizes.items()}

        def plan(budget, names):
            return compete_plans.bounded_prefill(names, constants, budget, min_rows=16, limit=128)

        for budget in range(1, 17):
            bindings = plan(budget, sizes)
            self.assertEqual(bindings, plan(budget, reversed(sizes)))
            self.assertEqual(set(bindings), {w for w, n in sizes.items() if n <= budget})
            shared = {w for w, b in bindings.items() if b.get("prefill_storage") == "shared"}
            private = set(bindings) - shared
            total = sum(sizes[w] for w in private) + max((sizes[w] for w in shared), default=0)
            self.assertLessEqual(total, budget)
            for w in shared:
                self.assertEqual(bindings[w]["min_rows"], 16)
            for w in private:
                self.assertEqual(bindings[w], prefix.LINEAR_PROVIDERS["cublas-prefill-packed"])
        self.assertEqual(plan(1, ["e"]), {})
        self.assertEqual(plan(5, sizes), {
            **prefix.provider_bindings(["a", "b"], "cublas-prefill-packed"),
            **prefix.provider_bindings(["c", "d"], "cublas-prefill-shared", min_rows=16, limit=128)})
        self.assertEqual(plan(15, sizes), prefix.provider_bindings(sizes, "cublas-prefill-packed"))

    def test_packed_decode_reserves_only_multirow_weights(self):
        groups = {"head": {"n3"}, "shared": {"n1", "n3"}, "unsupported": {"n0"}}
        weights = {k: dict(paired_gate=k != "unsupported") for k in groups}
        mapping = dict(projection_layouts=dict(version=1, weights=weights))
        plan = dict(last_logits="n3")
        self.assertEqual(prefix.packed_prefill_weights(groups, plan, mapping, groups), {"shared"})

    def test_dispatch_expands_only_identical_packed_decode_siblings(self):
        seed = dict(prefill_rows=512, contiguous_history=True)
        packed = prefix.provider_bindings(["w"], "cublas-prefill-shared", min_rows=128, limit=512)
        sibling = dict(seed, linear_providers=packed)
        plans = dict(native=seed, shared=sibling, different=dict(sibling, prefill_rows=256),
                     plain=dict(seed, linear_providers=prefix.provider_bindings(["w"], "cublas-prefill")))
        single = '["packed",1,512,1024,false]'
        multi = '["packed",512,512,1024,false]'
        policy = dict(version=1, multiprocessors=36, choices={single: 1, multi: 2})
        trials = list(compete_plans.dispatch_trials(plans, "native", policy))
        self.assertEqual(trials, [
            ("calibrated", "native", dict(seed, linear_dispatch=policy)),
            ("calibrated_shared", "shared", dict(sibling, linear_dispatch=dict(policy, choices={single: 1})))])
        self.assertNotIn("linear_dispatch", sibling)
        replay = dict(seed, decode_graph=True)
        reserved = dict(replay, reserved_session=True, linear_providers=packed)
        variants = dict(native=replay, reserved=reserved, changed=dict(reserved, prefill_rows=256))
        expanded = list(compete_plans.dispatch_trials(variants, "native", policy))
        self.assertEqual([name for _, name, _ in expanded], ["native", "reserved"])
        self.assertEqual(expanded[1][2], dict(reserved, linear_dispatch=dict(policy, choices={single: 1})))
        prompt = dict(policy, choices={multi: 2})
        self.assertEqual(len(list(compete_plans.dispatch_trials(plans, "native", prompt))), 1)

    def test_single_row_calibration_composes_with_independent_schedule_changes(self):
        seed = dict(graph_sha256="a"*64, weights_sha256="b"*64, prefill_rows=512,
                    last_rows=["n8"], parallel_linear={"n2": "n3"}, paired_gates=["n5"],
                    residual_rms={"n8": "n7"}, contiguous_history=True, scratch_slots=[0, 1])
        terminal = dict(seed, last_rows=["n6", "n7", "n8"], scratch_slots=[1, 0])
        del terminal["residual_rms"]
        blocked = dict(seed, prefill_rows=256, skip_prompt_logits=True, prompt_tail=6,
                       diagnostic_rows=2)
        paged = dict(seed)
        del paged["contiguous_history"]
        single = '["packed",1,512,1024,true]'
        prompt = '["packed",512,512,1024,true]'
        policy = dict(version=1, multiprocessors=36, choices={single: 1, prompt: 2})
        replay = dict(seed, decode_graph=True)
        plans = dict(parent=seed, terminal=terminal, blocked=blocked, paged=paged,
                     replay=replay, reserved=dict(replay, reserved_session=True),
                     changed=dict(seed, graph_sha256="c"*64), weights=dict(seed, weights_sha256="d"*64),
                     new_layout=dict(seed, future_layout=True), separate=dict(seed, parallel_linear={}),
                     ungated=dict(seed, paired_gates=[]), existing=dict(seed, linear_dispatch=policy))
        trials = list(compete_plans.dispatch_trials(plans, "parent", policy))
        self.assertEqual([name for _, name, _ in trials], ["parent", "terminal", "blocked", "paged", "replay", "reserved"])
        self.assertEqual(trials[0][2]["linear_dispatch"], policy)
        for key, name, trial in trials[1:]:
            self.assertEqual(key, "calibrated_"+name)
            self.assertNotIn("linear_dispatch", plans[name])
            self.assertEqual(trial, dict(plans[name], linear_dispatch=dict(policy, choices={single: 1})))
        only_prompt = dict(policy, choices={prompt: 2})
        self.assertEqual(len(list(compete_plans.dispatch_trials(plans, "parent", only_prompt))), 1)

    def test_shared_prefill_threshold(self):
        mode = "cublas-prefill-shared"
        bindings = prefix.provider_bindings(["w0"], mode, min_rows=128, limit=512)
        self.assertEqual(bindings["w0"], dict(prefix.LINEAR_PROVIDERS[mode], min_rows=128))
        self.assertNotIn("min_rows", prefix.LINEAR_PROVIDERS[mode])
        self.assertTrue(prefix.valid_binding(bindings["w0"], 128))
        self.assertFalse(prefix.valid_binding(bindings["w0"], 127))
        for invalid in (1, True, 2.0, 513):
            with self.assertRaisesRegex(ValueError, "threshold"):
                prefix.provider_bindings(["w0"], mode, min_rows=invalid, limit=512)
        with self.assertRaisesRegex(ValueError, "threshold"):
            prefix.provider_bindings(["w0"], "cublas-prefill-packed", min_rows=128, limit=512)

    def test_verify_each_physical_phase(self):
        graph = dict(nodes=[dict(op="linear", args=["x", "w0"])])
        for mode, prefill, decode in (("cublas", "cublas_linear.0", "cublas_linear.0"),
                                      ("cublas-prefill", "cublas_linear.0", "linear.0"),
                                      ("cublas-prefill-packed", "cublas_linear.0", "linear.0"),
                                      ("cublas-prefill-shared", "cublas_linear.0", "linear.0"),
                                      ("cublas-decode", "linear.0", "cublas_linear.0")):
            providers = prefix.provider_bindings(["w0"], mode)
            proof = dict(fallback=None, linear_providers=providers)
            plan = dict(proof, graph_sha256=prefix.graph_digest(graph), generation="greedy")
            phases = dict(prefill=dict(nodes=[dict(id="n0", op=prefill)]),
                          decode=dict(nodes=[dict(id="n0", op=decode)]))
            target = dict(worker_options=dict(graph=dict(graph, generation="greedy", prefix=dict(proof, page_rows=16))),
                          execution_plan=dict(tasks=dict(forward=dict(phases=phases))),
                          max_sessions=1, session_mib={"$device": 1})
            with patch.object(prefix, "verify_history"):
                prefix.verify_target(target, plan, 1)
                target["worker_options"]["graph"]["prefix"]["decode_graph"] = True
                if mode in ("cublas-prefill-packed", "cublas-prefill-shared"):
                    prefix.verify_target(target, dict(plan, decode_graph=True), 1)
                else:
                    with self.assertRaisesRegex(ValueError, "packed native decode"):
                        prefix.verify_target(target, dict(plan, decode_graph=True), 1)
                del target["worker_options"]["graph"]["prefix"]["decode_graph"]
                for phase in phases.values():
                    node = phase["nodes"][0]
                    expected = node["op"]
                    node["op"] = "linear.0" if expected == "cublas_linear.0" else "cublas_linear.0"
                    with self.assertRaisesRegex(ValueError, "provider bindings"):
                        prefix.verify_target(target, plan, 1)
                    node["op"] = expected

    def test_replay_requires_a_bound_mapping_and_independent_projections(self):
        plan = dict(self.seed, prefill_rows=128, parallel_linear={"n2": "n4"})
        offer = dict(decode_graph=True)
        with self.assertRaisesRegex(ValueError, "mapping digests"):
            prefix.verify_mapping(offer, "g", "w", base=True)
        for invalid in ({}, {"decode_graph": 1}):
            self.assertIsNone(compete_plans.decode_graph(plan, invalid))
        for change in (dict(parallel_linear={}), dict(history_windows={"n1": 8}),
                       dict(linear_providers={"w1": "cublas"}), dict(generation=None)):
            self.assertIsNone(compete_plans.decode_graph(dict(plan, **change), offer))
        self.assertEqual(compete_plans.decode_graph(plan, offer),
                         dict(plan, decode_graph=True, contiguous_history=True))
        self.assertNotIn("decode_graph", plan)
        independent = dict(self.seed, prefill_rows=128)
        for flag in (None, False, 1):
            self.assertIsNone(compete_plans.decode_graph(independent, dict(offer, unpaired_decode_graph=flag)))
        capable = dict(offer, unpaired_decode_graph=True)
        self.assertEqual(compete_plans.decode_graph(independent, capable),
                         dict(independent, contiguous_history=True, decode_graph=True))
        self.assertIsNone(compete_plans.decode_graph(dict(independent, parallel_linear={}), capable))
        with self.assertRaisesRegex(ValueError, "mapping digests"):
            prefix.verify_mapping({"unpaired_decode_graph": True}, "g", "w", base=True)

    def test_independent_replay_keeps_the_session_and_isolates_the_control(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            mapping = dict(graph_sha256="a"*64, weights_sha256="b"*64, decode_graph=True)
            plan = dict(self.seed, decode_graph=True, contiguous_history=True,
                        reserved_session=True, residual_rms={"n9": "n8"})
            paired = dict(plan, parallel_linear={"n2": "n4"})

            def trials(candidate, **caps):
                (base/"mapping.json").write_text(json.dumps(dict(mapping, **caps)))
                request = strategies.Request(base, candidate, 1, 128)
                return list(compete_plans.independent_branches(request))

            self.assertEqual(trials(paired), [])
            self.assertEqual(trials(paired, unpaired_decode_graph=True), [("independent", plan)])
            self.assertIn("parallel_linear", paired)
            for invalid in (plan, dict(paired, scratch_slots={}), dict(paired, linear_dispatch={}),
                            dict(paired, linear_providers={}), dict(paired, decode_graph=False)):
                self.assertEqual(trials(invalid, unpaired_decode_graph=True), [])
            with self.assertRaisesRegex(ValueError, "mapping digests"):
                trials(paired, unpaired_decode_graph=True, weights_sha256="c"*64)

    def test_fast_decode_uses_only_checked_replay_or_original(self):
        request = SimpleNamespace(plan=self.seed)
        trial = dict(self.seed, contiguous_history=True, decode_graph=True)
        with patch.object(compete_plans, "cross_node") as propose:
            propose.return_value = [("combined", dict(self.seed, fused=True))]
            self.assertEqual(list(compete_plans.fast_decode(request)), [("original", self.seed)])
            propose.assert_called_once_with(request, allow_replay=True)
            propose.return_value.append(("combined_graph", trial))
            self.assertEqual(list(compete_plans.fast_decode(request)), [("combined_graph", trial)])
            propose.side_effect = ValueError("invalid mapping")
            with self.assertRaisesRegex(ValueError, "invalid mapping"):
                list(compete_plans.fast_decode(request))

    def test_reserved_session_requires_capability_and_replay(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            request = strategies.Request(base, self.seed, 1, 128)
            mapping = base/"mapping.json"
            mapping.write_text("{}")
            with self.assertRaisesRegex(ValueError, "does not offer"):
                list(compete_plans.reserved_decode(request))
            identity = dict(graph_sha256=self.seed["graph_sha256"], weights_sha256=self.seed["weights_sha256"])
            mapping.write_text(json.dumps(dict(identity, reserved_session=True)))
            with patch.object(compete_plans, "cross_node") as propose:
                propose.return_value = []
                with self.assertRaisesRegex(ValueError, "replayable"):
                    list(compete_plans.reserved_decode(request))
                trial = dict(self.seed, decode_graph=True, contiguous_history=True)
                propose.return_value = [("combined_graph", trial)]
                self.assertEqual(list(compete_plans.reserved_decode(request)),
                                 [("combined_graph_reserved", dict(trial, reserved_session=True))])
                self.assertEqual(list(compete_plans.session_trials(request)), [
                    ("combined", self.seed),
                    ("combined_contiguous", dict(self.seed, contiguous_history=True)),
                    ("combined_graph", trial),
                    ("combined_graph_reserved", dict(trial, reserved_session=True))])
                self.assertNotIn("reserved_session", trial)

    def test_replay_and_reservation_are_independent_of_cross_node_changes(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            request = strategies.Request(base, self.seed, 1, 128)
            offer = dict(graph_sha256=self.seed["graph_sha256"], weights_sha256=self.seed["weights_sha256"],
                         decode_graph=True, unpaired_decode_graph=True, reserved_session=True)
            (base/"mapping.json").write_text(json.dumps(offer))
            replay = dict(self.seed, contiguous_history=True, decode_graph=True)
            with patch.object(compete_plans, "cross_node", return_value=[]) as propose:
                choices = dict(compete_plans.session_trials(request))
                self.assertEqual(choices, dict(
                    contiguous=dict(self.seed, contiguous_history=True),
                    seed_graph=replay, seed_graph_reserved=dict(replay, reserved_session=True)))
                with self.assertRaisesRegex(ValueError, "replayable"):
                    list(compete_plans.reserved_decode(request))
                paired = dict(replay, parallel_linear={"n1": "n2"})
                propose.return_value = [("combined_graph", paired)]
                trials = dict(compete_plans.session_trials(request))
                self.assertEqual(trials["combined"], dict(self.seed, parallel_linear={"n1": "n2"}))
                self.assertEqual(trials["combined_contiguous"], dict(trials["combined"], contiguous_history=True))
                self.assertEqual(trials["combined_graph"], dict(trials["combined_contiguous"], decode_graph=True))
                self.assertEqual(trials["combined_graph"], paired)
                self.assertEqual(trials["combined_graph_reserved"], dict(paired, reserved_session=True))
                self.assertEqual(dict(compete_plans.reserved_trials(request)),
                                 {name: plan for name, plan in trials.items() if name.endswith("_reserved")})
                self.assertNotIn("reserved_session", self.seed)
                (base/"mapping.json").write_text(json.dumps(dict(offer, graph_sha256="c"*64)))
                with self.assertRaisesRegex(ValueError, "mapping digests"):
                    list(compete_plans.session_trials(request))

    def test_direct_layout_is_an_optional_transform(self):
        provider = strategies.pipeline("direct", contiguous_history)
        choices, rejected, costs = explore(self.request, [provider], [], lambda plans: [1024]*len(plans))
        self.assertEqual(choices["direct"], dict(self.seed, contiguous_history=True))
        self.assertEqual(choices["original"], self.seed)
        self.assertNotIn("contiguous_history", self.seed)
        self.assertEqual(costs, {"original": 1024, "direct": 1024})
        self.assertFalse(rejected)
        for change in (dict(generation=None), dict(fallback="opaque dependency")):
            request = strategies.Request(Path("."), dict(self.seed, **change), 1, 4)
            self.assertEqual(list(provider(request)), [])

    def test_pack_each_proposal_before_budget_filter_and_feedback(self):
        rounds = []

        def prepare(plans):
            rounds.append([p["prefill_rows"] for p in plans])
            return [dict(p, scratch_slots=[0], diagnostic_rows=2) for p in plans]

        def inspect(plans):
            return [p["diagnostic_rows"] << 20 for p in plans]

        def search(req, rows):
            self.assertTrue(all(r.session_mib == 2 for r in rows))
            self.assertNotIn("scratch_slots", req.plan)
            if len(rows) == 2:
                return "followup", dict(req.plan, prefill_rows=8)

        half = strategies.pipeline("half", lambda r: dict(r.plan, prefill_rows=32))
        plans, rejected, costs = explore(self.request, [half], [search], inspect, prepare=prepare)
        self.assertEqual(rounds, [[64, 32], [8]])
        self.assertEqual(costs, dict.fromkeys(("original", "half", "followup"), 2 << 20))
        self.assertTrue(all(p["scratch_slots"] == [0] for p in plans.values()))
        self.assertFalse(rejected)

    def test_independent_transforms_and_feedback(self):
        groups = []

        def inspect(plans):
            groups.append([p["prefill_rows"] for p in plans])
            return [p["prefill_rows"]*65536 for p in plans]

        def provider(req):
            yield "alias", req.plan
            yield "too_big", dict(req.plan, prefill_rows=65)

        def search(req, rows):
            self.assertEqual([r.session_mib for r in rows[:3]], [4, 5, 2])
            if len(rows) == 3:
                return "adaptive", dict(req.plan, prefill_rows=16)

        pipeline = strategies.pipeline("half", lambda r: dict(r.plan, prefill_rows=32))
        plans, rejected, costs = explore(self.request, [provider, pipeline], [search], inspect)
        self.assertEqual(groups, [[64, 65, 32], [16]])
        self.assertEqual(list(plans), ["original", "half", "adaptive"])
        self.assertEqual(rejected, {"alias": "duplicate of original", "too_big": "session budget"})
        self.assertEqual(costs["adaptive"], 1 << 20)
        self.assertEqual(self.seed["prefill_rows"], 64)

    def test_incompatible_or_ineligible(self):
        for bad in (dict(generation=None), dict(fallback="replay"), dict(weights_sha256="c"*64)):
            with self.subTest(bad), self.assertRaises(ValueError):
                explore(self.request, [lambda r: [("bad", dict(r.plan, **bad))]], [], None)
        for size in (1, 5 << 20):
            with self.assertRaises(ValueError):
                explore(self.request, [lambda r: [("alias", r.plan)]], [], lambda plans: [size])

    def test_repeated_search_cannot_loop(self):
        def search(req, rows):
            return "duplicate", req.plan

        with self.assertRaisesRegex(ValueError, "no distinct"):
            explore(self.request, [], [search], lambda plans: [1])

    def test_duplicate_names_across_sources(self):
        def provider(req):
            return [("half", dict(req.plan, prefill_rows=32))]

        with self.assertRaisesRegex(ValueError, "duplicate"):
            explore(self.request, [provider], [lambda req, rows: provider(req)[0]], lambda plans: [1, 1])
