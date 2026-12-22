import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from .batch import inspect, select, sha


class DecoderAdmission(TestCase):
    def test_decode_graph_needs_single_session_and_worker_support(self):
        from .ir import _prepare, _digest, _describe, _request
        graph = dict(constants={}, nodes=[dict(op="embedding"), dict(op="linear"), dict(op="linear")])
        plan = dict(version=1, graph_sha256=_digest(graph), axes=["rows"]*3, history=[],
                    fallback=None, prefill_rows=16, generation="greedy", contiguous_history=True,
                    decode_graph=True, parallel_linear={"n1": "n2"})
        for change in (dict(decode_graph=1), dict(contiguous_history=False),
                       dict(history_windows={"n1": 8}), dict(linear_providers={"w1": "cublas"})):
            with self.assertRaisesRegex(ValueError, "decode graph"):
                _prepare(graph.copy(), dict(plan, **change), 1)
        with self.assertRaisesRegex(ValueError, "decode graph"):
            _prepare(graph.copy(), plan, 2)
        with self.assertRaisesRegex(ValueError, "parallel linear pairs"):
            _prepare(graph.copy(), dict(plan, parallel_linear={}), 1)
        reserved = dict(plan, reserved_session=True)
        _prepare(graph.copy(), reserved, 1)
        for invalid in (dict(plan, reserved_session=1), {k:v for k,v in reserved.items() if k != "decode_graph"}):
            with self.assertRaisesRegex(ValueError, "reserved session"):
                _prepare(graph.copy(), invalid, 1)
        unpaired = plan.copy()
        del unpaired["parallel_linear"]
        independent = graph.copy()
        declaration = _prepare(independent, unpaired, 1)
        old = dict(version=1, execution_plan=dict(states={"sample": {}}),
                   contiguous_history=True, decode_graph=True)
        with self.assertRaisesRegex(ValueError, "unpaired decode graph"):
            _describe(_request(independent, 1), old, {}, unpaired, declaration, 0, "")
        declared = _prepare(graph, plan, 1)
        with self.assertRaisesRegex(ValueError, "one session"):
            _request(graph, 1, max_sessions=2)
        info = dict(version=1, execution_plan=dict(states={"sample": {}}), contiguous_history=True)
        with self.assertRaisesRegex(ValueError, "confirm decode_graph"):
            _describe(_request(graph, 1), info, {}, plan, declared, 0, "")

        with self.assertRaisesRegex(ValueError, "confirm reserved_session"):
            _describe(_request(graph, 1), dict(info, decode_graph=True), {}, reserved, declared, 0, "")

    def test_width_panel_respects_capacity_and_vocabulary(self):
        from .widths import width_workloads, jobs
        bursts = [dict(prompt_lengths=[16, 32], generated=2), dict(prompt_lengths=[64, 1], generated=1)]
        panel = dict(schema="decoder-width-workloads-v1", bursts=bursts)
        self.assertEqual(width_workloads(panel, 64), bursts)
        for bad in (dict(panel, bursts=bursts[:1]*2), dict(panel, extra=True),
                    dict(panel, bursts=[*bursts, dict(prompt_lengths=[1], generated=False)])):
            with self.assertRaises(ValueError):
                width_workloads(bad, 64)
        with self.assertRaisesRegex(ValueError, "capacity"):
            width_workloads(panel, 63)
        timed = json.loads(jobs([7], 2, vocab=3))["input"]["token_ids"]
        self.assertEqual(timed, [2, 0, 1, 2, 0, 1, 2])
        self.assertEqual(timed, json.loads(jobs([7], 2, True, vocab=3))["input"]["token_ids"])

    def test_linear_provider_requires_explicit_worker_confirmation(self):
        from .ir import _prepare, _digest, _describe, _request
        graph = dict(constants={"w0": {}}, nodes=[{}])
        plan = dict(version=1, graph_sha256=_digest(graph), axes=["rows"], history=[],
                    fallback=None, prefill_rows=16, generation="greedy", linear_providers={"w0": "cublas"})
        for change in (dict(linear_providers={}), dict(linear_providers={"w0": "other"}),
                       dict(linear_providers={"w1": "cublas"}), dict(generation="sampling")):
            with self.assertRaisesRegex(ValueError, "provider"):
                _prepare(graph.copy(), dict(plan, **change), 1)
        with self.assertRaisesRegex(ValueError, "provider"):
            _prepare(graph.copy(), plan, 2)
        for binding in ({"prefill": "cublas"}, {"decode": "native", "prefill": "native"},
                        {"decode": "other", "prefill": "cublas"}):
            with self.assertRaisesRegex(ValueError, "provider"):
                _prepare(graph.copy(), dict(plan, linear_providers={"w0": binding}), 1)
        for left, right in (("native", "cublas"), ("cublas", "native")):
            split = dict(plan, linear_providers={"w0": dict(prefill=left, decode=right)})
            trial = graph.copy()
            _prepare(trial, split, 1)
            self.assertEqual(trial["prefix"]["linear_providers"], split["linear_providers"])
        declared = _prepare(graph, plan, 1)
        info = dict(version=1, execution_plan=dict(states={"sample": {}}))
        with self.assertRaisesRegex(ValueError, "confirm linear provider"):
            _describe(_request(graph, 1), info, {}, plan, declared, 0, "")

    def test_step_replay_only_accepts_confirmed_packed_native_decode(self):
        from .ir import _prepare, _digest, _request, _describe
        graph = dict(constants={"w0": {}}, nodes=[dict(op="linear")]*3)
        base = dict(version=1, graph_sha256=_digest(graph), axes=["rows"]*3, history=[],
                    fallback=None, prefill_rows=512, generation="greedy", contiguous_history=True,
                    parallel_linear={"n0":"n1"}, decode_graph=True)
        packed = dict(prefill="cublas", decode="native", decode_layout="packed")
        for binding in (packed, dict(packed, prefill_storage="shared", min_rows=128)):
            trial = graph.copy()
            plan = dict(base, linear_providers={"w0": binding})
            states = _prepare(trial, plan, 1)
            info = dict(version=1, execution_plan=dict(states={"sample": {}}), contiguous_history=True,
                        decode_graph=True, linear_providers=plan["linear_providers"])
            with self.assertRaisesRegex(ValueError, "confirm graph prefill"):
                _describe(_request(trial, 1), info, {}, plan, states, 0, "")
        for binding in ("cublas", dict(prefill="native", decode="cublas"),
                        dict(prefill="cublas", decode="native"), dict(packed, decode="cublas")):
            with self.assertRaisesRegex(ValueError, "packed native decode"):
                _prepare(graph.copy(), dict(base, linear_providers={"w0": binding}), 1)

    def test_dispatch_with_prefill_requires_single_row_and_packed_decode(self):
        from .ir import _prepare, _digest
        graph = dict(constants={"w0": dict(shape=[1024, 512])}, nodes=[{}, {}])
        fixed = dict(version=1, multiprocessors=36, choices={'["packed",1,512,1024,false]': 1})
        base = dict(version=1, graph_sha256=_digest(graph), axes=["rows"]*2, history=[],
                    fallback=None, prefill_rows=128, generation="greedy", linear_dispatch=fixed)
        packed = dict(prefill="cublas", decode="native", decode_layout="packed")
        for binding in (packed, dict(packed, prefill_storage="shared", min_rows=64)):
            trial = graph.copy()
            plan = dict(base, linear_providers={"w0": binding})
            _prepare(trial, plan, 1)
            self.assertEqual(trial["prefix"]["linear_dispatch"], fixed)
            multi = dict(fixed, choices={'["packed",128,512,1024,false]': 1})
            with self.assertRaisesRegex(ValueError, "single-row"):
                _prepare(graph.copy(), dict(plan, linear_dispatch=multi), 1)
        for binding in ("cublas", dict(prefill="native", decode="cublas"), dict(prefill="cublas", decode="native")):
            with self.assertRaisesRegex(ValueError, "provider"):
                _prepare(graph.copy(), dict(base, linear_providers={"w0": binding}), 1)

    def test_charge_separate_phase_layout_once_per_weight(self):
        from .ir import _prepare, _digest, _describe, _request
        graph = dict(constants={"w0": dict(shape=[1024, 512])}, nodes=[{}, {}])
        bindings = {"w0": dict(prefill="cublas", decode="native", decode_layout="packed")}
        plan = dict(version=1, graph_sha256=_digest(graph), axes=["rows"]*2, history=[],
                    fallback=None, prefill_rows=16, generation="greedy", linear_providers=bindings)
        declared = _prepare(graph, plan, 1)
        info = dict(version=1, execution_plan=dict(states={"sample": {}}), state_spec=None,
                    workspace_bytes=1024, scratch_slots=[], linear_providers=bindings)
        def describe():
            return _describe(_request(graph, 1), info, {}, plan, declared, 1 << 20, "")[0]
        with self.assertRaisesRegex(ValueError, "additional prefill weights"):
            describe()
        info["prefill_weight_bytes"] = 1 << 20
        target = describe()["targets"]["cuda"]
        self.assertEqual(target["resident_mib"]["$device"], 450)
        self.assertEqual(target["session_mib"]["$device"], 1)

    def test_shared_prefill_reserves_largest_matrix_alongside_private_copies(self):
        from .ir import _prepare, _digest, _describe, _request
        owned = dict(prefill="cublas", decode="native", decode_layout="packed")
        shared = dict(owned, prefill_storage="shared")
        providers = dict(w0=shared, w1=dict(shared, min_rows=16), w2=owned)
        graph = dict(constants={f"w{i}": dict(shape=[n, 512])
                                for i, n in enumerate((1024, 3072, 2048))}, nodes=[{}, {}])
        plan = dict(version=1, graph_sha256=_digest(graph), axes=["rows"]*2, history=[],
                    fallback=None, prefill_rows=16, generation="greedy", linear_providers=providers)
        for bad in (dict(shared, min_rows=1), dict(shared, min_rows=17), dict(shared, min_rows=2.0),
                    dict(owned, min_rows=8), dict(shared, prefill_storage="unknown"), dict(shared, decode="cublas"),
                    dict(prefill="cublas", decode="native", prefill_storage="shared")):
            with self.assertRaisesRegex(ValueError, "provider"):
                _prepare(graph.copy(), dict(plan, linear_providers={"w0": bad}), 1)
        declared = _prepare(graph, plan, 1)
        info = dict(version=1, execution_plan=dict(states={"sample": {}}), state_spec=None,
                    workspace_bytes=1024, scratch_slots=[], linear_providers=providers)
        def describe(size):
            return _describe(_request(graph, 1), dict(info, prefill_weight_bytes=size << 20),
                             {}, plan, declared, 6 << 20, "")[0]["targets"]["cuda"]
        self.assertEqual(describe(5)["resident_mib"]["$device"], 448+6+5)
        for wrong in (2, 3, 6):
            with self.assertRaisesRegex(ValueError, "additional prefill weights"):
                describe(wrong)

    def test_step_width_and_admission_are_independent(self):
        from .ir import _request
        graph = dict(generation="greedy", prefix=dict(fallback=None, prefill_rows=16))
        for width in (1, 2, 8):
            original = _request(graph, width)
            self.assertEqual(original, _request(graph, width, max_sessions=width))
            self.assertEqual(dict(original, max_sessions=12), _request(graph, width, max_sessions=12))
        for invalid in (True, 0, 1, 4.0, 65):
            with self.assertRaisesRegex(ValueError, "max sessions"):
                _request(graph, 2, max_sessions=invalid)
        for invalid in ({}, dict(graph, prefix=dict(fallback="replay", prefill_rows=16))):
            with self.assertRaisesRegex(ValueError, "incremental"):
                _request(invalid, 1, max_sessions=2)


@patch("builders.graph.batch.hardware", return_value="gpu")
class BatchPolicy(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.host = self.root/"host"
        self.host.write_bytes(b"host")
        self.folders = []
        for width in (1, 4):
            folder = self.root/str(width)
            package = folder/"package"
            package.mkdir(parents=True)
            (folder/"deploy.json").write_text(json.dumps(dict(
                models=[dict(path="package", device="gpu", prewarm=False)])))
            for file in ("weights.bin", "worker"):
                (package/file).write_bytes(file.encode())
            target = dict(native_worker="worker", max_sessions=width, session_mib={"$device": 4})
            if width > 1:
                target.update(step_batch={"forward": width}, open_batch=["forward"])
            (package/"muxrt_model.json").write_text(json.dumps(dict(
                files=["weights.bin", "worker"], targets=dict(cuda=target))))
            self.folders.append(folder)
        _, data = inspect(self.folders[0])
        data.pop("session_mib")
        self.policy = dict(schema="graph-batch-v1", host_sha256=sha(self.host),
                           hardware="gpu", batch_size=4, total_session_mib=16,
                           max_session_mib=16, **data)

    def test_serial_and_grouped(self, _):
        for folder, width in zip(self.folders, (1, 4)):
            policy = dict(self.policy, batch_size=width, total_session_mib=4*width)
            self.assertEqual(select(policy, self.host, self.folders, 16), folder/"deploy.json")

    @patch.dict("os.environ", MUXRT_POLICY="interactive")
    @patch("builders.graph.batch.CudaDevice")
    def test_fixed_sessions_match_manifest_and_budget(self, device, _):
        device.return_value.queue = "gpu0"
        for folder in self.folders:
            path = folder/"package/muxrt_model.json"
            manifest = json.loads(path.read_bytes())
            target = manifest["targets"]["cuda"]
            graph = dict(dtype="bf16", generation="greedy", prefix=dict(fallback=None))
            target.update(max_sessions=6, worker_options=dict(graph=graph))
            path.write_text(json.dumps(manifest))
        first = self.folders[0]
        width, data = inspect(first, fixed_sessions=6)
        self.assertEqual(width, 1)
        data.pop("session_mib")
        policy = dict(self.policy, **data)
        policy.update(schema="graph-batch-fixed-v1", batch_size=1, total_session_mib=24, max_session_mib=24,
                      scheduler="interactive", device_sha256=hashlib.sha256(b"gpu0").hexdigest())
        for width, folder in zip((1, 4), self.folders):
            selected = select(dict(policy, batch_size=width), self.host, self.folders, 24)
            self.assertEqual(selected, folder/"deploy.json")
        for edited in (dict(max_sessions=4, total_session_mib=16), dict(total_session_mib=4),
                       dict(schema="graph-batch-v1"), dict(max_sessions=True),
                       dict(scheduler="round-robin"), dict(device_sha256="a"*64)):
            with self.assertRaises(ValueError):
                select(dict(policy, **edited), self.host, self.folders, 24)
        with self.assertRaises(ValueError):
            select(policy, self.host, self.folders, 23)
        with self.assertRaises(ValueError):
            inspect(first)

    def test_independent_history_trials_keep_physical_contracts(self, _):
        from .batch import inspect_pair
        first = self.folders[0]
        second = shutil.copytree(first, self.root/"direct")
        desc = json.loads((first/"package/muxrt_model.json").read_bytes())
        graph = dict(nodes=[dict(op="embedding", shape=[17, 32]), dict(shape=[8, 17])],
                     dtype="bf16", generation="greedy", prefix=dict(fallback=None, axes=["rows", "keys"]))
        phases = {key: dict(nodes=[]) for key in ("prefill", "decode")}
        states = dict(n1=dict(group=0), sample=dict(group=1))
        groups = [dict(format="paged-rows-v1-16-n1", bytes_per_seq=528),
                  dict(format="paged-rows-v1-16-sample", bytes_per_seq=144)]
        desc["targets"]["cuda"].update(worker_options=dict(graph=graph), state_spec=dict(groups=groups),
                                       resident_mib={"$device": 449, "cpu:0": 256}, work_mib={"$device": 16},
                                       execution_plan=dict(states=states, tasks=dict(forward=dict(phases=phases))))
        (first/"package/muxrt_model.json").write_text(json.dumps(desc))
        path = second/"package/muxrt_model.json"
        graph["prefix"]["contiguous_history"] = True
        path.write_text(json.dumps(desc))
        inspect_pair([first, second], 1, direct=True)  # legacy worker
        groups[0].update(format="direct-rows-v1-16-n1", bytes_per_seq=272)
        groups[1].update(format="direct-rows-v1-16-sample", bytes_per_seq=68)
        path.write_text(json.dumps(desc))
        report, manifests = inspect_pair([first, second], 1, direct=True)
        self.assertEqual(manifests[1], desc)
        self.assertEqual(len(set(report["plans_sha256"])), 2)
        with self.assertRaisesRegex(ValueError, "same decoder"):
            inspect_pair([first, second], 1)
        graph["prefix"].update(decode_graph=True, reserved_session=True)
        path.write_text(json.dumps(desc))
        reserved, kept = inspect_pair([first, second], 1, direct=True)
        self.assertNotEqual(reserved["plans_sha256"], report["plans_sha256"])
        self.assertEqual(kept[1], desc)
        with self.assertRaisesRegex(ValueError, "same decoder"):
            inspect_pair([first, second], 1)
        graph["prefix"].pop("decode_graph")
        path.write_text(json.dumps(desc))
        with self.assertRaisesRegex(ValueError, "reserved session"):
            inspect_pair([first, second], 1, direct=True)
        graph["prefix"].pop("reserved_session")
        groups[0]["bytes_per_seq"] += 1
        path.write_text(json.dumps(desc))
        with self.assertRaisesRegex(ValueError, "direct history"):
            inspect_pair([first, second], 1, direct=True)

    def test_decoder_plan_weights_read_once_per_inode_per_pass(self, _):
        from .measure import decoder_plans
        original = self.folders[0]
        filename = original/"package/muxrt_model.json"
        desc = json.loads(filename.read_bytes())
        desc.update(model="graph", tasks=["forward"])
        graph = dict(nodes=[dict(op="embedding", shape=[640, 32])], dtype="bf16",
                     generation="greedy", prefix=dict(fallback=None, prefill_rows=512))
        phases = {key: dict(nodes=[]) for key in ("prefill", "decode")}
        desc["targets"]["cuda"].update(worker_options=dict(graph=graph),
                                       execution_plan=dict(tasks=dict(forward=dict(phases=phases))))
        filename.write_text(json.dumps(desc))
        trial = self.root/"trial"
        shutil.copytree(original, trial)
        graph["prefix"]["prefill_rows"] = 256
        (trial/"package/muxrt_model.json").write_text(json.dumps(desc))
        shared = original/"package/weights.bin"
        other = trial/"package/weights.bin"
        other.unlink()
        other.hardlink_to(shared)
        folders = dict(original=original, trial=trial)
        reads = []
        digest = hashlib.file_digest

        def observed(stream, algorithm):
            if Path(stream.name).name == "weights.bin":
                reads.append(stream.name)
            return digest(stream, algorithm)

        with patch("hashlib.file_digest", side_effect=observed):
            before = decoder_plans(folders, 512)
            self.assertEqual(len(reads), 1)
            shared.write_bytes(b"new contents")
            after = decoder_plans(folders, 512)
            self.assertNotEqual(before, after)
            self.assertEqual(len(reads), 2)
            other.unlink()
            other.write_bytes(b"other weight")
            with self.assertRaisesRegex(ValueError, "same decoder"):
                decoder_plans(folders, 512)
            self.assertEqual(len(reads), 4)

    def test_decoder_plan_uses_physical_digest(self, _):
        first, batch = self.folders
        second = self.root/"other"
        shutil.copytree(first, second)
        manifest = second/"package/muxrt_model.json"
        data = json.loads(manifest.read_bytes())
        data["targets"]["cuda"]["worker_options"] = {"plan": 2}
        manifest.write_text(json.dumps(data))
        plan = dict(self.policy, schema="graph-plan-v1", batch_size=1, total_session_mib=4)
        self.assertEqual(select(plan, self.host, [second, first], 4), first/"deploy.json")
        alternative = dict(plan, graph_sha256=inspect(second)[1]["graph_sha256"])
        self.assertEqual(select(alternative, self.host, [first, second], 4), second/"deploy.json")
        for paths in ([second], [first, first]):
            with self.assertRaises(ValueError):
                select(plan, self.host, paths, 4)
        with self.assertRaises(ValueError):
            select(dict(self.policy, schema="graph-plan-v1"), self.host, [batch], 16)

    def test_phase_coverage(self, _):
        policy = dict(self.policy, required_shared=["decode.rms"],
                      operator_widths={"decode.rms": 4, "prefill.rms": 3})
        self.assertEqual(select(policy, self.host, self.folders, 16), self.folders[1]/"deploy.json")
        for keys in (["prefill.rms"], ["decode.add"]):
            with self.assertRaises(ValueError):
                select(dict(policy, required_shared=keys), self.host, self.folders, 16)

    def test_reject_stale_or_ambiguous(self, _):
        for key in ("hardware", "host_sha256", "graph_sha256", "worker_sha256",
                    "weights_sha256", "schema", "total_session_mib", "batch_size", "max_session_mib"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                select(dict(self.policy, **{key: True}), self.host, self.folders, 16)
        for folders, budget in [(self.folders, 15), (self.folders[:1], 16), (self.folders*2, 16)]:
            with self.assertRaises(ValueError):
                select(self.policy, self.host, folders, budget)

    def test_changed_package(self, _):
        package = self.folders[1]/"package"
        for file in ("worker", "weights.bin"):
            path = package/file
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                select(self.policy, self.host, self.folders, 16)
            path.write_bytes(file.encode())
        manifest = package/"muxrt_model.json"
        data = json.loads(manifest.read_bytes())
        data["targets"]["cuda"]["step_batch"]["forward"] = 2
        manifest.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            select(self.policy, self.host, self.folders, 16)

    def denoiser(self):
        from .denoiser_batch import inspect_denoiser

        folder = self.folders[0]
        package = folder/"package"
        for name in ("config.json", "scheduler_config.json"):
            (package/name).write_text("{}")
        (package/"plugin.json").write_text('{"batch_size":2}')
        (package/"diffusion_pytorch_model.safetensors").write_bytes(b"weights")
        target = dict(native_worker="worker", max_sessions=4, session_mib={"$device": 4},
                      step_batch={"diffuse": 2}, open_batch=["diffuse"])
        (package/"muxrt_model.json").write_text(json.dumps(dict(targets=dict(cuda=target))))
        width, data = inspect_denoiser(folder)
        data.pop("session_mib")
        policy = dict(self.policy, **data, schema="denoiser-batch-v1", batch_size=width)
        return policy, folder, package

    def test_select_plan_by_identity_at_fixed_width(self, _hardware):
        policy, folder, package = self.denoiser()
        alternative = self.root/"alternative"
        shutil.copytree(folder, alternative)
        (alternative/"package/plugin.json").write_text('{"batch_size":2,"denoiser":{"version":1}}')
        chosen = dict(policy, schema="denoiser-plan-v1")
        for paths in ([alternative, folder], [folder, alternative]):
            self.assertEqual(select(chosen, self.host, paths, 16), folder/"deploy.json")
            with self.assertRaises(ValueError):
                select(policy, self.host, paths, 16)
        for paths in ([alternative], [folder, folder]):
            with self.assertRaises(ValueError):
                select(chosen, self.host, paths, 16)
        with self.assertRaises(ValueError):
            select(chosen, self.host, [folder], 15)
        for name in ("worker", "diffusion_pytorch_model.safetensors", "scheduler_config.json"):
            path = package/name
            original = path.read_bytes()
            path.write_bytes(b'{"changed":true}')
            with self.assertRaises(ValueError):
                select(chosen, self.host, [alternative, folder], 16)
            path.write_bytes(original)

    def test_decoder_profile_rejects_full_builder_policies_even_with_provider_installed(self, _hardware):
        policy, folder, _ = self.denoiser()
        with patch.dict("builders.graph.policies.EXTRA_POLICIES", clear=True):
            for schema in ("denoiser-batch-v1", "denoiser-plan-v1"):
                with self.assertRaisesRegex(ValueError, "unsupported batch policy"):
                    select(dict(policy, schema=schema), self.host, [folder], 16)

    def test_denoise_reserves_all_sessions(self, _hardware):
        policy, folder, package = self.denoiser()
        self.assertEqual(select(policy, self.host, [folder], 16), folder/"deploy.json")
        covered = dict(policy, required_shared=["attention"], operator_widths={"attention": 2})
        self.assertEqual(select(covered, self.host, [folder], 16), folder/"deploy.json")
        for widths in ({}, {"attention": 0}, {"attention": True}, {"attention": 4}):
            with self.assertRaises(ValueError):
                select(dict(covered, operator_widths=widths), self.host, [folder], 16)
        for change in (dict(total_session_mib=8), dict(max_sessions=2)):
            with self.assertRaises(ValueError):
                select(dict(policy, **change), self.host, [folder], 16)
        (package/"scheduler_config.json").write_text('{"different":true}')
        with self.assertRaises(ValueError):
            select(policy, self.host, [folder], 16)


class StaticPolicy(TestCase):
    def setUp(self):
        import hashlib
        from .batch import static_identity
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.host = self.root/"muxrt"
        self.host.write_bytes(b"host")
        self.folder = self.root/"candidate"
        self.package = self.folder/"package"
        self.package.mkdir(parents=True)
        (self.folder/"deploy.json").write_text(json.dumps(dict(
            models=[dict(path="package", device="gpu", prewarm=False)])))
        graph = dict(dtype="bf16", nodes=[dict(op="input"), dict(op="native")])
        target = dict(native_worker="worker", max_sessions=1, session_mib={"$device": 4},
                      worker_options=dict(operator_abi=1, graph=graph))
        names = ["worker", "weights.bin", "graph_ops.so"]
        for name in names:
            (self.package/name).write_bytes(name.encode())
        (self.package/"muxrt_model.json").write_text(json.dumps(dict(
            model="graph", tasks=["forward"], files=names, targets=dict(cuda=target))))
        device = patch("builders.graph.batch.CudaDevice")
        mock = device.start()
        self.addCleanup(device.stop)
        mock.return_value.hardware = "gpu"
        mock.return_value.queue = "cuda:device"
        self.policy = dict(schema="graph-static-v1", hardware="gpu", max_session_mib=4,
                           host_sha256=sha(self.host), device_sha256=hashlib.sha256(b"cuda:device").hexdigest(),
                           artifact=static_identity(self.folder))

    def test_direct_stream_binding(self):
        from .batch import static_identity
        from .measure import stream_variants
        path = self.folder/"deploy.json"
        deploy = json.loads(path.read_bytes())
        def record(turns, placement="pair"):
            deploy["direct_stream"] = dict(cpu_placement=placement, turns=turns)
            path.write_text(json.dumps(deploy))
            return static_identity(self.folder)
        with patch.dict("os.environ", {}, clear=True):
            a, b = record(1), record(16)
            self.assertTrue(stream_variants({"original": a, "candidate": b}))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                stream_variants({"original": a, "candidate": a})
            with self.assertRaisesRegex(ValueError, "identical"):
                stream_variants({"original": a, "candidate": dict(b, worker_sha256="changed")})
            policy = dict(self.policy, artifact=b)
            self.assertEqual(select(policy, self.host, [self.folder], 4), path)
            record(4)
            with self.assertRaises(ValueError):
                select(policy, self.host, [self.folder], 4)
            for bad in (True, 0, 17, 4.0):
                with self.assertRaises(ValueError):
                    record(bad)
            with patch.dict("os.environ", MUXRT_CPU_PLACEMENT="compact"), self.assertRaises(ValueError):
                record(16)

    def test_device_and_budget(self):
        self.assertEqual(select(self.policy, self.host, [self.folder], 4), self.folder/"deploy.json")
        for change in (dict(host_sha256="changed"), dict(device_sha256="changed"),
                       dict(hardware="changed"), dict(max_session_mib=3)):
            with self.assertRaises(ValueError):
                select(dict(self.policy, **change), self.host, [self.folder], 4)
        with self.assertRaises(ValueError):
            select(self.policy, self.host, [self.folder], 3)
        with self.assertRaises(ValueError):
            select(self.policy, self.host, [self.folder, self.folder], 4)

    def test_stale_library_is_not_part_of_measured_graph(self):
        (self.package/"graph_ops_1.so").write_bytes(b"unused")
        with self.assertRaises(ValueError):
            select(self.policy, self.host, [self.folder], 4)

    def test_second_library_is_part_of_selection(self):
        from .batch import static_identity
        path = self.package/"muxrt_model.json"
        data = json.loads(path.read_bytes())
        options = data["targets"]["cuda"]["worker_options"]
        options["operator_abi"] = 2
        options["graph"]["nodes"].append(dict(op="native", library=1))
        data["files"].append("graph_ops_1.so")
        path.write_text(json.dumps(data))
        extra = self.package/"graph_ops_1.so"
        extra.write_bytes(b"second")
        policy = dict(self.policy, artifact=static_identity(self.folder))
        self.assertEqual(select(policy, self.host, [self.folder], 4), self.folder/"deploy.json")
        extra.write_bytes(b"other")
        with self.assertRaises(ValueError):
            select(policy, self.host, [self.folder], 4)
        extra.unlink()
        with self.assertRaises(ValueError):
            select(policy, self.host, [self.folder], 4)

    def test_changed_files(self):
        for path in self.package.iterdir():
            original = path.read_bytes()
            path.write_bytes(original+b" ")
            with self.subTest(file=path.name), self.assertRaises(ValueError):
                select(self.policy, self.host, [self.folder], 4)
            path.write_bytes(original)

    def test_same_deployment_requires_measured_scheduler_and_total_budget(self):
        from .batch import burst_identity
        manifest = self.package/"muxrt_model.json"
        graph = dict(dtype="bf16", generation="greedy", prefix=dict(fallback=None),
                     nodes=[dict(op="embedding", shape=[32, 8])])
        target = dict(native_worker="worker", max_sessions=2, session_mib={"$device": 4},
                      step_batch={"forward": 2}, open_batch=["forward"], worker_options=dict(graph=graph))
        manifest.write_text(json.dumps(dict(model="graph", tasks=["forward"], files=["weights.bin", "worker"],
                                            targets=dict(cuda=target))))
        with self.assertRaisesRegex(ValueError, "operator library slots"):
            burst_identity(self.folder)
        (self.package/"graph_ops.so").unlink()
        policy = dict(self.policy, schema="graph-burst-v1", scheduler="round-robin",
                      max_session_mib=16, artifact=burst_identity(self.folder))
        with patch.dict("os.environ", MUXRT_POLICY="round-robin"):
            self.assertEqual(select(policy, self.host, [self.folder], 8), self.folder/"deploy.json")
            with self.assertRaises(ValueError):
                select(policy, self.host, [self.folder], 7)
            with self.assertRaises(ValueError):
                select(dict(policy, artifact=dict(policy["artifact"], width=2.0)), self.host, [self.folder], 8)
        with patch.dict("os.environ", MUXRT_POLICY="interactive"):
            with self.assertRaisesRegex(ValueError, "scheduler"):
                select(policy, self.host, [self.folder], 8)
        with patch.dict("os.environ", MUXRT_POLICY="unknown"):
            with self.assertRaisesRegex(ValueError, "scheduler"):
                select(dict(policy, scheduler="unknown"), self.host, [self.folder], 8)
        path = self.folder/"deploy.json"
        plain = path.read_bytes()
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(ValueError, "scheduler"):
                select(policy, self.host, [self.folder], 8)
            path.write_text(json.dumps(dict(json.loads(plain), scheduler="round-robin")))
            bound = dict(policy, artifact=burst_identity(self.folder, scheduler="round-robin"))
            self.assertEqual(select(bound, self.host, [self.folder], 8), path)
            with patch.dict("os.environ", EDGE_POLICY="interactive"):
                with self.assertRaisesRegex(ValueError, "scheduler"):
                    select(bound, self.host, [self.folder], 8)
            for changed in (plain, path.read_bytes()+b" ", path.read_bytes().replace(b"round-robin", b"interactive")):
                path.write_bytes(changed)
                with self.assertRaises(ValueError):
                    select(bound, self.host, [self.folder], 8)


class PlacementTest(TestCase):
    @patch("os.sched_getaffinity", return_value={2, 3})
    def test_inherited_two_threads_do_not_prove_a_physical_pair(self, mask):
        from .batch import placement_state
        for ids in ([0, 2, 0, 2], [0, 2, 1, 3], [-1, 2, -1, 3]):
            with patch.object(Path, "read_text", side_effect=ids), self.assertRaisesRegex(ValueError, "cores"):
                placement_state(99, "pair")
        with patch.object(Path, "read_text", side_effect=[0, 2, 0, 3]):
            state = placement_state(99, "pair", 16)
        self.assertEqual(state, dict(cpu_placement="pair", launcher=[2, 3], active=[2, 3],
                                     topology=[[0, 2], [0, 3]], stream_turns=16))
        self.assertEqual(placement_state(99, "inherit")["active"], [2, 3])
        with self.assertRaisesRegex(ValueError, "placement"):
            placement_state(99, "compact")


class DecoderMeasurement(TestCase):
    def test_release_and_legacy_continuations(self):
        from io import BytesIO
        from types import SimpleNamespace
        from .measure import digest, exchange, prediction_scores
        for n in (16, 17):
            ids = list(range(n))
            proc = SimpleNamespace(stdin=BytesIO())
            replies = [({"partial": {"position": 3, "token_ids": [0]}}, 1),
                       ({"ok": {"token_ids": ids}}, 2)]
            with patch("builders.graph.measure.receive", side_effect=replies):
                output, _, _ = exchange(proc, b"start\n", 3, n)
            self.assertEqual(json.loads(proc.stdin.getvalue().splitlines()[1])["data"]["max_new_tokens"], n-1)
            self.assertEqual(output, digest(ids))
            ops = [dict(position=i+2, top_scores=[[i, 1.]]) for i in ids]
            reply = dict(ok=dict(token_ids=ids), trace=[dict(resources=dict(operators=ops))])
            self.assertEqual(len(prediction_scores(reply, 3, output, n)), n)
            ops.pop()
            with self.assertRaisesRegex(ValueError, "incomplete prediction"):
                prediction_scores(reply, 3, output, n)
