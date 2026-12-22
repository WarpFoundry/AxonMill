import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from axonmill.compilers.graph_profile import (
    DecoderArtifacts, dispatch_policy, DecodeAttention, PrefillAttention, binding_schedule, page_schedule, check_shortlist, projection_choices, projection_symbol, qualify, shape_key, shortlist, split_activity, summarize, verify_packing,
)


class ArtifactTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        self.package = package = root/"package"
        package.mkdir()
        self.host = root/"muxrt"
        self.host.write_bytes(b"host")
        (package/"worker").write_bytes(b"worker")
        (package/"weights.bin").write_bytes(b"data")
        (root/"deploy.json").write_text(json.dumps(dict(models=[
            dict(device="gpu", path="package", prewarm=False)])))
        self.graph = dict(generation="greedy", prefix=dict(fallback=None))
        self.target = dict(native_worker="worker", max_sessions=1, worker_options=dict(graph=self.graph))
        self.desc = dict(files=["weights.bin", "worker"], targets=dict(cuda=self.target))
        self.manifest = package/"muxrt_model.json"
        self.manifest.write_text(json.dumps(self.desc))
        mapping = dict(graph_sha256=hashlib.sha256(json.dumps(self.graph, sort_keys=True).encode()).hexdigest(),
                       weights_sha256=hashlib.sha256(b"data").hexdigest())
        (root/"mapping.json").write_text(json.dumps(mapping))

    def test_published_stream(self):
        from unittest.mock import patch
        from axonmill.compilers.graph_profile import stream_ids

        path = self.root/"deploy.json"
        profile = dict(turns=16, cpu_placement="inherit")
        data = dict(json.loads(path.read_bytes()), direct_stream=profile)
        path.write_text(json.dumps(data))
        self.assertEqual(DecoderArtifacts(self.root, self.host).identity["direct_stream"], profile)
        jobs = [dict(input=dict(token_ids=[3, 4], max_new_tokens=3))]
        packets = [dict(partial=dict(position=2, token_ids=[5])), dict(ok=dict(token_ids=[5, 6, 7]))]
        with patch("subprocess.check_output", return_value="\n".join(map(json.dumps, packets))) as call:
            self.assertEqual(stream_ids(self.host, path, jobs, {}), [[5, 6, 7]])
            self.assertEqual(call.call_args.args[0], [self.host, "stream", path, "--reuse"])
            first, last = map(json.loads, call.call_args.kwargs["input"].splitlines())
            self.assertTrue(first["input"]["more_generation"])
            self.assertEqual(last["data"]["max_new_tokens"], 2)
            call.return_value = json.dumps(packets[0])
            with self.assertRaisesRegex(ValueError, "incomplete"):
                stream_ids(self.host, path, jobs, {})
        profile["turns"] = 25
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "invalid direct stream"):
            DecoderArtifacts(self.root, self.host)

    def test_mapping_must_match_graph_and_weights(self):
        (self.package/"weights.bin").write_bytes(b"same")
        with self.assertRaisesRegex(ValueError, "weights_sha256"):
            DecoderArtifacts(self.root, self.host)
        (self.package/"weights.bin").write_bytes(b"data")
        self.graph["prefix"]["prefill_rows"] = 16
        self.manifest.write_text(json.dumps(self.desc))
        with self.assertRaisesRegex(ValueError, "graph_sha256"):
            DecoderArtifacts(self.root, self.host)

    def test_replacement_and_physical_plan_change(self):
        original = DecoderArtifacts(self.root, self.host)
        self.target["session_mib"] = {"$device": 12}
        self.manifest.write_text(json.dumps(self.desc))
        with self.assertRaisesRegex(ValueError, "artifacts changed"):
            original.check()
        current = DecoderArtifacts(self.root, self.host)
        self.assertNotEqual(original.identity["plan_sha256"], current.identity["plan_sha256"])
        self.assertEqual(original.identity["graph_sha256"], current.identity["graph_sha256"])
        replacement = self.root/"replacement"
        replacement.write_bytes(b"data")
        replacement.replace(self.package/"weights.bin")
        with self.assertRaisesRegex(ValueError, "artifacts changed"):
            current.check()

    def test_reject_route_and_alternate_deployment(self):
        self.target["worker_options"]["length_route"] = {}
        self.manifest.write_text(json.dumps(self.desc))
        with self.assertRaisesRegex(ValueError, "local"):
            DecoderArtifacts(self.root, self.host)
        del self.target["worker_options"]["length_route"]
        self.manifest.write_text(json.dumps(self.desc))
        (self.root/"deploy.json").write_text('{"models":[]}')
        with self.assertRaisesRegex(ValueError, "local"):
            DecoderArtifacts(self.root, self.host)


class ActivityTest(unittest.TestCase):
    def setUp(self):
        self.lines = []
        for i in range(4):
            t = i * 10000
            entry = "feedback" if i % 2 else "gather_prompt"
            self.lines.extend([f"{t} {t+1000} graph::{entry}()",
                               f"{t+1500} {t+3500} void graph::tiled_projection<4>(int)",
                               f"{t+4000} {t+5000} graph::argmax_token()"])

    def test_prompt_packets_and_legacy_page_gathers(self):
        for width, pages in ((16, 1), (512, 2), (512, 32)):
            lines = [line.replace("gather_prompt()", f"gather_prompt<{width}>()") for line in self.lines]
            report = summarize(lines, 1, 1, gathers=[pages])
            self.assertEqual(report["prefill"]["mean_request"]["launches"]["gather_prompt"], 1)
            with self.assertRaisesRegex(ValueError, "packet capacity"):
                summarize(lines, 1, 1, gathers=[2 if pages == 1 else 1])
        with self.assertRaisesRegex(ValueError, "missing prompt gather"):
            summarize(self.lines, 1, 1, gathers=[2])
        mixed = self.lines.copy()
        mixed.insert(1, "1000 1100 graph::gather_prompt<16>()")
        with self.assertRaisesRegex(ValueError, "missing prompt gather"):
            summarize(mixed, 1, 1, gathers=[2])

    def test_separate_phases_and_warmup(self):
        self.lines[1] = "1500 1700 graph::warmup_only()"
        report = summarize(self.lines[::-1], 1, 1)
        for phase, start in (("prefill", "gather_prompt"), ("decode", "feedback")):
            row = report[phase]
            self.assertEqual(row["mean_kernel_us"], {start: 1, "tiled_projection": 2, "argmax_token": 1})
            self.assertEqual(row["mean_gap_us"], 1)
            self.assertEqual(row["mean_span_us"], 5)

    def test_explicit_copy_windows(self):
        trace = self.lines + ["memcpy-v1", "1 100 copy 1 128", "25000 26000 copy 2 8",
                              "31000 31200 copy 8 16", "35000 35200 copy 2 4"]
        kernels, copies = split_activity(trace)
        report = summarize(kernels, 1, 1, copies=copies)
        self.assertEqual(report["prefill"]["mean_request"]["copy_count"], 0)
        decode = report["decode"]["mean_request"]
        self.assertEqual((decode["copy_count"], decode["copy_bytes"]), (1, 16))
        self.assertEqual(decode["kernel_fraction"], 0.8)
        with self.assertRaisesRegex(ValueError, "boundary"):
            summarize(kernels, 1, 1, copies=[(29900, 30100, 2, 4)])
        for bad in (self.lines, trace + ["memcpy-v1"], trace + ["10 9 copy 1 4"]):
            with self.assertRaises(ValueError):
                split_activity(bad)

    def test_shared_kernels_and_argument_namespaces(self):
        rows = self.lines.copy()
        op = "tiled_projection<12, true, muxrt::cuda::projection::ContiguousRows>"
        rows[7] = f"21500 23500 void muxrt::cuda::projection::{op}(graph::History)"
        rows[10] = "31500 33500 void muxrt::cuda::bf16_detail::rms_rows<true>(int)"
        report = summarize(rows, 1, 1)
        self.assertIn(op.replace(" ", ""), report["prefill"]["mean_request"]["specializations"])
        self.assertEqual(report["decode"]["mean_kernel_us"]["rms_rows"], 2)
        rows[9] = "30000 31000 void graph::feedback(graph::TokenRows<int>, unsigned int)"
        self.assertEqual(summarize(rows, 1, 1)["decode"]["mean_kernel_us"]["feedback"], 1)
        rows[7] = "21500 23500 void other::compute(graph::TokenRows<__nv_bfloat16>)"
        with self.assertRaises(ValueError):
            summarize(rows, 1, 1)

    def test_partial_greedy_scan_is_part_of_sampling(self):
        scan = "23500 23900 void muxrt::cuda::greedy::argmax<true, __nv_bfloat16>(int)"
        report = summarize([*self.lines, scan], 1, 1)
        self.assertEqual(report["prefill"]["mean_sampling_us"], 1.4)
        self.assertEqual(report["decode"]["mean_sampling_us"], 1)
        self.assertEqual(report["prefill"]["steps"], 1)
        for bad in (scan.replace("true", "false"), scan.replace("__nv_bfloat16", "float"),
                    scan.replace("23500 23900", "21100 21400")):
            with self.assertRaises(ValueError):
                summarize([*self.lines, bad], 1, 1)

    def test_final_query_tracks_absolute_positions_after_prompt_cut(self):
        graph = dict(nodes=[dict(op="causal_gqa", width=64), dict(op="causal_gqa", width=128)],
                     prefix=dict(last_rows=["n1"], prompt_tail=1))
        audit = PrefillAttention(graph, [16, 8])
        self.assertEqual(audit.expected, [[(0, 16, 64, 8)], [(16, 8, 64, 8), (23, 1, 128, 1)]])

    def test_decode_attention_by_context_and_width(self):
        def measure(first, second, width=128, prompt=127):
            graph = dict(nodes=[dict(op="input"), dict(op="causal_gqa", width=width)])
            events = self.lines.copy()
            for index, variant in ((4, first), (10, second)):
                if variant:
                    events[index] = events[index].split("void")[0]+f"void graph::causal_attention{variant}(int)"
            return summarize(events, 1, 1, attention=DecodeAttention(graph, prompt))["decode_attention"]
        for params, width, staged in (("<1,128>", 128, 128), ("<1,true>", 64, 64),
                                      ("<1,64>", 64, 64), ("<1,false>", 128, 0), ("<1,0>", 64, 0)):
            self.assertEqual(measure(params, params, width), [
                dict(context=128, head_width=width, staged_width=staged, launches=1, kernel_us=2)])
        self.assertEqual(measure("<1,128,0>", "<1,128,0>"), measure("<1,128>", "<1,128>"))
        for width in (64, 128):
            fast = f"<1,{width},512>"
            self.assertEqual(measure(fast, fast, width, 191)[0]["softmax_threads"], 512)
            for prompt in (190, 1024):
                with self.assertRaises(ValueError):
                    measure(fast, fast, width, prompt)
            with self.assertRaises(ValueError):
                measure(fast, f"<1,{width},0>", width, 511)
        for params in ("<1,64>", "<1,true>", "<8,0>", "", "<1,0>"):
            with self.assertRaises(ValueError):
                measure("<1,128>", params)

    def test_direct_attention_has_no_value_stage(self):
        graph = dict(nodes=[dict(op="causal_gqa", width=64)])
        lines = self.lines.copy()
        for i in (4, 10):
            lines[i] = lines[i].split("void")[0]+"void graph::direct_attention<64>(int)"
        result = summarize(lines, 1, 1, attention=DecodeAttention(graph, 127))
        self.assertEqual(result["decode_attention"], [dict(context=128, head_width=64, staged_width=0,
                                                          direct_width=64, launches=1, kernel_us=2)])
        request = result["decode"]["mean_request"]
        self.assertEqual(request["kernel_us"]["causal_attention"], 2)
        self.assertEqual(request["specializations"]["direct_attention<64>"]["launches"], 1)
        for width, prompt in ((64, 128), (128, 32)):
            bad = dict(nodes=[dict(op="causal_gqa", width=width)])
            with self.assertRaisesRegex(ValueError, "short direct"):
                summarize(lines, 1, 1, attention=DecodeAttention(bad, prompt))
        audit = PrefillAttention(graph, [7])
        audit.observe(0, True, "direct_attention", "<64>", 1000)
        audit.observe(0, True, "argmax_token", "", 1000)
        self.assertEqual(audit.report(1)[0]["direct_width"], 64)
        with self.assertRaisesRegex(ValueError, "unstable"):
            audit.observe(0, True, "causal_attention", "<1,0,0>", 1000)
        with self.assertRaisesRegex(ValueError, "short direct"):
            PrefillAttention(graph, [8]).observe(0, True, "direct_attention", "<64>", 1000)

    def test_parallel_prompt_tail_binding(self):
        graph = dict(nodes=[dict(op="causal_gqa", width=64)])
        def record(block, tail):
            audit = PrefillAttention(graph, [block])
            audit.observe(0, True, "causal_attention", "<8,64,0>", 1000)
            audit.observe(0, True, "causal_attention", tail, 500)
            audit.observe(0, True, "argmax_token", "", 0)
            return audit.report(1)
        self.assertEqual(record(193, "<1,64,512>")[1]["softmax_threads"], 512)
        for length, tail in [(185, "<1,64,512>"), (194, "<1,64,512>"), (193, "<1,128,512>"),
                             (193, "<1,64,256>")]:
            with self.subTest(length=length, tail=tail), self.assertRaises(ValueError):
                record(length, tail)

    def test_grouped_prefill_and_tail(self):
        graph = dict(nodes=[dict(op="causal_gqa", width=128)])
        def run(first, second, tail="<1,128>"):
            events = self.lines.copy()
            for i, variant in ((1, first), (7, second)):
                events[i] = events[i].split("void")[0]+f"void graph::causal_attention{variant}(int)"
                if tail:
                    t = 3600 if i == 1 else 23600
                    events.append(f"{t} {t+100} void graph::causal_attention{tail}(int)")
            return summarize(events, 1, 1, prefill_attention=PrefillAttention(graph, [17]))["prefill_attention"]
        groups, tail = run("<8,128>", "<8,128>")
        self.assertEqual(groups, dict(first=0, rows=16, head_width=128, queries=8, fixed_width=128,
                                      launches=1, kernel_us=2))
        self.assertEqual(tail["first"], 16)
        self.assertEqual(tail["rows"], 1)
        self.assertEqual(run("<8,0>", "<8,0>")[0]["fixed_width"], 0)
        for args in (("<8,64>", "<8,64>"), ("<8,0>", "<8,128>"), ("<8,0>", "<8,0>", "")):
            with self.assertRaises(ValueError):
                run(*args)

    def test_reject_incomplete_or_overlapping_runs(self):
        for lines in (self.lines[:-1], self.lines+["incomplete"], self.lines[1:],
                      self.lines+["10 900 graph::compute()"], self.lines[3:]):
            with self.assertRaises(ValueError):
                summarize(lines, 1, 1)

    def test_overlap_partition_and_order_independent_counts(self):
        rows = self.lines + ["31600 33000 graph::rotate()", "32000 32800 graph::rotate()",
                             "12000 13200 graph::rotate()"]  # Warmup is excluded.
        with self.assertRaisesRegex(ValueError, "non-overlapping"):
            summarize(rows, 1, 1)
        report = summarize(rows[::-1], 1, 1, decode_overlap=True, copies=[])
        decode = report["decode"]
        req = decode["mean_request"]
        self.assertEqual(decode["mean_gap_us"], 1)
        self.assertEqual(req["kernel_union_us"], 4)
        self.assertEqual(req["kernel_fraction"], .8)
        self.assertEqual(req["peak_concurrency"], 3)
        self.assertEqual(req["overlap_us"], 1.4)
        self.assertEqual(req["overlap_by_kernels_us"], {
            "rotate+tiled_projection": .6, "rotate+rotate+tiled_projection": .8})
        self.assertEqual(req["kernel_us"]["rotate"], 2.2)
        with self.assertRaisesRegex(ValueError, "cannot qualify"):
            qualify(report, report)

    def test_overlap_rejects_crossing_turns_or_ambiguous_bindings(self):
        for bad in ("22000 22500 graph::rotate()", "24999 31000 graph::rotate()",
                    "33000 37000 graph::rotate()", "incomplete"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                summarize(self.lines+[bad], 1, 1, decode_overlap=True)
        with self.assertRaisesRegex(ValueError, "launch order"):
            summarize(self.lines, 1, 1, bindings=[[], []], decode_overlap=True)

    def test_overlap_without_concurrent_launches(self):
        result = summarize(self.lines, 1, 1, decode_overlap=True)["decode"]["mean_request"]
        self.assertEqual(result["peak_concurrency"], 1)
        self.assertEqual(result["overlap_us"], 0)

    def test_attention_arithmetic_matches_worker_templates(self):
        graph = dict(nodes=[dict(op="causal_sdpa", width=64), dict(op="causal_gqa", width=64)])
        pre = PrefillAttention(graph, [9])
        for params in ("<8, 0, 0, true>", "<1,0,0,true>", "<8,64,0,false>", "<1,0,0,false>"):
            pre.observe(0, True, "causal_attention", params, 100)
        pre.observe(0, True, "argmax_token", "", 20)
        dec = DecodeAttention(graph, 16)
        with self.assertRaisesRegex(ValueError, "SDPA"):
            dec.observe(0, True, "causal_attention", "<1,0,0,false>", 100)
        dec.observe(0, True, "causal_attention", "<1,0,0,true>", 100)
        with self.assertRaisesRegex(ValueError, "specialization"):
            dec.observe(0, True, "causal_attention", "<1,0,0,true>", 100)
        dec.observe(0, True, "causal_attention", "<1,64,0,false>", 100)

    def test_specializations_preserve_totals(self):
        self.lines[7] = "21500 23500 void graph::causal_attention<8>(int)"
        self.lines[10] = "31500 33500 void graph::causal_attention<1>(int)"
        self.lines.append("23700 23900 void graph::causal_attention<1>(int)")
        report = summarize(self.lines, 1, 1)
        prefill = report["prefill"]["mean_request"]
        self.assertEqual(prefill["launches"]["causal_attention"], 2)
        self.assertEqual(prefill["kernel_us"]["causal_attention"], 2.2)
        self.assertEqual(prefill["specializations"], {
            "causal_attention<8>": dict(launches=1, kernel_us=2),
            "causal_attention<1>": dict(launches=1, kernel_us=0.2)})
        self.assertEqual(report["decode"]["mean_request"]["specializations"],
                         {"causal_attention<1>": dict(launches=1, kernel_us=2)})

    def test_weight_setup_and_layouts(self):
        rows = self.lines.copy()
        rows[0] = "500 1000 graph::gather_prompt()"
        rows[7] = "21500 23500 void graph::tiled_projection<4, true>(int)"
        rows[10] = "31500 33500 void graph::tiled_projection<8, false>(int)"
        report = summarize(["0 250 graph::pack_projection()", *rows], 1, 1)
        self.assertEqual(report["setup"]["pack_projection"], dict(launches=1, kernel_us=0.25))
        self.assertIn("tiled_projection<4,true>", report["prefill"]["mean_request"]["specializations"])
        self.assertIn("tiled_projection<8,false>", report["decode"]["mean_request"]["specializations"])
        with self.assertRaisesRegex(ValueError, "packing during inference"):
            summarize([*rows, "23600 23700 graph::pack_projection()"], 1, 1)

    def test_wide_weight_setup(self):
        rows = ["0 100 graph::pack_projection_wide()", "100 200 graph::pack_projection_wide()",
                "200 300 graph::pack_projection_wide()", "500 1000 graph::gather_prompt()", *self.lines[1:]]
        setup = summarize(rows, 1, 1)["setup"]
        self.assertEqual(setup["pack_projection_wide"], dict(launches=3, kernel_us=0.3))
        weights = {"w0": dict(layout="packed", staging_bytes=4096),
                   "w1": dict(layout="packed", staging_bytes=2048)}
        mapping = dict(projection_layouts=dict(weights=weights))
        graph = dict(constants=dict(w0=dict(shape=[48, 64]), w1=dict(shape=[16, 64])))
        self.assertEqual(verify_packing(setup, graph, mapping),
                         dict(weights=2, staging_bytes=4096, copy_back_bytes=8192))
        for size in (0, True, 17, 8192, 2048):
            weights["w0"]["staging_bytes"] = size
            with self.assertRaises(ValueError):
                verify_packing(setup, graph, mapping)
        with self.assertRaisesRegex(ValueError, "packing during inference"):
            summarize([*self.lines, "23600 23700 graph::pack_projection_wide()"], 1, 1)

    def test_prompt_tail_changes_only_intermediate_blocks(self):
        graph = dict(prefix=dict(prompt_tail=2), nodes=[dict(op="embedding"), dict(op="linear"),
                     dict(op="causal_gqa", width=64), dict(op="linear")])
        attention = PrefillAttention(graph, [16, 4])
        self.assertEqual(attention.expected, [[], [(16, 4, 64, 1)]])
        phases = dict(prefill=dict(nodes=[dict(id="n2", op="causal_gqa.2"), dict(id="n3", op="linear.3")]))
        early = [dict(node=0, rows=16), dict(node=2, rows=0, skipped_prompt_tail=True),
                 dict(node=3, rows=0, skipped_prompt_logits=True)]
        final = [dict(node=0, rows=4), dict(node=3, packed=True, projection_kernel="tiled_projection",
                 tiles=4, rows=1, input_columns=64, columns=256)]
        trace = [dict(phase="prefill", resources=dict(operators=ops)) for ops in (early, final)]
        self.assertEqual(binding_schedule(trace, phases, [16, 4], 0, True, 2)[0], [])
        early.pop(1)
        with self.assertRaisesRegex(ValueError, "prompt tail"):
            binding_schedule(trace, phases, [16, 4], 0, True, 2)

    def test_projection_timing_by_observed_shape(self):
        op = dict(node=9, packed=True, projection_kernel="tiled_projection", tiles=4,
                  rows=1, input_columns=64, columns=256)
        phases = {k: dict(nodes=[dict(op="linear.9", id="n9")]) for k in ("prefill", "decode")}
        trace = [dict(phase=k, resources=dict(operators=[dict(node=0, rows=r), op]))
                 for k, r in zip(phases, (8, 1))]
        schedule = binding_schedule(trace, phases, [8], 1)
        marker = dict(node=9, rows=0, skipped_prompt_logits=True)
        early = dict(phase="prefill", resources=dict(operators=[dict(node=0, rows=8), marker]))
        self.assertEqual(binding_schedule([early, *trace], phases, [8, 8], 1, True), [[], *schedule])
        for node, enabled in ((8, True), (9, False)):
            marker["node"] = node
            with self.assertRaisesRegex(ValueError, "omission"):
                binding_schedule([early, *trace], phases, [8, 8], 1, enabled)
        name = "tiled_projection<4,true,muxrt::cuda::projection::ContiguousRows>"
        rows = [line.replace("tiled_projection<4>", name) for line in self.lines]
        report = summarize(rows, 1, 1, bindings=schedule)
        self.assertEqual(report["verified_projections"], [
            dict(phase=k, kernel=name, rows=1, inputs=64, outputs=256,
                 nodes=[9], launches_per_request=1, kernel_us_per_request=2) for k in phases])
        with self.assertRaisesRegex(ValueError, "projection mismatch"):
            summarize(self.lines, 1, 1, bindings=schedule)
        with self.assertRaisesRegex(ValueError, "missing projection"):
            summarize(rows[:-2]+rows[-1:], 1, 1, bindings=schedule)
        with self.assertRaisesRegex(ValueError, "single-stream"):
            projection_symbol(dict(op, projection_requests=2))
        with self.assertRaisesRegex(ValueError, "reordered"):
            binding_schedule(trace, phases, [7], 1)
        op["node"] = 1
        with self.assertRaisesRegex(ValueError, "reordered"):
            binding_schedule(trace, phases, [8], 1)

    def test_projection_specializations(self):
        op = dict(projection_kernel="gated_projection", packed=True, groups=4, tiles=6)
        self.assertEqual(projection_symbol(op),
                         "gated_projection<4,6,muxrt::cuda::projection::ContiguousRows>")
        with self.assertRaisesRegex(ValueError, "invalid projection layout"):
            projection_symbol(dict(op, packed=False))
        self.assertEqual(projection_symbol(dict(projection_kernel="projection", packed=False)), "projection")
        self.assertEqual(projection_symbol(dict(projection_kernel="block_projection", packed=False)),
                         "block_projection<false>")

    def test_three_projection_variants(self):
        op = dict(projection_kernel="block_projection", groups=8, packed=True, rows=65,
                  input_columns=256, columns=256, selection="restored",
                  medians_ms=[0.3, 0.2, 0.1], candidate=2)
        for groups in (4, 8):
            binding = dict(op, groups=groups)
            trace = [dict(resources=dict(operators=[binding]))]
            item, = projection_choices(trace)
            self.assertEqual(item["kernel"], f"block_projection<true,{groups}>")
            self.assertEqual(item["candidate"], 2)
        for bad in (dict(groups=1), dict(groups=4.0), dict(packed=False)):
            with self.assertRaisesRegex(ValueError, "invalid projection groups"):
                projection_symbol(dict(op, **bad))

    def test_eight_output_projection(self):
        op = dict(rows=1, input_columns=1024, columns=1024, packed=True, selection="miss",
                  projection_kernel="narrow_projection", tiles=16)
        self.assertEqual(projection_symbol(op), "narrow_projection<16>")
        prompt = dict(op, rows=16, projection_kernel="narrow_prompt")
        block = dict(op, rows=512, projection_kernel="narrow_block", groups=4)
        self.assertEqual(projection_symbol(prompt), "narrow_prompt<16>")
        pair = dict(prompt, rows=96, projection_kernel="paired_prompt")
        self.assertEqual(projection_symbol(pair), "paired_prompt<16>")
        self.assertEqual(shape_key(dict(rows=96, inputs=1024, outputs=1024, kernel=projection_symbol(pair))),
                         (96, 1024, 1024, False, True))
        self.assertEqual(projection_symbol(dict(pair, input_columns=576, tiles=12)), "paired_prompt<12>")
        for bad in (dict(rows=95), dict(rows=True), dict(columns=48), dict(tiles=12), dict(tiles=32)):
            with self.assertRaises(ValueError):
                projection_symbol(dict(pair, **bad))
        self.assertEqual(projection_symbol(block), "narrow_block<4>")
        column = dict(block, projection_kernel="column_block", input_columns=3072, rows=511)
        self.assertEqual(projection_symbol(column), "column_block<4>")
        for bad in (dict(rows=480), dict(input_columns=2048), dict(columns=65536*32), dict(groups=8)):
            with self.assertRaises(ValueError):
                projection_symbol(dict(column, **bad))
        for k, depth in ((512, 32), (768, 24), (1024, 32), (1536, 24), (3072, 24)):
            self.assertEqual(projection_symbol(dict(prompt, input_columns=k, tiles=depth)),
                             f"narrow_prompt<{depth}>")
        for bad in (dict(op, tiles=32), dict(prompt, tiles=24), dict(prompt, tiles=32, input_columns=1536),
                    dict(prompt, tiles=32, input_columns=576)):
            with self.assertRaisesRegex(ValueError, "eight-output"):
                projection_symbol(bad)
        for k in (512, 576, 768, 960, 1536, 1728):
            depth = 16 if k % 256 == 0 else 12
            for template, tile in ((op, 4), (op, depth), (prompt, depth)):
                self.assertEqual(projection_symbol(dict(template, input_columns=k, tiles=tile)),
                                 f"{template['projection_kernel']}<{tile}>")
            self.assertEqual(projection_symbol(dict(block, input_columns=k)), "narrow_block<4>")
        self.assertEqual(projection_symbol(dict(op, tiles=8)), "narrow_projection<8>")
        for bad in (dict(op, packed=False), dict(op, input_columns=704), dict(op, rows=2),
                    dict(op, input_columns=576), dict(op, input_columns=384, tiles=4),
                    dict(op, input_columns=512, tiles=8), dict(prompt, input_columns=768, tiles=12),
                    dict(op, columns=1008), dict(prompt, tiles=4), dict(block, groups=2)):
            with self.assertRaisesRegex(ValueError, "eight-output"):
                projection_symbol(bad)
        regular = dict(op, projection_kernel="tiled_projection")
        trace = [dict(resources=dict(operators=[op, regular, block, prompt]))]
        self.assertEqual(len(projection_choices(trace)), 4)

    def test_decode_reduction_depth(self):
        def audit(op):
            return projection_choices([dict(resources=dict(operators=[op]))])
        for k, depths in ((512, (4, 16, 32)), (576, (36, 12, 4))):
            op = dict(rows=1, input_columns=k, columns=192, packed=True, selection="restored", multiprocessors=36,
                      projection_kernel="narrow_projection", tiles=k//16, candidate=0, medians_ms=[1, 2, 3])
            for i, tile in enumerate(depths):
                times = [1 if j == i else 2 for j in range(3)]
                choice, = audit(dict(op, tiles=tile, candidate=i, medians_ms=times))
                self.assertEqual(choice["kernel"], f"narrow_projection<{tile}>")
            self.assertEqual(len(audit(dict(op, tiles=4, medians_ms=[1, 2]))), 1)
            for bad in (dict(candidate=1), dict(input_columns=2*k), dict(medians_ms=[1, 2]),
                        dict(tiles=4, candidate=1), dict(medians_ms=[1, 2, 3, 4])):
                with self.assertRaises(ValueError):
                    audit(dict(op, **bad))

        self.assertEqual(len(audit(dict(op, columns=1152, selection="miss"))), 1)
        self.assertEqual(len(audit(dict(op, columns=1184, tiles=4, selection="miss"))), 1)
        self.assertEqual(len(audit(dict(op, columns=1184, candidate=2, medians_ms=[3, 2, 1]))), 1)
        for bad in (dict(input_columns=512, tiles=32), dict(columns=1184),
                    dict(columns=1152, multiprocessors=35), dict(multiprocessors=True)):
            with self.assertRaises(ValueError):
                audit(dict(op, selection="miss", **bad))

    def test_column_grid_uses_existing_block_slot(self):
        op = dict(rows=481, input_columns=3072, columns=1024, packed=True, selection="restored",
                  projection_kernel="column_block", groups=4, candidate=0, medians_ms=[0.01, 0.02, 0.03])

        def choices(**updates):
            return projection_choices([dict(resources=dict(operators=[dict(op, **updates)]))])

        self.assertEqual(choices()[0]["kernel"], "column_block<4>")
        self.assertEqual(choices(columns=256, candidate=1)[0]["candidate"], 1)
        self.assertEqual(choices(input_columns=3264, medians_ms=[1, 2])[0]["candidate"], 0)
        for bad in (dict(candidate=1), dict(candidate=2), dict(medians_ms=[1, 2]), dict(columns=256)):
            with self.assertRaises(ValueError):
                choices(**bad)

    def test_paired_load_depth_requires_matching_calibration(self):
        op = dict(rows=128, input_columns=1536, columns=576, packed=True, selection="restored",
                  projection_kernel="paired_prompt", tiles=12, candidate=0, medians_ms=[0.013, 0.02, 0.014])

        def choices(**updates):
            return projection_choices([dict(resources=dict(operators=[dict(op, **updates)]))])

        self.assertEqual(choices()[0]["kernel"], "paired_prompt<12>")
        self.assertEqual(choices(input_columns=1024, tiles=8, candidate=2)[0]["kernel"], "paired_prompt<8>")
        self.assertEqual(choices(tiles=16, medians_ms=[1, 2])[0]["candidate"], 0)
        self.assertEqual(choices(rows=512, candidate=1)[0]["candidate"], 1)
        for bad in (dict(tiles=8), dict(input_columns=512, tiles=16), dict(medians_ms=[1, 2]),
                    dict(candidate=1), dict(rows=512), dict(medians_ms=[1, 2, 3, 4]),
                    dict(input_columns=1024, tiles=8, candidate=0),
                    dict(input_columns=1024, tiles=8, selection="miss"),
                    dict(input_columns=1024, tiles=16, candidate=2)):
            with self.assertRaises(ValueError):
                choices(**bad)

    def test_short_prompt_cache_requires_corresponding_depth(self):
        op = dict(rows=16, input_columns=1024, columns=1024, packed=True, selection="restored",
                  projection_kernel="narrow_prompt", tiles=32, candidate=1, medians_ms=[0.01, 0.009])
        def choices(**updates):
            return projection_choices([dict(resources=dict(operators=[dict(op, **updates)]))])
        self.assertEqual(choices()[0]["candidate"], 1)
        self.assertEqual(choices(tiles=16, candidate=0)[0]["candidate"], 0)
        for bad in (dict(rows=32), dict(selection="miss"), dict(candidate=0),
                    dict(tiles=16), dict(medians_ms=[1, 2, 3])):
            with self.assertRaises(ValueError):
                choices(**bad)

    def test_prompt_gate_choices(self):
        gate = dict(selection="restored", rows=64, input_columns=1024, columns=3072,
                    projection_kernel="gated_projection", packed=True, groups=2, tiles=2,
                    medians_ms=[0.03, 0.04, 0.05], candidate=0)
        def read(*ops):
            return projection_choices([dict(resources=dict(operators=ops))])
        decode = dict(gate, rows=1, groups=1, tiles=4, medians_ms=[0.01, 0.02])
        self.assertEqual(len(read(gate, decode)), 2)
        self.assertEqual(read(dict(gate, groups=4, input_columns=576, tiles=6))[0]["rows"], 64)
        for patch in (dict(groups=4), dict(rows=16), dict(tiles=4), dict(input_columns=1000),
                      dict(projection_kernel="split_gate"), dict(medians_ms=[0.03, 0.04])):
            with self.subTest(patch=patch), self.assertRaisesRegex(ValueError, "prompt gate"):
                read(dict(gate, **patch))

    def test_cached_projection_choices(self):
        op = dict(selection="restored", rows=1, input_columns=128, columns=512,
                  medians_ms=[0.1, 0.05], candidate=1, packed=True,
                  projection_kernel="tiled_projection", tiles=4)
        def read(*ops):
            return projection_choices([dict(resources=dict(operators=ops))])
        self.assertEqual(len(read(op, op)), 1)
        gate = dict(op, projection_kernel="gated_projection", groups=1, tiles=8)
        self.assertEqual(len(read(op, gate, gate)), 2)
        split = dict(op, projection_kernel="split_gate")
        self.assertEqual(read(split)[0]["kernel"], "split_gate<4>")
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            read(gate, split)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            read(gate, dict(gate, tiles=4))
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            read(op, dict(op, projection_kernel="block_projection"))
        self.assertEqual(read(dict(op, selection="miss"))[0]["status"], "miss")
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            read(op, dict(op, candidate=0))
        for times in ([0, 1], [1, float("nan")], [1]):
            with self.assertRaisesRegex(ValueError, "invalid projection timing"):
                read(dict(op, medians_ms=times))

    def test_independent_projection_qualification(self):
        row = dict(phase="decode", rows=1, inputs=576, outputs=192, launches_per_request=15,
                   kernel="default", nodes=[2], kernel_us_per_request=100)
        base = dict(hardware="device", host_sha256="host", worker_sha256="worker", weights_sha256="weights",
                    graph_sha256="graph", plan_sha256="plan", prompt_tokens=16, decode_steps=15, generated=[1, 2],
                    measured_requests=4, verified_projections=[row])
        def trial(**changes):
            return dict(base, verified_projections=[dict(row, kernel="alternate", **changes)])
        self.assertFalse(qualify(base, base)["accepted"])
        self.assertTrue(qualify(base, trial(kernel_us_per_request=94))["accepted"])
        self.assertFalse(qualify(base, trial(kernel_us_per_request=95))["accepted"])
        self.assertFalse(qualify(base, trial(kernel_us_per_request=90), 10)["accepted"])
        for bad in (4, 100, True):
            with self.assertRaises(ValueError):
                qualify(base, trial(kernel_us_per_request=90), bad)
        self.assertFalse(qualify(base, trial(kernel_us_per_request=106))["accepted"])
        with self.assertRaisesRegex(ValueError, "changed plan_sha256"):
            qualify(base, dict(base, plan_sha256="other"))
        with self.assertRaisesRegex(ValueError, "changed generated"):
            qualify(base, dict(base, generated=[0, 2]))
        with self.assertRaisesRegex(ValueError, "sites changed"):
            qualify(base, trial(nodes=[3]))

    def test_record_binding(self):
        op = dict(selection="restored", rows=1, input_columns=128, columns=512,
                  medians_ms=[0.1, 0.05], candidate=1, packed=True,
                  projection_kernel="tiled_projection", tiles=4)
        def read(name, records=True):
            trace = [dict(resources=dict(operators=[dict(op, timing_record=name)]))]
            return projection_choices(trace, records=records)[0]
        self.assertEqual(read("123.bin")["record"], "123.bin")
        self.assertNotIn("record", read("123.bin", False))
        for name in ("../2.bin", "/tmp/x", None, "3.bin.tmp", "3.bin\n"):
            with self.assertRaises(ValueError):
                read(name)

    def test_dispatch_requires_independent_gain(self):
        dims = dict(rows=1, inputs=128, outputs=512)
        row = dict(**dims, candidate=1, status="restored", kernel="split_gate<4>", medians_ms=[1, .9])
        change = dict(**dims, candidate=row["kernel"], passed=True, before_us=100, after_us=90)
        verdict = dict(accepted=True, minimum_gain_percent=5, changes=[change])
        report = dict(qualification=verdict, multiprocessors=36,
                      projection_choices=[row, dict(status="miss")])
        self.assertEqual(dispatch_policy(report)["choices"], {'["packed",1,128,512,true]': 1})
        with self.assertRaises(ValueError):
            dispatch_policy(dict(report, projection_choices=[]))
        change["after_us"] = 99
        with self.assertRaises(ValueError):
            dispatch_policy(report)
        verdict["accepted"] = False
        self.assertIsNone(dispatch_policy(report))

    def test_prune_and_verify_restart(self):
        dims = dict(rows=1, inputs=128, outputs=512)
        linear = dict(**dims, record="1.bin", candidate=1, status="restored", kernel="tiled_projection<4>")
        gate = dict(linear, record="2.bin", kernel="split_gate<4>")
        changes = [dict(**dims, candidate=r["kernel"], passed=True) for r in (linear, gate)]
        # Any failure excludes the linear shape even if it won in another phase.
        changes.append(dict(changes[0], passed=False))
        report = dict(qualification=dict(changes=changes), projection_choices=[linear, gate])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = root/"kernel-timings"
            records.mkdir()
            for name in ("1.bin", "2.bin", "3.bin"):
                (records/name).write_bytes(b"private")
            expected = shortlist(report, root, root/"filtered")
            files = root/"filtered/kernel-timings"
            self.assertEqual([p.name for p in files.iterdir()], ["2.bin"])
            self.assertEqual((files/"2.bin").read_bytes(), b"private")
            missed = dict(**dims, status="miss", kernel="tiled_projection<12>")
            check_shortlist([missed, gate], expected)
            for bad in ([linear, gate], [missed], [missed, dict(gate, candidate=0)]):
                with self.assertRaises(ValueError):
                    check_shortlist(bad, expected)
            changes[1]["passed"] = False
            self.assertIsNone(shortlist(report, root, root/"none"))
            self.assertFalse((root/"none").exists())
            gate["record"] = "1.bin"
            with self.assertRaisesRegex(ValueError, "duplicate"):
                shortlist(report, root, root/"dup")

    def test_multiple_prompt_blocks(self):
        lines = []
        for turn in range(6):
            start = turn*1000
            op = "feedback" if turn % 3 == 2 else "gather_prompt"
            lines.extend([f"{start} {start+200} graph::{op}()",
                          f"{start+300} {start+500} graph::argmax_token()"])
        report = summarize(lines, 1, 1, prefill=2)
        self.assertEqual(report["prefill"]["steps"], 2)
        prompt = report["prefill"]["mean_request"]
        self.assertEqual(prompt["span_us"], 1.5)
        self.assertEqual(prompt["inter_step_gap_us"], 0.5)
        self.assertEqual(prompt["kernel_us"]["gather_prompt"], 0.4)
        self.assertEqual(prompt["launches"]["argmax_token"], 2)
        with self.assertRaisesRegex(ValueError, "sampling boundary"):
            summarize(lines, 1, 1, prefill=2, skip_prompt_logits=True)
        skipped = [line.replace("argmax_token", "clear_feedback") if i%6 == 1 else line
                   for i, line in enumerate(lines)]
        result = summarize(skipped, 1, 1, prefill=2, skip_prompt_logits=True)
        self.assertEqual(result["prefill"]["mean_request"]["launches"]["clear_feedback"], 1)
        with self.assertRaisesRegex(ValueError, "sampling boundary"):
            summarize(skipped, 1, 1, prefill=2)
        self.assertEqual(report["decode"]["mean_request"]["span_us"], 0.5)
        self.assertEqual(report["decode"]["steps"], 1)
        with self.assertRaises(ValueError):
            summarize(lines, 1, 2, prefill=1)

    def test_deferred_page_directory(self):
        target = dict(state_spec=dict(groups=[dict(format="paged-rows-v1-16-"+k) for k in ("k", "sample")]),
                      execution_plan=dict(states=dict(k=dict(group=0), sample=dict(group=1))))
        self.assertEqual(page_schedule(target, [31], 3, "deferred"), [0, 0, 2, 0])
        self.assertEqual(page_schedule(target, [32, 16, 7], 1, "eager"), [2, 2, 2, 0])
        self.assertEqual(page_schedule(target, [12, 4, 16], 1, "deferred"), [0, 0, 2, 2])
        with self.assertRaisesRegex(ValueError, "invalid page run"):
            page_schedule(target, [12, 5], 1, "deferred")
        target["execution_plan"]["states"]["sample"]["group"] = 0
        with self.assertRaisesRegex(ValueError, "one paged group"):
            page_schedule(target, [8], 1, "deferred")
        with self.assertRaisesRegex(ValueError, "incomplete page schedule"):
            summarize(self.lines, 1, 1, page_maps=[0])
        with self.assertRaisesRegex(ValueError, "mapping mismatch"):
            summarize(self.lines, 1, 1, page_maps=[0, 2])
        summarize(self.lines, 1, 1, page_maps=[0, 0])

    def test_gap_group_uses_following_step(self):
        lines = []
        for i in range(12):
            start = i*1000
            op = "feedback" if i % 4 else "gather_prompt"
            lines.append(f"{start} {start+100} graph::{op}()")
            if i % 4 == 2:
                for t in (100, 200):
                    lines.append(f"{start+t} {start+t+100} graph::map_pages()")
            end = 700 if i == 5 else 500
            lines.append(f"{start+300} {start+end} graph::argmax_token()")
        report = summarize(lines, 2, 3)
        summarize(lines, 2, 3, page_maps=[0, 0, 2, 0])
        with self.assertRaisesRegex(ValueError, "mapping mismatch"):
            summarize(lines, 2, 3, page_maps=[0, 2, 0, 0])
        gaps = report["decode"]["step_gaps"]
        self.assertEqual(gaps["with_map_pages"], dict(count=2, total_us=0.8,
                         median_us=0.4, p95_us=0.5, max_us=0.5))
        self.assertEqual(gaps["without_map_pages"]["total_us"], 1)
        self.assertEqual(report["prefill"]["step_gaps"]["without_map_pages"]["count"], 0)

    def test_repeated_decode_span(self):
        lines = []
        for i in range(9):
            start = i*1000
            op = "feedback" if i % 3 else "gather_prompt"
            lines.extend([f"{start} {start+200} graph::{op}()",
                          f"{start+300} {start+500} graph::argmax_token()"])
        decode = summarize(lines, 2, 2)["decode"]["mean_request"]
        self.assertEqual(decode["span_us"], 1.5)
        self.assertEqual(decode["inter_step_gap_us"], 0.5)
        self.assertEqual(decode["launches"]["feedback"], 2)

    def test_prompt_block_spans_multiple_gathers(self):
        from axonmill.compilers.graph_profile import prompt_blocks
        self.assertEqual(prompt_blocks(512, 128), [128]*4)
        self.assertEqual(prompt_blocks(67, 17), [17, 15, 17, 15, 3])
        rows = [*self.lines, "1050 1150 graph::gather_prompt()", "21050 21150 graph::gather_prompt()"]
        self.assertEqual(summarize(rows, 1, 1, gathers=[2])["prefill"]["mean_gap_us"], 0.9)
        with self.assertRaises(ValueError):
            summarize(self.lines, 1, 1, gathers=[2])
