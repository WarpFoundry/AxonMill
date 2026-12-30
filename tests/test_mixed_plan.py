import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import unittest

from axonmill.compilers.mixed_plan import CapacityError, cache_state, fit_prefill, graph, plan, residency, routing_policy


class MixedPlan(unittest.TestCase):
    def test_prefill_calibration(self):
        text = dict(num_hidden_layers=2, num_experts=1, num_experts_per_tok=1)
        tensors = {}
        for proj in ("gate", "up", "down"):
            base = f"model.language_model.layers.0.mlp.experts.0.{proj}_proj"
            tensors[base + ".weight"] = dict(encoding="W4A16_NVFP4", input_scale=base + ".input_scale")
            tensors[base + ".input_scale"] = dict(dtype="F32", shape=[])
        self.assertEqual(routing_policy(text, tensors, "nvfp4"),
                         dict(experts=1, top_k=1, prefill_activation="nvfp4_except_last_layer"))
        tensors[base + ".input_scale"]["shape"] = [1]
        with self.assertRaises(ValueError):
            routing_policy(text, tensors, "nvfp4")
        with self.assertRaises(ValueError):
            routing_policy(text, {}, "fp8")
        self.assertEqual(routing_policy(text, {}, "bf16"), dict(experts=1, top_k=1))

    def setUp(self):
        self.text = dict(num_hidden_layers=40, num_experts=256, num_experts_per_tok=8,
                         hidden_size=2048, moe_intermediate_size=512, ple_layer_ids=[2],
                         layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 10)

    def test_layer_order(self):
        ops = graph(self.text)
        self.assertEqual(len(ops), 81)
        self.assertEqual(ops[2:4], [[1, "ngram_lookup"], [1, "linear_attention"]])
        self.assertEqual(ops[-2:], [[39, "full_attention"], [39, "routed_shared_mlp"]])
        self.text["layer_types"][19] = "unknown"
        with self.assertRaisesRegex(ValueError, "layer 19"):
            graph(self.text)

    def test_fit_respects_both_budgets_and_minimizes_grants(self):
        for device, host, placement in [(14848, 7316, "min-host"), (14848, 11264, "min-host"),
                                        (12288, 11264, "max-lru"), (6992, 768, "max-lru")]:
            feasible = []
            for width in range(8, 513, 8):
                try:
                    feasible.append(residency(self.text, device, width, host, placement))
                except CapacityError:
                    continue
            for length in (1, 17, 32, 127, 512, 513, 1009, 2048):
                expected = min(feasible, key=lambda a: ((length - 1) // a["chunk"], a["chunk"]))
                self.assertEqual(fit_prefill(self.text, device, length, host, placement), expected)
        self.assertEqual(fit_prefill(self.text, 14848, 512, 7316, "min-host")["chunk"], 256)
        self.assertEqual(fit_prefill(self.text, 14848, 512, 11264, "min-host")["chunk"], 512)
        for invalid in (True, None, 0, 2049, 3.5):
            with self.assertRaises(ValueError):
                fit_prefill(self.text, 14848, invalid)
        with self.assertRaises(CapacityError):
            fit_prefill(self.text, 14848, 512, 7315, "min-host")
        with self.assertRaisesRegex(ValueError, "unknown expert placement"):
            fit_prefill(self.text, 14848, 512, 7316, "unknown")

    def test_maximum_whole_triples(self):
        for budget in (4096, 6992, 12288, 16384):
            a = residency(self.text, budget, 24)
            self.assertLessEqual(a["device_mib"], budget)
            self.assertEqual(a["slot_bytes"], 1769472)
            self.assertGreater(3536 * 2**20 + (a["expert_slots"] + 1)*a["slot_bytes"],
                               budget * 2**20)
        self.assertEqual(residency(self.text, 6992, 32)["expert_slots"], 2048)
        self.assertEqual(residency(self.text, 65536, 32)["expert_slots"], 10240)

    def test_larger_chunks_trade_expert_slots_for_workspace(self):
        previous = 10241
        for chunk in [32, 33, 128, 256, 512]:
            a = residency(self.text, 12288, chunk, 11264)
            self.assertLessEqual(a["device_mib"], 12288)
            self.assertLessEqual(a["expert_slots"], previous)
            previous = a["expert_slots"]
            self.assertEqual(a["fixed_per_layer"] * 40 + a["host_expert_slots"], 10240)
            extra = ((chunk - 32) * 94224 + 1048575) // 1048576
            self.assertEqual(a["expert_slots"], (12288 - 3536 - extra) * 1048576 // 1769472)
        with self.assertRaises(ValueError):
            residency(self.text, 3550, 512)

    def test_reject_invalid_budget_or_chunk(self):
        for budget, chunk in [(3549, 1), (12288, 513), (8192, 0), (8192, True)]:
            with self.assertRaises(ValueError):
                residency(self.text, budget, chunk)

    def test_two_tiers_cover_all_experts(self):
        for budget in (10240, 11264, 18432):
            a = residency(self.text, 12288, 24, budget)
            fixed = 40 * a["fixed_per_layer"]
            self.assertEqual(fixed + a["host_expert_slots"], 10240)
            self.assertGreaterEqual(a["expert_slots"] - fixed, 8)
            self.assertLessEqual(a["host_mib"], budget)
            self.assertEqual(a["host_mib"], 768 + (a["host_expert_slots"] * a["slot_bytes"] + 2**20 - 1) // 2**20)
        self.assertEqual(residency(self.text, 12288, 24, 11264)["fixed_per_layer"], 101)
        self.assertNotIn("host_expert_slots", residency(self.text, 12288, 24))
        self.assertNotIn("host_expert_slots", residency(self.text, 65536, 24, 11264))
        for budget in (False, 767, 769, 8192, 9300):
            with self.assertRaises(ValueError):
                residency(self.text, 12288, 24, budget)

    def test_min_host_retains_a_decode_pass(self):
        for device in (12288, 14336, 15360):
            default = residency(self.text, device, 24, 11264)
            self.assertEqual(default, residency(self.text, device, 24, 11264, "max-lru"))
            compact = residency(self.text, device, 24, 11264, "min-host")
            fixed = compact["fixed_per_layer"] * 40
            self.assertEqual(compact["expert_slots"], default["expert_slots"])
            self.assertEqual(compact["device_mib"], default["device_mib"])
            self.assertLess(compact["host_mib"], default["host_mib"])
            self.assertEqual(compact["host_expert_slots"] + fixed, 10240)
            self.assertIn(compact["expert_slots"] - fixed, range(320, 360))
            cap = compact["host_mib"]
            self.assertEqual(compact, residency(self.text, device, 24, cap, "min-host"))
            with self.assertRaises(ValueError):
                residency(self.text, device, 24, cap - 1, "min-host")
        for device, host in [(12288, 768), (3550, 18432)]:
            with self.assertRaises(ValueError):
                residency(self.text, device, 24, host, "min-host")
        with self.assertRaises(ValueError):
            residency(self.text, 12288, 24, 11264, "unknown")
        self.assertEqual(residency(self.text, 65536, 24, 768, "min-host"),
                         residency(self.text, 65536, 24))

    def test_explicit_expert_reserve(self):
        def allocate(n, host=7383):
            return residency(self.text, 14848, 512, host, "min-host", reserve_experts=n)

        self.assertEqual(allocate(320), allocate(None))
        compact = allocate(64)
        self.assertEqual(compact["fixed_per_layer"], 165)
        self.assertEqual(compact["host_expert_slots"], 3640)
        self.assertEqual(compact["host_mib"], 6911)
        self.assertEqual(compact, fit_prefill(self.text, 14848, 512, 6911, "min-host", reserve_experts=64))
        self.assertEqual(allocate(77), compact)
        self.assertEqual(allocate(78)["fixed_per_layer"], 164)
        self.assertEqual(allocate(8)["fixed_per_layer"], 166)
        for invalid in (True, 7, 64.5, 6678):
            with self.assertRaises(ValueError):
                allocate(invalid)
        with self.assertRaises(CapacityError):
            allocate(64, 6910)
        with self.assertRaises(ValueError):
            residency(self.text, 14848, 512, 7383, reserve_experts=64)

    def test_runtime_kv_format(self):
        fp8 = "float8_e4m3fn"
        config = {"kv_cache_quant_algo": None}
        self.assertEqual(cache_state("bf16", config, {}), dict(linear_attention="fp32", full_attention="bf16"))
        self.assertEqual(cache_state(fp8, config, {}), dict(linear_attention="fp32", full_attention=fp8, kv_scale=1))
        for q, tensors in [({}, {}), ({"kv_cache_quant_algo": "FP8"}, {}),
                           (config, {"layer.k_proj.k_scale": {}}), (config, {"layer.v_proj.v_scale": {}})]:
            with self.assertRaises(ValueError):
                cache_state(fp8, q, tensors)
        with self.assertRaises(ValueError):
            cache_state("float16", config, {})

    @patch("axonmill.compilers.mixed_plan.build", return_value={"tensors": {}, "sha256": {}})
    def test_export_changes_only_the_session_contract(self, _audit):
        self.text["indexer_budget"] = 2048
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            (root / "config.json").write_text(json.dumps(dict(
                model_type="qwen4_moe", text_config=self.text, quantization_config={"kv_cache_quant_algo": None})))
            (root / "tokenizer-compat").mkdir()
            for name in ("tokenizer.json", "chat_template.jinja"):
                (root / "tokenizer-compat" / name).write_text("fixture")
            before = plan(root, 12288, 24, 11264)
            first = plan(root, 12288, 24, 11264, fixed_order="first-route")
            self.assertEqual(first["routing"].pop("fixed_order"), "first-route")
            self.assertEqual(first, before)
            fitted = plan(root, 14848, None, 7383, placement="min-host",
                          fit_prompt=512, fixed_order="first-route")
            self.assertEqual(fitted["allocation"]["fixed_per_layer"], 158)
            self.assertEqual(fitted["allocation"]["host_expert_slots"], 3920)
            self.assertEqual(_audit.return_value["sha256"], {})
            self.assertIsNot(fitted["source_sha256"], before["source_sha256"])
            options = dict(placement="min-host", fit_prompt=512, fixed_order="first-route",
                           kv_dtype="float8_e4m3fn")
            a16 = plan(root, 14848, None, 7383, moe_prefill="bf16", **options)
            self.assertNotIn("pinned_expert_slots", a16["allocation"])
            self.assertEqual(plan(root, 14848, None, 7383, pin_experts=0, **options), a16)
            staged = plan(root, 14848, None, 7383, preload_experts=True, **options)
            self.assertIs(staged["routing"].pop("preload_experts"), True)
            self.assertEqual(staged, a16)
            self.assertNotIn("input_cache_bytes", a16["allocation"])
            with patch("axonmill.compilers.mixed_plan.build", return_value={"sha256": {}, "tensors": {
                    "model.language_model.embed_tokens.weight": dict(access="resident", bytes=4096),
                    "table": dict(access="lookup", bytes=1044480),
                    "scale": dict(access="lookup", bytes=1),
                    "other": dict(access="resident", bytes=1234)}}):
                cached = plan(root, 14848, None, 7385, cache_inputs=True, **options)
                self.assertEqual(cached["allocation"].pop("input_cache_bytes"), 1048577)
                cached["allocation"]["host_mib"] -= 2
                self.assertEqual(cached, a16)
                for budget in (768, 7384):
                    with self.assertRaises(ValueError):
                        plan(root, 14848, 512, budget, cache_inputs=True, placement="min-host")
                with self.assertRaises(ValueError):
                    plan(root, 14848, None, 7385, cache_inputs=1, **options)
            for invalid in (1, "yes", None):
                with self.assertRaises(ValueError):
                    plan(root, 14848, None, 7383, preload_experts=invalid, **options)
            with self.assertRaises(ValueError):
                plan(root, 14848, 512, 7383, placement="min-host", preload_experts=True)
            for count in (1, 606, 3920):
                pinned = plan(root, 14848, None, 7383, pin_experts=count, **options)
                self.assertEqual(pinned["allocation"].pop("pinned_expert_slots"), count)
                self.assertEqual(pinned, a16)
            for count in (-1, True, 1.5, 3921):
                with self.assertRaisesRegex(ValueError, "host backing"):
                    plan(root, 14848, None, 7383, pin_experts=count, **options)
            with self.assertRaisesRegex(ValueError, "host backing"):
                plan(root, 14848, 512, pin_experts=1)
            narrow = plan(root, 14848, None, 6911, reserve_experts=64, **options)
            self.assertEqual(narrow["allocation"]["fixed_per_layer"], 165)
            expected = dict(a16["allocation"], fixed_per_layer=165, host_expert_slots=3640, host_mib=6911)
            self.assertEqual(narrow, dict(a16, allocation=expected))
            self.assertEqual(a16["allocation"], fitted["allocation"])
            self.assertEqual(a16["routing"], fitted["routing"])
            self.assertNotIn("prefill_activation", a16["routing"])
            self.assertEqual(a16["state"], dict(linear_attention="fp32", full_attention="float8_e4m3fn", kv_scale=1))
            with self.assertRaisesRegex(ValueError, "missing calibrated"):
                plan(root, 14848, None, 7383, moe_prefill="nvfp4", **options)
            for device, host, order in [(12288, 768, "first-route"),
                                        (32768, 11264, "first-route"),
                                        (12288, 11264, "unknown")]:
                with self.assertRaises(ValueError):
                    plan(root, device, 24, host, fixed_order=order)
            self.assertEqual(before, plan(root, 12288, None, 11264, fit_prompt=23))
            with self.assertRaisesRegex(ValueError, "either"):
                plan(root, 12288, 24, 11264, fit_prompt=23)
            compact = plan(root, 12288, 24, 11264, placement="min-host")
            self.assertLess(compact["allocation"]["host_mib"], before["allocation"]["host_mib"])
            self.assertEqual({**compact, "allocation": before["allocation"]}, before)
            after = plan(root, 12288, 24, 11264, "float8_e4m3fn")
            self.assertEqual(before.pop("state"), dict(linear_attention="fp32", full_attention="bf16"))
            self.assertEqual(after.pop("state"), dict(linear_attention="fp32", full_attention="float8_e4m3fn", kv_scale=1))
            self.assertEqual(before, after)
