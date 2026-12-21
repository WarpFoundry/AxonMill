from types import SimpleNamespace
from unittest import TestCase

from axonmill.compilers.graph_profile import binding_schedule, joint_depth, projection_changes
from axonmill.compilers.prefix import parallel_linears


class ParallelLinearTest(TestCase):
    def test_private_branches(self):
        nodes = [dict(op="linear", args=["x", w], shape=[16, 576]) for w in ("a", "b")]
        nodes.extend([dict(op="rms", args=["n0", "scale"]), dict(op="rotary", args=["n1"])])
        graph = SimpleNamespace(nodes=nodes, constants={"a", "b"}, shapes={"a": [576, 576], "b": [576, 576]})
        proof = SimpleNamespace(history=[], fallback=None, axes=["rows"]*4)

        def pairs(packed=("a", "b")):
            return parallel_linears(graph, proof, {}, packed)

        self.assertEqual(pairs(), {"n0": "n1"})
        self.assertFalse(pairs(("a",)))
        proof.history.append("n0")
        self.assertFalse(pairs())
        proof.history.clear()
        proof.axes[0] = "keys"
        self.assertFalse(pairs())
        proof.axes[0] = "rows"
        nodes[1]["args"][0] = "y"
        self.assertFalse(pairs())
        nodes[1]["args"][0] = "x"
        nodes.append(dict(op="relu", args=["n0"]))
        self.assertFalse(pairs())

    def test_prompt_grid_boundaries(self):
        self.assertEqual(joint_depth(95, 768, 576, 36), 16)
        self.assertEqual(joint_depth(96, 768, 576, 36), 12)
        self.assertEqual(joint_depth(128, 768, 576, 36), 12)
        self.assertEqual(joint_depth(129, 768, 576, 36), 16)
        self.assertIsNone(joint_depth(512, 576, 576, 36))
        self.assertEqual(joint_depth(512, 576, 192, 36), 12)

    def test_launch_order_and_depth(self):
        joint = dict(projection_kernel="parallel_projection", tiles=36, packed=True, columns=768)
        split = [dict(projection_kernel="narrow_prompt", tiles=12, packed=True, columns=n) for n in (576, 192)]

        def schedule(rows, planes, sm=36):
            op = dict(node=2, rows=rows, columns=768, input_columns=576, parallel_columns=[576, 192],
                      projection_planes=planes, multiprocessors=sm)
            phases = {"prefill": dict(nodes=[dict(id="n2", op="parallel_linear.2")])}
            trace = [dict(phase="prefill", resources=dict(operators=[op]))]
            return binding_schedule(trace, phases, [rows], 0)[0]

        self.assertEqual(schedule(1, [joint]), [("parallel_projection<36>", 1, 576, 768, 2, (576, 192), -1)])
        self.assertEqual([x[3] for x in schedule(16, split)], [576, 192])
        prompt = dict(joint, projection_kernel="parallel_prompt", tiles=12)
        for rows in (2, 16, 95, 96, 128):
            self.assertEqual(schedule(rows, [prompt]), [(f"parallel_prompt<12,{2 if rows >= 96 else 1}>", rows, 576, 768, 2, (576, 192), -1)])
        for rows, planes, sm in ((16, [joint], 36), (1, [prompt], 36), (512, [prompt], 36),
                                 (128, [dict(prompt, tiles=16)], 36), (1, [joint], 16), (1, [dict(joint, tiles=4)], 36),
                                 (16, split[::-1], 36), (16, split[:1], 36), (1, [dict(joint, packed=False)], 36)):
            with self.assertRaises(ValueError):
                schedule(rows, planes, sm)

    def test_compare_both_planes_with_joint_launch(self):
        row = dict(phase="prefill", rows=16, inputs=576, nodes=[2, 18], parallel_columns=[576, 192],
                   launches_per_request=2, kernel="narrow_prompt<12>", kernel_us_per_request=4)
        left = dict(row, outputs=576, plane=0)
        right = dict(row, outputs=192, plane=1)
        joint = dict(row, outputs=768, plane=-1, kernel="parallel_prompt<12,1>")
        trial = dict(verified_projections=[joint])
        change, = projection_changes(dict(verified_projections=[right, left]), trial)
        self.assertEqual((change["before_us"], change["after_us"]), (8, 4))
        missing = {k: v for k, v in joint.items() if k not in ("plane", "parallel_columns")}
        with self.assertRaises(ValueError):
            projection_changes(dict(verified_projections=[missing]), dict(verified_projections=[missing]))
        for rows in ([left], [left, left], [left, right, joint], [left, dict(right, nodes=[3, 18])],
                     [left, dict(right, launches_per_request=1)], [dict(joint, parallel_columns=[384, 384])]):
            with self.assertRaises(ValueError):
                projection_changes(dict(verified_projections=rows), trial)

    def test_mixed_layout_dispatch(self):
        def symbol(rows, widths, sm=36, k=1024):
            plane = dict(projection_kernel="mixed_projection", packed=True, columns=sum(widths))
            op = dict(node=2, rows=rows, columns=sum(widths), input_columns=k, parallel_columns=widths,
                      projection_planes=[plane], multiprocessors=sm)
            phases = {"prefill": dict(nodes=[dict(id="n2", op="parallel_linear.2")])}
            trace = [dict(phase="prefill", resources=dict(operators=[op]))]
            return binding_schedule(trace, phases, [rows], 0)[0][0][0]

        for widths in ([1024, 2048], [2048, 1024]):
            self.assertEqual(symbol(1, widths), "mixed_projection<true>")
            self.assertEqual(symbol(95, widths), "mixed_projection<false>")
            for rows, sm, k in ((96, 36, 1024), (1, 16, 1024), (1, 64, 1024), (1, 36, 960)):
                with self.assertRaises(ValueError):
                    symbol(rows, widths, sm, k)
        with self.assertRaises(ValueError):
            symbol(95, [1024, 4096], 72)
