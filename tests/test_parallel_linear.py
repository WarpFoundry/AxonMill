from types import SimpleNamespace
from unittest import TestCase

from axonmill.compilers.graph_profile import binding_schedule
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

    def test_launch_order_and_depth(self):
        joint = dict(projection_kernel="parallel_projection", tiles=36, packed=True, columns=768)
        split = [dict(projection_kernel="narrow_prompt", tiles=12, packed=True, columns=n) for n in (576, 192)]

        def schedule(rows, planes, sm=36):
            op = dict(node=2, rows=rows, columns=768, input_columns=576, parallel_columns=[576, 192],
                      projection_planes=planes, multiprocessors=sm)
            phases = {"prefill": dict(nodes=[dict(id="n2", op="parallel_linear.2")])}
            trace = [dict(phase="prefill", resources=dict(operators=[op]))]
            return binding_schedule(trace, phases, [rows], 0)[0]

        self.assertEqual(schedule(1, [joint]), [("parallel_projection<36>", 1, 576, 768, 2)])
        self.assertEqual([x[3] for x in schedule(16, split)], [576, 192])
        for rows, planes, sm in ((16, [joint], 36), (1, [joint], 16), (1, [dict(joint, tiles=4)], 36),
                                 (16, split[::-1], 36), (16, split[:1], 36), (1, [dict(joint, packed=False)], 36)):
            with self.assertRaises(ValueError):
                schedule(rows, planes, sm)
