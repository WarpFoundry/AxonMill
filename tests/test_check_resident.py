import unittest

from axonmill.compilers.check_resident import source_graph, validate_cases, validate_slots


class Service(unittest.TestCase):
    def setUp(self):
        self.tasks = ["left", "right"]
        self.binding = dict(length=32, token_start=1024,
                            models=dict(a=dict(vocab=2048, ids=[1]*17), b=dict(vocab=2048, ids=[2]*17)))
        self.cases = []
        for i, (key, n) in enumerate([(0, 32), (0, 64), (1, 32), (1, 64), (0, 32), (1, 64)]):
            prompt = dict(token_ids=list(range(1024, 1024+n)), max_new_tokens=17)
            request = dict(id=["0", "1", "2", "3", "mixed-0", "mixed-3"][i],
                           task=self.tasks[key], model="graph-group", input=prompt)
            start = i//2*34 + i%2
            self.cases.append(dict(request=request, expected=[key+1]*17, actual=[key+1]*17,
                                   turns=list(range(start, start+34, 2))))

    def validate(self):
        return validate_cases(self.binding, self.tasks, self.cases)

    def test_slot_reuse_needs_both_orders_and_isolated_outputs(self):
        rows = []
        for drop, queued, other in ((0, 1, 3), (3, 2, 0)):
            prefix = f"slot-{drop}-"
            outputs = {prefix+str(i): self.cases[i]["expected"] for i in (other, queued)}
            rows.append(dict(before=[prefix+"0", prefix+"3"], after=sorted(outputs),
                             cancelled=prefix+str(drop), queued=prefix+str(queued), outputs=outputs,
                             remaining=[], late_error="unknown session "+prefix+str(drop)))
        self.assertEqual(validate_slots(rows, self.cases), 2)
        for bad in (rows[:1], rows[::-1], [rows[0], dict(rows[1], remaining=["leak"])],
                    [dict(rows[0], outputs={}), rows[1]], [rows[0], dict(rows[1], late_error="")]):
            with self.assertRaises(ValueError):
                validate_slots(bad, self.cases)

    def test_private_storage_must_be_proven_only_on_source(self):
        shared = dict(prefix=dict(contiguous_history=True))
        record = dict(source_decode_graph=True, source_reserved_session=True)
        identity = {}
        original = source_graph(shared, record, identity)
        self.assertEqual(original["prefix"], dict(contiguous_history=True, decode_graph=True, reserved_session=True))
        self.assertEqual(identity, record)
        self.assertEqual(shared["prefix"], dict(contiguous_history=True))
        for graph, info in ((original, {}), (shared, dict(source_reserved_session=True)),
                            (shared, dict(record, source_reserved_session=1)), (dict(prefix={}), record)):
            with self.assertRaises(ValueError):
                source_graph(graph, info, {})

    def test_service(self):
        self.assertEqual(self.validate(), 102)
        self.cases[4]["actual"][0] = 42
        with self.assertRaises(ValueError):
            self.validate()

    def test_reference_drift(self):
        self.binding["models"]["b"]["ids"][0] = 3
        with self.assertRaises(ValueError):
            self.validate()

    def test_serial_mixed_requests(self):
        self.cases[-1]["turns"] = list(range(103, 120))
        with self.assertRaises(ValueError):
            self.validate()

    def test_duplicate_turn(self):
        self.cases[1]["turns"][0] = 0
        with self.assertRaises(ValueError):
            self.validate()
