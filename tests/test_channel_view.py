from copy import deepcopy
import unittest

from axonmill.compilers.channel_view import candidates


def graph():
    return dict(denoiser=dict(version=1, nodes=[
        dict(op="concat", inputs=[0, 1]),
        dict(op="norm", inputs=[2]),
        dict(op="project", inputs=[2, 3], kernel=1)]))


class ChannelView(unittest.TestCase):
    def test_multiple_uses(self):
        value = graph()
        original = deepcopy(value)
        indices = candidates(value["denoiser"])
        self.assertEqual(indices, [2])
        self.assertEqual(value, original)

    def test_all_consumers_must_support_view(self):
        for change in (dict(inputs=[3, 2]), dict(kernel=3), dict(kernel=True),
                       dict(op="nearest"), dict(implementation="unknown")):
            value = graph()
            value["denoiser"]["nodes"][-1].update(change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "no eligible"):
                candidates(value["denoiser"])

    def test_reject_forward_reference_or_duplicate_source(self):
        for index in (0, True, -1, 2):
            value = graph()
            value["denoiser"]["nodes"][0]["inputs"][1] = index
            with self.subTest(index=index), self.assertRaises(ValueError):
                candidates(value["denoiser"])
