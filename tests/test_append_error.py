from io import BytesIO
import struct
import unittest

from axonmill.compilers.append_error import blocks


def record(position, node, rows, value):
    return struct.pack("<QQQQ", position, node, rows, 1)+struct.pack("<H", value)*rows


class AppendCaptureTest(unittest.TestCase):
    nodes = [dict(physical=name, width=1) for name in ("embedding", None, "linear")]
    prompt = record(0, 0, 2, 0x3f80)+record(0, 2, 1, 0x4000)
    step = record(2, 0, 1, 0x4000)+record(2, 2, 1, 0x4040)

    def test_append(self):
        sizes, chunks = blocks(BytesIO(self.prompt+self.step), self.nodes, 3, 1)
        self.assertEqual(sizes, [2, 1])
        self.assertEqual(set(chunks), {0, 2})
        self.assertEqual([len(t) for t in chunks[0]], [2, 1])
        self.assertEqual([t.item() for t in chunks[2]], [3.0])

    def test_corrupt(self):
        for raw in (self.prompt+self.prompt, self.prompt+self.step[:-1],
                    self.prompt+record(2, 0, 2, 0), record(0, 0, 3, 0),
                    record(0, 0, 0, 0), record(0, 1, 2, 0)):
            with self.assertRaises(ValueError):
                blocks(BytesIO(raw), self.nodes, 3, 1)
