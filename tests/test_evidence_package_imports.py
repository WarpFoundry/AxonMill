from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evidence.fivefold.exact_bank import load_worker


class PackageImportTest(unittest.TestCase):
    def test_reused_role_keeps_each_package_and_its_lazy_imports(self):
        with TemporaryDirectory() as tmp:
            paths = []
            for name in ("first", "second"):
                root = Path(tmp) / name
                root.mkdir()
                (root / "model.py").write_text(
                    "class Worker:\n"
                    f"    def __init__(self, ctx): self.version = {name!r}\n"
                    "    def value(self):\n"
                    "        from .operator import VALUE\n"
                    "        return self.version, VALUE\n"
                )
                (root / "operator.py").write_text(f"VALUE = {name!r}\n")
                paths.append(root)
            a, b = [load_worker(path, "candidate") for path in paths]
            self.assertEqual(b.value(), ("second", "second"))
            self.assertEqual(a.value(), ("first", "first"))
