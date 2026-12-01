"""Select the verified causal self-attention call site in a packaged architecture."""

import ast
import hashlib
from pathlib import Path
import shutil


def apply(root, stage):
    contract = "60259c9cd9ec82664782a36e12f6979d195194a233879d639f6900287bc504c8"
    tree = ast.parse((root / "architecture.py").read_text())
    classes = [
        cls.name for cls in tree.body if isinstance(cls, ast.ClassDef)
        for fn in cls.body if isinstance(fn, ast.FunctionDef) and fn.name == "forward"
        and hashlib.sha256(ast.dump(fn).encode()).hexdigest() == contract
    ]
    if not classes:
        raise ValueError("unrecognized grouped causal attention interface")
    shutil.copyfile(Path(__file__).resolve().parents[1] / "runtime/varlen_attention.py",
                    root / "varlen_attention.py")
    binding = dict(module="varlen_attention", classes=classes)
    if stage.get("decode_attention"):
        shutil.copyfile(Path(__file__).resolve().parents[1] / "runtime/split_decode.py", root / "split_decode.py")
        binding.update(decode_attention=True, packed_prefill=stage.get("packed_prefill", True))
    return [binding]
