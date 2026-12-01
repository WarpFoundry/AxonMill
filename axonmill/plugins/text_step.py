"""Package the cached text entry for verified position, decoder and logits contracts."""

import ast
import hashlib
from pathlib import Path
import shutil


def apply(root, stage):
    source = ast.parse((root / "architecture.py").read_text())
    contracts = {hashlib.sha256(ast.dump(node).encode()).hexdigest()
                 for node in source.body if isinstance(node, ast.ClassDef)}
    needed = {
        "eb5f1f4c4b06e3a7d3241f2d8d7cd99785f51de04944deb71dd930558f4c2fbc",
        "99862f3bb111cbc6ed438517b351aa69415513c6d34177980d41b3980a5cff81",
        "a47af8e88fb5f3331e898c1d76c9ee639589155a98e625ae0e63d3333d8faeed",
    }
    if not needed <= contracts or not (root / "stack_graph.py").is_file():
        raise ValueError("text step requires the verified rotary, multimodal, logits and stack contracts")
    shutil.copyfile(Path(__file__).parents[1] / "runtime/text_step.py", root / "text_step.py")
    binding = dict(module="text_step")
    if "prefill_widths" in stage:
        widths = stage["prefill_widths"]
        if (not (root / "gdn_prefill_precision.py").is_file() or not widths
                or widths != sorted(set(widths)) or any(w < 64 or w % 16 for w in widths)
                or not 1 <= stage["max_graphs"] <= len(widths)):
            raise ValueError("invalid whole-prefix graph widths or recurrent operator")
        shutil.copyfile(Path(__file__).parents[1] / "runtime/text_prefill.py", root / "text_prefill.py")
        binding.update(prefill_widths=widths, max_graphs=stage["max_graphs"])
        if stage.get("grouped_export"):
            binding["grouped_export"] = True
        if stage.get("fuse_prefix_norm"):
            binding["fuse_prefix_norm"] = True
        if "warm_prefill" in stage:
            warm = stage["warm_prefill"]
            if (not warm or warm != sorted(set(warm)) or len(warm) > stage["max_graphs"]
                    or not set(warm) <= set(widths)):
                raise ValueError("prefix warmup must fit the declared graph capacities")
            binding["warm_prefill"] = warm
        if "prefill_batches" in stage:
            if stage["prefill_batches"] != [1, 4] or not stage.get("grouped_export"):
                raise ValueError("batched prefix requires the grouped cache export")
            binding["prefill_batches"] = [1, 4]
    return [binding]
