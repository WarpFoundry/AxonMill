"""Package decode graph replay for a verified gated DeltaNet forward contract."""

import ast
import hashlib
from pathlib import Path
import shutil

FORWARD_SHA256 = "444e97072140989833953061cff491e6b82c61e8c650957fbd2284b6f0a9235d"


def apply(root, stage):
    tree = ast.parse((root / "architecture.py").read_text())
    classes = [
        cls.name
        for cls in tree.body
        if isinstance(cls, ast.ClassDef)
        for fn in cls.body
        if isinstance(fn, ast.FunctionDef)
        and fn.name == "forward"
        and hashlib.sha256(ast.dump(fn).encode()).hexdigest() == FORWARD_SHA256
    ]
    if not classes:
        raise ValueError("the supplied architecture has no verified DeltaNet forward")
    module = "gdn_block_graph" if stage.get("whole_block") else "gdn_graph"
    if stage.get("prefill_backend") == "flashinfer":
        module = "gdn_prefill"
    prefill_width = stage.get("prefill_width")
    if prefill_width is not None:
        if not stage.get("decoder_layer") or prefill_width < 128 or prefill_width % 64:
            raise ValueError("prefill capture requires a decoder layer and a 64-token-aligned width")
        module = "gdn_prefill_graph"
    decoder_classes = []
    if stage.get("decoder_layer"):
        contracts = {
            hashlib.sha256(ast.dump(cls).encode()).hexdigest(): cls.name
            for cls in tree.body
            if isinstance(cls, ast.ClassDef)
        }
        decoder = contracts.get(
            "168dfcde56366044b6d86a7e675bda72004c9eaed532acd088ad94ceae9683a5"
        )
        if (
            not decoder
            or "fa3001ea98e73f206f08992798e07805b244268f049f02b8009ff4b49e5905bf"
            not in contracts
        ):
            raise ValueError(
                "unverified decoder residual or RMS normalization semantics"
            )
        decoder_classes.append(decoder)
    shutil.copyfile(
        Path(__file__).parents[1] / "runtime" / f"{module}.py", root / f"{module}.py"
    )
    binding = dict(module=module, classes=classes, batches=stage.get("batches", []))
    if stage.get("fused_update") or stage.get("direct_conv"):
        if module != "gdn_block_graph":
            raise ValueError("fused decode kernels require the full cached GDN block")
        shutil.copyfile(Path(__file__).parents[1] / "runtime/gdn_decode_kernels.py",
                        root / "gdn_decode_kernels.py")
        if stage.get("fused_update"):
            binding["fused_update"] = True
        if stage.get("direct_conv"):
            binding["direct_conv"] = True
    if stage.get("direct_recurrent") or stage.get("direct_conv"):
        if module != "gdn_block_graph":
            raise ValueError("direct request state requires a cached GDN block graph")
        shutil.copyfile(Path(__file__).parents[1] / "runtime/gdn_indirect.py",
                        root / "gdn_indirect.py")
        if stage.get("direct_recurrent"):
            binding["direct_recurrent"] = True
    if stage.get("capture_recurrence"):
        if module != "gdn_prefill_graph":
            raise ValueError("prefill recurrence capture requires a fixed-width decoder graph")
        shutil.copyfile(Path(__file__).parents[1] / "runtime/gdn_prefill_middle.py", root / "gdn_prefill_middle.py")
        binding["capture_recurrence"] = True
    if stage.get("padded_gates"):
        if not binding.get("capture_recurrence") or stage.get("hot_shapes"):
            raise ValueError("padded gate replay requires bounded recurrence graphs")
        binding["padded_gates"] = True
    if decoder_classes:
        binding["decoder_classes"] = decoder_classes
    if prefill_width is not None:
        binding["prefill_width"] = prefill_width
    if stage.get("hot_shapes"):
        if (module != "gdn_prefill_graph" or not stage.get("capture_recurrence")
                or not 1 <= stage["hot_shapes"] <= 4 or not 16 <= stage["minimum_length"] <= prefill_width):
            raise ValueError("invalid recurrent prefill graph shape cache")
        binding.update(share_workspace=True, hot_shapes=stage["hot_shapes"], minimum_length=stage["minimum_length"])
    if stage.get("prefill_widths") is not None:
        widths = stage["prefill_widths"]
        alignment = 16 if stage.get("share_workspace") else 64
        if stage.get("share_workspace"):
            if not stage.get("capture_recurrence"):
                raise ValueError("shared prefill buffers require captured recurrence")
            binding["share_workspace"] = True
        if (prefill_width is None or not widths or widths != sorted(set(widths))
                or widths[-1] != prefill_width or widths[0] < prefill_width // 2
                or any(w % alignment for w in widths)):
            raise ValueError("prefill capacities must be sorted aligned widths within the captured interval")
        binding["prefill_widths"] = widths
    if stage.get("warm_prefill"):
        shapes = stage["warm_prefill"]
        if module != "gdn_prefill_graph" or shapes != sorted(set(shapes)) or not shapes:
            raise ValueError("expected unique increasing prefill warmup lengths")
        allowed = binding.get("prefill_widths", [prefill_width])
        if binding.get("hot_shapes"):
            if len(shapes) > binding["hot_shapes"] or any(not binding["minimum_length"] <= n <= prefill_width for n in shapes):
                raise ValueError("warmup shapes exceed the configured exact-graph cache")
        elif not set(shapes) <= set(allowed):
            raise ValueError("warmup lengths must be graph capacities")
        binding["warm_prefill"] = shapes
    return [binding]
