"""Offline, explicit registrations. No frontend dependencies or process-wide state."""


class OperatorRegistry:
    def __init__(self):
        self.torch_rules = {}
        self.onnx_rules = {}

    @staticmethod
    def _add(table, key, reference, decompose, *metadata):
        if not callable(reference) or not callable(decompose):
            raise ValueError(f"invalid custom operation {key}")
        if key in table:
            raise ValueError(f"duplicate custom operation {key}")
        table[key] = (*metadata, reference, decompose)

    def torch(self, name, arguments, reference, decompose):
        namespace, sep, op = name.partition("::")
        if (not sep or not namespace.isidentifier() or not op.isidentifier()
                or namespace in {"aten", "prim", "prims", "quantized"}):
            raise ValueError(f"invalid custom operation {name}")
        self._add(self.torch_rules, name, reference, decompose, arguments)

    # Existing Torch providers use the registry as a function.
    __call__ = torch

    def onnx(self, domain, name, version, reference, decompose):
        if (not domain or domain.startswith("ai.onnx") or not name.isidentifier()
                or type(version) is not int or version < 1):
            raise ValueError(f"invalid custom operation {domain}::{name}")
        self._add(self.onnx_rules, (domain, name, version), reference, decompose)

    def extend(self, providers):
        for provider in providers:
            provider(self)
        return self


def row_bounds(bounds):
    if (len(bounds) != 2 or any(type(n) is not int for n in bounds)
            or not 1 <= bounds[0] < bounds[1] <= 262144):
        raise ValueError("invalid matrix row bounds")
    return tuple(bounds)


def checked_rows(bounds, sizes):
    low, high = row_bounds(bounds)
    rows = set(sizes)
    if (not {low, high} <= rows or min(rows) < low or max(rows) > high
            or len(rows) < min(3, high-low+1)):
        raise ValueError("expected both row bounds and an interior example when available")
    return sorted(rows)
