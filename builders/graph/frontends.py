"""Route an exported graph without loading the other source adapter."""


def torch_graph(path, *, row_range=None, bindings=None):
    from .torch_source import torch_graph as load
    return load(path, row_range=row_range, bindings=bindings)


def onnx_graph(path, *, row_range=None, bindings=None):
    from .onnx_source import onnx_graph as load
    return load(path, row_range=row_range, bindings=bindings)


LOADERS = {".pt2": torch_graph, ".onnx": onnx_graph}
