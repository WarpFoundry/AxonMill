"""Patterns for MuxRT's graph_operator ABI fixture."""
from dataclasses import replace

from axonmill.compilers.regions import Pattern

square = Pattern("demo.square", ("x",), (
    ("product", "mul", ("x", "x"), {}),
    ("output", "relu", ("product",), {}),
))
incorrect = replace(square, operation="demo.incorrect")
surround = replace(square, operation="demo.surround")
