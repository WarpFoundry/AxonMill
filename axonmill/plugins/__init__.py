"""Plugins transform a staged release and return model-side operator bindings."""

from importlib import import_module


def resolve(name):
    module, separator, symbol = name.partition(":")
    if not separator:
        module, symbol = "axonmill.plugins." + name, "apply"
    return getattr(import_module(module), symbol)
