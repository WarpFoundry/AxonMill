"""Recognize the exact gated MLP computation replaced by whole-forward lowerings."""

import ast
from functools import lru_cache
from inspect import getsource
from textwrap import dedent


@lru_cache(maxsize=128)
def _standard_forward(forward):
    try:
        function = ast.parse(dedent(getsource(forward))).body[0]
    except (OSError, TypeError, SyntaxError):
        return False
    if not isinstance(function, ast.FunctionDef) or function.decorator_list:
        return False
    args = function.args
    if (
        [a.arg for a in args.args] != ["self", "x"]
        or args.posonlyargs
        or args.kwonlyargs
        or args.defaults
        or args.vararg
        or args.kwarg
    ):
        return False
    body = function.body
    if not isinstance(body[-1], ast.Return):
        return False
    expr = body[-1].value
    if len(body) == 2 and isinstance(body[0], ast.Assign):
        targets = body[0].targets
        if (
            len(targets) != 1
            or not isinstance(targets[0], ast.Name)
            or not isinstance(expr, ast.Name)
            or expr.id != targets[0].id
        ):
            return False
        expr = body[0].value
    elif len(body) != 1:
        return False
    reference = ast.parse(
        "self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))", mode="eval"
    )
    return expr is not None and ast.dump(expr) == ast.dump(reference.body)


def standard_mlp(layer):
    return "forward" not in vars(layer) and _standard_forward(type(layer).forward)


def plain_call(module):
    return (
        "forward" not in vars(module)
        and not module._forward_hooks
        and not module._forward_pre_hooks
    )
