"""Source-level assertions for data routed through the Writer stages."""

import ast
import inspect
from textwrap import dedent


def writer_tree(owner) -> ast.Module:
    return ast.parse(dedent(inspect.getsource(owner)))


def writer_calls(owner, function: str) -> list[ast.Call]:
    tree = owner if isinstance(owner, ast.AST) else writer_tree(owner)
    return [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == function
    ]


def writer_keyword(call: ast.Call, name: str) -> str:
    return next(ast.unparse(item.value) for item in call.keywords if item.arg == name)
