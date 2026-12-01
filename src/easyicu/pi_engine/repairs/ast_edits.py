"""Read and replace exact source spans without round-tripping the script."""

import ast
import symtable
from hashlib import sha256


def parse(source):
    return compile(source, "<sandbox>", "exec", ast.PyCF_ONLY_AST, dont_inherit=True)


def digest(source):
    try:
        tree = parse(source)
        return sha256(ast.dump(tree).encode()).hexdigest()
    except (SyntaxError, ValueError, RecursionError):
        return None


def span(source, node):
    lines = source.encode().splitlines(keepends=True)
    start = sum(map(len, lines[: node.lineno - 1])) + node.col_offset
    end = sum(map(len, lines[: node.end_lineno - 1])) + node.end_col_offset
    return start, end


def edit(source, start, end, replacement):
    raw = source.encode()
    if not 0 <= start <= end <= len(raw):
        raise ValueError("invalid edit span")
    return (raw[:start] + replacement.encode() + raw[end:]).decode()


def symbol(source, name):
    scope = symtable.symtable(source, "<sandbox>", "exec")
    return scope.lookup(name) if name in scope.get_identifiers() else None


def imports_as(tree, name):
    return [
        (node, alias)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
        if alias.name == "*" or (alias.asname or alias.name.split(".")[0]) == name
    ]
