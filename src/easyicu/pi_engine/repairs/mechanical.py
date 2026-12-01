"""Closed edits for interpreter and library compatibility failures."""

import ast

from .ast_edits import edit, imports_as, parse, span, symbol


def strip_prefix(source, error):
    if (
        error.lineno != 1
        or error.msg != "invalid syntax"
        or not source.startswith("pythonimport ")
    ):
        return None
    head = next(iter(parse(source[6:]).body), None)
    if isinstance(head, ast.Import) and head.lineno == head.end_lineno == 1:
        return source[6:]
    return None


def missing_os(source, tree, line):
    info = symbol(source, "os")
    if (
        info is None
        or info.is_assigned()
        or info.is_imported()
        or imports_as(tree, "os")
    ):
        return None
    for node in tree.body:
        if node.lineno != line or not isinstance(node, (ast.Assign, ast.Expr)):
            continue
        if any(
            isinstance(attr, ast.Attribute)
            and isinstance(attr.value, ast.Name)
            and attr.value.id == "os"
            and attr.attr in {"environ", "path"}
            and attr.lineno == line
            for attr in ast.walk(node)
        ):
            start, _ = span(source, node)
            if node.col_offset == 0:
                return edit(source, start, start, "import os\n")
    return None


def nobs_keyword(source, tree, line):
    name = "proportion_confint"
    imported = imports_as(tree, name)
    if len(imported) != 1:
        return None
    statement = next((stmt for stmt in tree.body if stmt.lineno == line), None)
    if not isinstance(statement, (ast.Assign, ast.Expr)):
        return None
    call = statement.value
    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
        return None
    if call.func.id != name or call.args:
        return None
    node, alias = imported[0]
    if (
        node not in tree.body
        or not isinstance(node, ast.ImportFrom)
        or node.module != "statsmodels.stats.proportion"
        or node.level
        or node.lineno >= line
        or alias.name != name
        or symbol(source, name).is_assigned()
    ):
        return None
    keywords = {kw.arg: kw for kw in call.keywords}
    if "n" in keywords and "count" in keywords and not {None, "nobs"} & keywords.keys():
        start, _ = span(source, keywords["n"])
        return edit(source, start, start + 1, "nobs")
    return None


def shadowed_json(source, tree, line):
    imported = imports_as(tree, "json")
    if len(imported) != 1 or not isinstance(imported[0][0], ast.Import):
        return None
    node, alias = imported[0]
    definitions = [
        item
        for item in tree.body
        if isinstance(item, ast.FunctionDef) and item.name == "json"
    ]
    if (
        alias.name != "json"
        or node not in tree.body
        or len(definitions) != 1
        or not node.lineno < definitions[0].lineno < line
        or definitions[0].decorator_list
        or symbol(source, "_pi_repair_json") is not None
    ):
        return None
    for parent in tree.body:
        if not isinstance(parent, ast.With):
            continue
        for stmt in parent.body:
            if (
                not isinstance(stmt, ast.Expr)
                or stmt.lineno != line
                or not isinstance(stmt.value, ast.Call)
            ):
                continue
            func = stmt.value.func
            if (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and func.value.id == "json"
                and func.attr == "dump"
            ):
                start, end = span(source, func.value)
                replacement = (
                    "import json as _pi_repair_json\n"
                    + " " * stmt.col_offset
                    + "_pi_repair_json"
                )
                if span(source, stmt)[0] == start and source.splitlines()[
                    line - 1
                ].startswith(" " * stmt.col_offset + "json."):
                    return edit(source, start, end, replacement)
    return None
