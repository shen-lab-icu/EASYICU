"""Allowlisted edits and separate advisory-only legacy findings."""

import ast
import re
from dataclasses import dataclass

from . import mechanical
from .ast_edits import parse


@dataclass(frozen=True, slots=True)
class Rule:
    legacy_class: str
    rule_id: str


_PREFIX = Rule("SYNTACTIC", "strip_python_prefix_v1")
_RUNTIME = (
    (
        Rule("SYNTACTIC", "missing_os_import_v1"),
        "NameError: name 'os' is not defined",
        mechanical.missing_os,
    ),
    (
        Rule("STRUCTURAL", "proportion_confint_nobs_keyword_v1"),
        "TypeError: proportion_confint() got an unexpected keyword argument 'n'",
        mechanical.nobs_keyword,
    ),
    (
        Rule("SYNTACTIC", "restore_shadowed_json_module_v1"),
        "AttributeError: 'function' object has no attribute 'dump'",
        mechanical.shadowed_json,
    ),
)


def _frame(stderr, script):
    text = stderr.decode(errors="replace")
    if not text.startswith("Traceback (most recent call last):\n"):
        return [], ""
    frame = rf'^  File "{re.escape(str(script))}", line ([1-9][0-9]*), in <module>$'
    return re.findall(frame, text, re.M), text.rstrip("\n").rpartition("\n")[2]


def propose(source, stderr, script):
    if not isinstance(source, str) or not isinstance(stderr, bytes) or script is None:
        return None
    try:
        lines, diagnostic = _frame(stderr, script)
        try:
            compile(source, "<sandbox>", "exec", dont_inherit=True)
            tree = parse(source)
        except SyntaxError as error:
            head = source.splitlines()[:1]
            if not (
                head
                and stderr.startswith(f'  File "{script}", line 1\n'.encode())
                and stderr.count(b"  File ") == 1
                and b"\n    " + head[0].strip().encode() + b"\n" in stderr
                and stderr.rstrip(b"\r\n").endswith(b"\nSyntaxError: invalid syntax")
            ):
                return None
            rule, candidate = _PREFIX, mechanical.strip_prefix(source, error)
        else:
            if len(lines) != 1 or stderr.count(b"\n  File ") != 1:
                return None
            line = int(lines[0])
            text = source.splitlines()
            if (
                line > len(text)
                or b"\n    " + text[line - 1].strip().encode() + b"\n" not in stderr
            ):
                return None
            for rule, message, patch in _RUNTIME:
                if diagnostic == message:
                    candidate = patch(source, tree, line)
                    break
            else:
                return None
        if candidate and candidate != source:
            compile(candidate, "<sandbox>", "exec", dont_inherit=True)
            return rule, candidate
    except (SyntaxError, ValueError, RecursionError):
        pass
    return None


def advisories(source, stderr, script):
    if not isinstance(source, str) or not isinstance(stderr, bytes):
        return ()
    try:
        tree = parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return ()
    from easyicu.research_agent.gates import interval_method, preflight

    rules = []
    if preflight._lossy_numeric_coercion_findings(tree):
        rules.append(Rule("STRUCTURAL", "lossy_numeric_coercion_guard_v1"))
    if preflight._scalar_cast_before_reduction_findings(tree):
        rules.append(Rule("SYNTACTIC", "scalar_cast_before_reduction_v1"))
    if interval_method.confidence_interval_method_findings(tree):
        rules.append(Rule("SYNTACTIC", "statsmodels_interval_method_label_v1"))
    lines, diagnostic = _frame(stderr, script)
    if len(lines) == 1:
        nodes = [
            n for n in ast.walk(tree) if getattr(n, "lineno", None) == int(lines[0])
        ]
        if diagnostic.startswith(
            "pandas.errors.IndexingError: Unalignable boolean Series provided as indexer"
        ) and any(isinstance(n, ast.Subscript) for n in nodes):
            rules.append(Rule("SYNTACTIC", "pandas_boolean_index_alignment_v1"))
        if diagnostic == "ModuleNotFoundError: No module named 'seaborn'" and any(
            isinstance(n, ast.Import) and any(a.name == "seaborn" for a in n.names)
            for n in nodes
        ):
            rules.append(Rule("METHOD_SUBSTITUTION", "seaborn_matplotlib_fallback_v1"))
    return tuple(rules)
