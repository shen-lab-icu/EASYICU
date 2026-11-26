"""Advisory AST scanner for split, ID, and outcome leakage."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from easyicu.research_agent.mcp_policy import is_identifier_column

_BARE_IDS = frozenset("id subject stay patient admission hadm".split())
_SPLITS = frozenset(("train_test_split", "cross_val_score", "cross_validate"))
_FEAT = re.compile(r"\A(?:x(?:_\w+)?|features?|predictors?|covariates?)\Z", re.I)
_IDENT = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]{0,47}\Z")
_SKIP = frozenset("C I Q bs cr np log exp sqrt".split())
_KEYS = ("outcome", "outcomes", "target", "post_outcome", "post_outcome_columns")
_END = ("KFold", "Split")


@dataclass(frozen=True, slots=True)
class LeakageFinding:
    code: str
    line: int
    symbol: str | None = None


def _name(node: ast.AST | None) -> str:
    return node.id if isinstance(node, ast.Name) else getattr(node, "attr", "")


def _cols(node: ast.AST, lists: Mapping[str, list[str]]) -> list[str]:
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        vals = [e.value for e in node.elts if isinstance(e, ast.Constant)]
        return [v for v in vals if isinstance(v, str)]
    if isinstance(node, ast.Name):
        return list(lists.get(node.id, ()))
    if isinstance(node, ast.Subscript):
        if _name(getattr(node.value, "func", None)) == "drop":
            return []
        s = node.slice.elts[-1] if isinstance(node.slice, ast.Tuple) else node.slice
        if isinstance(s, ast.Constant):
            return [s.value] if isinstance(s.value, str) else []
        return _cols(s, lists)
    return []


def scan_analysis_code(
    code: str,
    *,
    outcome_columns: Iterable[str] = (),
    post_outcome_columns: Iterable[str] = (),
    spec: Mapping[str, Any] | None = None,
) -> tuple[LeakageFinding, ...]:
    """Return advisory leakage findings (code, line, short identifier)."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, TypeError):
        return ()
    vals: list[Any] = [*outcome_columns, *post_outcome_columns]
    if isinstance(spec, Mapping):
        for k in _KEYS:
            v = spec.get(k)
            vals.extend((v,) if isinstance(v, str) else v or ())
        for d in spec.get("definitions") or ():
            if isinstance(d, Mapping) and d.get("role") in ("outcome", "post_outcome"):
                vals.extend((d.get("key"), d.get("column")))
    outcomes = {s.strip().casefold() for s in vals if isinstance(s, str)} - {""}
    lists: dict[str, list[str]] = {}
    splitters, unsplit, splits, fits, preds = set(), set(), [], [], []
    for n in sorted(ast.walk(tree), key=lambda x: getattr(x, "lineno", 0)):
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name):
            tid, val = n.targets[0].id, n.value
            if isinstance(val, (ast.List, ast.Tuple, ast.Set)):
                lists[tid] = _cols(val, {})
            elif _name(getattr(val, "func", None)).endswith(_END):
                splitters.add(tid)
            if _FEAT.fullmatch(tid):
                preds.extend((c, n.lineno) for c in _cols(val, lists))
        elif isinstance(n, ast.Call):
            nm, a0 = _name(n.func), n.args[0] if n.args else None
            rv = getattr(n.func, "value", None)
            rfn = _name(getattr(rv, "func", None))
            cv = nm == "split" and (_name(rv) in splitters or rfn.endswith(_END))
            if nm in _SPLITS or cv:
                splits.append(n.lineno)
                if nm == "train_test_split" and isinstance(a0, ast.Name):
                    unsplit.add(a0.id)
            elif nm in ("fit", "fit_transform") and rv is not None:
                a0_id = a0.id if isinstance(a0, ast.Name) else ""
                fits.append((n.lineno, rfn or _name(rv), a0_id))
                if isinstance(a0, (ast.Subscript, ast.List, ast.Tuple)):
                    preds.extend((c, n.lineno) for c in _cols(a0, lists))
        elif isinstance(n, ast.Constant) and type(n.value) is str and "~" in n.value:
            lhs, rhs = n.value.split("~", 1)
            if "\n" not in n.value and re.search(r"[A-Za-z_]", lhs):
                toks = re.findall(r"\b[A-Za-z_]\w*\b", rhs)
                preds.extend((t, n.lineno) for t in toks if t not in _SKIP)
    first = min(splits, default=None)
    out = [
        LeakageFinding("pre_split_fit", ln, sym if _IDENT.fullmatch(sym) else None)
        for ln, sym, a0_id in fits
        if first is not None and (ln < first or a0_id in unsplit)
    ]
    for col, ln in preds:
        s = col.strip()
        norm, sym = s.casefold(), s if _IDENT.fullmatch(s) else None
        if norm in outcomes:
            out.append(LeakageFinding("outcome_predictor_leakage", ln, sym))
        elif norm and (norm in _BARE_IDS or is_identifier_column(norm)):
            out.append(LeakageFinding("identifier_feature_leakage", ln, sym))
    out.sort(key=lambda f: (f.line, f.code, f.symbol or ""))
    return tuple(dict.fromkeys(out))
