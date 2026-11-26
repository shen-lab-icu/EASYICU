"""Advisory AST scanner for split, ID, and outcome leakage."""

import ast
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from easyicu.research_agent.mcp_policy import is_identifier_column

_BARE_IDS = frozenset("id subject stay patient admission hadm".split())
_SPLITS = frozenset(("train_test_split", "cross_val_score", "cross_validate"))
_FCALLS = frozenset("ols logit glm mixedlm rlm wls from_formula dmatrices".split())
_FEAT = re.compile(r"\A(?:x(?:_\w+)?|features?|predictors?|covariates?)\Z", re.I)
_IDENT = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]{0,47}\Z")
_SKIP = frozenset("C I Q bs cr np log exp sqrt".split())
_KEYS = ("outcome", "outcomes", "target", "post_outcome", "post_outcome_columns")


@dataclass(frozen=True, slots=True)
class LeakageFinding:
    code: str
    line: int
    symbol: str | None = None


def scan_analysis_code(
    code: str,
    *,
    outcome_columns: Iterable[str] = (),
    post_outcome_columns: Iterable[str] = (),
    spec: Mapping[str, object] | None = None,
) -> tuple[LeakageFinding, ...]:
    """Return advisory leakage findings (code, line, short AST identifier)."""
    al, binds, unsplit = {}, {}, set()
    splits, fits, preds = [], [], []

    def _seq(v: object) -> Iterable[object]:
        if isinstance(v, (bytes, bytearray, Mapping)) or not isinstance(v, Iterable):
            return ()
        return (v,) if isinstance(v, str) else v

    def _name(n: ast.AST | None) -> str:
        return al.get(n.id, n.id) if isinstance(n, ast.Name) else getattr(n, "attr", "")

    def _post(n: ast.AST) -> Iterable[ast.AST]:
        for c in ast.iter_child_nodes(n):
            yield from _post(c)
        yield n

    def _cols(n: ast.AST | None) -> list[str]:
        if isinstance(n, ast.Constant):
            return [n.value] if isinstance(n.value, str) else []
        if isinstance(n, (ast.List, ast.Tuple, ast.Set)):
            return [s for e in n.elts for s in _cols(e)]
        if isinstance(n, ast.Name):
            return list(binds.get(n.id, ()))
        if isinstance(n, ast.Attribute):
            return _cols(n.value)
        if isinstance(n, ast.Subscript):
            s = n.slice.elts[-1] if isinstance(n.slice, ast.Tuple) else n.slice
            return _cols(s) or _cols(n.value)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            drop: set[str] = set()
            if n.func.attr == "drop":
                col = next((k.value for k in n.keywords if k.arg == "columns"), None)
                drop = {c.strip().casefold() for c in _cols(col)}
            return [c for c in _cols(n.func.value) if c.strip().casefold() not in drop]
        return []

    sp = spec if isinstance(spec, Mapping) else {}
    vals = [*_seq(outcome_columns), *_seq(post_outcome_columns)]
    vals.extend(x for k in _KEYS for x in _seq(sp.get(k)))
    for d in _seq(sp.get("definitions")):
        if isinstance(d, Mapping) and d.get("role") in ("outcome", "post_outcome"):
            vals.extend((d.get("key"), d.get("column")))
    outcomes = {s.strip().casefold() for s in vals if isinstance(s, str)} - {""}
    try:
        for seq, n in enumerate(_post(ast.parse(code))):
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                al |= {a.asname: a.name.split(".")[-1] for a in n.names if a.asname}
            elif isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name):
                tid, val = n.targets[0].id, n.value
                binds[tid] = cols = _cols(val)
                if _name(getattr(val, "func", None)).endswith(("KFold", "Split")):
                    al[tid] = "KFold"
                if _FEAT.fullmatch(tid) and isinstance(val, (ast.Subscript, ast.Call)):
                    preds.extend((c, n.lineno) for c in cols)
            elif isinstance(n, ast.Call):
                nm, rv = _name(n.func), getattr(n.func, "value", None)
                rc = _name(getattr(rv, "func", None)) or _name(rv)
                kw = {k.arg: k.value for k in n.keywords if k.arg}
                a0 = n.args[0] if n.args else kw.get("X", kw.get("x"))
                if nm in _SPLITS or (nm == "split" and rc.endswith(("KFold", "Split"))):
                    splits.append(seq)
                    if nm == "train_test_split" and isinstance(a0, ast.Name):
                        unsplit.add(a0.id)
                elif nm in ("fit", "fit_transform") and rv is not None:
                    fits.append((seq, n.lineno, rc, getattr(a0, "id", "")))
                    preds.extend((c, n.lineno) for c in _cols(a0))
                f = kw.get("formula") or (a0 if "data" in kw or nm in _FCALLS else None)
                for s in _cols(f):
                    if m := re.fullmatch(r"[^\n~]*[A-Za-z_][^\n~]*~([^\n]+)", s):
                        toks = re.findall(r"\b[A-Za-z_]\w*\b", m[1])
                        preds.extend((t, n.lineno) for t in toks if t not in _SKIP)
    except (SyntaxError, TypeError, ValueError, RecursionError, MemoryError):
        return ()
    out = {
        LeakageFinding("pre_split_fit", ln, sym if _IDENT.fullmatch(sym) else None)
        for pos, ln, sym, a0_id in fits
        if splits and (pos < splits[0] or a0_id in unsplit)
    }
    for col, ln in preds:
        norm = col.strip().casefold()
        if norm in outcomes:
            out.add(LeakageFinding("outcome_predictor_leakage", ln, None))
        elif norm and (norm in _BARE_IDS or is_identifier_column(norm)):
            out.add(LeakageFinding("identifier_feature_leakage", ln, None))
    return tuple(sorted(out, key=lambda f: (f.line, f.code, f.symbol or "")))
