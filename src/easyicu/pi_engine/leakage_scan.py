"""Analysis-code leakage advisory screen; does not guarantee absence of leakage.
FN limits (H1-H3): indirect column writes (H1); partial/lambda/attr/subscript
split aliases (H2); multi-split/inter-procedural/dynamic-attr chains (H3). Never blocks."""

import ast
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from easyicu.research_agent.mcp_policy import is_identifier_column

_BARE_IDS = frozenset("id subject stay patient admission hadm".split())
_SPLITS = frozenset(("train_test_split", "cross_val_score", "cross_validate"))
_FCALLS = frozenset(
    "ols logit glm mixedlm rlm wls gls glsar quantreg gee ordinal_gee nominal_gee mnlogit probit poisson negativebinomial phreg from_formula dmatrix dmatrices".split()
)
_FEAT = re.compile(r"\A(?:x(?:_\w+)?|features?|predictors?|covariates?)\Z", re.I)
_IDENT = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]{0,47}\Z")
_SKIP = frozenset("C I Q bs cr np log exp sqrt".split())
_KEYS = ("outcome", "outcomes", "target", "post_outcome", "post_outcome_columns")
_SC = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
_FT, _KF = ("fit", "fit_transform", "transform"), ("KFold", "Split")
_PREDICATES = ("isin", "notna", "isna", "notnull", "isnull")


class _OutcomeProxy(str):
    """Keep the selected label for exact drops while preserving its provenance."""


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
    al, binds, u, mods, deps = {}, {}, set(), set(), {}
    sp, fits, preds, assignments, cv = {}, [], [], {}, set()
    proxies, fitted = {}, {}

    def _seq(v: object, explicit=False) -> Iterable[object]:
        if explicit and isinstance(v, Mapping):
            v = v.keys()
        if isinstance(v, (bytes, bytearray, Mapping)) or not isinstance(v, Iterable):
            return ()
        return (v,) if isinstance(v, str) else v

    def _name(n: ast.AST | None) -> str:
        if isinstance(n, ast.Name):
            return al.get((sc, n.id), al.get((None, n.id), n.id))
        return getattr(n, "attr", "")

    def _key(n):
        if isinstance(n, ast.Subscript):
            return _key(n.value), ast.dump(n.slice)
        key = sc, n.id if isinstance(n, ast.Name) else ast.dump(n)
        return assignments.get(key, n if isinstance(n, ast.Call) else key)

    def _post(n: ast.AST, sc=None):
        nxt, ch = (n if isinstance(n, _SC) else sc), ast.iter_child_nodes(n)
        for c in sorted(ch, key=lambda c: not isinstance(c, ast.comprehension)):
            yield from _post(c, nxt)
        yield sc, n

    def _deps(n, sc):
        if isinstance(n, ast.Name):
            return ({n.id} | deps.get((sc, n.id), set())) - mods
        f = n.func if isinstance(n, ast.Call) else None
        sk = f if isinstance(f, ast.Name) or _name(f) in _FT else 0
        it = ast.iter_child_nodes(n) if n else ()
        sources = deps.get(_key(n) if isinstance(n, ast.Subscript) else n, set())
        return sources.union(x for c in it if c is not sk for x in _deps(c, sc))

    def _cols(n: ast.AST | None) -> list[str]:
        if isinstance(n, ast.Constant):
            return [n.value] if isinstance(n.value, str) else []
        if isinstance(n, (ast.List, ast.Tuple, ast.Set)):
            return [s for e in n.elts for s in _cols(e)]
        if isinstance(n, ast.Name):
            return list(binds.get((sc, n.id), binds.get((None, n.id), ((), False)))[0])
        if isinstance(n, ast.Attribute):
            return _cols(n.value)
        if isinstance(n, ast.Subscript):
            s = n.slice.elts[-1] if isinstance(n.slice, ast.Tuple) else n.slice
            if isinstance(s, (ast.Constant, ast.List, ast.Tuple, ast.Set, ast.Name)):
                key = _key(n.value)
                return [proxies.get((key, c), c) for c in _cols(s)] or _cols(n.value)
            return _cols(n.value)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            if isinstance(n.func.value, ast.Constant) or n.func.attr in _PREDICATES:
                return []
            drop: set[str] = set()
            if n.func.attr == "drop":
                kw = {k.arg: k.value for k in n.keywords}
                col, axis = kw.get("columns"), kw.get("axis")
                if getattr(axis, "value", None) in (1, "columns"):
                    col = col or (n.args[0] if n.args else kw.get("labels"))
                drop = set(_cols(col))
            return [c for c in _cols(n.func.value) if c not in drop]
        if isinstance(n, ast.BinOp) and not any(
            isinstance(operand, ast.Constant) and isinstance(operand.value, str)
            for operand in (n.left, n.right)
        ):
            return _cols(n.left) + _cols(n.right)
        return []

    def _outcome(col):
        return isinstance(col, _OutcomeProxy) or col.strip().casefold() in outcomes

    def _reads_outcome(n):
        if isinstance(n, ast.Name):
            return binds.get((sc, n.id), binds.get((None, n.id), ((), False)))[1]
        if isinstance(n, (ast.BinOp, ast.List, ast.Tuple, ast.Set, ast.Attribute)):
            return any(map(_reads_outcome, ast.iter_child_nodes(n)))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            if n.func.attr not in ("drop", *_PREDICATES):
                return _reads_outcome(n.func.value)
        return not isinstance(n, ast.Constant) and any(map(_outcome, _cols(n)))

    try:
        cfg = spec if isinstance(spec, Mapping) else {}
        vals = [*_seq(outcome_columns, True), *_seq(post_outcome_columns, True)]
        vals.extend(x for k in _KEYS for x in _seq(cfg.get(k)))
        for d in _seq(cfg.get("definitions")):
            if isinstance(d, Mapping) and d.get("role") in ("outcome", "post_outcome"):
                vals.extend((d.get("key"), d.get("column")))
        outcomes = {s.strip().casefold() for s in vals if isinstance(s, str)} - {""}
        for seq, (sc, n) in enumerate(_post(ast.parse(code))):
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                al |= {(sc, a.asname or a.name): a.name.split(".")[-1] for a in n.names}
                mods |= {a.asname or a.name.split(".")[0] for a in n.names}
            elif isinstance(n, (ast.arg, *_SC)) and not isinstance(n, ast.Lambda):
                al[sc, n.arg if isinstance(n, ast.arg) else n.name] = ""
            elif isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None:
                targets = n.targets if isinstance(n, ast.Assign) else (n.target,)
                t, val = targets[0], n.value
                alias, ctor = _name(val), _name(getattr(val, "func", None))
                cols, tainted, parents = _cols(val), _reads_outcome(val), _deps(val, sc)
                identity = _key(val) if isinstance(val, ast.Name) else val
                if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name):
                    deps[_key(t)] = parents
                    if isinstance(col := getattr(t.slice, "value", None), str):
                        key = _key(t.value), col
                        proxies[key] = _OutcomeProxy(col) if tainted else col
                for t in (x for g in targets for x in ast.walk(g)):
                    if type(t) is ast.Name and type(t.ctx) is ast.Store:
                        key = sc, t.id
                        u.discard((sc, t.id))
                        al[key], binds[key], assignments[key] = "", ((), False), t
                        deps.pop(key, None)
                if not isinstance(targets[0], ast.Name):
                    continue
                tid = targets[0].id
                key = sc, tid
                binds[key] = cols, tainted
                deps[key], assignments[key] = parents, identity
                if alias in _SPLITS or alias.endswith(_KF) or ctor.endswith(_KF):
                    al[key] = "KFold" if ctor.endswith(_KF) else alias
                if _FEAT.fullmatch(tid) and isinstance(val, (ast.Subscript, ast.Call)):
                    preds.extend((str(c), n.lineno) for c in cols)
            elif isinstance(n, ast.Call):
                nm, rv, ln = _name(n.func), getattr(n.func, "value", None), n.lineno
                rc = _name(getattr(rv, "func", None)) or _name(rv)
                kw = {k.arg: k.value for k in n.keywords if k.arg}
                pos = int(nm in _SPLITS and nm != "train_test_split")
                a0 = n.args[pos] if len(n.args) > pos else kw.get("X", kw.get("x"))
                inline = isinstance(rv, ast.Call) and rc.endswith(_KF)
                if pos:
                    cv.update(_deps(a0, sc))
                    preds.extend((c, ln) for c in _cols(a0))
                elif nm in _SPLITS or (nm == "split" and (inline or rc == "KFold")):
                    for d in _deps(a0, sc):
                        sp.setdefault((sc, d), seq)
                    if nm == "train_test_split" and isinstance(a0, ast.Name):
                        u.add((sc, a0.id))
                elif nm in ("fit", "fit_transform") and rv is not None:
                    symbol = rc or getattr(rv, "id", "")
                    fits.append(
                        (sc, seq, ln, symbol, getattr(a0, "id", ""), n, _deps(a0, sc))
                    )
                    preds.extend((c, ln) for c in _cols(a0))
                if nm in _FT and rv is not None and a0 is not None:
                    key, matrix = _key(rv), _key(a0)
                    if nm != "transform":
                        fitted[key] = fitted[n] = matrix, n
                        if nm == "fit_transform":
                            deps[n] = {n}
                    elif key in fitted and fitted[key][0] == matrix:
                        deps[n] = {fitted[key][1]}
                f = kw.get("formula") or (a0 if nm in _FCALLS else None)
                for s in _cols(f):
                    if m := re.fullmatch(r"[^\n~]*[A-Za-z_][^\n~]*~([^\n]+)", s):
                        toks = re.findall(r"\b[A-Za-z_]\w*\b", m[1])
                        preds.extend((t, ln) for t in toks if t not in _SKIP)
    except Exception:
        return ()
    out = {
        LeakageFinding("pre_split_fit", ln, sym if _IDENT.fullmatch(sym) else None)
        for sc, p, ln, sym, aid, fit, fd in fits
        if fit in cv or (sc, aid) in u or any(p < sp.get((sc, d), -1) for d in fd)
    }
    for col, ln in preds:
        norm = col.strip().casefold()
        if _outcome(col):
            out.add(LeakageFinding("outcome_predictor_leakage", ln, None))
        elif norm and (norm in _BARE_IDS or is_identifier_column(norm)):
            out.add(LeakageFinding("identifier_feature_leakage", ln, None))
    return tuple(sorted(out, key=lambda f: (f.line, f.code, f.symbol or "")))
