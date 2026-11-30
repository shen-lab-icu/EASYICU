import os
import sys
from argparse import ArgumentParser
from fnmatch import fnmatchcase
from hashlib import sha256
from json import dumps, loads
from pathlib import Path
from subprocess import check_output, run
from tempfile import TemporaryDirectory

from easyicu.pi_engine.evo import launcher
from tools.pi_engine.sandbox_pi import read_scope_deny

OK = {(".", ".md"), ("skills", ".md"), ("rules", ".json")}
READ_SCOPE_DENY = (*read_scope_deny(), "eval_registry")
R = "Generalise; never name benchmark items or reference answers; use only evidence."
OLD = "old must be an exact verbatim substring."
P_SYS = f"Minimal *.md/rules/*.json edit. {OLD} {R} JSON:path,old,new,rationale."
R_SYS = f"Review diff vs evidence. {R} JSON:verdict(accept|reject),reason."


def _call_model(system: str, user: str, cwd: Path) -> tuple[str, str]:
    lp = launcher()
    m = os.environ.get("PI_ENGINE_MODEL") or lp.DEFAULT_MODEL
    env = {**os.environ, **lp.discover_proxy_env(lp.import_s2432("launch"))}
    env["PI_ENGINE_NODE_MODULES"] = str(lp.pi_node_modules())
    inp = [{"role": "user", "content": [{"type": "input_text", "text": user}]}]
    req = dumps(dict(model=m, instructions=system, input=inp, tools=[])).encode()
    cmd = [str(lp.node_binary()), str(lp.TOOLS_DIR / "codex_bridge.mjs"), "--respond"]
    res = run([*cmd, m, "medium"], input=req, env=env, cwd=cwd, capture_output=True)
    evs = [loads(x[6:]) for x in res.stdout.decode().splitlines() if x[:6] == "data: "]
    by = {e.get("type"): e for e in evs}
    t = (by.get("response.output_text.done") or {}).get("text", "")
    u = (by.get("response.completed", {}).get("response") or {}).get("model", "")
    assert not res.returncode and t and u
    return t, u


def main(argv: list[str] | None = None) -> int:
    registry = os.environ.get("PI_ENGINE_SNAPSHOT_REGISTRY")
    registry_parent = (
        Path(os.path.realpath(Path(registry).parent))
        if registry and os.path.isabs(registry)
        else None
    )

    def _ok(r: str) -> bool:
        p = Path(r)
        return (p.parent.as_posix(), p.suffix) in OK and ".." not in p.parts

    def _bad(p: str | Path) -> bool:
        resolved = Path(os.path.realpath(p))
        if registry_parent is not None and resolved.is_relative_to(registry_parent):
            return True
        return any(
            fnmatchcase(f"{resolved}/", f"{'' if s[0] == '/' else '*/'}{s}/*")
            for s in READ_SCOPE_DENY
        )

    def _unsafe(p: Path, root: Path, strict: bool = True) -> bool:
        rel = p.relative_to(root).parts if strict else ()
        if any(root.joinpath(*rel[: i + 1]).is_symlink() for i in range(len(rel))):
            return True
        return _bad(p) or (strict and not p.resolve().is_relative_to(root.resolve()))

    def _chk(ok: object, msg: str) -> None:
        if not ok:
            raise ValueError(msg)

    def _locked(p: Path) -> bytes | None:
        with os.fdopen(os.open(p, os.O_RDONLY | os.O_NOFOLLOW), "rb") as f:
            return None if os.fstat(f.fileno()).st_nlink != 1 else f.read(2048)

    ap = ArgumentParser()
    ap.add_argument("--skills-root", type=Path, required=True)
    ap.add_argument("--pack", type=Path)
    ap.add_argument("--snapshot", type=Path, action="append", default=[])
    ap.add_argument("--max", type=int, default=2)
    ap.add_argument("--stub", action="store_true")
    a = ap.parse_args(argv)
    for i, p in enumerate([a.skills_root, *([a.pack] if a.pack else []), *a.snapshot]):
        st, bad = i > 0, (i > 0 and (".." in p.parts or p.is_symlink())) or _bad(p)
        rt = Path() if bad else Path(os.path.realpath(p))
        w = () if bad or not rt.is_dir() else os.walk(rt)
        if bad or any(_unsafe(Path(r, n), rt, st) for r, d, f in w for n in d + f):
            return print("read_scope_denied", file=sys.stderr) or print("[]") or 0
    raw = loads(sys.stdin.read() or "{}").get("evidence")
    xs = [raw] if isinstance(raw, dict) else raw if isinstance(raw, list) else []
    ks = ("item_id", "check_id", "cause", "pointers")
    ev = [{k: e[k] for k in ks if k in e} for e in xs if isinstance(e, dict) and e]
    if not ev:
        return print("refused: empty_evidence", file=sys.stderr) or print("[]") or 0
    fids = [[str(e.get("item_id", "")), str(e.get("check_id", ""))] for e in ev]
    out, why, pk, rr = [], "", {}, '{"verdict":"accept","reason":"ok"}'
    with TemporaryDirectory(prefix="evo-propose-") as td:
        c = (Path(td) / "skills").resolve()
        run(["git", "clone", "-q", str(a.skills_root), str(c)], check=True)
        ps = [p for p in sorted(c.rglob("*")) if p.is_file()]
        files = {r: p.read_text() for p in ps if _ok(r := str(p.relative_to(c)))}
        pr = Path(os.path.realpath(a.pack)) if a.pack else None
        for p in sorted(pr.glob("*/engine/prompt.md"))[:4] if pr else ():
            if _unsafe(p, pr) or (p.is_file() and (bs := _locked(p)) is None):
                return print("read_scope_denied", file=sys.stderr) or print("[]") or 0
            if p.is_file():
                pk[p.parents[1].name] = bs.decode(errors="replace")[:500]
        for _ in range(1 if a.stub else max(0, min(a.max, 6))):
            try:
                if a.stub:
                    r0 = next(r for r in files if r.endswith(".md"))
                    ln = files[r0].splitlines()[-1]
                    s = dict(path=r0, old=ln, new=f"{ln}\nOk.", rationale="General.")
                    used = "stub-pi-model"
                else:
                    p_in = dumps({"evidence": ev, "files": files, "pack": pk})
                    raw_p, used = _call_model(P_SYS, p_in, c)
                    s = loads(raw_p[raw_p.find("{") : raw_p.rfind("}") + 1])
                t = (c / str(s["path"])).resolve()
                b = t.read_text() if t.is_relative_to(c) and t.is_file() else ""
                _chk(b and (o := s["old"]) and o in b and o != s["new"], "bad_edit")
                t.write_text(b.replace(o, s["new"], 1))
                diff = check_output(["git", "diff"], cwd=c, text=True)
                run(["git", "checkout", "--", "."], cwd=c, check=True)
                hs = [x[4:] for x in diff.splitlines() if x[:4] in {"--- ", "+++ "}]
                ok_d = hs and all(h[:2] in ("a/", "b/") and _ok(h[2:]) for h in hs)
                _chk(ok_d, "disallowed_path")
                _chk(len(diff.encode()) <= 4000, "diff_too_large")
                r_in = dumps({"evidence": ev, "diff": diff})
                raw_r = rr if a.stub else _call_model(R_SYS, r_in, c)[0]
                rev = loads(raw_r[raw_r.find("{") : raw_r.rfind("}") + 1])
                _chk(str(rev.get("verdict", "")).lower() == "accept", "review_rejected")
                rcpt = f"accept:{sha256(raw_r.encode()).hexdigest()}"
                item = dict(diff=diff, failure_ids=fids, rationale=str(s["rationale"]))
                out.append({**item, "proposer_model": used, "review_receipt": rcpt})
            except ValueError as exc:
                why = f"refused: {exc}"
            except Exception:
                out, why = [], "refused: model_error"
                break
    return (not out and print(why, file=sys.stderr)) or print(dumps(out)) or 0


if __name__ == "__main__":
    raise SystemExit(main())
