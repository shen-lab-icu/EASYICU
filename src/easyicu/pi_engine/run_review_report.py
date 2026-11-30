"""Projection-only engineering run review report (HTML + PDF) for pi_engine."""

import html
import json
import os
import re
import stat
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from subprocess import SubprocessError
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from easyicu.research_agent.canonical_json import canonical_sha256, sha256_bytes
from easyicu.research_agent.reporting.latex import scaffold_to_latex
from easyicu.research_agent.reporting.pdf_render import render_pdf_for_run

from .contracts import EngineConfig, ToolContext
from .guard import _reject_constant, guard_output, scan_text_lines

_SHA = re.compile(r"^[0-9a-f]{64}$")
_KMAP = {"n": "size", "excluded": "removed", "events": "tally", "count": "qty"}
_SKIP = frozenset({"html_path", "pdf_path", "pdf_unavailable"})
_META = frozenset({"run_id", "authority_class", "publication_authorized"})
_NOTE = "Engineering run review projection only. Not a clinical manuscript; clinical and publication authority remain withheld."
_CSS = "body{margin:0;background:#f5f3ec;color:#17211d;font:15px/1.5 sans-serif}main{max-width:960px;margin:0 auto;padding:24px;background:#fffdf8}header{padding:16px;border-radius:8px;background:#143a34;color:#fff}.meta{font:12px monospace;color:#cde8e1}section{margin:14px 0;padding-top:8px;border-top:1px solid #d8d4c8}footer{margin-top:16px;padding:10px;background:#edf0ea;font-size:12px}"


class RunReviewReportResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    authority_class: str = "engineering_validation_only"
    publication_authorized: Literal[False] = False
    run_id: str = "unavailable"
    status: Literal["complete", "partial", "guard_blocked"] = "partial"
    guard_status: Literal["passed", "redacted", "blocked"] = "passed"
    payload_sha256: str = ""
    missing_inputs: list[str] = Field(default_factory=list)
    corrupt_inputs: list[str] = Field(default_factory=list)
    plan_review: dict[str, Any] = Field(default_factory=dict)
    steps: list[dict[str, Any]] = Field(default_factory=list)
    gates: dict[str, Any] = Field(default_factory=dict)
    evidence_counts: dict[str, Any] = Field(default_factory=dict)
    advisory_review: dict[str, Any] | None = None
    deliverables: list[dict[str, Any]] = Field(default_factory=list)
    source_bindings: list[dict[str, Any]] = Field(default_factory=list)
    html_path: str | None = None
    pdf_path: str | None = None
    pdf_unavailable: str | None = None


def _load(base: Path, rel: str, jl: bool = False) -> tuple[Any, bytes | None, str]:
    parts = PurePosixPath(rel).parts
    if not parts or parts[0] in ("/", "\\") or ".." in parts or "\\" in rel:
        return None, None, "corrupt"
    cur = base
    for p in parts:
        cur /= p
        if cur.is_symlink() or not os.path.lexists(cur):
            return None, None, "corrupt" if cur.is_symlink() else "missing"
    try:
        fl = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(os.open(cur, fl), "rb") as fh:
            st = os.fstat(fh.fileno())
            if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
                return None, None, "corrupt"
            raw = fh.read(8_388_609)
        if len(raw) > 8_388_608:
            return None, None, "corrupt"
        txt = raw.decode("utf-8")
        ls = [x for x in txt.splitlines() if x.strip()] if jl else [txt]
        rs = [json.loads(x, parse_constant=_reject_constant) for x in ls]
        ok = all(isinstance(r, dict) for r in rs)
        return ((rs if jl else rs[0]), raw, "ok") if ok else (None, raw, "corrupt")
    except (OSError, UnicodeDecodeError, ValueError, RecursionError):
        return None, None, "corrupt"


def _render(res: RunReviewReportResult) -> tuple[str, str]:
    def fmt(v: Any) -> list[str]:
        if isinstance(v, Mapping):
            out: list[str] = []
            for k, x in v.items():
                lb = _KMAP.get(k, str(k))
                if isinstance(x, list):
                    out.extend([f"{lb} ({len(x)})", *fmt(x)])
                elif isinstance(x, Mapping):
                    out.append(f"{lb} | " + (", ".join(fmt(x)) if x else "none"))
                elif x not in (None, ""):
                    out.append(f"{lb} | {x}")
            return out or ["none"]
        if isinstance(v, list):
            xs = [x for x in v if x not in (None, "")]
            ls = [" | ".join(fmt(x)) if isinstance(x, Mapping) else str(x) for x in xs]
            return ls or ["none"]
        return [str(v)] if v not in (None, "") else ["none"]

    e, rid, sha = html.escape, html.escape(res.run_id), html.escape(res.payload_sha256)
    md = [f"# Run Review Report: {res.run_id}", "", _NOTE]
    hdr = f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="easyicu-authority-class" content="{e(res.authority_class)}"><meta name="easyicu-payload-sha256" content="{sha}"><title>Run Review Report: {rid}</title><style>{_CSS}</style></head><body><main><header><h1>Run Review Report: {rid}</h1><div class="meta">status {e(res.status)} | guard {e(res.guard_status)} | payload_sha256 {sha}</div></header>'
    hp = [hdr]
    for k, val in res.model_dump(exclude=_SKIP | _META).items():
        if val is not None:
            ti, ls = k.replace("_", " ").title(), fmt(val)
            md.extend(["", f"## {ti}", *(f"- {x}" for x in ls)])
            lis = "".join(f"<li>{e(x)}</li>" for x in ls)
            hp.append(f"<section><h2>{e(ti)}</h2><ul>{lis}</ul></section>")
    hp.append(f"<footer><strong>{_NOTE}</strong></footer></main></body></html>")
    return "\n".join(md) + "\n", "\n".join(hp) + "\n"


def project_run_review_report(
    run_dir: Path | str | None,
) -> tuple[RunReviewReportResult, str, str]:
    """Project a finished pi run directory into a guarded review report."""
    ok = isinstance(run_dir, (str, Path)) and str(run_dir).strip()
    root = Path(run_dir) if ok else None
    if root is None or root.is_symlink() or not root.is_dir():
        g0 = {"deliverables_status": "missing", "authority_withheld": True}
        sha = canonical_sha256({"missing_inputs": ["run_dir"]})
        kw0 = dict(payload_sha256=sha, missing_inputs=["run_dir"], gates=g0)
        r0 = RunReviewReportResult(**kw0, evidence_counts={"cohort_status": "missing"})
        return r0, *_render(r0)
    w = root / "work"
    use_w = not (root / "receipts").exists() and w.is_dir() and not w.is_symlink()
    work = w if use_w else root
    miss, corr, binds = [], [], []

    def _t(v: Any, n: int = 160) -> str:
        return re.sub(r"\s+", " ", "" if v is None else str(v)).strip()[:n]

    def _u(v: Any) -> int | None:
        v = int(v) if type(v) is float and v.is_integer() else v
        return v if type(v) is int and v >= 0 else None

    def ms(x: Any) -> list[Mapping[str, Any]]:
        return [r for r in x if isinstance(r, Mapping)] if isinstance(x, list) else []

    def get(base: Path, rel: str, req: bool = False, jl: bool = False) -> Any:
        obj, raw, st = _load(base, rel, jl)
        if st != "missing" or req:
            h = sha256_bytes(raw) if raw else ""
            binds.append({"artifact": rel, "sha256": h, "status": st})
        if st == "missing" and req:
            miss.append(rel)
        elif st == "corrupt":
            corr.append(rel)
        return obj

    def tally(src: Any, rows: list[Any], keys: tuple[str, ...]) -> dict[str, int]:
        out: dict[str, int] = {}
        if isinstance(src, Mapping):
            for k, v in src.items():
                if isinstance(k, str) and (n := _u(v)) is not None:
                    out[_t(k, 80)] = n
        for r in [] if out else (ms(src) or rows):
            nm = next((r[k] for k in keys if isinstance(r.get(k), str) and r[k]), "")
            if nm:
                k = _t(nm, 80)
                out[k] = out.get(k, 0) + 1
        return dict(sorted(out.items()))

    def row(r: Mapping[str, Any], ks: tuple[str, str], fb: str, *opt: str):
        d: dict[str, Any] = {"label": _t(r.get(ks[0]) or r.get(ks[1]), 80) or fb}
        for k in ("n", *opt):
            if k == "n" or r.get(k) is not None:
                v = r.get(k)
                fv = _u(v) if type(v) is float else v
                d[k] = _t(v, 40) if k == "measure" else fv
        return d

    rec = get(work, "receipts/run_receipt.json", True) or {}
    res_doc = get(work, "results/result_tables.json")
    if res_doc is None and "results/result_tables.json" not in corr:
        res_doc = get(work, "deliverables/result_tables.json")
        if res_doc is None and "deliverables/result_tables.json" not in corr:
            miss.append("results/result_tables.json")
    dlv = get(work, "receipts/deliverables.json", True) or {}
    adv_d = get(work, "receipts/advisory_review.json", True)
    disc = get(work, "receipts/discovery.jsonl", False, True) or []
    gr = get(root, "guard.jsonl", False, True) if root != work else None
    g_rows = gr if gr is not None else (get(work, "guard_log.jsonl", False, True) or [])
    specs, sd = [], work / "results/specs"
    if not sd.is_symlink() and sd.is_dir():
        for p in sorted(sd.iterdir(), key=lambda x: x.name):
            if p.suffix == ".json" and (sp := get(work, f"results/specs/{p.name}")):
                mt = sp.get("method")
                tl = _t(mt.get("tool"), 64) if isinstance(mt, Mapping) else ""
                iid = _t(sp.get("idea_id"), 64) or p.stem
                specs.append({"idea_id": iid, "tool": tl})
    cnt = tally(rec.get("tools_called"), g_rows, ("tool",))
    gsum = tally(rec.get("guard_summary"), g_rows, ("guard", "status"))
    fk = (("severity", 24), ("code", 64), ("message", 160))
    fs = ms(rec.get("validator_findings"))
    finds = [{k: _t(f.get(k), n) for k, n in fk} for f in fs]
    confs, delivs = [], []
    for c in ms(rec.get("confirmations")):
        cp, aa = _t(c.get("confirm_point"), 40), bool(c.get("auto_accepted"))
        confs.append({"confirm_point": cp, "auto_accepted": aa})
    for d in ms(dlv.get("files") or rec.get("deliverables")):
        if isinstance(p := d.get("path"), str):
            low = d["sha256"].lower() if isinstance(d.get("sha256"), str) else ""
            sh = low if _SHA.fullmatch(low) else ""
            sz = _u(d.get("size_bytes", d.get("bytes"))) or 0
            delivs.append({"path": _t(p, 140), "sha256": sh, "size_bytes": sz})
    rd = res_doc or {}
    fl, es = ms(rd.get("cohort_flow")), ms(rd.get("estimates"))
    flow = [row(r, ("step", "name"), "stage", "excluded") for r in fl]
    ests = [row(r, ("label", "id"), "estimate", "events", "measure") for r in es]
    adv = None
    if isinstance(adv_d, Mapping):
        cr = []
        for c in ms(adv_d.get("critiques")):
            a, b = _t(c.get("reviewer"), 32), _t(c.get("recommendation"), 32)
            n = len(ms(c.get("comments")))
            cr.append({"reviewer": a, "recommendation": b, "notes": n})
        ar = _t(adv_d.get("aggregated_recommendation"), 32) or "unknown"
        adv = {"advisory_only": True, "recommendation": ar, "critiques": cr}
    cd = rec.get("engine_config") or rec.get("config")
    cd = cd if isinstance(cd, Mapping) else {}
    mc = max(10, _u(cd.get("min_cell")) or 10, _u(rd.get("min_cell")) or 10)
    rt = max(1, _u(cd.get("round_to")) or 10)
    cfg = EngineConfig(engine="pi", min_cell=mc, round_to=rt)
    rid = _t(rec.get("run_id"), 100) or _t(root.name, 100) or "unknown"
    cstat = "missing" if res_doc is None else ("empty" if not flow else "present")
    bs = sorted(binds, key=lambda b: b["artifact"])
    ms_l, cs_l = sorted(set(miss)), sorted(set(corr))
    ctx = ToolContext("review", rid, work, {}, cfg, work / "guard_log.jsonl")
    bk = {"missing_inputs": ms_l, "corrupt_inputs": cs_l, "source_bindings": bs}

    g_in: dict[str, Any] = {"run_label": rid, "cohort_flow": flow, "estimates": ests}
    g_in["database"] = _t(rd.get("database"), 40) or "unspecified"
    g_in["question"] = _t(rd.get("question"), 260)
    g_in["finding_messages"] = [f["message"] for f in finds if f["message"]]
    g_in["deliverable_paths"] = [d["path"] for d in delivs if d["path"]]
    env = {"status": "ok", "summary": "Review.", "data": g_in, "files": []}
    g1, st1 = guard_output(env, ctx)
    res, md_txt, html_txt, st2, md_l = None, "", "", st1, []
    if st1 != "blocked":
        gd = g1["data"]
        g_fl = gd.get("cohort_flow", [])
        sup = any(isinstance(r.get("n"), str) for r in g_fl if isinstance(r, Mapping))
        ev = {k: gd[k] for k in ("database", "question", "cohort_flow", "estimates")}
        ev["cohort_status"] = "suppressed" if cstat == "present" and sup else cstat
        for k in ("definitions", "tables", "figures"):
            ev[f"{k[:-1]}_items"] = len(rd.get(k) or ())
        frz = [_t(r.get("idea_id"), 64) for r in disc if r.get("event") == "freeze"]
        ds = _t(dlv.get("analysis_status"), 40) or "missing"
        gt = {"deliverables_status": ds, "guard_summary": gsum}
        gt["validator_findings"], gt["authority_withheld"] = finds, True
        kw = dict(bk, run_id=gd.get("run_label", rid), deliverables=delivs)
        kw["status"] = "partial" if (ms_l or cs_l) else "complete"
        kw["guard_status"] = "redacted" if st1 == "redacted" else "passed"
        kw["plan_review"] = {"specs": specs, "freezes": frz, "confirmations": confs}
        kw["steps"] = [{"tool": k, "calls": v} for k, v in cnt.items()]
        kw["gates"], kw["evidence_counts"], kw["advisory_review"] = gt, ev, adv
        res = RunReviewReportResult(**kw)
        drop = _SKIP | {"payload_sha256", "guard_status"}
        psha = canonical_sha256(res.model_dump(exclude=drop))
        res = res.model_copy(update={"payload_sha256": psha})
        md_txt, html_txt = _render(res)
        shas = (psha, *(b["sha256"] for b in bs), *(d["sha256"] for d in delivs))
        allow = {d for d in shas if _SHA.fullmatch(d)}
        htm_l: list[str] = []
        for src, dst in ((md_txt, md_l), (html_txt, htm_l)):
            for raw in src.splitlines():
                if ln := raw.replace("\r", "").replace("\t", " ").strip():
                    for d in allow:
                        ln = ln.replace(d, "sha256-verified")
                    dst.append(ln)
        env["data"] = {"report_text": md_l, "report_html": htm_l}
        _, st2 = guard_output(env, ctx)
    if res is None or st2 == "blocked" or scan_text_lines(md_l, min_cell=cfg.min_cell):
        bsha = canonical_sha256({"source_bindings": bs, "blocked": True})
        kw = dict(bk, run_id="redacted", status="guard_blocked", guard_status="blocked")
        kw["payload_sha256"], kw["pdf_unavailable"] = bsha, "guard_blocked"
        kw["gates"] = {"authority_withheld": True}
        kw["evidence_counts"] = {"cohort_status": cstat}
        return RunReviewReportResult(**kw), "", ""
    if st2 == "redacted":
        res = res.model_copy(update={"guard_status": "redacted"})
    return res, md_txt, html_txt


def write_run_review_report(
    run_dir: Path | str | None, out_dir: Path | str | None, *, render_pdf: bool = True
) -> RunReviewReportResult:
    """Project a finished pi run and write ``review_report.html`` + ``review_report.pdf``."""

    def write_one(p: Path, data: bytes) -> None:
        bad = os.path.lexists(p) and (not p.is_file() or p.lstat().st_nlink != 1)
        if p.is_symlink() or bad:
            raise ValueError("Unsafe report output path.")
        with NamedTemporaryFile(dir=p.parent, prefix=".review-", delete=False) as fh:
            fh.write(data)
            tmp_p = Path(fh.name)
        os.chmod(tmp_p, 0o600)
        os.replace(tmp_p, p)

    res, md_txt, html_txt = project_run_review_report(run_dir)
    if res.guard_status == "blocked":
        return res
    ok = isinstance(out_dir, (str, Path)) and str(out_dir).strip()
    dest = Path(out_dir) if ok else None
    upd: dict[str, Any] = {"status": "partial", "pdf_unavailable": "invalid_out_dir"}
    if dest and not dest.is_symlink() and not (dest.exists() and not dest.is_dir()):
        hf = dest / "review_report.html"
        try:
            dest.mkdir(parents=True, exist_ok=True)
            write_one(hf, html_txt.encode("utf-8"))
            upd = {"html_path": str(hf), "pdf_unavailable": "pdf_disabled"}
        except (OSError, ValueError):
            upd["pdf_unavailable"] = "write_failed"
    if render_pdf and "html_path" in upd and dest is not None:
        try:
            with TemporaryDirectory(prefix=".review-pdf-", dir=dest) as tmp:
                tp = Path(tmp) / "review_report.tex"
                db = res.evidence_counts.get("database") or None
                ti = f"Run Review Report: {res.run_id}"
                au = ["EasyICU Engineering Review Projection"]
                kw = dict(markdown=md_txt, title=ti, authors=au, source_database=db)
                tex = scaffold_to_latex(**kw).replace(r"\date{\today}", r"\date{}")
                tp.write_text(tex, encoding="utf-8")
                ren = render_pdf_for_run(tex_path=tp)
                if ren.success and ren.pdf_path is not None:
                    pf = dest / "review_report.pdf"
                    write_one(pf, ren.pdf_path.read_bytes())
                    upd.update(pdf_path=str(pf), pdf_unavailable=None)
                else:
                    why = "pdf_render_failed" if ren.engine else "no_tex_engine"
                    upd["pdf_unavailable"] = why
        except (OSError, ValueError, SubprocessError):
            upd["pdf_unavailable"] = "pdf_render_failed"
    return res.model_copy(update=upd)
