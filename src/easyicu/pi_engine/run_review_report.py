"""Projection-only engineering run review report (HTML + PDF) for pi_engine."""

import html
import json
import os
import re
import stat
from enum import Enum
from pathlib import Path
from subprocess import SubprocessError
from tempfile import TemporaryDirectory
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from easyicu.research_agent.authority import filesystem
from easyicu.research_agent.canonical_json import canonical_sha256, sha256_bytes
from easyicu.research_agent.reporting.latex import _escape_latex
from easyicu.research_agent.reporting.pdf_render import render_pdf_for_run
from easyicu.runtime.platform_compat import lock_exclusive, secure_directory_tree

from . import guard
from .contracts import EngineConfig, ToolContext
from .tools_results import _open_artifact

_COUNT_LABELS = {"n": "size", "excluded": "removed", "events": "tally"}
_PATH = re.compile(r"""(?:^|[\s=:('"\[])(?:/|[A-Za-z]:[\\/]|\.\./)|\\""")
_PUBLIC = {"manuscript", "deliverables", "results", "figures", "code", "receipts"}
_SKIP = frozenset({"html_path", "pdf_path", "pdf_unavailable"})
_NOTE = "Engineering validation only. Clinical and publication authority are withheld."
_TEX = r"\documentclass{article}\usepackage[T1]{fontenc}\begin{document}\sloppy "
_CSS = "body{margin:0;background:#f5f3ec;color:#17211d;font:15px/1.5 sans-serif}main{max-width:960px;margin:0 auto;padding:24px;background:#fffdf8}header{padding:16px;border-radius:8px;background:#143a34;color:#fff}.meta{font:12px monospace;color:#cde8e1}section{margin:14px 0;padding-top:8px;border-top:1px solid #d8d4c8}footer{margin-top:16px;padding:10px;background:#edf0ea;font-size:12px}"


class PDFUnavailable(str, Enum):
    NO_TEX = "no_tex_engine"
    FAILED = "pdf_render_failed"
    DISABLED = "pdf_disabled"
    BLOCKED = "guard_blocked"
    INVALID_DIR = "invalid_out_dir"
    WRITE_FAILED = "write_failed"


class RunReviewReportResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    authority_class: str = "engineering_validation_only"
    publication_authorized: Literal[False] = False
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
    html_path: str | None = None
    pdf_path: str | None = None
    pdf_unavailable: PDFUnavailable | None = None


def _load(base: Path, rel: str, jl: bool = False) -> tuple[Any, bytes | None, str]:
    raw = None
    try:
        with _open_artifact(base, rel) as stream:
            raw = stream.read(8_388_609)
        if len(raw) > 8_388_608:
            return None, None, "corrupt"
        txt = raw.decode("utf-8")
        ls = [x for x in txt.splitlines() if x.strip()] if jl else [txt]
        parser = json.JSONDecoder(
            object_pairs_hook=guard._unique_pairs, parse_constant=guard._reject_constant
        )
        rs = [parser.decode(line) for line in ls]
        if any(not isinstance(r, dict) for r in rs):
            return None, raw, "corrupt"
        return (rs if jl else rs[0]), raw, "ok"
    except FileNotFoundError:
        return None, None, "missing"
    except (OSError, ValueError, RecursionError):
        return None, raw, "corrupt"


def _render(res: RunReviewReportResult, *, checking=False) -> tuple[str, str]:
    def fmt(v):
        if isinstance(v, list):
            return [" | ".join(fmt(item)) for item in v]
        if not isinstance(v, dict):
            return [f"{v:,}" if type(v) is int else str(v)]
        return [
            f"{_COUNT_LABELS.get(k, k)} | {line}"
            for k, x in v.items()
            if x not in (None, "", [], {})
            for line in fmt(x)
        ]

    sha = "digest" if checking else res.payload_sha256
    md = ["# Run review report", "", _NOTE, f"Payload SHA-256 | {sha}"]
    hdr = f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="easyicu-authority-class" content="{res.authority_class}"><meta name="easyicu-payload-sha256" content="{sha}"><title>Run review report</title><style>{_CSS}</style></head><body><main><header><h1>Run review report</h1><div class="meta">status {res.status} | guard {res.guard_status} | payload_sha256 {sha}</div></header>'
    hp = [hdr]
    metadata = {"payload_sha256", "authority_class", "publication_authorized"}
    for key, value in res.model_dump(exclude=_SKIP | metadata).items():
        title = key.replace("_", " ").title()
        lines = fmt(value) if value else ["None recorded"]
        md.extend(["", f"## {title}", *(f"- {line}" for line in lines)])
        lis = "\n".join(f"<li>{html.escape(line)}</li>" for line in lines)
        hp.append(f"<section><h2>{title}</h2><ul>{lis}</ul></section>")
    hp.append(f"<footer><strong>{_NOTE}</strong></footer></main></body></html>")
    return "\n".join(md) + "\n", "\n".join(hp) + "\n"


def project_run_review_report(
    run_dir: Path | str | None,
) -> tuple[RunReviewReportResult, str, str]:
    """Project a finished pi run directory into a guarded review report."""
    root = None
    if isinstance(run_dir, (Path, str)) and str(run_dir).strip():
        candidate = Path(run_dir)
        if candidate.is_dir() and not candidate.is_symlink():
            root = candidate
    work = root or Path(".")
    if root and not os.path.lexists(root / "receipts") and (root / "work").exists():
        work = root / "work"
    miss, corr, bindings = ([] if root else ["run_dir"]), [], {}

    def fields(record, names):
        return {
            k: " ".join(v.split())
            for k in names.split()
            if isinstance(v := record.get(k), str)
        }

    def records(value, names):
        return [fields(r, names) for r in rows(value)]

    def rows(value):
        return [
            r for r in (value if isinstance(value, list) else []) if isinstance(r, dict)
        ]

    def get(rel, key="", *, digest=""):
        if root is None:
            return None
        obj, raw, st = _load(work, rel, rel.endswith(".jsonl"))
        h = sha256_bytes(raw) if raw is not None else ""
        if st == "ok" and ((key and obj.get(key) is None) or (digest and h != digest)):
            obj, st = None, "corrupt"
        if raw is not None:
            bindings[rel] = h
        if st == "missing" and key:
            miss.append(rel)
        if st == "corrupt":
            corr.append(rel)
        return obj

    def counters(src: Any) -> dict[str, int]:
        if not isinstance(src, dict):
            return {}
        return {k: v for k, v in src.items() if type(v) is int and 0 <= v < 10**9}

    def count(value):
        return int(value) if type(value) is float and value.is_integer() else value

    def counts(items, labels, key):
        return [
            dict(fields(item, labels), **{k: count(item.get(k)) for k in ("n", key)})
            for item in items
        ]

    rec = get("receipts/run_receipt.json", "tools_called") or {}
    results_path = "results/result_tables.json"
    res_doc = get(results_path)
    if root and res_doc is None and results_path not in corr:
        res_doc = get("deliverables/result_tables.json")
        if res_doc is None and "deliverables/result_tables.json" not in corr:
            miss.append(results_path)
    dlv = get("receipts/deliverables.json", "analysis_status") or {}
    adv_d = get("receipts/advisory_review.json", "aggregated_recommendation")
    disc = get("receipts/discovery.jsonl") or []
    specs, seen = [], set()
    for event in disc:
        if event.get("event") != "freeze":
            continue
        idea, sha = event.get("idea_id"), event.get("sha256")
        if not isinstance(idea, str) or not guard.safe_file_part(idea) or idea in seen:
            corr.append("receipts/discovery.jsonl")
            continue
        seen.add(idea)
        name = f"results/specs/{idea}.json"
        spec = get(name, "method", digest=sha) if isinstance(sha, str) and sha else None
        if spec and spec.get("idea_id") == idea and isinstance(spec["method"], dict):
            specs.append(dict(idea=idea, **fields(spec["method"], "tool")))
        elif spec or not isinstance(sha, str) or not sha:
            corr.append(name)
    tools = rec.get("tools_called")
    steps = records(tools, "tool guard_status")
    steps.extend(dict(tool=k, calls=v) for k, v in counters(tools).items())
    paths = (
        item.get("path") for item in rows(dlv.get("files", rec.get("deliverables")))
    )
    delivs = [
        {"path": path}
        for path in paths
        if isinstance(path, str)
        and guard._safe_files([path])
        and path.partition("/")[0] in _PUBLIC
    ]
    rd = res_doc or {}
    fl = rows(rd.get("cohort_flow"))
    adv = fields(adv_d, "aggregated_recommendation") if adv_d else None
    if adv is not None:
        adv["critiques"] = records(adv_d.get("critiques"), "reviewer recommendation")
    config = rec.get("engine_config", rec.get("config")) or {}
    if not isinstance(config, dict):
        return _blocked()
    min_cell = "min_cell"
    policy = config.get(min_cell, 10), rd.get(min_cell, 10), config.get("round_to", 10)
    if not all(type(v) is int and 0 < v < 10**9 for v in policy):
        return _blocked()
    floor, step = max(10, *policy[:2]), policy[2]
    cfg = EngineConfig(engine="pi", min_cell=floor, round_to=step)
    ctx = ToolContext("review", "review", work, {}, cfg, work / "guard_log.jsonl")
    raw_flow = rd.get("cohort_flow")
    cstat = "present" if fl else "empty" if raw_flow == [] else "missing"
    if res_doc is not None and raw_flow != fl:
        corr.append("result_tables.cohort_flow")
    clinical = fields(rd, "database question")
    clinical.update(
        cohort_status=cstat,
        cohort_flow=counts(fl, "step name", "excluded"),
        estimates=counts(rows(rd.get("estimates")), "label measure", "events"),
    )
    env = dict(status="ok", summary="Review.", data=clinical, files=[])
    guarded, status = guard.guard_output(env, ctx)
    if status == "blocked":
        return _blocked()
    evidence = guarded["data"]
    if any(isinstance(r.get("n"), str) for r in evidence["cohort_flow"]):
        evidence["cohort_status"] = "suppressed"
    plan = {"specs": specs}
    plan["confirmations"] = records(rec.get("confirmations"), "confirm_point")
    plan["review_rounds"] = records(rec.get("review_rounds"), "role action")
    gates = fields(dlv, "analysis_status reason")
    gates["guard_summary"] = counters(rec.get("guard_summary"))
    gates["validator_findings"] = records(
        rec.get("validator_findings"), "severity code message"
    )
    gates["authority_withheld"] = True
    res = RunReviewReportResult(
        missing_inputs=sorted(set(miss)),
        corrupt_inputs=sorted(set(corr)),
        status="partial" if miss or corr else "complete",
        guard_status=status,
        plan_review=plan,
        steps=steps,
        gates=gates,
        evidence_counts=evidence,
        advisory_review=adv,
        deliverables=delivs,
    )
    plain, page = _render(res, checking=True)
    lines = plain.splitlines()
    env["data"] = dict(report_text=lines, report_html=page.splitlines())
    _, decision = guard.guard_output(env, ctx)
    if (
        decision != "passed"
        or guard.scan_text_lines(lines, min_cell=floor)
        or _PATH.search(plain)
    ):
        return _blocked()
    payload = res.model_dump(exclude=_SKIP | {"payload_sha256"})
    try:
        digest = canonical_sha256([bindings, payload])
    except UnicodeError:
        return _blocked()
    res = res.model_copy(update={"payload_sha256": digest})
    return res, *_render(res)


def _blocked() -> tuple[RunReviewReportResult, str, str]:
    res = RunReviewReportResult(status="guard_blocked", guard_status="blocked")
    return res.model_copy(update={"pdf_unavailable": PDFUnavailable.BLOCKED}), "", ""


def write_run_review_report(
    run_dir: Path | str | None, out_dir: Path | str | None, *, render_pdf: bool = True
) -> RunReviewReportResult:
    """Project a finished pi run and write ``review_report.html`` + ``review_report.pdf``."""

    res, plain, page = project_run_review_report(run_dir)
    if not page:
        return res
    html_name, pdf_name = "review_report.html", "review_report.pdf"
    reason = PDFUnavailable.INVALID_DIR
    try:
        if not isinstance(out_dir, (Path, str)) or not str(out_dir).strip():
            raise ValueError
        dest = Path(out_dir).absolute()
        selection = secure_directory_tree(
            Path(dest.anchor), dest.parts[1:], create=True
        )
        with selection as selected, filesystem.AnchoredDirectory.open(dest) as out:
            if selected.fd is not None:
                lock_exclusive(selected.fd)
            reason = PDFUnavailable.WRITE_FAILED
            for name in (html_name, pdf_name):
                if not out.is_absent(name):
                    info = out.stat(name)
                    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                        raise ValueError
            selected.assert_still_selected()
            out.unlink(pdf_name)
            out.replace_bytes(html_name, page.encode())
            res = res.model_copy(update={"html_path": str(dest / html_name)})
            reason = PDFUnavailable.DISABLED
            if render_pdf:
                reason = PDFUnavailable.FAILED
                with TemporaryDirectory(prefix=".review-", dir=dest) as scratch:
                    tex = Path(scratch) / "review_report.tex"
                    body = "\n".join(
                        _escape_latex(line) + r"\par" for line in plain.splitlines()
                    )
                    tex.write_text(_TEX + body + r"\end{document}", encoding="utf-8")
                    pdf = render_pdf_for_run(tex_path=tex)
                    if pdf.success and pdf.pdf_path is not None:
                        out.replace_bytes(pdf_name, pdf.pdf_path.read_bytes())
                        return res.model_copy(update={"pdf_path": str(dest / pdf_name)})
                    if pdf.engine is None:
                        reason = PDFUnavailable.NO_TEX
    except (OSError, filesystem.AuthorityFilesystemError, ValueError, SubprocessError):
        if not res.html_path:
            res = res.model_copy(update={"status": "partial"})
    return res.model_copy(update={"pdf_unavailable": reason})
