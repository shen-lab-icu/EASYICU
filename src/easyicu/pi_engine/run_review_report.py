"""Projection-only engineering run review report (HTML + PDF) for pi_engine."""

import html
import json
import os
import re
import stat
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from easyicu.research_agent.authority import filesystem
from easyicu.research_agent.canonical_json import canonical_sha256, sha256_bytes
from easyicu.runtime.platform_compat import lock_exclusive, secure_directory_tree

from . import guard
from .contracts import EngineConfig, ToolContext
from .registry import all_tools
from .tools_results import AdvisoryReview, _ENDPOINT_STATES, _open_artifact

_COUNT_LABELS = {"n": "size", "excluded": "removed", "events": "tally"}
_ENDPOINT_KEYS = ("primary", "secondary", "primary-outcome", "secondary-outcome")
_ALLOWED = dict(
    kind=("confirmatory", "discovery", "descriptive"),
    measure=("risk difference", "OR", "RR", "HR", "RD", "proportion", "rate", "RMST"),
    point=("data_source", "study_design", "export", "custom"),
    confirmed_by=("system", "user"),
    mode=("headless_auto_accept", "rpc", "interactive", "tui", "print"),
    guard_status=("passed", "redacted", "blocked"),
    analysis_status="complete completed completed_not_estimable not_completed".split(),
)
_PUBLIC = {"manuscript", "deliverables", "results", "figures", "code", "receipts"}
_ENDPOINTS = TypeAdapter(dict[str, list[str]])
_SKIP = frozenset({"html_path", "pdf_path", "pdf_unavailable"})
_NOTE = "Engineering validation only. Clinical and publication authority are withheld."
_CSS = "body{margin:0;background:#f5f3ec;color:#17211d;font:15px/1.5 sans-serif}main{max-width:960px;margin:0 auto;padding:24px;background:#fffdf8}header{padding:16px;border-radius:8px;background:#143a34;color:#fff}.meta{font:12px monospace;color:#cde8e1}section{margin:14px 0;padding-top:8px;border-top:1px solid #d8d4c8}footer{margin-top:16px;padding:10px;background:#edf0ea;font-size:12px}"


class PDFUnavailable(str, Enum):
    FAILED = "pdf_render_failed"
    DISABLED = "pdf_disabled"
    BLOCKED = "guard_blocked"
    INVALID_DIR = "invalid_out_dir"
    WRITE_FAILED = "write_failed"


class RunReviewReportResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    authority_class: str = "engineering_validation_only"
    publication_authorized: Literal[False] = False
    status: Literal["complete", "incomplete", "partial", "guard_blocked"] = "partial"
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

    tools_allowed = "unknown_tool questionnaire subagent".split()
    tools_allowed.extend(t.name for t in all_tools(EngineConfig()))

    allowed = dict(_ALLOWED, tool=tools_allowed)

    def fields(record, names):
        return {
            k: v for k in names.split() if (v := record.get(k)) in allowed.get(k, ())
        }

    def records(value, names):
        return [fields(r, names) for r in rows(value, "run_receipt")]

    def rows(value, label="result_tables"):
        if isinstance(value, list) and all(isinstance(r, dict) for r in value):
            return value
        corr.append(label)
        return []

    def get(rel, key="", *, digest=""):
        if root is None:
            return None
        label = "frozen_spec" if digest else Path(rel).stem
        obj, raw, st = _load(work, rel, rel.endswith(".jsonl"))
        h = sha256_bytes(raw) if raw is not None else ""
        if st == "ok" and ((key and obj.get(key) is None) or (digest and h != digest)):
            obj, st = None, "corrupt"
        if raw is not None:
            bindings[rel] = h
        if st == "missing" and key:
            miss.append(label)
        if st == "corrupt":
            corr.append(label)
        return obj

    def counters(src: Any) -> dict[str, int]:
        if not isinstance(src, dict):
            return {}
        return {k: v for k, v in src.items() if type(v) is int and 0 <= v < 10**9}

    def count(value):
        if value == "<10":
            return f"<{floor}"
        return int(value) if type(value) is float and value.is_integer() else value

    def span(d):  # shown count -> attacker interval (rounding edges)
        lo = d - step // 2 if type(d) is int else 0
        return lo, lo + step - 1 if lo else floor - 1 if str(d)[:1] == "<" else 1e18

    def counts(items, labels, key):
        if any(
            not isinstance(r.get(k, ""), str) for r in items for k in labels.split()
        ):
            corr.append("result_tables")
        return [
            dict(fields(item, labels), **{k: count(item.get(k)) for k in ("n", key)})
            for item in items
        ]

    rec = get("receipts/run_receipt.json", "tools_called") or {}
    results_path = "results/result_tables.json"
    res_doc = get(results_path)
    if root and res_doc is None and "result_tables" not in corr:
        res_doc = get("deliverables/result_tables.json")
        if res_doc is None and "result_tables" not in corr:
            miss.append("result_tables")
    dlv = get("receipts/deliverables.json", "analysis_status") or {}
    adv_d = get("receipts/advisory_review.json", "aggregated_recommendation")
    disc = get("receipts/discovery.jsonl") or []
    specs, seen = [], set()
    for event in disc:
        if event.get("event") != "freeze":
            continue
        idea, sha = event.get("idea_id"), event.get("sha256")
        if not isinstance(idea, str) or not guard.safe_file_part(idea) or idea in seen:
            corr.append("discovery")
            continue
        seen.add(idea)
        name = f"results/specs/{idea}.json"
        spec = get(name, "method", digest=sha) if isinstance(sha, str) and sha else None
        if spec and spec.get("idea_id") == idea and isinstance(spec["method"], dict):
            design = fields(spec["method"], "tool")
            design.update(fields(spec, "kind"))
            if isinstance(estimand := spec.get("estimand"), dict):
                labels = "population_summary contrast measure intercurrent"
                if all(isinstance(estimand.get(k), str) for k in labels.split()):
                    design["estimand"] = fields(estimand, "measure")
            if design.get("tool") and (estimand is None or "estimand" in design):
                specs.append(design)
            else:
                corr.append("frozen_spec")
        elif spec or not isinstance(sha, str) or not sha:
            corr.append("frozen_spec")
    tools = rec.get("tools_called")
    steps = records(tools, "tool guard_status") if isinstance(tools, list) else []
    guards = {"passed", "redacted", "blocked"}
    steps = [s for s in steps if s.get("tool") and s.get("guard_status") in guards]
    steps.extend(
        dict(tool=k, calls=v) for k, v in counters(tools).items() if k in tools_allowed
    )
    if rec and (not isinstance(tools, (dict, list)) or len(steps) != len(tools)):
        corr.append("run_receipt")
    terminal = rec.get("status", "running" if isinstance(tools, list) else "done")
    if isinstance(tools, list) or rec.keys() & {"job_id", "started", "ended"}:
        try:
            ended = datetime.fromisoformat(rec["ended"])
            started = datetime.fromisoformat(rec.get("started", rec["ended"]))
            if ended.tzinfo is None or ended < started or not isinstance(tools, list):
                terminal = "running"
        except (KeyError, TypeError, ValueError):
            terminal = "running"
    if terminal != "done" or rec.get("stop_reason"):
        miss.append("terminal_run_receipt")
    frozen = [s for s in steps if s.get("tool") == "pe_spec_freeze"]
    if not specs and any(s.get("guard_status") != "blocked" for s in frozen):
        miss.append("discovery")
    manifest = rows(dlv.get("files", rec.get("deliverables", [])), "deliverables")
    paths = (row.get("path") for row in manifest)
    categories = {p.partition("/")[0] for p in paths if isinstance(p, str)}
    delivs = [dict(category=category) for category in sorted(categories & _PUBLIC)]
    rd = res_doc if res_doc is not None else {"cohort_flow": [], "estimates": []}
    fl = rows(rd.get("cohort_flow"))
    adv = None
    if adv_d:
        try:
            AdvisoryReview.model_validate({"advisory_only": None, **adv_d}, strict=True)
            adv = {"aggregated_recommendation": adv_d["aggregated_recommendation"]}
        except ValidationError:
            corr.append("advisory_review")
            adv = None
    config = rec.get("engine_config", rec.get("config")) or {}
    if not isinstance(config, dict):
        return _blocked()
    min_cell = "min_cell"
    policy = config.get(min_cell, 10), rd.get(min_cell, 10), config.get("round_to", 10)
    if not all(type(v) is int and 0 < v < 10**9 for v in policy) or policy[2] < 10:
        return _blocked()  # Publication requires round_to >= 10.
    floor, step = max(10, *policy[:2]), policy[2]
    cfg = EngineConfig(engine="pi", min_cell=floor, round_to=step)
    ctx = ToolContext("review", "review", work, {}, cfg, work / "guard_log.jsonl")
    raw_flow = res_doc.get("cohort_flow") if res_doc is not None else None
    cstat = "present" if fl else "empty" if raw_flow == [] else "missing"
    subgroups = rows(rd.get("subgroups", []))
    tags = [0] * len(subgroups)  # Declared partition of each row: list or table.
    for t, table in enumerate(rows(rd.get("tables", [])), 1):
        try:
            if "n" in (columns := table["columns"]):
                subgroups.extend(
                    dict(zip(columns, row, strict=True)) for row in table["rows"]
                )
        except (KeyError, TypeError, ValueError):
            corr.append("result_tables")
        tags += [t] * (len(subgroups) - len(tags))
    clinical = dict(
        cohort_status=cstat,
        cohort_flow=counts(fl, "step name", "excluded"),
        estimates=counts(rows(rd.get("estimates")), "label measure", "events"),
        subgroups=counts(subgroups, "label measure", "events"),
    )
    blocks, sg = {}, clinical["subgroups"]  # block = table + raw label prefix
    for i, row in enumerate(subgroups):  # labels group rows only, never shown
        key = tags[i], str(row.get("label")).rpartition(":")[0]
        blocks.setdefault(key, []).append(i)
    g = {f"g{j}": [sg[i] for i in b] for j, b in enumerate(blocks.values())}
    env = dict(status="ok", summary="Review.", data=clinical, files=[])
    env["data"] = dict(clinical, subgroups=g)  # one guard margin per block
    guarded, status = guard.guard_output(env, ctx)
    if status == "blocked":
        corr.append("result_tables")
        guarded, status, blocks = {"data": dict.fromkeys(clinical, [])}, "redacted", {}
        guarded["data"]["cohort_status"] = "missing"
    evidence = guarded["data"]
    if isinstance(sub := evidence["subgroups"], dict):  # complements stay in a block
        got = zip([i for b in blocks.values() for i in b], sum(sub.values(), []))
        evidence["subgroups"] = [row for _, row in sorted(got)]
    comp = {  # cells the guard hid as complements
        (id(r), k)
        for s in ("cohort_flow", "estimates", "subgroups")
        for r in evidence[s]
        for k, x in r.items()
        if x == "suppressed"
    }
    reasons = rd.get("missing_reasons")
    reasons = reasons if isinstance(reasons, dict) else {}
    previous, hidden = None, False
    seeds: set[tuple[int, str]] = set()  # upstream privacy_suppressed cells
    for raw, safe in zip(fl, evidence["cohort_flow"]):
        n, denominator = count(raw.get("n")), count(raw.get("denominator", previous))
        small = type(n) is type(denominator) is int and 0 < denominator - n < floor
        small |= hidden and n == previous
        label = raw.get("step", raw.get("name"))
        for key in ("n", "excluded"):
            reason = reasons.get(f"cohort_flow.{label}.{key}")
            if isinstance(reason, dict) and reason.get("code") == "privacy_suppressed":
                safe[key], status = "suppressed", "redacted"
                seeds.add((id(safe), key))
        small |= (id(safe), "excluded") in seeds or str(safe["excluded"])[:1] == "<"
        if small and type(safe["n"]) is int:  # own exclusion only: no cascade
            safe["n"], status = "suppressed", "redacted"
        hidden_n = isinstance(safe["n"], str)
        if (hidden or hidden_n) and type(safe["excluded"]) is int:
            safe["excluded"] = "suppressed"
        previous, hidden = n, hidden_n
    parts: dict[tuple[str, int], list[tuple[Any, dict, str]]] = {}
    for sec in ("cohort_flow", "estimates", "subgroups"):
        for i, (r, s) in enumerate(zip(clinical[sec], evidence[sec])):
            part = parts.setdefault((sec, tags[i] if sec == "subgroups" else 0), [])
            part += [(r[k], s, k) for k in _COUNT_LABELS if k in r]
    cells = [cell for part in parts.values() for cell in part]
    hidden_values = {  # equal displays: hidden counts other than complements
        v
        for v, row, k in cells
        if isinstance(row[k], str)
        if (id(row), k) in seeds or (id(row), k) not in comp and k != "excluded"
    }
    hidden_rounded = {guard._count(n, floor, step) for n in hidden_values}
    for _, row, key in cells:
        if type(row[key]) is int and row[key] in hidden_rounded:
            row[key], status = "suppressed", "redacted"
    from collections import Counter

    def possible_totals(raw):
        literal = f"<{floor}"
        if not all(type(v) is int or v == literal for v in raw):
            return ()
        low = sum(v for v in raw if type(v) is int)
        return range(low, low + (floor - 1) * raw.count(literal) + 1)

    # 1-D intervals: no block adding up to a flow n narrows its "<" cells or exclusion.
    box, info, es, bounds = {}, [], evidence["subgroups"], [(0, 1e18)]
    totals = {r["n"] for r in clinical["cohort_flow"] if type(r["n"]) is int}
    copies = Counter(v for v, row, k in cells if k == "n" and type(row[k]) is int)
    for b in blocks.values():
        raw = [sg[i]["n"] for i in b]
        sp = [span(es[i]["n"]) for i in b]
        for j, (i, v) in enumerate(zip(b, raw)):
            if es[i]["n"] == "suppressed" and copies[v] and raw.count(v) == 1:
                sp[j] = span(guard._count(v, floor, step))
        lo, hi = map(sum, zip(*sp))
        candidates = possible_totals(raw)
        for t in (t for t in totals if t in candidates):
            box[t] = max(box.get(t, (0,))[0], lo), min(box.get(t, (0, 1e18))[1], hi)
            info.append((b, sp, t, lo, hi))  # box: a flow n with raw total t
    flow = evidence["cohort_flow"]
    for i, (r, row) in enumerate(zip(clinical["cohort_flow"], flow)):
        (lo, hi), e, p = span(row["n"]), span(row["excluded"]), bounds[-1]
        if i and hi == e[1] == floor - 1 and p[0] > 2 * hi - 4:
            # The two small counts jointly constrain each other through the prior total.
            if type(flow[i - 1]["n"]) is int:
                flow[i - 1]["n"], status = "suppressed", "redacted"
                bounds[-1] = p = box.get(clinical["cohort_flow"][i - 1]["n"], bounds[0])
        lo, hi = (lo, hi) if hi < 1e18 else (p[0] - e[1], p[1] - e[0])  # chained
        c = box.get(r["n"], (lo, hi))
        bounds.append((max(lo, c[0]), min(hi, c[1])))
    for b, sp, t, lo, hi in info:
        vis = [(sg[i]["n"], i) for i in b if type(es[i]["n"]) is int]
        for k in [k for k, r in enumerate(clinical["cohort_flow"], 1) if r["n"] == t]:
            (t_lo, t_hi), (p_lo, p_hi) = bounds[k], bounds[k - 1]
            cut = [(t_lo - hi + x, t_hi - lo + a) for a, x in sp if x == floor - 1]
            if str(evidence["cohort_flow"][k - 1]["excluded"])[:1] == "<":
                cut.append((p_lo - hi, p_hi - lo))
            if vis and any(c_lo > 1 or c_hi < floor - 1 for c_lo, c_hi in cut):
                _, i = min(vis, key=lambda c: (copies[c[0]], c[0]))
                es[i]["n"], status = "suppressed", "redacted"
    for raw, total in zip(clinical["estimates"], evidence["estimates"]):
        for b in blocks.values() if type(raw["events"]) is int else ():
            if raw["events"] not in possible_totals([sg[i]["events"] for i in b]):
                continue
            lo, hi = map(sum, zip(*(sp := [span(es[i]["events"]) for i in b])))
            a, z = span(total["events"])
            vis = [i for i in b if type(es[i]["events"]) is int]
            cut = [(a - hi + x, z - lo + lb) for lb, x in sp if x == floor - 1]
            if vis and any(min(floor - 1, y) - max(0, x) < 4 for x, y in cut):
                i = min(vis, key=lambda i: sg[i]["events"])
                es[i]["events"], status = "suppressed", "redacted"
    # Fixpoint: no protected count (raw, rounded +/- step) or chained cell is a sum;
    # protected: privacy_suppressed (all but complements if round_to < min_cell).
    hid, work, table_work = set(), 0, Counter()
    for v, row, k in cells:
        cell = (id(row), k)
        seed = cell in seeds or step < floor and cell not in comp
        if isinstance(row[k], str) and type(v) is int and seed:
            r = guard._count(v, floor, step)
            hid |= {v, *(r + d for d in (-step, 0, step) if type(r) is int)}
    while hid := {h for h in hid if h > 0}:
        for part in sorted(parts.values(), key=len):  # small partitions first
            vis = [(row[k], row, k, v) for v, row, k in part if type(row[k]) is int]
            start, limit = work - table_work[id(part)], max(hid | {c[0] for c in vis})
            work += (len(part) + 2) * len(hid)  # scan + match cost of this visit
            sums: dict[int, list[int]] = {0: []}
            for i, (x, *_) in enumerate(vis):
                work += len(sums) + sum(map(len, sums.values()))  # copy cost
                if work - start > 2**24 or work > 2**26:
                    break
                for tot, idx in list(sums.items()):
                    if tot + x <= limit and len(sums.get(tot + x, ())) <= len(idx):
                        sums[tot + x] = [*idx, i]
            table_work[id(part)] = work - start
            if work - start > 2**24 or work > 2**26:  # Over budget: hide this one.
                if work > 2**26:
                    res, _, _ = _blocked()
                    return res.model_copy(update={"gates": {"budget": "run"}}), "", ""
                for _, cell_row, cell_key, _ in vis:
                    cell_row[cell_key], status = "suppressed", "redacted"
                continue
            match = [sums[h] for h in hid if len(sums.get(h, ())) > 1]
            match += [
                [*sums[p - h], j]
                for j, (p, *_) in enumerate(vis)
                for h in hid
                if 0 < p - h in sums
            ]
            if match:
                break
        else:
            break
        x, row, key, v = min((vis[i] for i in match[0]), key=lambda c: c[0])
        row[key], status = "suppressed", "redacted"
        hid |= {v, x}
    if any(isinstance(r.get("n"), str) for r in evidence["cohort_flow"]):
        evidence["cohort_status"] = "suppressed"
    plan = {"specs": specs}
    confirms = rec.get("confirmations", [])
    plan["confirmations"] = records(confirms, "point confirmed_by mode")
    if any(len(r) != 3 for r in plan["confirmations"]):
        corr.append("run_receipt")
    gates = fields(dlv, "analysis_status")
    if dlv and not gates.get("analysis_status"):
        corr.append("deliverables")
    try:
        groups = _ENDPOINTS.validate_python(dlv.get("endpoints", {}), strict=True)
        outcomes = {e.strip(): state for state, ids in groups.items() for e in ids}
        invalid = groups.keys() - _ENDPOINT_STATES or "" in outcomes
        if invalid or len(outcomes) != sum(map(len, groups.values())):
            raise ValueError
        gates["endpoints"] = {e: outcomes[e] for e in _ENDPOINT_KEYS if e in outcomes}
        other = outcomes.keys() - _ENDPOINT_KEYS
        gates["other_endpoints"] = [outcomes[e] for e in sorted(other)]
    except ValueError:
        corr.append("deliverables")

    gates["authority_withheld"] = True
    res = RunReviewReportResult(
        missing_inputs=sorted(set(miss)),
        corrupt_inputs=sorted(set(corr)),
        status=("incomplete" if miss or corr else "complete") if root else "partial",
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
    if decision != "passed" or guard.scan_text_lines(lines, min_cell=floor):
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


def _typeset_pdf(page: str) -> bytes:
    import pymupdf

    visible = re.findall(r'<(?:h[12]|li|strong|div class="meta")>([^<]*)</', page)
    lines = list(map(html.unescape, visible))
    with pymupdf.open() as doc:
        for start in range(0, len(lines), 35):
            p = doc.new_page(width=842, height=595)
            p.insert_text((40, 48), lines[start : start + 35], fontname="cour")
        return doc.tobytes(no_new_id=True, garbage=4)


_render_html_pdf = _typeset_pdf


def _guard_pdf(raw: bytes, page: str, digest: str) -> bytes | None:
    try:
        import pymupdf

        with pymupdf.open(stream=raw, filetype="pdf") as pdf:
            if pdf.is_repaired or pdf.needs_pass:
                return None
            pdf.set_metadata({})
            pdf.del_xml_metadata()
            pdf.xref_set_key(-1, "ID", "null")
            clean = pdf.tobytes(garbage=4, no_new_id=True)
        if clean != _typeset_pdf(page):
            return None
        with pymupdf.open(stream=clean, filetype="pdf") as doc:
            text = "\n".join(guard._pdf_lines(doc, pymupdf.INFINITE_RECT()))
            lines = text.replace(digest, "digest").splitlines()
            return None if guard.scan_text_lines(lines) else clean
    except Exception:
        return None  # An uninspectable PDF is unavailable.


def write_run_review_report(
    run_dir: Path | str | None, out_dir: Path | str | None, *, render_pdf: bool = True
) -> RunReviewReportResult:
    """Project a finished pi run and write ``review_report.html`` + ``review_report.pdf``."""

    res, _, page = project_run_review_report(run_dir)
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
                data = _render_html_pdf(page)
                reason = PDFUnavailable.BLOCKED
                if raw := _guard_pdf(data, page, res.payload_sha256):
                    out.replace_bytes(pdf_name, raw)
                    pdf_path = str(dest / pdf_name)
                    return res.model_copy(update={"pdf_path": pdf_path})
    except (ImportError, OSError, ValueError, RuntimeError):
        if not res.html_path:
            res = res.model_copy(update={"status": "partial"})
    return res.model_copy(update={"pdf_unavailable": reason})
