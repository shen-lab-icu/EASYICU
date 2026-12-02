"""Persist pi's aggregate results and render or package the run's deliverables."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path, PurePosixPath
from subprocess import SubprocessError
from tempfile import TemporaryDirectory
from typing import Any, BinaryIO, Literal
from urllib.parse import quote

from pydantic import AliasChoices as Aliases, BaseModel, ConfigDict, Field

from easyicu.research_agent.authority import runtime_artifacts as artifacts
from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.authority.filesystem import (
    AnchoredDirectory,
    AuthorityFilesystemError,
)
from easyicu.research_agent.gates import figure_egress as egress
from easyicu.research_agent.bibliographic_metadata import (
    CitationRecord,
    LiteratureScreeningDecision,
    complete_missing_authors,
)
from easyicu.research_agent.contracts.product_files import EMPTY_BIBTEX
from easyicu.research_agent.literature import (
    _CURATED,
    LiteratureBundle,
    manuscript_citable_keys,
)
from easyicu.research_agent.planning.method_literature import (
    method_literature_citations,
)
from easyicu.research_agent.reporting.bibtex import render_bibtex
from easyicu.research_agent.reporting import figure_claim_boundaries
from easyicu.research_agent.reporting.latex import (
    _LITERATURE_CITATION_PATTERN,
    scaffold_to_latex,
)
from easyicu.research_agent.reporting.manuscript_literature import (
    verify_literature_reference_completeness,
)
from easyicu.research_agent.reporting.manuscript_sections import (
    _assemble_scientific_sections,
    _ensure_section_heading,
    manuscript_section_specs,
)
from easyicu.research_agent.reporting.manuscript_text_primitives import _sections
from easyicu.research_agent.reporting.reporting_checklist import (
    build_record_checklist,
    build_strobe_checklist,
)
from easyicu.research_agent.reporting.manuscript_tables import ManuscriptTable
from easyicu.research_agent.reporting.pdf_render import render_pdf_for_run
from easyicu.runtime.platform_compat import (
    SecureDirectory,
    lock_exclusive,
    secure_directory_tree,
)

from .aggregate_rows import has_unlabelled_total
from .article_displays import is_supplementary_figure
from .builder_definitions import _display, render_cohort, render_definitions
from .contracts import (
    Definition,
    Estimate,
    FlowStep,
    ResultsDocument,
    ResultTable,
    ToolContext,
    ToolResult,
    ToolSpec,
)
from .flow_projection import flow_with_denominators
from .guard import _identifier, _is_count, _normalize, _project, _unsafe_text, safe_file_part
from .receipts import read_analysis, read_builder_definitions, read_population_context, read_receipt
from .replication_artifacts import replication_artifacts
from .tools_data import bound_source_info
from .validators_w2 import _measure
from .contracts import EngineConfig
from .guard import _reject_constant, _safe_files, _unique_pairs, scan_figure_file

_RESULTS = "results/result_tables.json"
_FIGURE_AUDIT = "results/figure_claim_boundaries.json"
_MARKDOWN = "manuscript/manuscript.md"
_PDF = "manuscript/manuscript.pdf"
_BIB = "manuscript/references.bib"
_MANUSCRIPT = (_MARKDOWN, _PDF, _BIB)
_SECTION_CHECKPOINT = "manuscript/sections.json"
_EXPORT_RESULTS = "deliverables/result_tables.json"
_EXPORT_RECEIPT = "receipts/deliverables.json"
_ENDPOINT_STATES = ("delivered", "suppressed", "not_estimable", "substituted", "open")
_OPTIONAL_DELIVERABLES = (
    "code/analysis.py",
    "receipts/run.log",
    "receipts/run_receipt.json",
)
_PDF_FIGURES = {".png", ".jpg", ".jpeg", ".pdf"}
_SECTION_KEYS = {
    "cohort_flow": ("step",),
    "definitions": ("role", "key", "variant"),
    "estimates": ("id",),
    "tables": ("id",),
    "figures": (),
    "limitations": (),
    "citation_keys": (),
}
_IO_ERRORS = (OSError, AuthorityFilesystemError)
_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_BIB_ENTRY = re.compile(r"@([a-z]+)\s*([{(])", re.I)
_BIB_SKIP = re.compile(r"(?:%[^\n]*|\s)*")
_BIB_DELIM = re.compile(r'\\\\|\\[{}"]|[{}()"]')
_BIB_FIELD = re.compile(r"\s*([\w-]+)\s*=\s*")
_BIB_PART = re.compile(r'[^\s,{}"=()#%]+')
_BACKGROUND = re.compile(r"^##[ \t]+(?:Introduction|Background|引言|背景)[ \t]*\r?\n+\s*(?!#{1,2}\s)\S", re.M | re.I)
_CLOSED_FENCE = re.compile(
    r"(?m)^ {0,3}(?:(`{3,})[^`\n]*\n(?s:.*?)^ {0,3}\1`*"
    r"|(~{3,})(?!~)[^\n]*\n(?s:.*?)^ {0,3}\2~*)[ \t]*$"
)


class RecordResultsParams(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    mode: Literal["append", "replace"] = "append"
    schema_version: Literal["easyicu.pi_engine.results/1"] = (
        "easyicu.pi_engine.results/1"
    )
    question: str | None = None
    database: str | None = None
    cohort_flow: list[FlowStep] = Field(default_factory=list)
    definitions: list[Definition] = Field(default_factory=list)
    estimates: list[Estimate] = Field(default_factory=list)
    tables: list[ResultTable] = Field(default_factory=list)
    figures: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    citation_keys: list[str] = Field(
        default_factory=list,
        description="BibTeX keys selected from pe_literature_search.",
    )


class ManuscriptSections(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str
    abstract: str
    introduction: str
    methods: str
    results: str
    discussion: str
    limitations: str
    conclusion: str = Field("", validation_alias=Aliases("conclusion", "conclusions"))


class WriteManuscriptParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sections: ManuscriptSections
    citation_keys: list[str] = Field(default_factory=list, description="Keys from the offline literature tool.")
    literature: LiteratureBundle | None = Field(default=None, description="An existing reviewed literature bundle.")
    authors: list[str] = Field(default_factory=list)
    language: Literal["en", "zh"] = "en"


class _SectionCheckpoint(WriteManuscriptParams):
    sections: ManuscriptSections
    rendered: ManuscriptSections

    def model_post_init(self, __context: Any) -> None:
        if any(not text.strip() for key, text in self.rendered if key != "conclusion"):
            raise ValueError("Missing rendered manuscript section")


class LiteratureSearchParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(max_length=500)
    limit: int = Field(default=8, ge=1, le=20)


class AggregateSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    denominator: int | None = Field(ge=0)
    numerator: int | None = Field(default=None, ge=0)
    statistics: dict[str, float | None] = Field(default_factory=dict)
    units: str | None = None
    reason: str | None = None


class IntervalMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")
    level: float = Field(gt=0, lt=1, description="Confidence level as a fraction.")
    method: str


class ExportPackageParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    exposure_summaries: dict[str, AggregateSummary] = Field(default_factory=dict)
    outcomes: dict[str, AggregateSummary] = Field(default_factory=dict)
    interval_metadata: dict[str, IntervalMetadata] = Field(default_factory=dict)


_Reviewer = Literal["statistician", "clinician", "methodologist"]
_Recommendation = Literal["accept", "minor_revision", "major_revision", "reject"]
_ADVISORY_REVIEW = "receipts/advisory_review.json"


class ReviewComment(BaseModel):
    reviewer: _Reviewer
    severity: Literal["info", "minor", "major", "reject"]
    topic: str
    message: str
    evidence_refs: list[str]


class PerspectiveCritique(BaseModel):
    reviewer: _Reviewer
    recommendation: _Recommendation = "accept"
    comments: list[ReviewComment] = Field(default_factory=list)


class AdvisoryReview(BaseModel):
    schema_version: Literal[1] = 1
    advisory_only: Literal[True] = True
    aggregated_recommendation: _Recommendation
    counts: dict[str, int]
    critiques: list[PerspectiveCritique]


def _error(code: str, message: str) -> ToolResult:
    return ToolResult(status="error", summary=message, error_code=code)


@contextmanager
def _workspace_lock(root: Path) -> Iterator[None]:
    with SecureDirectory(root) as directory:
        fd = directory.open(".pi-results.lock", os.O_CREAT | os.O_RDWR | _NONBLOCK)
        try:
            lock_exclusive(fd)
            directory.assert_still_selected()
            yield
        finally:
            os.close(fd)


@contextmanager
def _open_artifact(root: Path, relative: str) -> Iterator[BinaryIO]:
    path = PurePosixPath(relative)
    with secure_directory_tree(root, path.parts[:-1], create=False) as directory:
        fd = directory.open(path.name, os.O_RDONLY | _NONBLOCK)
        with os.fdopen(fd, "rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("Deliverable input must be a private regular file.")
            yield handle


def _write_artifact(root: Path, relative: str, payload: bytes) -> None:
    path = PurePosixPath(relative)
    with secure_directory_tree(root, path.parts[:-1], create=True) as selected:
        with AnchoredDirectory.open(selected.path) as directory:
            selected.assert_still_selected()
            directory.replace_bytes(path.name, payload)


def _read_figure_audit(root: Path, relative: str):
    with _open_artifact(root, relative) as handle:
        payload = handle.read()
    return payload, json.loads(
        payload, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant
    )


def _authorize_figure(root: Path, run_id: str, config: EngineConfig, relative: str):
    if config.allow_external_figure_upload is not True:
        raise ValueError("Figure upload disabled.")
    if not _safe_files([relative]) or not relative.startswith("evidence/"):
        raise ValueError("Invalid figure reference.")
    for manifest in ("manifest.json", "manifest_partial.json"):
        with suppress(FileNotFoundError):
            _read_figure_audit(root, manifest)
    checkpoint = artifacts.load_run_artifact_authority(root) or {}
    if (
        checkpoint.get("run_id") != run_id
        or (sequence := artifacts._checkpoint_sequence(checkpoint)) is None
    ):
        raise ValueError("No current run checkpoint.")
    active = artifacts.active_step_evidence_ids(checkpoint["per_step_records"])
    evidence = EvidenceStore(root).read_view()
    policy = egress.FigureEgressPolicy(
        True, evidence, root, frozenset(active), read_audit=_read_figure_audit
    )
    with _open_artifact(root, relative) as handle:
        payload = handle.read(2 * 1024**2 + 1)
    if len(payload) > 2 * 1024**2 or scan_figure_file(
        "figure.png", min_cell=config.min_cell, payload=payload
    ):
        raise ValueError("Invalid figure payload.")
    (receipt,) = egress.authorize_figure_upload(
        [root / relative], policy=policy, destination="external"
    )
    if hashlib.sha256(payload).hexdigest() != receipt["sha256"]:
        raise ValueError("Changed figure payload.")
    receipt["checkpoint_sequence"] = sequence
    return payload, receipt


def _json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    ).encode("utf-8")


def _read_results(ctx: ToolContext) -> ResultsDocument:
    with _open_artifact(ctx.workspace, _RESULTS) as handle:
        return ResultsDocument.model_validate(
            json.load(handle), context={"min_cell": ctx.config.min_cell}
        )


def _builder_flow(ctx: ToolContext, *, owned=False) -> list[FlowStep] | None:
    from .discovery_safeguards import latest_protocol

    journal = read_analysis(ctx)
    protocol = None
    with suppress(FileNotFoundError):
        protocol = latest_protocol(ctx)
    if protocol:
        path = protocol.method.arguments.get("table_path")
    else:
        analyses = reversed(journal.get("analyses", []))
        paths = ((call.get("arguments") or {}).get("table_path") for call in analyses)
        path = next(filter(None, paths), None)
    build = next(
        (
            row
            for row in reversed(read_builder_definitions(ctx))
            if path is None or row["path"] == path
        ),
        {},
    )
    rules = next(
        (
            row["population_rules"]
            for row in build.get("definitions", [])
            if row.get("population_rules")
        ),
        {},
    )
    context = read_population_context(ctx, build["path"]) if build else None
    args = journal.get("tables", {}).get(build.get("path"), {})
    if owned and (
        context is None or not (args.get("landmark_hours") or args.get("population"))
    ):
        return None
    criteria = context["population"]["criteria"] if context else ()
    criteria_by_step = {item["criterion_id"]: item for item in criteria}
    flow = []
    rows = (build.get("cohort_flow", {}) | dict.fromkeys(criteria_by_step, {})).items()
    for step, cells in rows if context == build.get("population_context") else ():
        if criterion := criteria_by_step.get(step):
            cells = {"n": criterion["n_remaining"], "excluded": criterion["n_excluded"]}
        counts = {key: cells.get(key) for key in ("n", "excluded")}
        counts = {
            key: value if isinstance(value, int) else None
            for key, value in counts.items()
        }
        reason = None
        if step in {"source_icu_stays", "first_icu_stay"} and "index_stay" in rules:
            reason = f"index_stay={rules['index_stay']}"
        elif rule := criteria_by_step.get(step) or rules.get("criteria", {}).get(step):
            reason = f"{rule['action']} {rule['key']} (missing_policy={rule['missing_policy']})"
        flow.append(FlowStep(step=step, reason=reason, **counts))
    return flow


def _write_figure_boundaries(document: ResultsDocument, ctx: ToolContext) -> None:
    from .discovery_safeguards import _BINDINGS, _events, _registered_spec
    from .validators import _read

    root = ctx.workspace
    receipts = _events(ctx, _BINDINGS)
    ideas = (row["idea_id"] for row in receipts if row["event"] == "freeze")
    specs = (_registered_spec(ctx, idea, receipts) for idea in ideas)
    protocols = {digest: spec for spec, digest, _ in specs}
    methods = {}
    for call in read_analysis(ctx)["analyses"]:
        if call["tool"].startswith("pe_methods_"):
            methods.update(dict.fromkeys(call.get("files", []), call))

    def load(path: Path) -> tuple[bytes, Any, bool, Path]:
        relative = _figure_path(path.relative_to(root).as_posix())
        call = methods.get(str(relative))
        artifact = relative if call else relative.with_suffix(".figure_contract.json")
        with _open_artifact(root, str(relative)):
            raw = _read(root, str(artifact))
        if not call:
            return raw, json.loads(raw), False, root / artifact
        bound = (protocol := protocols.get(call.get("figure_spec_hash"))) is not None
        args = call["effective_arguments"]
        role = (protocol.kind or "frozen") if bound else "exploratory"
        model = args.get("model", {})
        threshold = 0 if model.get("treatment") or model.get("group_by") else 1
        adjusted = len(model.get("covariates") or ()) > threshold or model.get("strata")
        adjust = "adjusted" if adjusted else "unadjusted"
        ids = [estimate["id"] for estimate in call["estimates"]]
        claim = f"{role} {adjust} {call['tool']} on {args['table_path']}: {ids}."
        if bound and protocol.estimand:
            claim += f" Estimand: {protocol.estimand}."
        fields = {
            "core_claim": claim,
            "panels": [{"panel_id": "A", "claim": claim}],
            "cannot_prove": "The recorded analysis alone cannot establish causality or transportability.",
        }
        return raw, fields, bound, path

    paths = [root / p for p in dict.fromkeys(document.figures)]
    audit = figure_claim_boundaries.build_figure_claim_boundary_audit(
        plan=None, run_dir=root, paths=paths, read_contract=load
    )
    _write_artifact(root, _FIGURE_AUDIT, audit.model_dump_json().encode())


def _record(params: RecordResultsParams, ctx: ToolContext) -> ToolResult:
    if any(map(has_unlabelled_total, params.tables)):
        return _error(
            "unlabelled_aggregate_row",
            "Mark the total row as overall or give it an explicit total label.",
        )
    with _workspace_lock(ctx.workspace):
        try:
            prior = _read_results(ctx).model_dump()
        except FileNotFoundError:
            prior = {"cohort_flow": [], "definitions": [], "estimates": []}
        except (*_IO_ERRORS, ValueError):
            return _error(
                "invalid_results_document",
                "The saved results document could not be read or validated.",
            )

        omitted = {
            key for key in params.model_fields_set if getattr(params, key) is None
        }
        updates = params.model_dump(exclude_unset=True, exclude=omitted | {"mode"})
        superseded = []
        if params.mode == "append":
            for section, fields in _SECTION_KEYS.items():
                if section not in updates:
                    continue
                if section == "definitions":
                    u = updates[section]
                    for x in [*prior.get(section, []), *u]:
                        x["variant"] = (x.get("variant") or "").strip() or None
                    refined = {(x["role"], x["key"]) for x in u if x.get("variant")}
                    # Bare definitions with a refined twin are dropped.
                indexed = {}
                for item in (*prior.get(section, ()), *updates[section]):
                    identity = (
                        tuple(item.get(field) for field in fields) if fields else item
                    )
                    if (
                        section == "definitions"
                        and identity[:2] in refined
                        and not identity[2]
                    ):
                        if item in prior[section]:
                            superseded.append(f"{item['role']}:{item['key']}")
                        continue
                    indexed[identity] = item
                updates[section] = list(indexed.values())
        try:
            merged = prior | updates
            if (builder_flow := _builder_flow(ctx, owned=True)) is not None:
                merged["cohort_flow"] = builder_flow
            elif not merged.get("cohort_flow"):
                merged["cohort_flow"] = _builder_flow(ctx)
            merged["min_cell"] = max(prior.get("min_cell", 10), ctx.config.min_cell)
            document = ResultsDocument.model_validate(
                merged, context={"min_cell": ctx.config.min_cell}
            )
            payload = _json_bytes(document.model_dump())
        except ValueError:
            return _error(
                "invalid_results_document",
                "Results must match the aggregate document schema.",
            )
        if document.figures:
            try:
                _write_figure_boundaries(document, ctx)
            except (OSError, ValueError, AuthorityFilesystemError):
                return _error("figure_boundary_write_failed", "Figure audit failed.")
        elif prior.get("figures"):
            (ctx.workspace / _FIGURE_AUDIT).unlink(missing_ok=True)
        _write_artifact(ctx.workspace, _RESULTS, payload)
    return ToolResult(
        status="ok",
        summary="Recorded the aggregate results document.",
        files=[_RESULTS, _FIGURE_AUDIT] if document.figures else [_RESULTS],
        data={"superseded": list(dict.fromkeys(superseded))} if superseded else {},
    )


def _curated_citations() -> dict[str, CitationRecord]:
    records = (
        *(
            complete_missing_authors(record.model_dump(mode="json"))[0]
            for record in _CURATED
        ),
        *method_literature_citations(),
    )
    return {record["key"]: CitationRecord.model_validate(record) for record in records}


def _parse_bibtex(
    text: str, *, starts: set[int] | None = None
) -> tuple[bool, list[tuple[str, str, dict[str, str]]]]:
    def close(s: str, i: int, ch: str, quote: bool = False) -> int | None:
        d, q, want = 0, False, {"{": "}", "(": ")", '"': '"'}[ch]
        for t in _BIB_DELIM.finditer(s, i):
            if t[0] == '"' and d == 0 and quote:
                q = not q
            elif not q and d == 0 and t[0] == want:
                return t.start()
            elif (d := d + (t[0] == "{") - (t[0] == "}")) < 0:
                return None

    macros = {
        month: month
        for month in "jan feb mar apr may jun jul aug sep oct nov dec".split()
    }

    def value(s: str, pos: int) -> tuple[str, int] | None:
        parts = []
        while True:
            pos = len(s) - len(s[pos:].lstrip())
            if pos == len(s):
                return None
            if s[pos] in '{"':
                if (end := close(s, pos + 1, s[pos])) is None:
                    return None
                part, pos = s[pos + 1 : end], end + 1
            elif match := _BIB_PART.match(s, pos):
                part, pos = match[0], match.end()
                if not part.isdecimal():
                    if part.lower() not in macros:
                        return None
                    part = macros[part.lower()]
            else:
                return None
            parts.append(part)
            pos = len(s) - len(s[pos:].lstrip())
            if pos == len(s) or s[pos] != "#":
                return "".join(parts), pos
            pos += 1

    entries, declarations, pos = [], [], 0
    while not text.startswith("\ufeff"):
        if (pos := _BIB_SKIP.match(text, pos).end()) == len(text):
            return True, entries
        if not (head := _BIB_ENTRY.match(text, pos)):
            break
        kind = head[1].lower()
        if (end := close(text, head.end(), head[2], kind != "comment")) is None:
            break
        body = text[head.end() : end]
        if kind in {"string", "preamble"}:
            fm = _BIB_FIELD.match(body) if kind == "string" else None
            if kind == "string" and not fm:
                break
            parsed = value(body, fm.end() if fm else 0)
            if not parsed or body[parsed[1] :].strip() not in ("", "," if fm else ""):
                break
            if fm:
                macros[fm[1].lower()] = parsed[0]
                declarations.append(text[head.start() : end + 1])
        elif kind != "comment":
            key, sep, rest = body.partition(",")
            fields, fpos = {}, 0
            if sep and (key := key.strip()) and not re.search(r'[\s{}()"=#%]', key):
                while fm := _BIB_FIELD.match(rest, fpos):
                    if not (parsed := value(rest, fm.end())):
                        break
                    fields[fm[1].lower()], fpos = parsed
                    if starts is not None:
                        starts.add(end - len(rest) + fm.start(1))
                    if not (tail := rest[fpos:].lstrip()).startswith(","):
                        break
                    fpos = len(rest) - len(tail) + 1
            if not fields or rest[fpos:].strip():
                break
            entries.append(
                (
                    key,
                    "\n".join([*declarations, text[head.start() : end + 1].strip()]),
                    fields,
                )
            )
        pos = end + 1
    return False, entries


def _packet_citations(ctx: ToolContext) -> dict[str, tuple[CitationRecord, str, str]]:
    if ctx.literature_packet is None:
        return {}
    try:
        with _open_artifact(ctx.literature_packet, "references.bib") as handle:
            text = handle.read().decode("utf-8-sig")
    except FileNotFoundError:
        return {}
    abstracts = {}
    try:
        with _open_artifact(ctx.literature_packet, "abstracts.jsonl") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except ValueError:
                    continue
                if isinstance(item, dict):
                    key = (
                        item.get("key")
                        or item.get("bibtex_key")
                        or item.get("citation_key")
                    )
                    abstract = (
                        item.get("abstract")
                        or item.get("abstract_snippet")
                        or item.get("snippet")
                    )
                    if isinstance(key, str) and isinstance(abstract, str):
                        abstracts[key] = abstract
    except FileNotFoundError:
        pass
    records = {}
    valid, entries = _parse_bibtex(text)
    for key, entry, fields in entries if valid else ():
        if not fields.get("title"):
            continue
        record = CitationRecord(
            key=key,
            title=fields["title"],
            year=fields.get("year", "n/a"),
            authors=re.split(r"\s+and\s+", fields["author"])
            if fields.get("author")
            else [],
            venue=fields.get("journal") or fields.get("booktitle"),
            doi=fields.get("doi"),
            pmid=fields.get("pmid"),
            url=fields.get("url"),
        )
        records.setdefault(
            key, (record, entry, abstracts.get(key, fields.get("abstract", "")))
        )
    return records


_CJK_TERMS = {
    "重症监护": "intensive care icu",
    "脓毒症 败血症 敗血症 패혈증": "sepsis",
    "感染性休克": "septic shock",
    "机械通气 人工呼吸 인공호흡": "mechanical ventilation",
    "呼吸衰竭": "respiratory failure",
    "急性呼吸窘迫综合征": "acute respiratory distress syndrome ards",
    "呼气末正压": "positive end expiratory pressure peep",
    "潮气量": "tidal volume",
    "拔管": "extubation",
    "急性肾损伤": "acute kidney injury aki",
    "肾脏替代": "renal replacement",
    "透析": "dialysis",
    "升压药": "vasopressor vasopressors",
    "去甲肾上腺素": "norepinephrine",
    "乳酸": "lactate",
    "血流动力学": "hemodynamic hemodynamics",
    "死亡率": "mortality",
    "生存": "survival",
    "预后": "prognosis",
}
_LIT_STOPWORDS = frozenset(
    "a an and are as at by for from in is of on or the to with".split()
)
_CJK_TEXT = r"\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af"
_LIT_WORD = re.compile(rf"[{_CJK_TEXT}]+|[^\W_{_CJK_TEXT}]+")


def _lit_tokens(text: str) -> list[str]:
    tokens = _LIT_WORD.findall(text.casefold())
    for aliases, english in _CJK_TERMS.items():
        if any(term in text for term in aliases.split()):
            tokens.extend(english.split())
    return [token for token in tokens if token not in _LIT_STOPWORDS]


def _search_literature(params: LiteratureSearchParams, ctx: ToolContext) -> ToolResult:
    from collections import Counter
    from math import log1p

    pubmed = None
    if ctx.pubmed_egress:
        from .pubmed import authorized_query, search

        query = authorized_query(params.query, ctx.config.pubmed_question)
        if query is None:
            return ToolResult(
                status="error",
                error_code="pubmed_query_refused",
                summary="Use the original question or comma-separated registered concept keys.",
            )
        pubmed = search(query, params.limit, ctx.config.pubmed_email, ctx.proxy_env)
        if pubmed and pubmed["citations"]:
            return ToolResult(
                status="ok",
                summary="Searched PubMed.",
                data={"source": "pubmed", **pubmed},
            )

    legacy_words = params.query.casefold().split()
    terms = set(_lit_tokens(params.query))
    try:
        packet = _packet_citations(ctx)
    except (OSError, ValueError):
        packet = {}
    records = {key: record for key, (record, _, _) in packet.items()}
    for key, record in _curated_citations().items():
        records.setdefault(key, record)
    metadata = {"title", "year", "authors", "venue", "doi", "pmid", "url"}
    matches = {}
    docs = {}
    for key, record in records.items():
        abstract = packet[key][2] if key in packet else ""
        heading = f"{key} {record.title}"
        body = f"{record.venue or ''} {abstract}"
        freq = Counter(_lit_tokens(heading) * 2 + _lit_tokens(body))
        haystack = f"{heading} {body}".casefold()
        exact = all(word in haystack for word in legacy_words)
        docs[key] = (freq, abstract, exact)
    size = len(docs)
    lengths = [sum(freq.values()) for freq, _, _ in docs.values()]
    average = sum(lengths) / max(1, size) or 1
    df = Counter(t for freq, _, _ in docs.values() for t in terms.intersection(freq))
    idf = {t: log1p((size - count + 0.5) / (count + 0.5)) for t, count in df.items()}
    ranked = {}
    for key, (freq, _, exact) in docs.items():
        if exact:
            ranked[key] = (0, 0.0, "")
            continue
        hits = sorted(terms.intersection(freq))
        if not hits:
            continue
        norm = 1.2 * (0.25 + 0.75 * sum(freq.values()) / average)
        score = sum(idf[t] * (2.2 * freq[t]) / (freq[t] + norm) for t in hits)
        ranked[key] = (1, -score, key)
    for key in sorted(ranked, key=ranked.__getitem__)[: params.limit]:
        record = records[key]
        abstract = docs[key][1]
        item = record.model_dump(include=metadata, exclude_none=True)
        for field in ("year", "pmid"):
            if re.fullmatch(r"[0-9]{1,12}", item.get(field, "")):
                item[field] = int(item[field])
        snippets = (
            part[:600].strip() for part in re.split(r"\r?\n|(?<=[.!?])\s+", abstract)
        )
        safe = (part for part in snippets if part and not _unsafe_text(part))
        # Stable sorting breaks token-overlap ties by legacy substring overlap.
        safe = sorted(
            safe, key=lambda s: -sum(word in s.casefold() for word in legacy_words)
        )
        if snippet := max(
            safe, key=lambda s: len(terms & set(_lit_tokens(s))), default=""
        ):
            item["abstract"] = snippet
        with suppress(ValueError):
            matches.update(_project({key: item}, 10, 10))
    return ToolResult(
        status="ok",
        summary="Searched the offline literature sources.",
        data={"source": "offline_staged", **(pubmed or {}), "citations": matches},
    )


def _literature_bundle(
    params: WriteManuscriptParams,
    document: ResultsDocument,
    ctx: ToolContext,
    *,
    unresolved: list[str] | None = None,
) -> tuple[LiteratureBundle, str]:
    bundle = params.literature or LiteratureBundle(
        research_question=document.question, citations=[]
    )
    keys = dict.fromkeys((*document.citation_keys, *params.citation_keys))
    packet = _packet_citations(ctx) if keys else {}
    citations = (
        _curated_citations() | {key: record for key, (record, _, _) in packet.items()}
        if keys
        else {}
    )
    selected = {record.key for record in bundle.citations}
    if unresolved is not None:
        missing = keys.keys() - citations.keys() - selected
        unresolved.extend(sorted(missing))
        keys = dict.fromkeys(key for key in keys if key not in missing)
    seen, extra = set(), []
    for r in (*bundle.citations, *(citations[k] for k in keys if k not in selected)):
        ids = {v.strip().lower().split("doi.org/")[-1] for v in (r.pmid, r.doi) if v}
        if r.key in selected or not (ids & seen):
            seen |= ids
            extra.extend(() if r.key in selected else (r,))
    staged = {
        record.key: packet[record.key][1] for record in extra if record.key in packet
    }
    decisions = [
        LiteratureScreeningDecision(
            citation_key=key,
            source="staged_packet",
            disposition="include",
            evidence_role="related_context",
            rationale="Selected from the run's staged offline literature packet.",
        )
        for key in staged
    ]
    bundle = bundle.model_copy(
        update={
            "citations": [*bundle.citations, *extra],
            "screening_decisions": [*bundle.screening_decisions, *decisions],
        }
    )
    eligible = set(manuscript_citable_keys(bundle))
    other = bundle.model_copy(
        update={
            "citations": [
                record
                for record in bundle.citations
                if record.key in eligible and record.key not in staged
            ]
        }
    )
    bibtex = render_bibtex(other) + "".join(
        entry + "\n" for key, entry in staged.items() if key in eligible
    )
    return bundle, bibtex or EMPTY_BIBTEX


def _figure_path(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if (
        not path.parts
        or path.parts[0] != "figures"
        or ".." in path.parts
        or "\\" in value
        or path.suffix.lower() not in _PDF_FIGURES | {".svg"}
    ):
        raise ValueError(
            "Figure paths must be workspace-relative image files under figures/."
        )
    return path


def _workspace_figures(ctx: ToolContext, declared: list[str]):
    root = ctx.workspace / "figures"
    found = []
    if not root.is_symlink():
        for path in sorted(root.rglob("*.png")):
            relative = path.relative_to(ctx.workspace)
            if all(map(safe_file_part, relative.parts)):
                with suppress(OSError):
                    info = path.lstat()
                    if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                        found.append(relative)
    return tuple(dict.fromkeys((*map(_figure_path, declared), *found)))


def _table_exhibits(document: ResultsDocument) -> tuple[ManuscriptTable, ...]:
    from itertools import zip_longest

    exhibits = []
    for table in document.tables:
        labels, cells = [], []
        for label, column in zip(table.columns, zip_longest(*table.rows)):
            if any(str(value).strip() for value in column if value is not None):
                labels.append(label)
                cells.append(tuple("—" if v is None else str(v) for v in column))
        if labels:
            rows = tuple(zip(*cells))
            exhibits.append(ManuscriptTable(table.title, tuple(labels), rows))
    return tuple(exhibits)


def _markdown_exhibits(
    tables: tuple[ManuscriptTable, ...], figures: list[PurePosixPath]
) -> str:
    def row(cells) -> str:
        escaped = [cell.replace("|", r"\|").replace("\n", " ") for cell in cells]
        return "| " + " | ".join(escaped) + " |"

    exhibits = []
    if tables:
        exhibits.append("## Tables")
        for table in tables:
            exhibits.append(
                "\n".join(
                    [
                        f"### {table.caption}",
                        "",
                        row(table.columns),
                        row(["---"] * len(table.columns)),
                        *(row(cells) for cells in table.rows),
                    ]
                )
            )
    for supplementary, heading in (
        (False, "Main figures"),
        (True, "Supplementary figures"),
    ):
        links = [
            f"![{figure.stem}](../{quote(figure.as_posix())})" for figure in figures
            if is_supplementary_figure(figure) == supplementary
        ]
        if links:
            exhibits.extend((f"## {heading}", *links))
    return "\n\n".join(exhibits)


_NOT_COMPLETED_NOTE = (
    "> **Analysis not completed.** No supported estimate was recorded; this draft documents the attempt only "
    "and reports no study findings.\n\n"
)


def _binds(call, estimate, endpoint, status):
    from .discovery_safeguards import _describe_variables, _endpoint

    roles = (call.get("arguments") or {}).get("model") or {}
    described = "variables" in roles and _describe_variables(call["tool"], roles) or ()
    outcomes = {_endpoint(roles), *(item["column"] for item in described)}
    exposures = {
        roles.get(key) for key in ("exposure", "group_by", "treatment", "onset_hours")
    } - {None}
    covariates = roles.get("covariates", ())
    if endpoint.exposure and endpoint.exposure not in (exposures or covariates):
        return False
    term = endpoint.exposure if not exposures and len(covariates) > 1 else None
    strategy = roles.get("strategy")
    term = {"clone_censor": "risk_difference", "msm": "treatment"}.get(strategy, term)
    return (
        endpoint.outcome.key in outcomes
        and call.get("endpoint_id") == endpoint.id
        and call.get("variant_id") == estimate.variant_id
        and any(
            row.get("id") == estimate.id
            and (term is None or row.get("label") == estimate.label == term)
            and _measure(row.get("measure", estimate.measure)) == _measure(estimate)
            and (
                row.get("supported", True)
                or (
                    status == "suppressed"
                    and row.get("unsupported_reason") == "small_cell"
                )
            )
            for row in call.get("estimates", ())
        )
    )


def _analysis_status(document, ctx):
    from .discovery_safeguards import latest_protocol

    try:
        if (protocol := latest_protocol(ctx)) is None or not protocol.endpoints:
            done = any(
                e.supported and e.estimate is not None for e in document.estimates
            )
            feedback = {"analysis_status": "completed" if done else "not_completed"}
            return dict(feedback, protocol="missing") if protocol is None else feedback
        calls = read_analysis(ctx).get("analyses", [])
    except (OSError, KeyError, TypeError, ValueError):
        return {
            "analysis_status": "not_completed",
            "reason": "endpoint_records_unreadable",
        }
    states = {key: [] for key in _ENDPOINT_STATES}
    for endpoint in protocol.endpoints:
        candidates = {"open"}
        for estimate in (
            item for item in document.estimates if item.endpoint_id == endpoint.id
        ):
            status = estimate.status.replace("completed_with_suppression", "suppressed")
            if status == "not_estimable":
                if estimate.not_estimable_reason is None:
                    continue
            elif status == "delivered" and estimate.estimate is None:
                continue
            elif not any(_binds(call, estimate, endpoint, status) for call in calls):
                status = "substituted"
            candidates.add(
                "substituted"
                if _measure(estimate) != _measure(endpoint.measure)
                else status
            )
        states[next(key for key in states if key in candidates)].append(endpoint.id)
    status = (
        "completed"
        if states["delivered"] or states["suppressed"]
        else "completed_not_estimable"
    )
    if states["open"] or states["substituted"]:
        status = "not_completed"
    return {"analysis_status": status, "endpoints": states}


def _render_design(protocol, coverage, document: ToolContext, ctx: ToolContext) -> str:
    from .discovery_safeguards import _LEDGER, _events

    if protocol is None:
        return "Design not recorded." + (
            "\n\nprotocol: missing" if coverage.get("protocol") == "missing" else ""
        )
    lines = []
    design = protocol.model_dump(mode="json", exclude_none=True)
    for label in ("kind", "question", "estimand", "index_time", "sensitivity_variants"):
        value = design.get(label)
        if value is not None:
            lines.append(f"- {label.replace('_', ' ').capitalize()}: {_display(value)}")
    if spec := protocol.exposure:
        fields = spec.model_dump(mode="json", exclude_none=True, exclude_defaults=True)
        lines.append(f"- Exposure: {_display(fields)}")
    if trial := design.get("target_trial"):
        keys = ("treatment", "strategies", "time_zero", "grace_period")
        lines.append(f"- Target trial: {_display({key: trial[key] for key in keys})}")
    states = {
        key: state
        for state, keys in coverage.get("endpoints", {}).items()
        for key in keys
    }
    for endpoint in protocol.endpoints or ():
        fields = endpoint.model_dump(
            mode="json", exclude={"id", "outcome"}, exclude_none=True
        )
        state = states.get(endpoint.id, "not recorded")
        lines.append(
            f"- Endpoint **{endpoint.id}** ({endpoint.outcome.key}): {state}. {_display(fields)}"
        )
        if state == "not_estimable":
            reasons = dict.fromkeys(
                e.not_estimable_reason
                for e in document.estimates
                if e.endpoint_id == endpoint.id and e.not_estimable_reason
            )
            lines.extend(f"  - Reason: {reason}" for reason in reasons)
    idea, parent = protocol.idea_id, protocol.amends
    amendments = {
        event["idea_id"]: event["amends"]
        for event in _events(ctx, _LEDGER)
        if event.get("event") == "deviation"
        and event.get("idea_id")
        and event.get("amends")
    }
    amendments.pop(idea, None)
    while parent:
        lines.append(f"- Protocol deviation: **{idea}** amends **{parent}**.")
        idea, parent = parent, amendments.pop(parent, None)
    return "\n".join(lines) or "Design not recorded."


def _engine_identity(ctx: ToolContext, receipt: dict) -> dict:
    identity = receipt.get("engine_identity")
    if not isinstance(identity, dict) or not identity:
        artifact = _open_artifact(ctx.workspace, "engine_identity.json")
        with suppress(*_IO_ERRORS, ValueError), artifact as handle:
            identity = json.load(handle)
    return identity if isinstance(identity, dict) else {}


def _recorded_methods(document: ResultsDocument, ctx: ToolContext, coverage: dict) -> str:
    from .discovery_safeguards import latest_protocol

    builds = read_builder_definitions(ctx)
    for row in builds[:]:
        if row.get("population_context") != read_population_context(ctx, row["path"]):
            builds.remove(row)
    journal = read_analysis(ctx)
    calls = []
    for call in journal.get("analyses", ()):
        arguments = {
            **(call.get("arguments") or {}),
            **(call.get("effective_arguments") or {}),
        }
        table = arguments.pop("table_path", None)
        keys = ("assessable_subset", "ci_method")
        for key in ("matching", "weighting", "balance_summary", "tte_methods", *keys):
            if key in call:
                arguments[key] = call[key]
        source = f" on **{table}**" if table else ""
        calls.append(
            f"- **{call['tool']}**{source}: {_display(arguments) or 'arguments not recorded'}"
        )
        if call["tool"] == "pe_methods_describe" and arguments.get("model", {}).get(
            "p_values_required"
        ):
            names = {r[-1] for t in call.get("tables", ()) for r in t["rows"]}
            refs = {"welch_t": "Welch (1947)", "chi_square": "Pearson chi-square"}
            for name in sorted(n for n in names if n and not n.startswith("not_")):
                calls.append(f"- Table 1: {refs.get(name, name)}.".replace("_", " "))
    identity = _engine_identity(ctx, read_receipt(ctx.workspace) or {})
    provenance = {key: identity[key] for key in ("commit", "pi_engine_tree_sha256", "engine_tree_dirty",
                                                  "source_tree_dirty") if identity.get(key) is not None}
    protocol = latest_protocol(ctx)
    roles = {definition.key: definition.role for definition in document.definitions}
    if protocol:
        endpoints = protocol.endpoints or []
        roles.update((col.key, "covariate") for col in protocol.covariates)
        roles.update((ep.outcome.key, "outcome") for ep in endpoints)
        roles.update((ep.exposure, "exposure") for ep in endpoints if ep.exposure)
        roles[protocol.outcome.key] = "outcome"
        if trial := protocol.target_trial:
            roles.update(dict.fromkeys(trial.treatment.concepts, "exposure"))
        if exposure := protocol.exposure:
            roles[exposure.key] = "exposure"
    sections = {
        "Design": _render_design(protocol, coverage, document, ctx),
        "Cohort": render_cohort(builds) or "Cohort not recorded.",
        "Definitions": render_definitions(builds, roles) or "Definitions not recorded.",
        "Statistical analysis": "\n".join(calls)
        or "Statistical analysis not recorded.",
    }
    if label := bound_source_info(ctx.source)[1]:
        sections["Cohort"] += f"\n\nData source: {label}."
    sections["Statistical analysis"] += (
        f"\n\nAnalysis status: {coverage['analysis_status']}.\n\n"
        f"Engine provenance: {_display(provenance) or 'not recorded'}."
    )
    sections["Statistical analysis"] += (
        "\n\nLeakage screening: advisory screen; does not guarantee absence of leakage"
        " (omits H1-H3 proxies, partial/lambda aliases, inter-procedural/dynamic flows)."
    )
    return "".join(f"\n\n### {heading}\n\n{body}" for heading, body in sections.items())


def _with_table_one(document: ResultsDocument, ctx: ToolContext) -> ResultsDocument:
    for call in reversed(read_analysis(ctx).get("analyses", [])):
        for table in call.get("tables", ()):
            if (
                call.get("tool") == "pe_methods_describe"
                and table.get("id") == "table_one"
            ):
                measured = ResultTable.model_validate(table)
                tables = list(document.tables)
                index = next(
                    (i for i, item in enumerate(tables) if item.id == measured.id),
                    len(tables),
                )
                tables[index : index + 1] = [measured]
                return document.model_copy(update={"tables": tables})
    return document


def _reporting_advice(markdown: str, bibliography: LiteratureBundle) -> dict[str, Any]:
    items: dict[str, Any] = {}
    for name, build in (
        ("RECORD", build_record_checklist),
        ("STROBE", build_strobe_checklist),
    ):
        try:
            checklist = build(evidence_records=(), bound_manuscript=markdown)
            # Label checklist numbers so the output guard keeps them as keys.
            items[name] = {
                f"item_{item.item_id}": {
                    "status": item.status,
                    "message": item.statement,
                }
                for item in checklist.items
                if item.status in {"open", "partial", "researcher_to_complete"}
            }
        except ValueError:
            items[name] = {"status": "unavailable"}
    try:
        findings = verify_literature_reference_completeness(bibliography)
        incomplete = {}
        for key, reasons in findings.items():
            if _identifier(key) or _unsafe_text(key):
                continue
            label = (
                f"{key} (citation)"
                if _is_count(_normalize(key)) or key.endswith(" (citation)")
                else key
            )
            if _is_count(_normalize(label)):
                label = f"ref {label}"
            incomplete[label] = list(reasons)
        items["incomplete_literature_references"] = incomplete
    except ValueError:
        items["literature_completeness"] = {"status": "unavailable"}
    return items


def _missing_primary_endpoints(
    prose: dict[str, str], ctx: ToolContext
) -> dict[str, list[str]]:
    from .discovery_safeguards import latest_protocol

    protocol = latest_protocol(ctx)
    if not protocol or not protocol.endpoints:
        return {}
    primary = [item for item in protocol.endpoints if item.priority == "primary"]
    names = [item.outcome.key.removeprefix("custom:") for item in primary]
    labels = [
        (item.id, name if names.count(name) == 1 else item.id)
        for item, name in zip(primary, names, strict=True)
    ]

    def words(text: str) -> str:
        return " " + re.sub(r"[\W_]+", " ", text.casefold()).strip() + " "

    def mentions(body: str, *labels: str) -> bool:
        aliases = "|".join(words(label).strip() or r"(?!)" for label in labels)
        return bool(re.search(rf"(?<![a-z0-9])(?:{aliases})(?![a-z0-9])", body))

    missing = {}
    for section in ("abstract", "results"):
        body = words(prose[section])
        if gaps := [pair[0] for pair in labels if not mentions(body, *pair)]:
            missing[section] = gaps
    return missing


def _advisory_review(document, coverage, ctx, has_bibliography) -> AdvisoryReview:
    receipt = read_receipt(ctx.workspace) or {}
    journal = read_analysis(ctx)
    tools = {call["tool"] for call in journal.get("analyses", [])}
    tools.update(journal.get("advisory_methods", ()))
    findings = receipt.get("validator_findings") or []
    levels = ("info", "minor", "major", "reject")
    verdicts = ("accept", "minor_revision", "major_revision", "reject")
    counts = dict.fromkeys(levels, 0)
    reviewers = ("statistician", "clinician", "methodologist")
    critiques = {r: PerspectiveCritique(reviewer=r) for r in reviewers}

    def add(reviewer, severity, topic, message):
        review = critiques[reviewer]
        data = dict(reviewer=reviewer, severity=severity, topic=topic, message=message)
        source = _RESULTS if reviewer == "statistician" else "receipts/run_receipt.json"
        source = {"reproducibility": "engine_identity.json", "literature": _BIB}.get(
            topic, source
        )
        if topic == "leakage_screen":
            source = "code/"
        review.comments.append(ReviewComment(**data, evidence_refs=[source]))
        counts[severity] += 1

    tested = sum(e.supported and e.p_value is not None for e in document.estimates)
    if tested > 1 and "pe_methods_multiple_testing" not in tools:
        add("statistician", "minor", "multiple_testing", "Adjust for multiple tests.")
    missingness = any(t.id == "missingness" for t in document.tables)
    audits = {
        "pe_methods_describe",
        "pe_methods_missing_data",
        "pe_methods_ipw_missing",
    }
    if not missingness and not tools & audits:
        add("statistician", "minor", "missingness", "Record a missingness audit.")
    if coverage["analysis_status"] == "not_completed":
        add("statistician", "major", "primary_results", "Bind the primary results.")

    errors = {f.get("code", "") for f in findings if f.get("severity") == "error"}
    if "observational_causal_overclaim" in errors:
        add("clinician", "reject", "causal_overclaim", "Resolve causal overclaims.")
    elif any(
        f.get("code") == "observational_causal_overclaim"
        and f.get("severity") == "warning"
        for f in findings
    ):
        add("clinician", "major", "causal_language", "Qualify causal claims.")
    if "table_one_contract" in errors or any(
        code.startswith(("cohort_", "flow_", "analysis_n_")) for code in errors
    ):
        add("clinician", "major", "cohort_integrity", "Review cohort integrity.")
    if not _engine_identity(ctx, receipt):
        add("methodologist", "minor", "reproducibility", "Record the engine identity.")
    if not has_bibliography:
        add("methodologist", "info", "literature", "Record supporting references.")
    if errors:
        add("methodologist", "major", "scientific_gate", "Resolve validator findings.")
    from .leakage_advisory import leakage_advisory_message

    if message := leakage_advisory_message(ctx, document, journal, _open_artifact):
        add("methodologist", "info", "leakage_screen", message)

    reviews = list(critiques.values())
    for review in reviews:
        rank = max((levels.index(c.severity) for c in review.comments), default=0)
        review.recommendation = verdicts[rank]
    verdict = max((r.recommendation for r in reviews), key=verdicts.index)
    return AdvisoryReview(
        aggregated_recommendation=verdict, counts=counts, critiques=reviews
    )


def _write_manuscript(params: WriteManuscriptParams, ctx: ToolContext) -> ToolResult:
    with _workspace_lock(ctx.workspace):
        try:
            document = _read_results(ctx)
        except (*_IO_ERRORS, ValueError):
            return _error(
                "invalid_results_document",
                "Record a valid aggregate results document before rendering.",
            )
        try:
            prose = params.sections.model_dump()
            sections = {
                spec.key: _ensure_section_heading(spec, prose[spec.key])
                for spec in manuscript_section_specs()
            }
            coverage = _analysis_status(document, ctx)
            if gaps := _missing_primary_endpoints(prose, ctx):
                coverage["missing_primary_endpoints"] = gaps
            sections["methods"] += _recorded_methods(document, ctx, coverage)
            if label := bound_source_info(ctx.source)[1]:
                sections["limitations"] += (
                    f"\n\nBound data source: {label}; generalizability is limited to this source."
                )
            markdown = _assemble_scientific_sections(sections)
            completed = coverage["analysis_status"] != "not_completed"
            title = (
                prose["title"]
                if completed
                else f"Analysis not completed: {prose['title']}"
            )
            markdown = markdown if completed else _NOT_COMPLETED_NOTE + markdown
            tables = _table_exhibits(_with_table_one(document, ctx))
            figure_paths = _workspace_figures(ctx, document.figures)
            exhibits = _markdown_exhibits(tables, figure_paths)
            unresolved: list[str] = []
            bibliography, bibtex = _literature_bundle(
                params, document, ctx, unresolved=unresolved
            )
            requested = {*params.citation_keys, *document.citation_keys}
            unresolved.extend(requested - {key for key, *_ in _parse_bibtex(bibtex)[1]})
            with secure_directory_tree(
                ctx.workspace, ("manuscript",), create=True
            ) as directory:
                with TemporaryDirectory(
                    prefix=".render-", dir=directory.path
                ) as temporary:
                    stage = Path(temporary)
                    pdf_figures, pdf_supplement = [], []
                    for index, figure in enumerate(figure_paths, start=1):
                        with _open_artifact(ctx.workspace, figure.as_posix()) as source:
                            if figure.suffix.lower() in _PDF_FIGURES:
                                name = f"figure-{index}{figure.suffix.lower()}"
                                (stage / name).write_bytes(source.read())
                                group = (
                                    pdf_supplement
                                    if is_supplementary_figure(figure)
                                    else pdf_figures
                                )
                                group.append((figure.stem.replace("_", " "), name))
                    tex_path = stage / "manuscript.tex"
                    pdf_md = _CLOSED_FENCE.sub(
                        lambda block: block[0].replace("\n#", "\n #"), markdown
                    )
                    tex_path.write_text(scaffold_to_latex(
                        markdown=pdf_md, title=title, authors=params.authors,
                        bibliography=bibliography, inline_bibliography=True, tables=tables,
                        supplementary_figure_paths=pdf_supplement,
                        figure_paths=pdf_figures, draft_watermark=True, language=params.language, source_database=bound_source_info(ctx.source)[1] or document.database,
                    ), encoding="utf-8")
                    rendered = render_pdf_for_run(tex_path=tex_path)
                    if not rendered.success:
                        message = (
                            "The local PDF renderer could not compile the manuscript."
                            if rendered.engine
                            else "No compatible local PDF renderer was available."
                        )
                        return _error("pdf_render_failed", message)
                    if rendered.pdf_path is None:
                        return _error("pdf_render_failed", "The PDF renderer did not produce an artifact.")
                    markdown_payload = "\n\n".join(part for part in (markdown, exhibits) if part) + "\n"
                    payloads = (markdown_payload.encode("utf-8"), rendered.pdf_path.read_bytes(), bibtex.encode("utf-8"))
                    checkpoint = params.model_dump(mode="json")
                    checkpoint.update(sections=prose, rendered=sections)
                    artifacts = dict(zip(_MANUSCRIPT, payloads, strict=True))
                    try:
                        _SectionCheckpoint.model_validate(checkpoint)
                    except ValueError:
                        pass  # Blank rendered sections make only the checkpoint unusable.
                    else:
                        artifacts[_SECTION_CHECKPOINT] = _json_bytes(checkpoint)
                    for relative in artifacts:
                        with suppress(FileNotFoundError):
                            info = directory.stat(PurePosixPath(relative).name)
                            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                                raise ValueError("Invalid manuscript artifact target")
                    for relative, payload in artifacts.items():
                        _write_artifact(ctx.workspace, relative, payload)
        except (*_IO_ERRORS, ValueError, KeyError, SubprocessError):
            return _error("manuscript_render_failed", "Could not render the manuscript from the sections and run artifacts.")
        with suppress(*_IO_ERRORS):
            review = _advisory_review(document, coverage, ctx, bibtex != EMPTY_BIBTEX)
            _write_artifact(
                ctx.workspace, _ADVISORY_REVIEW, review.model_dump_json().encode()
            )
            coverage["advisory_review"] = _ADVISORY_REVIEW
    advisory = _reporting_advice(markdown_payload, bibliography)
    advisory["unresolved_literature_references"] = sorted(
        {key for key in unresolved if not _unsafe_text(key)}
    )
    return ToolResult(
        status="ok",
        summary="Wrote the manuscript and bibliography.",
        data={**coverage, "advisory": advisory},
        files=list(_MANUSCRIPT),
    )


def _delivery_results(
    document: ResultsDocument, params: ExportPackageParams, ctx: ToolContext
) -> dict:
    missing = {}

    def unavailable(path: str, code: str, explanation: str) -> None:
        missing[path] = {"code": code, "explanation": explanation}

    def suppressed(value: int | None) -> bool:
        return value is not None and value < max(document.min_cell, ctx.config.min_cell)

    def count(
        value: int | None, path: str, reason: str = "The count was not reported."
    ) -> int | None:
        if suppressed(value):
            unavailable(
                path,
                "privacy_suppressed",
                "The count is below the disclosure threshold.",
            )
            return None
        if value is None:
            unavailable(path, "not_reported", reason)
            return None
        step = ctx.config.round_to
        return (value + step // 2) // step * step

    flow = []
    for stage, denominator in flow_with_denominators(
        document.cohort_flow, lambda stage: stage.n
    ):
        path = f"cohort_flow.{stage.step}"
        row = {
            "step": stage.step,
            "n": count(stage.n, f"{path}.n"),
            "denominator": count(denominator, f"{path}.denominator"),
            "excluded": count(
                stage.excluded,
                f"{path}.excluded",
                "No excluded count was reported for this stage.",
            ),
        }
        if stage.reason:
            row["reason"] = stage.reason
        flow.append(row)

    def summaries(name: str, entries: dict[str, AggregateSummary]) -> dict:
        output = {}
        for key, entry in entries.items():
            path = f"{name}.{key}"
            hide = suppressed(entry.denominator) or suppressed(entry.numerator)
            values = {
                "denominator": count(
                    entry.denominator,
                    f"{path}.denominator",
                    entry.reason or "No denominator was reported.",
                ),
                "statistics": {
                    label: None if hide else value
                    for label, value in entry.statistics.items()
                },
            }
            if "numerator" in entry.model_fields_set:
                values["numerator"] = count(
                    entry.numerator,
                    f"{path}.numerator",
                    entry.reason or "No numerator was reported.",
                )
            if entry.units is not None:
                values["units"] = entry.units
            if hide:
                unavailable(
                    path,
                    "privacy_suppressed",
                    "Statistics depend on a suppressed count.",
                )
            elif entry.denominator is None or any(
                value is None for value in entry.statistics.values()
            ):
                unavailable(
                    path,
                    "not_reported",
                    entry.reason or "One or more quantities were unavailable.",
                )
            output[key] = values
        return output

    estimates, intervals = [], []
    for estimate in document.estimates:
        path = f"estimates.{estimate.id}"
        row = estimate.model_dump(exclude={"ci_low", "ci_high"}, exclude_none=True)
        hide = (
            suppressed(estimate.n)
            or suppressed(estimate.events)
            or estimate.unsupported_reason == "small_cell"
        )
        has_value = estimate.supported and not hide
        row["n"] = count(estimate.n, f"{path}.n")
        if estimate.events is not None:
            row["events"] = count(estimate.events, f"{path}.events")
        row["estimate"] = estimate.estimate if has_value else None
        if row.get("p_value") is not None and not has_value:
            row["p_value"] = None
        if hide:
            unavailable(
                path,
                "privacy_suppressed",
                "The estimate depends on a suppressed count.",
            )
        elif row["estimate"] is None:
            code = "not_reported" if estimate.supported else "not_estimable"
            unavailable(
                path,
                code,
                estimate.unsupported_reason or "The estimate was unavailable.",
            )
        estimates.append(row)

        metadata = params.interval_metadata.get(estimate.id)
        if (
            metadata is not None
            or estimate.ci_low is not None
            or estimate.ci_high is not None
        ):
            ci_path = f"intervals.{estimate.id}"
            interval = {
                "id": estimate.id,
                "ci_low": estimate.ci_low if has_value else None,
                "ci_high": estimate.ci_high if has_value else None,
                "level": metadata.level if metadata else None,
                "method": metadata.method if metadata else None,
            }
            if hide:
                unavailable(
                    ci_path,
                    "privacy_suppressed",
                    "The interval depends on a suppressed count.",
                )
            elif None in interval.values():
                unavailable(
                    ci_path,
                    "not_reported",
                    "Interval bounds or confidence metadata were unavailable.",
                )
            intervals.append(interval)

    return {
        "cohort_flow": flow,
        "definition_keys": [
            definition.model_dump(exclude_none=True)
            for definition in document.definitions
        ],
        "exposure_summaries": summaries(
            "exposure_summaries", params.exposure_summaries
        ),
        "outcomes": summaries("outcomes", params.outcomes),
        "estimates": estimates,
        "intervals": intervals,
        "missing_reasons": missing,
        **_landmark_metadata(ctx),
    }


def _landmark_metadata(ctx: ToolContext) -> dict[str, Any]:
    from .validators_w2 import _timing_records

    *_, hours = _timing_records(ctx)
    return {"landmark_hours": hours, "time_origin": "icu_landmark"} if hours else {}


def _file_entry(relative: str, payload: bytes) -> dict[str, str | int]:
    return {
        "path": relative,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "size_bytes": len(payload),
    }


def _empty_bibliography(root: Path) -> bool:
    with _open_artifact(root, _BIB) as handle:
        bibtex = handle.read().decode("utf-8")
    valid, entries = _parse_bibtex(bibtex)
    if not valid or entries:
        return not valid
    with _open_artifact(root, _MARKDOWN) as handle:
        markdown = handle.read().decode("utf-8")
    return bool(
        _LITERATURE_CITATION_PATTERN.search(markdown) or _BACKGROUND.search(markdown)
    )


def _export(params: ExportPackageParams, ctx: ToolContext) -> ToolResult:
    from . import discovery_export
    from . import review_checkpoint as review
    from .discovery_safeguards import assert_plan_lock_byte_identity
    files = [_EXPORT_RECEIPT, _EXPORT_RESULTS]
    with _workspace_lock(ctx.workspace):
        assert_plan_lock_byte_identity(ctx)
        from .export_scan import _MESSAGES, _MSG, scan_export_bytes, scan_export_workspace

        if ref := scan_export_workspace(ctx.workspace, ctx.config.min_cell):
            return _error(*ref)
        from .validators import _finding
        from .validators_w2b import _Checklist, _Completeness, _checklist, _completeness

        try:
            document = _read_results(ctx)
            discovery, refusal = discovery_export.assess(ctx, document)
            if refusal:
                return _error(refusal, "Discovery package evidence could not be verified.")
            if discovery is None:
                figures = tuple(map(str, _workspace_figures(ctx, document.figures)))
            elif discovery:
                figures = tuple(
                    sorted(path for package in discovery.values() for path in package["figures"])
                )
            else:
                figures = tuple(map(str, map(_figure_path, document.figures)))
            aggregate = _json_bytes(_delivery_results(document, params, ctx))
            entries = [_file_entry(_EXPORT_RESULTS, aggregate)]
            replication = [
                path.relative_to(ctx.workspace).as_posix()
                for path in replication_artifacts(ctx.workspace)
            ]
            for relative in dict.fromkeys(
                (*_MANUSCRIPT, *figures, *replication, *_OPTIONAL_DELIVERABLES)
            ):
                if review.active.get() and relative == "receipts/run_receipt.json":
                    continue
                try:
                    with _open_artifact(ctx.workspace, relative) as handle:
                        payload = handle.read()
                except FileNotFoundError:
                    if relative in _OPTIONAL_DELIVERABLES:
                        continue
                    raise
                if code := scan_export_bytes(payload, ctx.config.min_cell, relative):
                    return _error(code, _MESSAGES.get(code, _MSG))
                if relative not in _MANUSCRIPT and Path(relative).suffix.lower() in _PDF_FIGURES | {".svg"}:
                    if scan_figure_file(relative, min_cell=ctx.config.min_cell, payload=payload):
                        raise ValueError("unsafe_artifact")
                entries.append(_file_entry(relative, payload))
            missing_bibliography = _empty_bibliography(ctx.workspace)
            interactive = archive = None
            if interactive := review.active.get():
                from .receipts import _ANALYSIS_FILE
                from .reproducible_project import ARCHIVE, project_payload

                cohort = interactive[0]["cohort"]
                args = params.model_dump(mode="json", exclude_unset=True)
                with _open_artifact(ctx.workspace, _RESULTS) as handle:
                    available = [_file_entry(_RESULTS, handle.read()), *entries[1:]]
                journal = archive = None
                with suppress(FileNotFoundError), _open_artifact(ctx.workspace, _ANALYSIS_FILE) as handle:
                    journal = hashlib.file_digest(handle, "sha256").hexdigest()
                if ctx.config.round_to == 10:
                    with suppress(Exception):
                        archive = project_payload(ctx, params, saved=json.loads(aggregate))
                if archive is not None:
                    files.append(ARCHIVE)
                approved = {entry["path"]: entry["sha256"] for entry in available}
                display = cohort["display"] | {"outputs": sorted({*approved, *files})}
                binding = [cohort, approved, journal, hashlib.sha256(archive).hexdigest() if archive else None]
                if discovery:
                    binding.append(discovery)
                if gate := review.offer(ctx, "export", "pe_export_package", args, binding, display, approved):
                    return gate
            with _open_artifact(ctx.workspace, _MARKDOWN) as handle:
                markdown = handle.read().decode("utf-8")
            feedback = _analysis_status(document, ctx)
            if discovery:
                feedback["discovery"] = discovery
            if feedback.get("protocol") == "missing":
                with suppress(OSError, ValueError, AttributeError):
                    with _open_artifact(ctx.workspace, _EXPORT_RECEIPT) as handle:
                        if json.load(handle).get("protocol_nudged"):
                            feedback["protocol_nudged"] = True
            sections = _sections(markdown)
            draft_export = (
                not missing_bibliography
                and feedback
                == {"protocol": "missing", "analysis_status": "not_completed"}
                and all(
                    sections.get(key)
                    for key in "Abstract Introduction Methods Results Discussion Limitations".split()
                )
            )
            audit_markdown = markdown
            labels = ("Background", "Methods", "Results", "Conclusions")
            for zh, en in zip(("背景", "方法", "结果", "结论"), labels, strict=True):
                audit_markdown = re.sub(
                    rf"(?m)^\*\*{zh}[:：]\*\*", f"**{en}:**", audit_markdown
                )
            findings = [
                item
                for item in _completeness(audit_markdown, _Completeness(), ctx)
                if not draft_export or item["code"] != "manuscript_section_incomplete"
                if item["location"] != f"{_MARKDOWN}#Conclusion"
                or "Conclusion" in sections
            ]
            checklist = _Checklist(database=document.database)
            findings.extend(_checklist(markdown, checklist, ctx))
            legacy = (
                r"(?:^[ \t]*|^[ \t]*-[^\n]*?[:=][ \t]+)"
                r"(?:\w+_undisclosed|No producer declaration)\.?(?=[ \t\r]*(?:$|\[|\|))"
            )
            if re.search(legacy, markdown, re.IGNORECASE | re.MULTILINE):
                finding = _finding(
                    "definition_disclosure_incomplete",
                    "The manuscript contains an unresolved definition placeholder.",
                    "Disclose the available definition metadata.",
                    _MARKDOWN,
                )
                findings.append(finding)
            if any(item["severity"] == "error" for item in findings):
                result = _error("disclosure_incomplete", "Disclosure is incomplete.")
                result.data["findings"] = findings
                return result
            delivery = {_EXPORT_RESULTS: aggregate}
            if interactive and archive is not None:
                delivery[ARCHIVE] = archive
            if feedback.get("protocol") == "missing":
                if not missing_bibliography and not feedback.get("protocol_nudged"):
                    feedback.update(
                        analysis_status="not_completed",
                        reason="protocol_missing",
                        protocol_nudged=True,
                    )
            if missing_bibliography:
                if not feedback.get("protocol_nudged"):
                    feedback.pop("protocol", None)
                feedback.update(
                    analysis_status="not_completed", reason="empty_bibliography"
                )
            if findings:
                feedback["disclosure_findings"] = {
                    item["location"].partition("#")[2]: item
                    | {"message": "Checklist item is open."}
                    for item in findings
                }
            delivery[_EXPORT_RECEIPT] = _json_bytes({**feedback, "files": entries})
            for path, payload in delivery.items():
                if interactive:
                    interactive[2][path] = payload.hex()
                else:
                    _write_artifact(ctx.workspace, path, payload)
            if draft_export:
                feedback.pop("disclosure_findings", None)
        except (*_IO_ERRORS, ValueError):
            return _error(
                "export_package_failed",
                "Could not package the current results and manuscript artifacts.",
            )
    summary = f"Package {feedback['analysis_status']}."
    if reason := feedback.get("reason"):
        summary += f" {reason}."
    return ToolResult(
        status="ok",
        summary=summary,
        data=feedback,
        files=files,
    )


TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec(
        "pe_results_record", "results",
        "Aggregate results. Append upserts. Replace uses given sections, even empty. First needs question/database.",
        RecordResultsParams, _record, mutating=True,
    ),
    ToolSpec(
        "pe_results_write_manuscript", "results",
        "Saved aggregates into prose (Markdown/PDF/BibTeX).",
        WriteManuscriptParams, _write_manuscript, mutating=True,
    ),
    ToolSpec(
        "pe_literature_search",
        "literature",
        "BibTeX keys/abstract snippets in staged offline packet and built-in catalog.",
        LiteratureSearchParams,
        _search_literature,
    ),
    ToolSpec(
        "pe_export_package", "export",
        "Final deliverables, SHA-256/sizes. Fill missing aggregate exposure/outcome summaries and interval metadata.",
        ExportPackageParams, _export, mutating=True,
    ),
)
