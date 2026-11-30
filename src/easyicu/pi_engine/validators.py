"""Read-only, advisory checks of typed pi-engine delivery artifacts."""

from __future__ import annotations

import json
import math
import os
import re
import stat
import subprocess
from collections.abc import Callable, Iterable, Iterator
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal, DecimalException
from functools import partial
from itertools import islice
from pathlib import Path
from typing import Literal, NamedTuple, TypedDict, get_args
from unicodedata import normalize

from pydantic import BaseModel, ConfigDict

from easyicu import resources
from easyicu.concept.catalog import CONCEPT_DICTIONARY
from easyicu.concept.export_metadata import AbsenceSemantics
from easyicu.concept_output_sources import COMPOSITE_CONCEPT_OUTPUT_SOURCES
from easyicu.databases.profiles import normalize_database_key
from easyicu.research_agent.authority import numeric_claim_identity as _nci
from easyicu.research_agent.gates.publication_disclosure import (
    count_name_key, is_subject_count_name, source_disclosure, strictest_profile,
)
from easyicu.research_agent.mcp_policy import is_identifier_column
from easyicu.research_agent.reporting.manuscript_sections import _existing_scientific_sections
from easyicu.runtime.platform_compat import SecureDirectory
from easyicu.scores.aki_profiles import list_aki_profiles

from .contracts import ResultsDocument, ToolContext, ToolResult, ToolSpec
from .receipts import RECEIPT_FILE, read_builder_definitions
from .validator_rules import read_rule

_RESULTS = "results/result_tables.json"
_MANUSCRIPT = "manuscript/manuscript.md"
_PDF = "manuscript/manuscript.pdf"
_BIB = "manuscript/references.bib"
_MAX_TEXT_BYTES = 2_000_000
_MAX_PDF_BYTES = 16_000_000
_MAX_FINDINGS = 75
_MIN_CELL = 10
_NUMBER = re.compile(
    r"(?<![A-Za-z0-9_.])(?P<cn_percent>百分之[ \t]*)?"
    r"(?P<number>[+\-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+|(?=\.[0-9]))"
    r"(?:\.[0-9]+)?(?:e[+\-]?[0-9]+)?)(?P<percent>[ \t]*(?:%|percent\b|percentage[ \t]+points?\b|个百分点))?",
    re.I,
)
_MARKDOWN_SYNTAX = re.compile(
    r"<!--[\s\S]*?-->|(?<=\])\([^\n)]*\)|(?<=!)\[[^\n\]]*\]|"
    r"(?m:^[ \t]*(?:\[[^\n\]]+\]:[ \t]*|[0-9]+[.)][ \t]+))|\[\^[^\n\]]+\]"
)
_P_CONTEXT = re.compile(r"(?<![A-Za-z0-9_])p(?:[ _-]?value|值)?\s*([<>=≤≥])?\s*$", re.I)
_COUNT_CONTEXT = re.compile(r"(?<![A-Za-z0-9_])n\s*[=:]\s*$", re.I)
_SUPPRESSION_CONTEXT = re.compile(r"(?:^|\||(?<![A-Za-z0-9_])n\s*[=:]?)\s*<$", re.I)
_COUNT_UNIT = re.compile(r"^\s*(?:patients?\b|stays?\b|admissions?\b|participants?\b|例|人(?:次)?|名|次住院)", re.I)
_ZH_DIGITS = {char: index for index, char in enumerate("零一二三四五六七八九")} | {"〇": 0, "两": 2}
_ZH_UNITS = {"十": 10, "百": 100, "千": 1000}
_ZH_CARDINAL = r"[零〇一二两三四五六七八九十百千万]+(?:点[零〇一二三四五六七八九]+)?"
_ZH_NUMBER = re.compile(
    rf"(?P<percent>百分之)(?P<ratio>负?{_ZH_CARDINAL})|"
    rf"(?<!第)(?P<quantity>负?{_ZH_CARDINAL})(?=\s*(?:例|名|人|天|小时|岁|倍|分钟|个月))"
)
_DECLINE_CONTEXT = re.compile(
    r"(?:\b(?:lower|decreased?|reduced?|fell|dropped)\s+by\b|\b(?:reduction|decrease|decline)\s+of\b"
    r"|下降|降低|减少|降幅)(?:[ \t]|了|为)*$", re.I,
)
_QK = _nci.NumericQuantityKind
_DB_ALIAS = {"mimic4": "miiv", "miiv_demo": "mimic_demo", "aumcdb": "aumc"}
_DB_VER = r"(?i)(?:\s+\(?|\()(?:v(?:er\w*)?\.?\s*\d+|\d+\.\d+)(?:\.\d+)*\s*\)?$"
_DELTA_CUE = re.compile(r"(?:delta|change|diff|improv|gain|drop|Δ)\w*\s*(?:in\s+)?$", re.I)
_CI_LVL = r"(?i)(?<![A-Za-z0-9_.])9[059]\s*%\s*(?:CI|CrI|confidence\s+interval)\b"
_VITAL_U = r"(?i)^\s*(?:\([^)\n]+\)\s*)?(?:bpm|(?:beat|breath)?s?/min|min[-−]1|min⁻¹)"
_VITAL_C = r"(?i)\b(?:bpm|(?:heart|respiratory)\s+rate)\b|/min\b"
_STAT_A = r"(?i)[\s,(\[;]*(?:with\s+)?(?:(?:9[059]\s*%\s*)?(?:CI|CrI|confidence\s+interval)\b|p(?:[ _-]?value)?\s*[<>=≤≥]|\d+\.\d+\s*(?:[-–—,]|\bto\b)\s*\d+\.\d+)"
_AUX_COL = (
    r"(?i)(?:^|[^a-z])(?:ci|lower|upper|sd|se)(?:$|[^a-z])"
    r"|^\s*(?:\d+(?:\.\d+)?\s*%\s*)?(?:low|hi(?:gh)?)\s*$"
    r"|^\s*(?:\d+(?:\.\d+)?\s*%\s*)?(?:(?:est(?:imate)?|val(?:ue)?|cri|conf(?:idence)?|pred(?:iction)?"
    r"|boot(?:strap)?|q\d*(?:\.\d+)?|quant(?:ile)?|pct(?:ile)?|percentile)[\s_-]+)?"
    r"(?:(?:low|hi(?:gh)?)[\s_-]+(?:bound|limit)s?|(?:bound|limit)s?[\s_-]+(?:low|hi(?:gh)?))\s*$"
    r"|_(?:low|hi(?:gh)?)\s*$"
    r"|(?:^|[\s_-])(?:est(?:imate)?|val(?:ue)?|cri|conf(?:idence)?|pred(?:iction)?"
    r"|boot(?:strap)?|q\d*(?:\.\d+)?|quant(?:ile)?)-(?:low|hi(?:gh)?)\s*$"
)
_OPT_P = r"(?:\s*\((?:[^0-9)\n]|9[059]\s*%\s*(?:CI|confidence\s+interval)){1,30}\))?"
_ROLE_RE = re.compile(
    r"(?<![A-Za-z0-9_])(a?(?:OR|HR|RR)|IRR|[sS]HR|RD|(?i:(?:adjusted\s+)?(?:odds|hazard|risk)\s+ratio|"
    r"relative\s+risk|(?:absolute\s+)?risk\s+difference|incidence\s+rate\s+ratio|sub(?:distribution)?[- ]?hazard\s+ratio))"
    rf"{_OPT_P}\s*(?:of|was|were|is|=|:|,)?\s*([+\-]?(?:\d+(?:\.\d+)?|\.\d+))\s*(%|percent\b|percentage[ \t]+points?\b)?"
)
_ROLE_MAP = dict(p.split(":") for p in "aor:or odds_ratio:or ahr:hr hazard_ratio:hr arr:rr risk_ratio:rr relative_risk:rr risk_difference:rd incidence_rate_ratio:irr subdistribution_hazard_ratio:shr sub_hazard_ratio:shr subhazard_ratio:shr".split())
_PAIR_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?P<m>PR[-_ ]?AUC|AUC[-_ ]?PR|AUPRC|AUROC|AUC(?:[-_ ]?ROC)?|c[- ]?statistic|c[- ]?index|Brier(?:\s+score)?)"
    rf"{_OPT_P}\s*(?:of|was|were|is|=|:|,)?\s*(?P<v>[01]\.\d+)"
    r"(?:\s*,?\s*(?:[\(\[]\s*(?:(?:9[059]\s*%\s*)?(?:CI|confidence\s+interval)[:,=\s]*)?|"
    r"9[059]\s*%\s*(?:CI|confidence\s+interval)[:,=\s]*)"
    r"(?P<lo>[01]\.\d+)\s*(?:\u2013|\u2014|-|to|,)\s*(?P<hi>[01]\.\d+)\s*[\)\]]?)?",
    re.I,
)
_PROPORTION_SCALES = {
    "absolute_risk", "incidence_proportion", "prevalence", "probability", "proportion", "rate", "rd",
    "risk", "risk_difference", "absolute_risk_difference",
}
_COUNT_COLUMNS = {"cases", "missing", "observations", "participants", "patients", "records", "stays",
                  "人数", "例数", "样本量", "事件数", "缺失数", "排除数"}
_ARTIFACT_IDS = {"analysis_id", "concept_id", "definition_id", "estimate_id", "figure_id", "model_id",
                 "table_id", "term_id", "variant_id"}
_PERSON_ROWS = re.compile(r"\b(?:patient|person|subject|individual|record)[ _-]level\b|个体数据|逐例数据", re.I)
_PERSON_FIELDS = re.compile(
    r"^(?:id|mrn|dob|patient_sn|inp_no|charttime|intime|outtime|"
    r"(?:patient|subject|person|admission|encounter|record|row|stay)_(?:name|identifier|number|index|key))$",
)
_PERSON_TEXT = re.compile(
    r"(?:\b(?:patient|subject|person|icu_?stay|stay|hadm|admission|encounter)[ _-]?"
    r"(?:unitstay|healthsystemstay)?[ _-]?(?:id|identifier)|\bmrn|患者(?:编号|姓名|ID)|病历号|住院号)"
    r"[\s_*：:=#\x60]*\s*(?:[a-z]+[-_])?[0-9]+|"
    r"(?:\b(?:patient|subject|person)[ _-]?(?:id|identifier)|患者(?:编号|姓名|ID)|病历号|住院号)"
    r"[\s_*\x60]*[:：=#]\s*[\w-]",
    re.I,
)
_RECORD_TEXT = re.compile(
    r"\b(?:patient|subject|participant)\s+#?[0-9]+\s+(?:had|was|received|measured|showed)\b"
    r"|(?:患者|受试者)\s*#?[0-9]+\s*(?:的|接受|测得)",
    re.I,
)

_Scale = Literal["count", "percent", "proportion", "p_value", "statistic", "unknown"]


FindingClass = Literal["integrity", "editorial"]
_EDITORIAL = frozenset("reader_display_label_issue manuscript_section_incomplete reporting_checklist_item_open reporting_checklist_item_unavailable figure_svg_layout_issue".split())


class _Finding(TypedDict):
    severity: Literal["error", "warning"]
    code: str
    message: str
    fix_hint: str
    location: str
    finding_class: FindingClass


class _Number(NamedTuple):
    value: Decimal
    scale: _Scale
    location: str


class _NoParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _finding(code: str, message: str, fix_hint: str, location: str, *, severity: Literal["error", "warning"] = "error", finding_class: FindingClass | None = None) -> _Finding:
    cls: FindingClass = finding_class or ("editorial" if code in _EDITORIAL else "integrity")
    return {"severity": severity, "code": code, "message": message, "fix_hint": fix_hint, "location": location, "finding_class": cls}


def _feedback(issues: Iterable[_Finding]) -> ToolResult:
    findings = list(islice(issues, _MAX_FINDINGS + 1))
    return ToolResult(
        status="ok",
        summary="Advisory check found items for review." if findings else "Advisory check found no issues.",
        data={"findings": findings[:_MAX_FINDINGS], "more_findings": len(findings) > _MAX_FINDINGS},
    )


def _read(workspace: Path, relative: str, limit: int = _MAX_TEXT_BYTES) -> bytes:
    path = workspace / relative
    with SecureDirectory(path.parent) as directory:
        fd = directory.open(path.name, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
                raise ValueError("Unsupported artifact")
            data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Oversized artifact")
    return data


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate JSON fields")
    return fields


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("Nonfinite JSON numeric value")
    return value


def _read_results(ctx: ToolContext) -> ResultsDocument:
    data = json.loads(_read(ctx.workspace, _RESULTS), object_pairs_hook=_unique_fields,
                      parse_float=_finite_float, parse_constant=_finite_float)
    return ResultsDocument.model_validate(data, strict=True, context={"min_cell": ctx.config.min_cell})


def _results_unreadable() -> _Finding:
    return _finding("results_unreadable", "The typed results document could not be read.",
                    "Write a readable ResultsDocument to the expected location and rerun this check.", _RESULTS)


def _recorded_absence(ctx: ToolContext) -> dict[str, AbsenceSemantics]:
    receipt = json.loads(_read(ctx.workspace, RECEIPT_FILE), object_pairs_hook=_unique_fields)
    semantics: dict[str, AbsenceSemantics] = {}
    for call in receipt.get("tools_called", ()):
        if call.get("tool") != "pe_data_build_table" or call.get("guard_status") not in ("passed", "redacted"):
            continue
        for key, kind in call.get("absence_semantics", {}).items():
            if kind in get_args(AbsenceSemantics):
                # Several builds can cover the same column. Preserve the stricter reading on disagreement.
                semantics[key] = kind if semantics.get(key, kind) == kind else "missing_is_unknown"
    return semantics


def _discloses_absence(methods: str, key: str, ctx: ToolContext, concept: str) -> bool:
    names = (key, concept, "ventilation") if concept == "vent_ind" else (key, concept)
    aliases = "|".join(map(re.escape, (*names, *CONCEPT_DICTIONARY.get(concept, ())[:2])))
    return any(re.search(pattern.format(concept=rf"(?:{aliases})", window=r"[^.!?。！？]+?\bwindow"),
                         methods, re.IGNORECASE) for pattern in read_rule("event_absence_disclosures", skills_dir=ctx.skills_dir))


def _no_manuscript(ctx: ToolContext, pdf: bool) -> bool:
    from .registry import _manuscript_state

    return _manuscript_state(ctx, pdf) == "no_manuscript"


def _absence_issues(document: ResultsDocument, ctx: ToolContext, manuscript: str | None) -> Iterator[_Finding]:
    try:
        semantics = _recorded_absence(ctx)
        concepts = {}
        for build in read_builder_definitions(ctx) if semantics else ():
            for entry in build.get("definitions", ()):
                if isinstance(w := entry.get("window"), dict) and "concept_key" in w:
                    concepts[entry["key"]] = w["concept_key"]
    except FileNotFoundError:
        return
    except (AttributeError, OSError, TypeError, ValueError, RecursionError):
        yield _finding("absence_receipt_unreadable", "The table absence receipt could not be read.",
                       "Review the table-build receipt and rerun this check.", RECEIPT_FILE, severity="warning")
        return
    if not semantics:
        return

    coding: dict[str, bool] = {}
    aliases = semantics.keys() | set(concepts.values())
    for definition in document.definitions:
        key = definition.variant if definition.variant in aliases else definition.key
        if definition.absence_coded_negative is not None:
            coding[key] = definition.absence_coded_negative or coding.get(key, False)
    present = manuscript is not None
    manuscript = _MARKDOWN_SYNTAX.sub(_space_markup, _text(manuscript or ""))
    methods = _existing_scientific_sections(manuscript, accept_aliases=True).get("methods", "")
    methods = " ".join(methods.replace("`", "").replace("**", "").split())

    for key, kind in semantics.items():
        coded = coding.get(key, coding.get(concept := concepts.get(key, key)))
        if coded is False or kind == "explicit_negative":
            continue
        if kind == "missing_is_unknown" and (coded is True or _discloses_absence(methods, key, ctx, concept)):
            yield _finding("unknown_absence_coded_negative", "An unknown absence was coded as negative.",
                           f"Keep missing {key} values unknown in the analysis.", _MANUSCRIPT, severity="warning")
        elif (kind == "positive_only_event" and coded is True and present and not _discloses_absence(methods, key, ctx, concept)):
            yield _finding("event_absence_disclosure_missing", "Negative coding of a positive-only event needs disclosure.",
                           f"State in Methods that stays without a recorded {key} event in the window were classified as negative.",
                           _MANUSCRIPT, severity="warning")


def _definition_issues(document: ResultsDocument, ctx: ToolContext, manuscript: str | None) -> Iterator[_Finding]:
    yield from _absence_issues(document, ctx, manuscript)
    if not document.definitions:
        yield _finding("definition_disclosure_missing", "No study definitions were disclosed.",
                       "Record the definitions used by the analysis.", f"{_RESULTS}#/definitions")
        return
    profiles = {profile.profile_id for profile in list_aki_profiles(document.database)}
    for index, definition in enumerate(document.definitions):
        location = f"{_RESULTS}#/definitions/{index}"
        key, variant = definition.key, definition.variant
        custom = key.startswith("custom:") and bool(key.removeprefix("custom:").strip())
        mapped_key = COMPOSITE_CONCEPT_OUTPUT_SOURCES.get(key, key)
        base = resources.registered_definition(key) or resources.registered_definition(mapped_key)
        if base is None and key not in profiles and not custom:
            yield _finding("unregistered_definition", "The definition key is unknown.",
                           "Use an exact registry key or disclose a custom definition.", f"{location}/key")
        if variant is not None:
            mapped_variant = COMPOSITE_CONCEPT_OUTPUT_SOURCES.get(variant, variant)
            alternate = resources.registered_definition(variant) or resources.registered_definition(mapped_variant)
            same_family = base is not None and alternate is not None and (
                (alternate.family or alternate.name) == (base.family or base.name)
            )
            profile_base = COMPOSITE_CONCEPT_OUTPUT_SOURCES["aki_reference_profile"]
            profile_variant = variant in profiles and (key in profiles or mapped_key == profile_base)
            if not same_family and not profile_variant:
                yield _finding("unregistered_variant", "The variant is unknown for the selected definition.",
                               "Select an exact variant from the definition's registry family.", f"{location}/variant")
        variant_disclosure = base is not None and (base.requires_explicit_opt_in or base.canonical_definition is False)
        if (custom or variant is not None or mapped_key != key or key in profiles
                or variant_disclosure) and not (definition.note or "").strip():
            yield _finding("definition_disclosure_missing", "The definition needs an analysis-specific disclosure.",
                           "Describe the selected definition, criteria and applicable windows.", f"{location}/note")


def _flow_issues(document: ResultsDocument, _ctx: ToolContext) -> Iterator[_Finding]:
    if not document.cohort_flow:
        yield _finding("flow_missing", "No cohort flow is available.",
                       "Record the initial cohort and each exclusion step.", f"{_RESULTS}#/cohort_flow")
        return
    previous: int | None = None
    for index, step in enumerate(document.cohort_flow):
        location = f"{_RESULTS}#/cohort_flow/{index}"
        if step.n is None or step.n < 0 or (index and step.excluded is None) or (step.excluded is not None and step.excluded < 0):
            yield _finding("flow_count_unavailable", "A cohort flow count is absent or invalid.",
                           "Record the remaining and applicable excluded counts.", location)
        elif previous is not None and step.n is not None and step.excluded is not None and step.n != previous - step.excluded:
            yield _finding("flow_arithmetic_mismatch", "The remaining cohort disagrees with the preceding step.",
                           "Reconcile the remaining and excluded counts against the preceding cohort.", location)
        previous = step.n if step.n is not None and step.n >= 0 else None
    if not any(estimate.supported for estimate in document.estimates):
        yield _finding("analysis_n_unavailable", "No supported estimate supplies an analysis denominator.",
                       "Record the analysis denominator with a supported estimate.", f"{_RESULTS}#/estimates")
    for index, estimate in enumerate(document.estimates):
        if not estimate.supported:
            continue
        location = f"{_RESULTS}#/estimates/{index}/n"
        if estimate.n is None or estimate.n < 0 or previous is None:
            yield _finding("analysis_n_unavailable", "The final flow count or analysis denominator is unavailable.",
                           "Record the analysis denominator and final cohort count.", location)
        elif estimate.n != previous:
            yield _finding("analysis_n_mismatch", "The analysis denominator disagrees with the final cohort.",
                           "Reconcile the model's analysis denominator with the last cohort flow step.", location)


def _text(text: str) -> str:
    return normalize("NFKC", text).replace("−", "-")


def _scale(name: str) -> _Scale:
    key = count_name_key(re.sub(r"(?<=[a-z])(?=[A-Z])", "_", name))
    if (is_subject_count_name(key) or key in _COUNT_COLUMNS or name.strip() in _COUNT_COLUMNS
            or key.startswith(("number_of_", "no_of_"))):
        return "count"
    if key in {"p", "p_value", "pvalue"} or name.strip() in {"P值", "p值"}:
        return "p_value"
    if "%" in _text(name) or {"pct", "percent", "percentage"} & set(key.split("_")) or "百分比" in name:
        return "percent"
    if key in _PROPORTION_SCALES or name.strip() in {"比例", "发生率", "风险差"}:
        return "proportion"
    return "unknown"


def _decimal(text: str) -> Decimal | None:
    try:
        value = Decimal(text.replace(",", ""))
        return value if value.is_finite() and abs(value.adjusted()) <= 1000 else None
    except DecimalException:
        return None


def _zh_decimal(text: str) -> Decimal | None:
    if len(text) > 32:
        return None
    sign = "-" if text.startswith("负") else ""
    integer, _, fraction = text.removeprefix("负").partition("点")
    digits = section = total = 0
    for char in integer:
        if char in _ZH_DIGITS:
            digits = digits * 10 + _ZH_DIGITS[char]
        elif char == "万":
            total += (section + digits) * 10_000
            section = digits = 0
        else:
            section += (digits or 1) * _ZH_UNITS[char]
            digits = 0
    fractional = "".join(str(_ZH_DIGITS[char]) for char in fraction)
    return Decimal(f"{sign}{total + section + digits}.{fractional}")


def _table_cells(document: ResultsDocument, *, evidence: bool = False) -> Iterator[tuple[object, _Scale, str]]:
    for index, table in enumerate(document.tables):
        if evidence and (_PERSON_ROWS.search(_text(table.title)) or any(map(_identifier_field, table.columns))):
            continue
        for row_index, row in enumerate(table.rows):
            if evidence and len(row) != len(table.columns):
                continue
            row_scale = _scale(row[0]) if row and isinstance(row[0], str) else "unknown"
            for column_index, cell in enumerate(row):
                scale = _scale(table.columns[column_index]) if column_index < len(table.columns) else "unknown"
                yield (cell, row_scale if scale == "unknown" else scale,
                       f"{_RESULTS}#/tables/{index}/rows/{row_index}/{column_index}")


def _cell_numbers(cell: object, scale: _Scale, location: str) -> Iterator[_Number]:
    if isinstance(cell, (list, dict)):
        items = cell.items() if isinstance(cell, dict) else enumerate(cell)
        for index, (key, child) in enumerate(items):
            child_scale = _scale(key) if isinstance(key, str) else "unknown"
            # Use positions even for objects. Arbitrary keys can contain identifiers.
            yield from _cell_numbers(child, scale if child_scale == "unknown" else child_scale,
                                     f"{location}/{index}")
    elif type(cell) in (float, int):
        value = _decimal(str(cell))
        if value is not None:
            yield _Number(value, scale, location)
    elif isinstance(cell, str):
        text = _text(cell).strip()
        if text.startswith("<") and scale == "count":
            return  # Inequality or suppression marker, without a disclosed exact count.
        for match in _NUMBER.finditer(text):
            if scale == "unknown" and match.span() != (0, len(text)):
                continue
            value = _decimal(match["number"])
            if value is not None:
                unit = "percent" if match["percent"] or match["cn_percent"] else scale
                yield _Number(value, unit, location)


def _result_numbers(document: ResultsDocument, *, evidence: bool = False) -> Iterator[_Number]:
    for index, step in enumerate(document.cohort_flow):
        for field in ("n", "excluded"):
            yield from _cell_numbers(getattr(step, field), "count", f"{_RESULTS}#/cohort_flow/{index}/{field}")
    for index, estimate in enumerate(document.estimates):
        if evidence and not estimate.supported:
            continue
        for field in ("n", "events"):
            yield from _cell_numbers(getattr(estimate, field), "count", f"{_RESULTS}#/estimates/{index}/{field}")
        if estimate.supported:
            scale = _scale(estimate.measure)
            for field in ("estimate", "ci_low", "ci_high", "p_value"):
                unit = "p_value" if field == "p_value" else "statistic" if scale == "unknown" else scale
                yield from _cell_numbers(getattr(estimate, field), unit, f"{_RESULTS}#/estimates/{index}/{field}")
    for cell, scale, location in _table_cells(document, evidence=evidence):
        if not evidence or next(_cell_privacy(cell, location), None) is None:
            yield from _cell_numbers(cell, scale, location)


def _resolve_db(token: str) -> str:
    for cand in (token, re.sub(_DB_VER, "", token)):
        try:
            return normalize_database_key(cand.strip())
        except KeyError:
            k = re.sub(r"[^a-z0-9]+", "_", cand.lower()).strip("_")
            if k in _DB_ALIAS:
                return _DB_ALIAS[k]
    return k


def _small_cell_issues(document: ResultsDocument, ctx: ToolContext) -> Iterator[_Finding]:
    cdb = ctx.source.get("database")
    raw = (document.database, cdb) if isinstance(cdb, str) else (document.database,)
    srcs = [_resolve_db(p) for s in raw for p in re.split(r"(?i:[,;+/&]+|\band\b)", s) if p.strip()]
    if not document.database.strip() or strictest_profile(tuple(map(source_disclosure, srcs))) is None:
        yield _finding("disclosure_profile_undeclared", "Undeclared profile.", "Declare source.", f"{_RESULTS}#/database")
    threshold = max(ctx.config.min_cell, document.min_cell)
    for value, scale, location in _result_numbers(document):
        if scale == "count" and 0 <= value < threshold and value == value.to_integral_value():
            yield _finding("small_cell_statistics", "The results disclose a count below the privacy threshold.",
                           "Suppress the count and any statistics that would disclose it.", location)


def _pdf_text(content: bytes) -> str:
    process = subprocess.run(  # noqa: S603
        ["/usr/bin/pdftotext", "-enc", "UTF-8", "-layout", "-", "-"],
        input=content, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=15, check=True,
    )
    if not process.stdout.strip() or len(process.stdout) > _MAX_TEXT_BYTES:
        raise ValueError("Unavailable PDF text")
    return process.stdout.decode("utf-8")


def _manuscript_sources(ctx: ToolContext, *, bibliography: bool = False) -> Iterator[tuple[str, str | None]]:
    found = False
    paths = (_MANUSCRIPT, _PDF, _BIB) if bibliography else (_MANUSCRIPT, _PDF)
    for path in paths:
        try:
            content = _read(ctx.workspace, path, _MAX_PDF_BYTES if path == _PDF else _MAX_TEXT_BYTES)
        except FileNotFoundError:
            continue
        except (OSError, ValueError):
            yield path, None
        else:
            try:
                text = _pdf_text(content) if path == _PDF else content.decode("utf-8")
                yield path, text if text.strip() else None
            except (OSError, ValueError, subprocess.SubprocessError):
                yield path, None
        found |= path != _BIB
    if not found:
        yield "manuscript/", None


def _manuscript_unavailable(path: str) -> _Finding:
    if path == "manuscript/":
        return _finding("manuscript_missing", "No manuscript was available for review.",
                        "Write the manuscript in the expected workspace location.", path)
    return _finding("manuscript_unreadable", "The manuscript artifact could not be read.",
                    "Provide a regular UTF-8 text file or a PDF with a text layer.", path)


def _space_markup(match: re.Match[str]) -> str:
    return "".join("\n" if char == "\n" else " " for char in match[0])


def _matches(observed: Decimal, expected: Decimal) -> bool:
    if observed == expected:
        return True
    try:
        quantum = Decimal((0, (1,), observed.as_tuple().exponent))
        return observed in (
            expected.quantize(quantum, rounding=ROUND_HALF_EVEN),
            expected.quantize(quantum, rounding=ROUND_HALF_UP),
        )
    except DecimalException:
        return False


def _bound(observed: Decimal, scale: _Scale, op: str | None, decline: bool,
           sources: list[_Number], ctx: ToolContext) -> bool:
    for expected, source_scale, _location in sources:
        if scale == "count" and source_scale not in {"count", "unknown"}:
            continue
        if scale == "p_value" and source_scale != "p_value":
            continue
        if scale == "percent":
            if source_scale not in {"proportion", "percent"}:
                continue
            expected = expected.scaleb(2) if source_scale == "proportion" else expected
        elif source_scale == "percent":
            expected = expected.scaleb(-2)
        if decline and source_scale in {"proportion", "percent"}:
            if expected >= 0:
                continue
            expected = -expected
        if op in {"<", "≤", ">", "≥"}:
            if (op in {"<", "≤"} and expected < observed or op in {">", "≥"} and expected > observed
                    or op in {"≤", "≥"} and observed == expected):
                return True
            continue
        if _matches(observed, expected):
            return True
        if (source_scale == "count" and expected >= max(ctx.config.min_cell, _MIN_CELL)
                and ctx.config.round_to > 0 and observed == observed.to_integral_value()):
            increment = ctx.config.round_to
            quotient, remainder = divmod(int(expected), increment)
            if observed == increment * (quotient + (2 * remainder >= increment)):
                return True
    return False


def _src_kind(doc: ResultsDocument, n: _Number):
    if n.scale in ("count", "percent", "proportion"):
        return _QK.COUNT if n.scale == "count" else _QK.PROPORTION
    if n.scale == "p_value" or "#/" not in n.location:
        return None
    p = n.location.split("#/", 1)[1].split("/")
    if p[0] == "estimates" and len(p) >= 2:
        e = doc.estimates[int(p[1])]
        return _nci.source_field_quantity_kind(f"{e.label}.{e.measure}")
    if p[0] == "tables" and len(p) >= 5:
        t, ri, ci = doc.tables[int(p[1])], int(p[3]), int(p[4])
        col = t.columns[ci] if ci < len(t.columns) else ""
        lbl = t.rows[ri][0] if ci > 0 and t.rows[ri] else ""
        return _nci.source_field_quantity_kind(f"{lbl}.{col}")
    return None


def _kind_split(typed, pk):
    ok, bad = [], []
    for n, k in typed:
        non_int = pk is _QK.COUNT and n.value != n.value.to_integral_value()
        (bad if pk is not None and (non_int or (k is not None and k is not pk)) else ok).append(n)
    return ok, bad


def _mrole(name: str) -> str:
    if re.search(_VITAL_C, name) and not re.search(r"(?i)ratio|risk|odds|hazard", name):
        return ""
    s = re.sub(r"\([^)]*\)|(?i:\b(?:(?:un)?adjusted|crude|absolute)\b)", " ", name)
    k = re.sub(r"[^a-z]+", "_", s.lower()).strip("_")
    return _ROLE_MAP.get(k, k if k in {"or", "hr", "rr", "irr", "shr", "rd"} else "")


def _mfam(name: str) -> str:
    k = name.lower()
    if re.search(r"auprc|pr[-_ ]?auc|auc[-_ ]?pr", k):
        return "auprc"
    if re.search(r"auroc|auc|c[-_ ]?(?:stat|ind)", k):
        return "auroc"
    return "brier" if "brier" in k else ""


def _role_has(v: Decimal, pct: bool, r: str, dec: bool, pairs) -> bool:
    for x, s in pairs:
        if pct and s not in {"proportion", "percent"}:
            continue
        sh = 2 if pct and s == "proportion" else (-2 if not pct and s == "percent" else 0)
        exp = x.scaleb(sh) if sh else x
        if _matches(v, -exp if r == "rd" and dec and exp < 0 else exp):
            return True
    return False


def _is_vital(line: str, m: re.Match[str], v: Decimal, vitals) -> bool:
    if m[1] not in {"HR", "RR"}:
        return False
    a = line[m.end() : m.end() + 32]
    if re.match(_STAT_A, a):
        return False
    return bool(re.match(_VITAL_U, a)) or any(_matches(v, x) for x in vitals)


def _line_claims(line: str, path: str, ln: int, roles, fams, pairs):
    out, cov = [], {m.start() for m in re.finditer(_CI_LVL, line)}

    def _emit(code: str, msg: str, col: int) -> None:
        loc = f"{path}#line={ln},column={col + 1}"
        out.append(_finding(code, msg, "Verify against results.", loc))

    for m in _PAIR_RE.finditer(line):
        if _DELTA_CUE.search(line[max(0, m.start() - 28) : m.start()]):
            continue
        fam, val = _mfam(m.group("m")), _decimal(m.group("v"))
        lo, hi = _decimal(m.group("lo") or ""), _decimal(m.group("hi") or "")
        if not fam or val is None:
            continue
        hit = [r for r in fams.get(fam, ()) if _matches(val, r[0])]
        if not hit:
            cov.update(m.start(g) for g in ("v", "lo", "hi") if m.group(g))
            _emit("metric_claim_mismatch", "Metric claim mismatch.", m.start("v"))
        elif lo is not None and hi is not None and not any(
            None not in r[1:] and _matches(lo, r[1]) and _matches(hi, r[2]) for r in hit
        ):
            cov.update((m.start("lo"), m.start("hi")))
            _emit("ci_claim_mismatch", "CI claim mismatch.", m.start("lo"))
    for m in _ROLE_RE.finditer(line):
        pos, r, v = m.start(2), _mrole(m.group(1)), _decimal(m.group(2))
        if (
            pos in cov
            or not r
            or v is None
            or _DELTA_CUE.search(line[max(0, m.start() - 28) : m.start()])
            or _is_vital(line, m, v, roles.get("_v", ()))
        ):
            continue
        pct = bool(m.group(3))
        dec = bool(_DECLINE_CONTEXT.search(line[max(0, m.start() - 32) : m.start()]))
        if not _role_has(v, pct, r, dec, roles.get(r, ())) and _role_has(v, pct, r, dec, pairs):
            cov.add(pos)
            _emit("number_role_mismatch", "Number role mismatch.", pos)
    return out, cov


def _idx_tbl(doc: ResultsDocument, n: _Number, roles, fams) -> None:
    if "#/tables/" in n.location and len(s := n.location.split("/")) >= 7:
        t, ri, ci = doc.tables[int(s[3])], int(s[5]), int(s[6])
        col, row = t.columns[ci], t.rows[ri]
        lbl = row[0] if ci and isinstance(row[0], str) else ""
        aux = n.scale in {"p_value", "count"} or re.search(_AUX_COL, col)
        if r := _mrole(col) or ("" if aux else _mrole(lbl)):
            roles.setdefault(r, []).append((n.value, n.scale))
        if f := _mfam(col) or ("" if aux else _mfam(lbl)):
            lo = hi = None
            if len(s) == 7 and ci + 2 < len(row) and "low" in t.columns[ci + 1].lower():
                lo, hi = _decimal(str(row[ci + 1])), _decimal(str(row[ci + 2]))
            fams.setdefault(f, []).append((n.value, lo, hi))
        elif not r and not aux and re.search(_VITAL_C, f"{lbl} {col}"):
            roles.setdefault("_v", []).append(n.value)


def _numeric_issues(document: ResultsDocument, ctx: ToolContext) -> Iterator[_Finding]:
    threshold = max(ctx.config.min_cell, document.min_cell)
    typed, roles, fams = [], {}, {}
    for n in _result_numbers(document, evidence=True):
        if n.scale == "count" and n.value < threshold:
            continue
        k = _src_kind(document, n)
        if n.scale == "unknown" and k is _QK.PROPORTION and 0 <= n.value <= 1:
            n = _Number(n.value, "proportion", n.location)
        typed.append((n, k))
        _idx_tbl(document, n, roles, fams)
    for e in document.estimates:
        if e.supported and e.estimate is not None:
            v = Decimal(str(e.estimate))
            if r := _mrole(e.measure):
                roles.setdefault(r, []).append((v, _scale(e.measure)))
            if f := _mfam(e.measure):
                lo = None if e.ci_low is None else Decimal(str(e.ci_low))
                hi = None if e.ci_high is None else Decimal(str(e.ci_high))
                fams.setdefault(f, []).append((v, lo, hi))
    pairs = [(n.value, n.scale) for n, _ in typed]
    for path, content in _manuscript_sources(ctx):
        if content is None:
            yield _manuscript_unavailable(path)
            continue
        text = _text(content).replace("&lt;", "<").replace("&gt;", ">")
        if path == _MANUSCRIPT:
            text = _MARKDOWN_SYNTAX.sub(_space_markup, text)
        for line_number, line in enumerate(text.splitlines(), start=1):
            claims, covered = _line_claims(line, path, line_number, roles, fams, pairs)
            yield from claims
            for match in sorted((*_NUMBER.finditer(line), *_ZH_NUMBER.finditer(line)), key=lambda item: item.start()):
                st, en = match.span()
                if st in covered:
                    continue
                chinese = match.re is _ZH_NUMBER
                value = _zh_decimal(match["ratio"] or match["quantity"]) if chinese else _decimal(match["number"])
                before = line[max(0, st - 32):st]
                after = line[en:en + 24]
                p_context = _P_CONTEXT.search(before)
                scale: _Scale = "unknown"
                if match["percent"] or (not chinese and match["cn_percent"]):
                    scale = "percent"
                elif p_context:
                    scale = "p_value"
                elif _COUNT_CONTEXT.search(before) or _COUNT_UNIT.match(after):
                    scale = "count"
                if (value == threshold and _SUPPRESSION_CONTEXT.search(before)
                        and (not after.strip() or after.lstrip().startswith("|"))):
                    continue
                op, decline = p_context[1] if p_context else None, bool(_DECLINE_CONTEXT.search(before))
                pk = _nci.prose_quantity_kind(line, start=st, end=en)
                if pk is None and scale in ("count", "percent") and not decline:
                    pk = _QK.COUNT if scale == "count" else _QK.PROPORTION
                ok_s, bad_s = _kind_split(typed, pk)
                if value is None or not _bound(value, scale, op, decline, ok_s, ctx):
                    bad_ok = [n for n in bad_s if not (decline and n.scale == "count")]
                    km = value is not None and pk is not None and (
                        _bound(value, "unknown", op, decline, bad_ok, ctx) or any(_matches(value, n.value) for n in bad_ok)
                    )
                    code = "quantity_kind_mismatch" if km else "number_unbound"
                    msg = "Quantity kind mismatch." if km else "No compatible recorded result."
                    loc = f"{path}#line={line_number},column={st + 1}"
                    yield _finding(code, msg, "Verify value, unit and precision.", loc)


def _identifier_field(field: str) -> bool:
    field = count_name_key(_text(field))
    return bool(field not in _ARTIFACT_IDS and (is_identifier_column(field) or _PERSON_FIELDS.fullmatch(field)))


def _cell_privacy(cell: object, location: str) -> Iterator[_Finding]:
    if isinstance(cell, dict):
        for index, (key, child) in enumerate(cell.items()):
            if _identifier_field(key):
                yield _privacy_finding("identifier_in_results", f"{location}/{index}")
            yield from _cell_privacy(child, f"{location}/{index}")
    elif isinstance(cell, list):
        if any(isinstance(item, (dict, list)) for item in cell) or len(cell) >= _MIN_CELL:
            yield _privacy_finding("row_values_in_results", location)
        for index, child in enumerate(cell):
            yield from _cell_privacy(child, f"{location}/{index}")
    elif isinstance(cell, str) and _PERSON_TEXT.search(_text(cell)):
        yield _privacy_finding("identifier_in_results", location)


def _privacy_finding(code: str, location: str) -> _Finding:
    return _finding(code, "A deliverable contains a possible identifier or record-level disclosure.",
                    "Remove any identifiers and replace individual records with aggregate results.", location)


def _privacy_issues(document: ResultsDocument, _ctx: ToolContext) -> Iterator[_Finding]:
    for index, table in enumerate(document.tables):
        location = f"{_RESULTS}#/tables/{index}"
        if _PERSON_ROWS.search(_text(table.title)) and table.rows:
            yield _privacy_finding("row_values_in_results", f"{location}/title")
        for column, label in enumerate(table.columns):
            if _identifier_field(label):
                yield _privacy_finding("identifier_in_results", f"{location}/columns/{column}")
        for row, cells in enumerate(table.rows):
            if len(cells) != len(table.columns):
                yield _privacy_finding("row_values_in_results", f"{location}/rows/{row}")
    for cell, _scale_name, location in _table_cells(document):
        yield from _cell_privacy(cell, location)
    # Other typed fields may carry free text. Their schema names are safe to show.
    metadata = document.model_dump(exclude={"tables"})
    for field, value in metadata.items():
        yield from _metadata_privacy(value, f"{_RESULTS}#/{field}")
    for index, table in enumerate(document.tables):
        yield from _metadata_privacy([table.id, table.title], f"{_RESULTS}#/tables/{index}")


def _metadata_privacy(value: object, location: str) -> Iterator[_Finding]:
    if isinstance(value, dict):
        for name, item in value.items():
            yield from _metadata_privacy(item, f"{location}/{name}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _metadata_privacy(item, f"{location}/{index}")
    elif isinstance(value, str):
        text = _text(value)
        if _PERSON_TEXT.search(text):
            yield _privacy_finding("identifier_in_results", location)
        elif _RECORD_TEXT.search(text):
            yield _privacy_finding("row_values_in_results", location)


def _manuscript_privacy(ctx: ToolContext) -> Iterator[_Finding]:
    for path, content in _manuscript_sources(ctx, bibliography=True):
        if content is None:
            yield _manuscript_unavailable(path)
            continue
        for index, line in enumerate(_text(content).splitlines(), start=1):
            location = f"{path}#line={index}"
            if _PERSON_TEXT.search(line) or ("|" in line and any(map(_identifier_field, line.split("|")))):
                yield _privacy_finding("identifier_in_manuscript", location)
            elif _RECORD_TEXT.search(line):
                yield _privacy_finding("row_values_in_manuscript", location)


_Audit = Callable[[ResultsDocument, ToolContext], Iterator[_Finding]]


def _definition_snapshot(ctx: ToolContext) -> tuple[str | None, bool]:
    try:
        text = _read(ctx.workspace, _MANUSCRIPT).decode("utf-8")
        if not text.strip():
            raise ValueError("Empty manuscript")
        return text, False
    except FileNotFoundError:
        return None, False
    except (OSError, ValueError):
        return "", True


def _run(audit: _Audit, _params: BaseModel, ctx: ToolContext) -> ToolResult:
    definitions = audit is _definition_issues
    text, unreadable = _definition_snapshot(ctx) if definitions else (None, False)
    try:
        document = _read_results(ctx)
    except (OSError, ValueError, RecursionError):
        document = None
    def feedback() -> ToolResult:
        issues = [_results_unreadable()] if document is None else list(
            _definition_issues(document, ctx, text) if definitions else audit(document, ctx)
        )
        if unreadable:
            issues.insert(0, _manuscript_unavailable(_MANUSCRIPT))
        return _feedback(issues)

    result = feedback()
    if definitions and text is None:
        text, unreadable = _definition_snapshot(ctx)
        if text is None:
            result.data["not_applicable"] = "no_manuscript"
        else:
            result = feedback()
    return result


def _run_privacy(_params: BaseModel, ctx: ToolContext) -> ToolResult:
    def issues(absent: bool) -> Iterator[_Finding]:
        try:
            document = _read_results(ctx)
        except (OSError, ValueError, RecursionError):
            yield _results_unreadable()
        else:
            yield from _privacy_issues(document, ctx)
        yield from (item for item in _manuscript_privacy(ctx) if not absent or item["code"] != "manuscript_missing")

    absent = _no_manuscript(ctx, True)
    result = _feedback(issues(absent))
    if absent and _no_manuscript(ctx, True):
        result.data["not_applicable"] = "no_manuscript"
    elif absent:
        return _feedback(issues(False))
    return result


TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec("pe_validators_definitions", "validators", "Check definition keys, variants and disclosures.",
             _NoParams, partial(_run, _definition_issues)),
    ToolSpec("pe_validators_flow", "validators", "Check cohort exclusions and analysis denominators.",
             _NoParams, partial(_run, _flow_issues)),
    ToolSpec("pe_validators_small_cells", "validators", "Find disclosed small counts in typed results and tables.",
             _NoParams, partial(_run, _small_cell_issues)),
    ToolSpec("pe_numeric_audit_manuscript", "numeric_audit", "Trace manuscript numbers to typed results.",
             _NoParams, partial(_run, _numeric_issues)),
    ToolSpec("pe_validators_privacy", "validators", "Check results and manuscript text for record-level disclosure.",
             _NoParams, _run_privacy),
)
