"""Single-owner LAYOUT vs DATA classification for publication-figure visual QA.

Every visual-QA / figure-export finding code emitted by ``gates/visual_qa.py``,
``figures/publication.py``, ``figures/skill.py``, or model-based figure QA is
classified here as either:

* ``"layout"`` — purely presentation / spacing / readability defects (text
  overlap, spacing, panel label close to title, text clipped/outside canvas,
  legend overlap, font size below readability minimum, publication canvas size).
  After bounded automatic redraws fail, a layout-only failure does NOT set
  ``analysis_validated=False`` or fail-close the run; it keeps
  ``manuscript_ready=False`` and ``publication_ready=False`` and surfaces under
  the existing ``draft_with_open_items`` / "researcher to complete" contract.
* ``"data"`` — anything about content correctness, missing/blank marks,
  corrupt/unreadable/missing files, numeric or source mismatches, wrong axis or
  unit, missing panel evidence, or any unknown/unclassified code. Always blocks
  fail-closed.

This module is a pure leaf (stdlib only) so gates, figures, reporting, and
webserver projections can share one rule without import cycles.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
import re
from types import MappingProxyType
from typing import Any, Literal

VisualQAFindingClass = Literal["layout", "data"]
VisualQARedrawOutcome = Literal["passed", "layout_failed", "data_failed", "mixed_failed"]

VISUAL_QA_VALIDATORS: frozenset[str] = frozenset(
    {
        "publication_figure_export",
        "visual_qa",
        "vlm_visual_qa",
    }
)

# Closed allow-list of purely layout/readability figure QA codes.
LAYOUT_VISUAL_QA_CODES: frozenset[str] = frozenset(
    {
        "svg_text_overlap_spacing",
        "svg_panel_label_title_overlap",
        "svg_text_outside_canvas",
        "figure_canvas_too_small",
        "svg_legend_overlap",
        "figure_font_size_below_minimum",
    }
)

# Exhaustive registry of known DATA / integrity / export-completeness QA codes.
# Any code not listed in LAYOUT_VISUAL_QA_CODES also defaults to "data".
DATA_VISUAL_QA_CODES: frozenset[str] = frozenset(
    {
        "figure_missing_on_disk",
        "figure_file_too_small",
        "figure_unreadable_image",
        "figure_solid_colour_blank",
        "figure_missing_svg_companion",
        "svg_parse_error",
        "svg_numeric_consistency_mismatch",
        "figure_egress_denied",
        "vlm_visual_qa_error",
        "vlm_visual_qa_unparseable",
        "export_file_missing",
        "export_file_too_small",
        "svg_non_editable_text",
        "contract_missing_core_claim",
        "contract_missing_panels",
        "contract_duplicate_panel_roles",
        "contract_missing_panel_evidence",
        "contract_missing_svg_export",
        "skill_render_failed",
        "skill_robustness_render_failed",
        "figure_missing_data_marks",
        "figure_value_source_mismatch",
        "figure_axis_unit_error",
    }
)

assert LAYOUT_VISUAL_QA_CODES.isdisjoint(DATA_VISUAL_QA_CODES)

VISUAL_QA_CLASS_BY_CODE: Mapping[str, VisualQAFindingClass] = MappingProxyType(
    {
        **{code: "layout" for code in LAYOUT_VISUAL_QA_CODES},
        **{code: "data" for code in DATA_VISUAL_QA_CODES},
    }
)

# Bounded, single-line, digit-free researcher-facing instructions for each
# layout-class finding surfaced in "Items for the researcher to complete".
LAYOUT_OPEN_ITEM_INSTRUCTIONS: Mapping[str, str] = MappingProxyType(
    {
        "svg_text_overlap_spacing": (
            "Adjust figure text spacing in the editable SVG so panel labels, "
            "annotations, and axis labels do not overlap before submission."
        ),
        "svg_panel_label_title_overlap": (
            "Increase spacing between panel letters and panel titles in the "
            "editable SVG before final manuscript export."
        ),
        "svg_text_outside_canvas": (
            "Expand the figure margins or reposition clipped labels in the "
            "editable SVG so all text sits inside the canvas."
        ),
        "figure_canvas_too_small": (
            "Increase the publication figure canvas dimensions in the editable "
            "SVG so all panels remain readable at journal scale."
        ),
        "svg_legend_overlap": (
            "Reposition the figure legend in the editable SVG so it does not "
            "overlap plot annotations or axis text."
        ),
        "figure_font_size_below_minimum": (
            "Increase small annotation or tick label font sizes in the "
            "editable SVG to meet journal readability minimums."
        ),
    }
)

assert set(LAYOUT_OPEN_ITEM_INSTRUCTIONS) == set(LAYOUT_VISUAL_QA_CODES)
assert all(not re.search(r"\d", text) for text in LAYOUT_OPEN_ITEM_INSTRUCTIONS.values())

# Exact canonical legacy messages predating explicit detail["reason"] tags.
_LEGACY_LAYOUT_MESSAGE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "svg_text_overlap_spacing",
        re.compile(
            r"^svg figure '[^']+' has overlapping text elements; "
            r"multi-panel labels, annotations or axis text need more spacing\.?$",
            re.IGNORECASE,
        ),
    ),
    (
        "svg_panel_label_title_overlap",
        re.compile(
            r"^svg figure '[^']+' has a panel label close to a title; "
            r"check title spacing before final manuscript export\.?$",
            re.IGNORECASE,
        ),
    ),
    (
        "svg_text_outside_canvas",
        re.compile(
            r"^svg figure '[^']+' has text outside the canvas; "
            r"labels may be cropped or pushed into the export margin\.?$",
            re.IGNORECASE,
        ),
    ),
    (
        "figure_canvas_too_small",
        re.compile(
            r"^figure '[^']+' is unusually small for publication \(\d+x\d+\)\.?$",
            re.IGNORECASE,
        ),
    ),
)

_LEGACY_DATA_MESSAGE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("figure_missing_on_disk", re.compile(r"^registered figure missing on disk:", re.IGNORECASE)),
    ("figure_unreadable_image", re.compile(r"^could not open figure '[^']+':", re.IGNORECASE)),
    ("svg_parse_error", re.compile(r"^could not parse svg figure '[^']+'", re.IGNORECASE)),
    ("figure_solid_colour_blank", re.compile(r"appears to be solid-colour", re.IGNORECASE)),
    ("svg_numeric_consistency_mismatch", re.compile(r"numeric consistency before manuscript use", re.IGNORECASE)),
    ("export_file_missing", re.compile(r"^figure export missing:", re.IGNORECASE)),
    ("svg_non_editable_text", re.compile(r"does not contain editable <text> nodes", re.IGNORECASE)),
)

# Data-integrity signals that override any layout code claim in message text.
_DATA_INTEGRITY_MESSAGE_RE = re.compile(
    r"\b(?:blank|missing|absent|numeric|mismatch|disagree|wrong\s+axis|"
    r"wrong\s+unit|corrupt|truncat(?:ed|ion)|unreadable|unparsable|no\s+data[- ]backed|"
    r"empty\s+plot|could\s+not\s+(?:open|parse)|source\s+mismatch|"
    r"panel\s+evidence)\b",
    re.IGNORECASE,
)

_DATA_INTEGRITY_DETAIL_KEYS: frozenset[str] = frozenset(
    {
        "missing_expected_values",
        "value_mismatch",
        "source_mismatch",
        "missing_panel_evidence",
        "wrong_axis",
        "wrong_unit",
        "data_integrity_error",
    }
)


@dataclass(frozen=True, slots=True)
class VisualQAFindingClassification:
    """Typed classification verdict for one visual-QA finding."""

    code: str
    finding_class: VisualQAFindingClass
    reason: str

    @property
    def blocking(self) -> bool:
        return self.finding_class != "layout"


@dataclass(frozen=True, slots=True)
class VisualQASummary:
    """Aggregate visual-QA error summary across a set of findings."""

    outcome: VisualQARedrawOutcome
    layout_errors: tuple[Any, ...]
    data_errors: tuple[Any, ...]
    all_errors: tuple[Any, ...]

    @property
    def passed(self) -> bool:
        return self.outcome == "passed"

    @property
    def layout_only_failure(self) -> bool:
        return self.outcome == "layout_failed"


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def classify_visual_qa_code(code: str) -> VisualQAFindingClass:
    """Return ``'layout'`` only for explicitly classified layout codes; else ``'data'``."""

    normalized = str(code or "").strip()
    if normalized in LAYOUT_VISUAL_QA_CODES:
        return "layout"
    return "data"


def extract_visual_qa_code(finding: Any) -> str:
    """Extract the canonical reason/code from a ValidationFinding or serialized dict."""

    detail = _field(finding, "detail", None)
    if isinstance(detail, Mapping):
        for key in ("reason", "code"):
            raw = str(detail.get(key) or "").strip()
            if raw:
                return raw
    message = str(_field(finding, "message", "") or "").strip()
    if message:
        for code, pattern in _LEGACY_LAYOUT_MESSAGE_PATTERNS:
            if pattern.fullmatch(message) is not None:
                return code
        for code, pattern in _LEGACY_DATA_MESSAGE_PATTERNS:
            if pattern.search(message) is not None:
                return code
    return ""


def classify_visual_qa_finding(finding: Any) -> VisualQAFindingClassification:
    """Classify one visual-QA finding as ``layout`` or ``data`` (default blocking).

    Even a finding carrying a layout code is escalated to ``data`` if its
    message or structured detail signals a data-integrity defect.
    """

    code = extract_visual_qa_code(finding)
    detail = _field(finding, "detail", None)
    detail_map: Mapping[str, Any] = detail if isinstance(detail, Mapping) else {}
    message = str(_field(finding, "message", "") or "").strip()

    if code in DATA_VISUAL_QA_CODES:
        return VisualQAFindingClassification(code, "data", "classified_data")
    if code not in LAYOUT_VISUAL_QA_CODES:
        return VisualQAFindingClassification(code or "unknown_visual_qa_code", "data", "unknown_code")

    for key in _DATA_INTEGRITY_DETAIL_KEYS:
        if detail_map.get(key):
            return VisualQAFindingClassification(code, "data", "data_integrity_detail_present")
    if message and _DATA_INTEGRITY_MESSAGE_RE.search(message):
        return VisualQAFindingClassification(code, "data", "data_integrity_signal_in_message")
    if code == "svg_text_overlap_spacing" and re.search(
        r"\b(?:clip(?:ped|ping)?|crop(?:ped|ping)?|overflow)\b", message, re.IGNORECASE,
    ):
        return VisualQAFindingClassification(code, "data", "mixed_layout_signal_in_message")

    return VisualQAFindingClassification(code, "layout", "classified_layout")


def is_layout_only_visual_qa_finding(finding: Any) -> bool:
    """Recognize actionable layout warnings and errors from visual QA."""

    if str(_field(finding, "severity", "") or "").strip().lower() not in {"error", "warning"}:
        return False
    validator = str(_field(finding, "validator", "") or "").strip()
    if validator not in VISUAL_QA_VALIDATORS:
        return False
    return classify_visual_qa_finding(finding).finding_class == "layout"


def summarize_visual_qa_findings(
    findings: Sequence[Any],
    *,
    validators: Collection[str] | None = None,
) -> VisualQASummary:
    """Partition error findings into layout vs data and compute the closed outcome."""

    allowed_validators = set(validators) if validators is not None else None
    all_errors: list[Any] = []
    layout_errors: list[Any] = []
    data_errors: list[Any] = []
    for finding in findings or ():
        if str(_field(finding, "severity", "") or "").strip().lower() != "error":
            continue
        validator = str(_field(finding, "validator", "") or "").strip()
        if allowed_validators is not None and validator not in allowed_validators:
            continue
        all_errors.append(finding)
        if validator in VISUAL_QA_VALIDATORS and classify_visual_qa_finding(finding).finding_class == "layout":
            layout_errors.append(finding)
        else:
            data_errors.append(finding)

    if not all_errors:
        outcome: VisualQARedrawOutcome = "passed"
    elif layout_errors and not data_errors:
        outcome = "layout_failed"
    elif data_errors and not layout_errors:
        outcome = "data_failed"
    else:
        outcome = "mixed_failed"
    return VisualQASummary(
        outcome=outcome,
        layout_errors=tuple(layout_errors),
        data_errors=tuple(data_errors),
        all_errors=tuple(all_errors),
    )


def has_open_layout_visual_qa_findings(findings: Sequence[Any]) -> bool:
    """Recognize open figure layout work when visual data checks are clear."""

    summary = summarize_visual_qa_findings(
        findings,
        validators=VISUAL_QA_VALIDATORS,
    )
    return not summary.data_errors and any(is_layout_only_visual_qa_finding(finding) for finding in findings)


def visual_qa_layout_open_item_instruction(code: str) -> str:
    """Return the bounded, digit-free researcher instruction for a layout QA code."""

    normalized = str(code or "").strip()
    if normalized not in LAYOUT_OPEN_ITEM_INSTRUCTIONS:
        raise KeyError(f"not_a_layout_visual_qa_code: {normalized!r}")
    return LAYOUT_OPEN_ITEM_INSTRUCTIONS[normalized]


__all__ = [
    "DATA_VISUAL_QA_CODES",
    "LAYOUT_OPEN_ITEM_INSTRUCTIONS",
    "LAYOUT_VISUAL_QA_CODES",
    "VISUAL_QA_CLASS_BY_CODE",
    "VISUAL_QA_VALIDATORS",
    "VisualQAFindingClass",
    "VisualQAFindingClassification",
    "VisualQARedrawOutcome",
    "VisualQASummary",
    "classify_visual_qa_code",
    "classify_visual_qa_finding",
    "extract_visual_qa_code",
    "has_open_layout_visual_qa_findings",
    "is_layout_only_visual_qa_finding",
    "summarize_visual_qa_findings",
    "visual_qa_layout_open_item_instruction",
]
