"""Reader projection of registered figure exports and their exact contracts.

The caller supplies current evidence membership. This owner verifies bytes,
selects one export, and projects an existing legend; it computes no statistics
and never discovers manuscript authority by walking mutable step directories.
"""

from __future__ import annotations

import csv
import json
import re
from xml.etree import ElementTree as ET
from decimal import Decimal, InvalidOperation
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..authority.evidence_store import evidence_artifact_basename_stem
from ..authority.runtime_artifacts import verified_run_evidence_path
from ..contracts.manuscript_result_structure import (
    COHORT_RESULT_HEADING,
    RESULT_HEADINGS_BY_ROLE,
)
from ..contracts.manuscript_sentence_context import manuscript_regions, prose_sentences, sentence_deletion_bounds
from ..figures.contracts import (
    ArticleDisplayPolicyError, ArticleDisplayPolicyRequest, decide_article_display,
)
from ..figures.publication import FigureContract
from ..schema import AnalysisPlan, ValidationFinding
from .manuscript_labels import (
    ReaderFigureText, normalize_paper_language, paper_display_text_projector, paper_language_display_labels,
)


class ManuscriptFigureProjectionError(ValueError):
    """A reader figure cannot be bound to one unchanged source contract."""


@dataclass(frozen=True)
class ManuscriptFigure:
    evidence_id: str
    relative_path: str
    caption: str
    placement: str
    figure_sha256: str
    contract_evidence_id: str | None = None
    contract_sha256: str | None = None
    panel_roles: tuple[str, ...] = ()
    registered_caption: str | None = None


@dataclass(frozen=True)
class ReaderFigureCallout:
    """The reader's number for a registered figure, its source and Results subsection."""

    label: str
    caption: str
    evidence_id: str
    placement: str
    subsection: str
    contract_evidence_id: str | None = None


@dataclass(frozen=True)
class ManuscriptFigures:
    figures: tuple[ManuscriptFigure, ...]
    omitted_evidence_ids: tuple[str, ...]
    findings: tuple[ValidationFinding, ...]
    context_notes: tuple[dict[str, str], ...] = ()

    def as_receipt(self) -> dict[str, Any]:
        return {
            "schema_version": "easyicu.manuscript_figure_projection/1",
            "figures": [
                {**{k: v for k, v in asdict(figure).items() if k not in {"panel_roles", "registered_caption"}},
                 "caption": figure.registered_caption or figure.caption}
                for figure in self.figures
            ],
            "omitted_evidence_ids": list(self.omitted_evidence_ids),
            "findings": [finding.model_dump(mode="json") for finding in self.findings],
            "context_notes": list(self.context_notes),
        }


def _owner(record: Any) -> tuple[Any, ...]:
    return tuple(getattr(record, key, None) for key in (
        "producer", "generation_mode", "produced_by_step",
    ))


def _stem(record: Any) -> str:
    return evidence_artifact_basename_stem(Path(record.relative_path), record.evidence_id)


def select_figure_exports(records: Sequence[Any], *, prefer_png: bool = False) -> tuple[list[Any], tuple[str, ...]]:
    """Choose PDF then PNG within one owner, never across different steps."""
    priority = {".pdf": int(prefer_png), ".png": int(not prefer_png)}
    selected: dict[tuple[Any, ...], tuple[int, int, Any]] = {}
    unsupported: dict[tuple[Any, ...], str] = {}
    for index, record in enumerate(records):
        if record.kind != "figure" or not record.relative_path:
            continue
        key = (*_owner(record), _stem(record))
        suffix = Path(record.relative_path).suffix.lower()
        if suffix not in priority:
            unsupported.setdefault(key, record.evidence_id)
            continue
        candidate = (priority[suffix], index, record)
        if key not in selected or candidate[:2] < selected[key][:2]:
            selected[key] = candidate
    return (
        [row[2] for row in sorted(selected.values(), key=lambda row: row[1])],
        tuple(identifier for key, identifier in unsupported.items() if key not in selected),
    )


def _contract_record(figure: Any, contracts: Sequence[Any]) -> Any | None:
    metadata = getattr(figure, "metadata", None) or {}
    linked = metadata.get("contract_evidence_id") or metadata.get("figure_contract")
    if linked:
        candidates = [record for record in contracts if record.evidence_id == linked]
        if len(candidates) != 1 or linked not in (getattr(figure, "inputs", None) or []):
            raise ManuscriptFigureProjectionError("Figure's explicit contract link is unavailable")
        if _owner(candidates[0]) != _owner(figure):
            raise ManuscriptFigureProjectionError("Figure and contract have different owners")
        return candidates[0]
    candidates = [record for record in contracts
                  if _owner(record) == _owner(figure)
                  and _stem(record).removesuffix(".figure_contract") == _stem(figure)]
    if len(candidates) > 1:
        raise ManuscriptFigureProjectionError("Figure contract membership is ambiguous")
    return candidates[0] if candidates else None


def _read_contract(record: Any, root: Path) -> FigureContract:
    path = verified_run_evidence_path(root, record)
    if path is None:
        raise ManuscriptFigureProjectionError("Figure contract bytes could not be verified")
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise ManuscriptFigureProjectionError("Figure contract could not be verified again") from exc
    if sha256(payload).hexdigest() != record.sha256:
        raise ManuscriptFigureProjectionError("Figure contract changed after it was verified")
    try:
        return FigureContract.model_validate(json.loads(payload))
    except (ValueError, TypeError) as exc:
        raise ManuscriptFigureProjectionError("Registered figure contract is invalid") from exc


def _placement(contract: FigureContract) -> str:
    placements = []
    for panel in contract.panels:
        placement = panel.metadata.get("placement")
        if placement is None:
            # Legacy contracts use the same typed policy owner as the producer;
            # never classify scientific content from a filename or figure title.
            try:
                placement = decide_article_display(ArticleDisplayPolicyRequest(
                    article_role=panel.role,
                )).placement
            except ArticleDisplayPolicyError as exc:
                raise ManuscriptFigureProjectionError(str(exc)) from exc
        if placement not in {"main", "supplementary"}:
            raise ManuscriptFigureProjectionError("Figure contract has an invalid placement")
        placements.append(placement)
    # A composite cannot be split without redrawing it. A main panel keeps that
    # whole display in main; a routine all-audit display stays supplementary.
    return "main" if "main" in placements else "supplementary"


def _is_primary(record: Any) -> bool:
    return _owner(record) == ("publication_figure_skill", "deterministic_figure_skill", None)


def _denominator_note(figure, contract, records, root, *, language: str = "en"):
    """A verified single accounting count is prose, not a result figure.

    Never infer this from the image, its title, or a study identifier. A mixed
    panel or a full attrition ledger still retains its figure representation.
    """
    if contract is None or len(contract.panels) != 1:
        return None
    panel = contract.panels[0]
    if panel.role != "cohort_accounting" or panel.metadata.get("accounting_completeness") != "analysis_denominator_only":
        return None
    names = panel.metadata.get("source_data") or []
    candidates = [r for r in records if r.kind == "table" and _owner(r) == _owner(figure)
                  and _stem(r) + Path(r.relative_path).suffix in names]
    if len(candidates) != 1:
        raise ManuscriptFigureProjectionError("Single-denominator display has no unique registered source")
    source = candidates[0]
    path = verified_run_evidence_path(root, source)
    if path is None or path.suffix.lower() != ".csv":
        raise ManuscriptFigureProjectionError("Single-denominator source changed")
    try:
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != 1 or rows[0]["accounting_completeness"] != "analysis_denominator_only":
            raise ValueError("Expected one accounting row")
        count = Decimal(rows[0]["n_remaining"])
        if not count.is_finite() or count < 0 or count != count.to_integral_value():
            raise ValueError("Invalid denominator")
    except (OSError, UnicodeError, csv.Error, KeyError, ValueError, InvalidOperation) as exc:
        raise ManuscriptFigureProjectionError("Single-denominator source is invalid") from exc
    lang = normalize_paper_language(language)
    text = (
        f"已记录的分析分母为 {int(count):,} 条记录。来源台账仅包含单一阶段，"
        "无法由此台账重建更早期的纳入与排除过程。"
        if lang == "zh"
        else f"The recorded analysis denominator is {int(count):,} records. "
        "The source ledger contains only one stage; earlier eligibility stages "
        "and exclusions cannot be reconstructed from this ledger."
    )
    return {
        "text": text,
        "source_evidence_id": source.evidence_id,
        "source_sha256": source.sha256,
        "figure_evidence_id": figure.evidence_id,
        "reason_code": "SINGLE_DENOMINATOR_AS_TEXT",
    }


def build_manuscript_figures(
    *,
    evidence_records: Sequence[Any],
    run_dir: Path,
    prefer_png: bool = False,
    language: str = "en",
) -> ManuscriptFigures:
    """Project captions and placement from current digest-verified contracts."""
    lang = normalize_paper_language(language)
    versions: dict[tuple[Any, ...], set[tuple[str, Any]]] = {}
    for record in evidence_records:
        if record.kind == "figure" and Path(record.relative_path).suffix.lower() in {".pdf", ".png"}:
            metadata = getattr(record, "metadata", None) or {}
            key = (*_owner(record), _stem(record), Path(record.relative_path).suffix.lower())
            versions.setdefault(key, set()).add((
                record.sha256, metadata.get("contract_evidence_id") or metadata.get("figure_contract"),
            ))
    if any(len(choices) > 1 for choices in versions.values()):
        raise ManuscriptFigureProjectionError("Current figure export versions are ambiguous")
    selected, omitted = select_figure_exports(evidence_records, prefer_png=prefer_png)
    contracts = [record for record in evidence_records
                 if record.kind == "log" and record.relative_path.endswith(".figure_contract.json")]
    resolved: list[tuple[Any, Any | None, FigureContract | None]] = []
    canonical_paths: dict[str, str] = {}
    for figure in selected:
        image_path = verified_run_evidence_path(run_dir, figure)
        if image_path is None:
            raise ManuscriptFigureProjectionError("Figure image bytes could not be verified")
        canonical_paths[figure.evidence_id] = image_path.relative_to(run_dir.resolve()).as_posix()
        record = _contract_record(figure, contracts)
        resolved.append((figure, record, _read_contract(record, run_dir) if record else None))

    # Promotion copies bytes and explicitly records the source export. Shared
    # roles alone do not prove duplication: they may describe different results.
    promoted = [figure for figure, record, _contract in resolved
                if record is not None and _is_primary(figure)]
    findings: list[ValidationFinding] = []
    figures: list[ManuscriptFigure] = []
    context_notes: list[dict[str, str]] = []
    for figure, record, contract in sorted(resolved, key=lambda row: not _is_primary(row[0])):
        if not _is_primary(figure) and any(
            figure.evidence_id in parent.inputs and figure.sha256 == parent.sha256
            for parent in promoted
        ):
            continue
        note = _denominator_note(figure, contract, evidence_records, run_dir, language=lang)
        if note is not None:
            context_notes.append(note)
            continue
        caption = _reader_caption(contract) if contract is not None else None
        if contract is not None:
            caption, finding = _project_landmark_flow_caption(caption, contract, evidence_records, run_dir)
            if finding is not None:
                findings.append(finding)
        if not caption:
            reason = ("MANUSCRIPT_FIGURE_CAPTION_MISSING" if contract
                      else "MANUSCRIPT_FIGURE_CONTRACT_MISSING")
            findings.append(ValidationFinding(
                validator="manuscript_figure_projection", severity="error",
                message="A reader figure has no source-bound explanatory legend.",
                evidence_ids=[figure.evidence_id], detail={"reason_code": reason},
            ))
            if contract and contract.panels:
                titles = [panel.title.strip().rstrip(".。") or panel.role.replace("_", " ")
                          for panel in contract.panels]
                if len(titles) > 1:
                    titles = [f"({panel.panel_id}) {title}" for panel, title in zip(contract.panels, titles)]
                caption = ("。".join(titles) + "。") if lang == "zh" else ". ".join(titles) + "."
            else:
                caption = (
                    "来源绑定的图注说明不可用，该图需人工审核。"
                    if lang == "zh"
                    else "Source-bound explanatory legend unavailable; figure requires review."
                )
        figures.append(ManuscriptFigure(
            evidence_id=figure.evidence_id, relative_path=canonical_paths[figure.evidence_id],
            caption=caption, placement=_placement(contract) if contract else "supplementary",
            figure_sha256=figure.sha256,
            contract_evidence_id=record.evidence_id if record else None,
            contract_sha256=record.sha256 if record else None,
            panel_roles=tuple(panel.role for panel in contract.panels) if contract is not None else (),
            registered_caption=contract.reader_caption if contract else None,
        ))
    return ManuscriptFigures(tuple(figures), omitted, tuple(findings), tuple(context_notes))


_LEGACY_DESCRIPTIVE_CAVEAT = "It is a descriptive contrast and does not authorize association or causal interpretation."
OBSERVED_RISK_DIFFERENCE_CAVEAT = "The observed, unadjusted risk difference does not estimate a causal effect."


def _project_landmark_flow_caption(caption, contract, records, root):
    """Restore landmark text in archived legends using the bound flow producer."""
    panels = [panel for panel in contract.panels if panel.metadata.get("cohort_flow_scope") in {
        "eligibility_only", "analysis_selection",
    }]
    if not panels or all(panel.metadata.get("landmark_hours") for panel in panels):
        return caption, None
    from ..authority.manuscript_method_facts import MethodFactAuthorityError, load_manuscript_method_facts
    from .manuscript_finding_classes import LANDMARK_REGISTRATION_MISSING

    caption = re.sub(r"The landmark time is not recorded\.\s*", "", caption or "").strip()
    # Older sequential ledgers could already document the hour in the caption.
    if re.search(r"at the \d+(?:\.\d+)? h landmark\b", caption):
        return caption, None
    inputs = {key for panel in panels for key in panel.evidence_ids}
    owners = {record.produced_by_step for record in records
              if record.kind == "table" and record.evidence_id in inputs
              and verified_run_evidence_path(root, record) is not None}
    sources = [record for record in records if record.kind == "statistic"
               and record.produced_by_step and record.produced_by_step in owners
               and record.relative_path.endswith("__step_summary.json")]
    if len(sources) == 1 and any(panel.metadata["cohort_flow_scope"] == "analysis_selection" for panel in panels):
        context = [record for record in records if record.evidence_id == "research_context"]
        try:
            facts = load_manuscript_method_facts(root=root, records=(*sources, *context))
        except MethodFactAuthorityError:
            facts = ()
        statements = [fact.text for fact in facts if fact.text.startswith("At the landmark, ")]
        if len(statements) == 1:
            return f"{statements[0]}. {caption}".strip(), None
    return caption or "Cohort eligibility.", ValidationFinding(
        validator="manuscript_figure_projection", severity="warning",
        message="Register the executed eligibility landmark for the cohort flow figure.",
        detail={"reason_code": LANDMARK_REGISTRATION_MISSING, "finding_class": "editorial"},
    )


def _reader_caption(contract: FigureContract) -> str | None:
    caption = contract.reader_caption
    if caption and any(path.endswith("_risk_difference_source_data.csv") for path in contract.source_data):
        # This verified contract product is the descriptive contrast owner's
        # comparison-minus-reference estimate, including in saved contracts.
        return caption.replace(_LEGACY_DESCRIPTIVE_CAVEAT, OBSERVED_RISK_DIFFERENCE_CAVEAT)
    return caption


_PREDICTION_PANEL_ROLES = {"calibration", "model_performance", "validation", "validation_design", "clinical_utility"}
_ENDPOINT_WINDOW_LABEL = re.compile(
    r"\b(?:in[- ]hospital|in[- ]ICU|\d+(?:\.\d+)?[- ](?:hour|day|week|month|year)s?)\b", re.I,
)


def _prediction_endpoint_label(context, plan):
    if context is None or getattr(plan, "analysis_type", None) != "prediction_model":
        return None
    endpoint = getattr(context, "endpoint", None)
    name = getattr(endpoint, "name", None) or context.target_outcome
    if not name or (plan.endpoint and plan.endpoint.name != name):
        return None
    labels = paper_language_display_labels(context, plan.display_labels)
    variable = next((variable for variable in context.variables if variable.name == name), None)
    label = next((value for value in (labels.get(name), getattr(variable, "description", None))
                  if value and _ENDPOINT_WINDOW_LABEL.search(value)
                  and re.fullmatch(r"[\w .()/-]+", value) and "_" not in value), None)
    if label:
        return label
    window_name = getattr(variable, "analysis_window", None)
    window = next((window for window in context.time_windows if window.name == window_name), None)
    label = labels.get(name)
    if window and label and window.start_hours == 0 and window.end_hours > 0:
        duration = window.end_hours
        unit = "hours"
        if duration % 24 == 0:
            duration /= 24
            unit = "days"
        anchor = "ICU admission" if window.anchor == "icu_admission" else window.anchor.replace("_", " ")
        unit = unit.removesuffix("s") if duration == 1 else unit
        return f"{label} within {duration:g} {unit} of {anchor}"
    return None


def project_figure_reader_labels(
    gallery: ManuscriptFigures,
    *,
    context: Any,
    plan: AnalysisPlan | None,
    language: str,
) -> ManuscriptFigures:
    """Localize display text after verifying the source figure contract."""
    project_text = paper_display_text_projector(
        context, plan.display_labels if plan else {}, language=language, registered_codes=True,
    )
    endpoint = _prediction_endpoint_label(context, plan) if normalize_paper_language(language) == "en" else None

    def project_caption(figure):
        caption = project_text(figure.caption)
        if (endpoint and _PREDICTION_PANEL_ROLES.intersection(figure.panel_roles)
                and endpoint.casefold() not in caption.casefold()):
            caption = f"Prediction endpoint: {endpoint[:1].lower() + endpoint[1:]}. {caption}"
        return replace(figure, caption=caption)

    return replace(
        gallery,
        figures=tuple(project_caption(figure) for figure in gallery.figures),
        context_notes=tuple({**note, "text": project_text(note["text"])} for note in gallery.context_notes),
    )


def reader_figure_text(
    figures: Sequence[ManuscriptFigure],
    records: Sequence[Any],
    run_dir: Path,
    labels: Mapping[str, str],
) -> tuple[ReaderFigureText, ...]:
    """Read editable labels from the digest-verified companion of a projected image."""
    scopes = {key.partition("=")[0] for key in labels if "=" in key}
    name_scopes: dict[str, set[str]] = {}
    for scope in sorted(scopes):
        for name in (scope, labels.get(scope, scope), scope.replace("_", " ")):
            name_scopes.setdefault(name.casefold(), set()).add(scope)
    scope_by_name = {
        name: next(iter(candidates)) for name, candidates in name_scopes.items()
        if len(candidates) == 1
    }
    selected = {record.evidence_id: record for record in records}
    result = []

    def content(node):
        return " ".join("".join(node.itertext()).split())

    for figure in figures:
        image = selected.get(figure.evidence_id)
        if image is None:
            continue
        companions = [
            record for record in records
            if record.kind == "figure" and Path(record.relative_path).suffix.lower() == ".svg"
            and _owner(record) == _owner(image) and _stem(record) == _stem(image)
        ]
        if len(companions) != 1:
            continue
        path = verified_run_evidence_path(run_dir, companions[0])
        if path is None:
            continue
        try:
            payload = path.read_bytes()
            if sha256(payload).hexdigest() != companions[0].sha256:
                continue
            root = ET.fromstring(payload)
        except (ET.ParseError, OSError):
            continue

        variable_panel = set(figure.panel_roles) == {"data_quality"}

        def visit(node, scope=None, tick_axis=None):
            identity = node.get("id", "")
            if identity.startswith("matplotlib.axis_"):
                # Matplotlib puts the axis title under a separate text group
                # beside the tick groups. Only those ticks have a typed scope.
                known = {
                    scope_by_name[content(text).casefold()]
                    for child in node
                    if not child.get("id", "").startswith(("xtick_", "ytick_"))
                    for text in child.iter()
                    if text.tag.rsplit("}", 1)[-1] == "text"
                    and content(text).casefold() in scope_by_name
                }
                scope = next(iter(known)) if len(known) == 1 else None
            elif identity.startswith(("xtick_", "ytick_")):
                tick_axis = identity[0]
            alt = node.get("aria-label")
            if alt:
                result.append(ReaderFigureText(alt))
            tag = node.tag.rsplit("}", 1)[-1]
            if tag in {"title", "desc"}:
                result.append(ReaderFigureText(content(node)))
                return
            variable_tick = variable_panel and tick_axis == "y" and scope is None
            if (variable_tick and tag == "g" and identity.startswith("text_") and len(node) > 1
                    and all(child.tag.rsplit("}", 1)[-1] == "text" and not child.get("aria-label")
                            for child in node)):
                # Matplotlib emits one SVG text element per line of a wrapped
                # tick. Audit the complete source name at its row-axis slot.
                result.append(ReaderFigureText(
                    " ".join(content(child) for child in node), is_level=True, is_variable_axis=True,
                ))
                return
            if tag == "text":
                result.append(ReaderFigureText(
                    content(node), scope, tick_axis is not None,
                    is_variable_axis=variable_tick,
                ))
                return
            for child in node:
                visit(child, scope, tick_axis)

        visit(root)
    return tuple(result)


def _figure_callout_subsection(
    figure: ManuscriptFigure,
    *,
    analysis_plan: AnalysisPlan | None = None,
) -> str:
    roles = {str(role or "").strip().lower() for role in figure.panel_roles}
    if analysis_plan is None:
        primary = "Primary association"
    else:
        from .manuscript_result_structure import primary_result_heading

        primary = primary_result_heading(analysis_plan)
    sensitivity_heading = RESULT_HEADINGS_BY_ROLE["sensitivity"]
    if roles & {"cohort_accounting", "cohort_flow"}:
        return COHORT_RESULT_HEADING
    if roles & {"primary_result", "primary_estimand", "primary_association"}:
        return primary
    if figure.placement == "supplementary" or roles & {
        "robustness",
        "sensitivity",
        "subgroup",
        "audit",
        "data_quality",
        "missingness",
        "diagnostic",
    }:
        return sensitivity_heading
    return primary


def declared_figure_callouts(
    *,
    evidence_records: Sequence[Any],
    run_dir: Path,
    analysis_plan: AnalysisPlan | None = None,
    context: Any = None,
    language: str = "en",
) -> tuple[ReaderFigureCallout, ...]:
    """Number every registered main and supplementary figure exactly as LaTeX does."""

    try:
        projection = build_manuscript_figures(
            evidence_records=evidence_records,
            run_dir=run_dir,
            language=language,
        )
    except ManuscriptFigureProjectionError:
        return ()
    projection = project_figure_reader_labels(
        projection, context=context, plan=analysis_plan, language=language,
    )
    callouts: list[ReaderFigureCallout] = []
    main_figures = [f for f in projection.figures if f.placement == "main"]
    supp_figures = [f for f in projection.figures if f.placement == "supplementary"]
    for idx, fig in enumerate(main_figures, start=1):
        callouts.append(
            ReaderFigureCallout(
                label=f"Figure {idx}",
                caption=fig.caption,
                evidence_id=fig.evidence_id,
                placement="main",
                subsection=_figure_callout_subsection(fig, analysis_plan=analysis_plan),
                contract_evidence_id=fig.contract_evidence_id,
            )
        )
    for idx, fig in enumerate(supp_figures, start=1):
        callouts.append(
            ReaderFigureCallout(
                label=f"Figure S{idx}",
                caption=fig.caption,
                evidence_id=fig.evidence_id,
                placement="supplementary",
                subsection=_figure_callout_subsection(fig, analysis_plan=analysis_plan),
                contract_evidence_id=fig.contract_evidence_id,
            )
        )
    return tuple(callouts)


def reader_figure_digest(callouts: Sequence[ReaderFigureCallout]) -> str:
    """The Writer's list of registered figures printed in the reader PDF."""

    if not callouts:
        return ""
    return "\n".join(
        (
            "## reader figures",
            "Writer instruction: call out each registered figure once by its exact label "
            "in its Results subsection and cite its evidence ID.",
            *(
                f"- {callout.label} ({callout.placement}): {callout.caption}; "
                f"subsection={callout.subsection}; cite={{evidence:{callout.evidence_id}}}"
                for callout in callouts
            ),
        )
    )


_FIGURE_REFERENCE = re.compile(r"\bFigure [Ss]?\d+\b", re.I)


def order_reader_figure_callouts(manuscript: str, callouts: Sequence[ReaderFigureCallout]) -> str:
    """Move first neutral callouts forward while keeping figure/source numbering fixed."""
    by_label = {figure.label.casefold(): figure for figure in callouts}
    if not by_label:
        return manuscript
    first: dict[str, tuple[int, int]] = {}
    neutral: dict[str, tuple[int, int]] = {}
    for region in manuscript_regions(manuscript):
        if region.kind != "prose":
            continue
        paragraph = manuscript[region.start:region.end]
        for sentence in prose_sentences(paragraph):
            text = paragraph[sentence.start:sentence.end]
            start = region.start + sentence.start
            for match in _FIGURE_REFERENCE.finditer(text):
                label = match[0].casefold()
                if label not in by_label or label in first:
                    continue
                first[label] = (start + match.start(), region.start)
                figure = by_label[label]
                if text.strip() == f"See {figure.label} {{evidence:{figure.evidence_id}}}.":
                    neutral[label] = sentence_deletion_bounds(manuscript, start, region.start + sentence.end)

    edits: dict[tuple[int, int], str] = {}
    for placement in ("main", "supplementary"):
        numbered = [fig for fig in callouts if fig.placement == placement and fig.label.casefold() in first]
        earliest = (len(manuscript), len(manuscript))
        for figure in reversed(numbered):
            label = figure.label.casefold()
            if first[label] <= earliest:
                earliest = first[label]
                continue
            # Anchor before the paragraph, so the new callout never splits a
            # sentence or changes which exhibit a scientific assertion cites.
            position = earliest[1]
            coordinate = (position, position)
            edits[coordinate] = f"See {figure.label} {{evidence:{figure.evidence_id}}}.\n\n" + edits.get(coordinate, "")
            if label in neutral:
                edits[neutral[label]] = ""
    for (start, end), replacement in sorted(edits.items(), reverse=True):
        manuscript = manuscript[:start] + replacement + manuscript[end:]
    return manuscript


def manuscript_figure_receipt_is_current(*, run_dir: Path, evidence_records: Sequence[Any]) -> bool:
    """Supersede earlier legend errors only with an exact current clean receipt."""
    receipts = [record for record in evidence_records
                if record.kind == "log" and _owner(record) == ("pipeline", "system", None)
                and record.metadata.get("artifact_role") == "manuscript_figure_projection"]
    if not receipts:
        return False
    try:
        projection = build_manuscript_figures(evidence_records=evidence_records, run_dir=run_dir)
        if projection.findings or projection.omitted_evidence_ids:
            return False
        for record in receipts:
            path = verified_run_evidence_path(run_dir, record)
            if path is not None:
                payload = path.read_bytes()
                if (sha256(payload).hexdigest() == record.sha256
                        and json.loads(payload) == projection.as_receipt()):
                    return True
    except (OSError, ValueError, TypeError):
        return False
    return False


def register_manuscript_figure_projection(evidence: Any, projection: ManuscriptFigures) -> Any:
    return evidence.register_json(
        kind="log", description="Source-bound reader figure legends and placements.",
        payload=projection.as_receipt(),
        filename="manuscript_figure_projection.json", evidence_id="manuscript_figure_projection",
        inputs=[identifier for figure in projection.figures
                for identifier in (figure.evidence_id, figure.contract_evidence_id) if identifier],
        producer="pipeline", generation_mode="system", on_sha_change="new_id",
        metadata={"artifact_role": "manuscript_figure_projection"},
    )
