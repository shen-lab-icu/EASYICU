"""Browser-safe scientific and publication-readiness projection.

The scientific owners remain Idea Mining, Literature, Data Foundation, the
Research Agent validators, and Reporting.  This module does not repeat their
science and never upgrades an authority decision.  It compiles their immutable
receipts into one bounded Web contract so a technically complete run cannot be
presented as a reliable idea or publication-ready manuscript by omission.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field

from easyicu.research_agent.cohort.schema import registered_run_cohort_concept_ids
from easyicu.research_agent.planning.cohort_contract import (
    CohortDefinition,
    cohort_concept_id_scope,
    cohort_definition_sha,
)
from easyicu.webserver.research_evidence_preview import project_review_evidence_refs


DomainName = Literal["idea", "literature", "data", "analysis", "manuscript"]
DomainState = Literal["passed", "review_required", "blocked", "not_assessed"]
FindingSeverity = Literal["blocker", "major", "minor"]


class ScientificReadinessFinding(BaseModel):
    """One source-attributable readiness defect with a stable code."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str
    domain: DomainName
    severity: FindingSeverity
    message: str
    evidence_refs: list[str] = Field(default_factory=list, max_length=20)
    remediation: str
    requires_user_authorization: bool = False
    authorization_question: str | None = None


class ScientificDomainReadiness(BaseModel):
    """Bounded status for one owner domain."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    domain: DomainName
    status: DomainState
    summary: str
    evidence_refs: list[str] = Field(default_factory=list, max_length=20)


class ScientificReadinessProjection(BaseModel):
    """Cross-owner read-only projection; never a new scientific authority."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["easyicu.web-scientific-readiness/1"] = (
        "easyicu.web-scientific-readiness/1"
    )
    run_id: str
    status: Literal[
        "blocked", "analysis_only", "ready_for_human_review", "publication_ready"
    ]
    claim_ceiling: Literal["unsupported", "analysis_only", "reportable"]
    publication_ready: bool
    paper_authorized: bool
    human_review_required: bool = True
    source: Literal["owner_artifacts_only"] = "owner_artifacts_only"
    domains: list[ScientificDomainReadiness] = Field(max_length=5)
    findings: list[ScientificReadinessFinding] = Field(default_factory=list)
    facts: dict[str, Any] = Field(default_factory=dict)


def _text(value: Any, limit: int = 1_200) -> str:
    return " ".join(str(value or "").split())[:limit]


def _read_json(run_dir: Path | None, name: str) -> Mapping[str, Any]:
    if run_dir is None:
        return {}
    try:
        path = run_dir / name
        if path.stat().st_size > 2 * 1024 * 1024:
            return {}
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, UnicodeDecodeError, ValueError):
        return {}
    return payload if isinstance(payload, Mapping) else {}


def _idea_status(
    idea_handoff: Mapping[str, Any],
) -> tuple[ScientificDomainReadiness, list[ScientificReadinessFinding], dict[str, Any]]:
    accepted = _text(idea_handoff.get("status"), 80) == "accepted"
    digest = _text(idea_handoff.get("canonical_handoff_sha256"), 80)
    prior_digest = _text(idea_handoff.get("prior_art_sha256"), 80)
    prior_status = _text(idea_handoff.get("prior_art_status"), 80)
    prior_searched_at = _text(idea_handoff.get("prior_art_searched_at"), 80)
    try:
        result_count = max(0, int(idea_handoff.get("prior_art_result_count") or 0))
    except (TypeError, ValueError):
        result_count = 0
    reviewed = bool(
        accepted
        and len(digest) == 64
        and len(prior_digest) == 64
        and prior_status not in {"", "not_checked", "search_failed", "blocked"}
        and bool(prior_searched_at)
        and result_count > 0
    )
    findings: list[ScientificReadinessFinding] = []
    if reviewed:
        domain = ScientificDomainReadiness(
            domain="idea",
            status="passed",
            summary="The selected idea carries an accepted, digest-bound prior-art receipt.",
            evidence_refs=[],
        )
    else:
        findings.append(
            ScientificReadinessFinding(
                code="IDEA_PRIOR_ART_AUTHORITY_NOT_ESTABLISHED",
                domain="idea",
                severity="blocker",
                message=(
                    "No accepted, digest-bound prior-art review proves that this "
                    "question is a reliable or sufficiently differentiated research idea."
                ),
                evidence_refs=[],
                remediation=(
                    "Run Idea Mining prior-art retrieval, inspect same-topic hits, and "
                    "accept the refreshed handoff before treating the idea as publishable."
                ),
            )
        )
        domain = ScientificDomainReadiness(
            domain="idea",
            status="not_assessed",
            summary="Technical executability is not evidence of novelty or publication value.",
            evidence_refs=[],
        )
    return (
        domain,
        findings,
        {
            "handoff_accepted": accepted,
            "prior_art_status": prior_status or "not_checked",
            "prior_art_result_count": result_count,
            "prior_art_digest_bound": len(prior_digest) == 64,
            "prior_art_searched_at": prior_searched_at or None,
        },
    )


def _literature_status(
    literature: Mapping[str, Any],
) -> tuple[ScientificDomainReadiness, list[ScientificReadinessFinding], dict[str, Any]]:
    search = literature.get("search")
    search = search if isinstance(search, Mapping) else {}
    searched = bool(search.get("search_conducted"))
    sources = [
        _text(value, 80)
        for value in list(search.get("sources_returning") or [])[:12]
        if _text(value, 80)
    ]
    mapping_status = _text(
        literature.get("scientific_mapping_status") or literature.get("mapping_status"),
        40,
    )
    searched_at = _text(search.get("searched_at"), 80)
    citation_count = int(literature.get("citation_count") or 0)
    findings: list[ScientificReadinessFinding] = []
    if not searched:
        findings.append(
            ScientificReadinessFinding(
                code="LITERATURE_RETRIEVAL_NOT_CONDUCTED",
                domain="literature",
                severity="blocker",
                message=(
                    "The bundle contains curated seed references, but no retrieval "
                    "source completed a search; recency, relevance, and novelty are unverified."
                ),
                evidence_refs=["preplan_literature_bundle.json.search_provenance"],
                remediation=(
                    "Run a dated database search with inspectable queries and screening "
                    "receipt, then rebind the exact retained records to the plan."
                ),
            )
        )
    elif not searched_at:
        findings.append(
            ScientificReadinessFinding(
                code="LITERATURE_SEARCH_DATE_NOT_RECORDED",
                domain="literature",
                severity="major",
                message=(
                    "Retrieval is marked complete, but no bound search timestamp is "
                    "retained, so literature currency cannot be audited."
                ),
                evidence_refs=["preplan_literature_bundle.json.search_provenance"],
                remediation=(
                    "Refresh the search and retain its UTC searched_at value in the "
                    "digest-bound prior-art and literature receipts."
                ),
            )
        )
    if mapping_status not in {"complete", "not_applicable"}:
        findings.append(
            ScientificReadinessFinding(
                code="LITERATURE_PLAN_BINDING_INCOMPLETE",
                domain="literature",
                severity="major",
                message=(
                    "Not every governed scientific plan step has an exact retained "
                    "citation binding; a paper list alone does not justify the design."
                ),
                evidence_refs=["analysis_plan.json", "preplan_literature_bundle.json"],
                remediation=(
                    "Bind each primary, secondary, and sensitivity decision to exact "
                    "citation keys, and remove irrelevant citations from those steps."
                ),
            )
        )
    passed = (
        searched
        and bool(searched_at)
        and bool(sources)
        and mapping_status
        in {
            "complete",
            "not_applicable",
        }
    )
    domain = ScientificDomainReadiness(
        domain="literature",
        status="passed" if passed else "blocked",
        summary=(
            "A dated search returned sources and the plan mapping is complete."
            if passed
            else "The current literature package cannot establish currency or design support."
        ),
        evidence_refs=["preplan_literature_bundle.json", "analysis_plan.json"],
    )
    return (
        domain,
        findings,
        {
            "search_conducted": searched,
            "searched_at": searched_at or None,
            "sources_returning": sources,
            "citation_count": citation_count,
            "mapping_status": mapping_status or "unavailable",
        },
    )


def _data_status(
    run_dir: Path | None,
) -> tuple[ScientificDomainReadiness, list[ScientificReadinessFinding], dict[str, Any]]:
    provenance = _read_json(run_dir, "cohort_provenance.json")
    analysis_provenance = _read_json(run_dir, "cohort_analysis_provenance.json")
    locked_cohort = _read_json(run_dir, "cohort_locked.json")
    analysis_receipt_path = (
        run_dir / "cohort_analysis_provenance.json" if run_dir is not None else None
    )
    lock_path = run_dir / "cohort_locked.json" if run_dir is not None else None
    analysis_receipt_present = bool(
        analysis_receipt_path is not None and analysis_receipt_path.is_file()
    )
    lock_present = bool(lock_path is not None and lock_path.is_file())
    # A cohort may filter on a column the run materialized; validation knows
    # it only with the roster of the run's sealed context.
    cohort_concept_ids = (
        registered_run_cohort_concept_ids(run_dir) if run_dir is not None else ()
    )

    cohort_definition = provenance.get("cohort_definition")
    export_authority = provenance.get("export_authority")
    database = _text(provenance.get("database"), 80) or None
    source_scope_explicit = bool(cohort_definition)

    analysis_definition = analysis_provenance.get("cohort_definition")
    analysis_sha = _text(analysis_provenance.get("cohort_sha256"), 64)
    analysis_scope_explicit = False
    analysis_cohort_denominator: int | None = None
    if analysis_receipt_present:
        definition_is_mapping = isinstance(analysis_definition, Mapping)
        inclusion = (
            analysis_definition.get("inclusion", [])
            if definition_is_mapping
            else []
        )
        exclusion = (
            analysis_definition.get("exclusion", [])
            if definition_is_mapping
            else []
        )
        selection_mode = (
            _text(
                analysis_definition.get("selection_mode") or "predicate_filtered",
                40,
            )
            if definition_is_mapping
            else ""
        )
        explicit_selection = (
            definition_is_mapping
            and bool(_text(analysis_definition.get("name"), 160))
            and isinstance(inclusion, list)
            and isinstance(exclusion, list)
            and (
                (
                    selection_mode == "all_input_rows"
                    and not inclusion
                    and not exclusion
                )
                or (
                    selection_mode == "predicate_filtered"
                    and bool(inclusion or exclusion)
                )
            )
        )
        try:
            with cohort_concept_id_scope(cohort_concept_ids):
                observed_analysis_sha = cohort_definition_sha(
                    CohortDefinition.from_dict(dict(analysis_definition))
                )
        except (TypeError, ValueError, KeyError):
            observed_analysis_sha = ""
        digest_is_valid = bool(
            observed_analysis_sha and analysis_sha == observed_analysis_sha
        )
        locked_definition = locked_cohort.get("cohort")
        locked_sha = _text(locked_cohort.get("cohort_sha256"), 64)
        try:
            with cohort_concept_id_scope(cohort_concept_ids):
                observed_locked_sha = (
                    cohort_definition_sha(
                        CohortDefinition.from_dict(dict(locked_definition))
                    )
                    if isinstance(locked_definition, Mapping)
                    else ""
                )
        except (TypeError, ValueError, KeyError):
            observed_locked_sha = ""
        lock_bound = (
            not lock_present
            or (
                observed_locked_sha
                and locked_sha == observed_locked_sha
                and analysis_sha == locked_sha
            )
        )
        raw_n_universe = analysis_provenance.get("n_universe")
        raw_n_analysis_cohort = analysis_provenance.get("n_analysis_cohort")
        if (
            not isinstance(raw_n_universe, int)
            or isinstance(raw_n_universe, bool)
            or not isinstance(raw_n_analysis_cohort, int)
            or isinstance(raw_n_analysis_cohort, bool)
        ):
            denominator_is_valid = False
        else:
            n_universe = raw_n_universe
            n_analysis_cohort = raw_n_analysis_cohort
            analysis_cohort_denominator = raw_n_analysis_cohort
            denominator_is_valid = (
                n_universe >= 0
                and n_analysis_cohort >= 0
                and n_analysis_cohort <= n_universe
                and (
                    selection_mode != "all_input_rows"
                    or n_analysis_cohort == n_universe
                )
            )
        analysis_scope_explicit = (
            explicit_selection
            and digest_is_valid
            and lock_bound
            and denominator_is_valid
        )

    scope_explicit = (
        analysis_scope_explicit
        if analysis_receipt_present
        else source_scope_explicit
    )
    authority_present = isinstance(export_authority, Mapping) and bool(export_authority)
    evidence_refs = ["cohort_provenance.json"]
    if analysis_receipt_present:
        evidence_refs.append("cohort_analysis_provenance.json")
    findings: list[ScientificReadinessFinding] = []
    if not scope_explicit:
        findings.append(
            ScientificReadinessFinding(
                code="COHORT_SOURCE_SCOPE_NOT_EXPLICIT",
                domain="data",
                severity="major",
                message=(
                    "The materialized cohort may be technically traceable, but the source "
                    "population, selection path, and representativeness are not explicitly closed."
                ),
                evidence_refs=evidence_refs,
                remediation=(
                    "Persist the source population, eligibility/exclusion flow, source "
                    "coverage, and final denominator as a reproducible cohort definition."
                ),
            )
        )
    passed = bool(provenance) and scope_explicit and authority_present
    domain = ScientificDomainReadiness(
        domain="data",
        status="passed" if passed else "review_required",
        summary=(
            "The cohort definition and export authority are explicit."
            if passed
            else "Provenance exists, but scientific population scope is not fully established."
        ),
        evidence_refs=evidence_refs,
    )
    return (
        domain,
        findings,
        {
            "database": database,
            "cohort_definition_explicit": scope_explicit,
            "cohort_definition_source": (
                "cohort_analysis_provenance.json"
                if analysis_scope_explicit
                else (
                    "cohort_provenance.json"
                    if source_scope_explicit and not analysis_receipt_present
                    else None
                )
            ),
            "analysis_cohort_denominator": analysis_cohort_denominator,
            "export_authority_present": authority_present,
        },
    )


def _analysis_status(
    run_dir: Path | None,
    axes: Mapping[str, Any],
) -> tuple[ScientificDomainReadiness, list[ScientificReadinessFinding], dict[str, Any]]:
    report = _read_json(run_dir, "reviewer_report.json")
    summary = report.get("summary")
    summary = summary if isinstance(summary, Mapping) else {}
    recommendation = _text(summary.get("aggregated_recommendation"), 80)
    counts = summary.get("counts") if isinstance(summary.get("counts"), Mapping) else {}
    major_count = int(counts.get("major") or 0) + int(counts.get("reject") or 0)
    analysis_validated = bool(axes.get("analysis_validated"))
    display_complete = bool(axes.get("display_suite_complete"))
    display_errors = [
        _text(value, 500)
        for value in list(axes.get("display_suite_errors") or [])[:20]
        if _text(value, 500)
    ]
    maturity = _read_json(run_dir, "scientific_maturity_audit.json")
    maturity_status = _text(maturity.get("status"), 80)
    maturity_score = maturity.get("score")
    raw_maturity_findings = maturity.get("findings")
    raw_maturity_findings = (
        raw_maturity_findings if isinstance(raw_maturity_findings, list) else []
    )
    findings: list[ScientificReadinessFinding] = []
    if recommendation in {"major_revision", "reject"} or major_count:
        findings.append(
            ScientificReadinessFinding(
                code="SCIENTIFIC_REVIEW_MAJOR_REVISION_OPEN",
                domain="manuscript",
                severity="blocker",
                message=(
                    "The persisted manuscript reviewer package still contains an "
                    "open major-revision or reject-level finding."
                ),
                evidence_refs=["reviewer_report.json"],
                remediation=(
                    "Resolve or explicitly adjudicate every major finding and regenerate "
                    "the reviewer receipt before human publication review."
                ),
            )
        )
    if not display_complete and display_errors:
        findings.append(
            ScientificReadinessFinding(
                code="PUBLICATION_DISPLAY_SUITE_INCOMPLETE",
                domain="analysis",
                severity="major",
                message="The article-level result display suite is incomplete.",
                evidence_refs=["display_suite_audit.json"],
                remediation="Repair the named display-suite defects from the owner audit.",
            )
        )
    duplicate_codes = {
        "TOP_JOURNAL_LITERATURE_SEARCH_NOT_ESTABLISHED",
        "FINAL_PLAN_LITERATURE_BINDING_INCOMPLETE",
        "ARTICLE_DISPLAY_SUITE_INCOMPLETE",
        "INDEPENDENT_SCIENTIFIC_REVIEW_NOT_CLOSED",
    }
    # These findings limit publication authority, not the validity of the
    # executed, authorized estimand. Unknown scientific defects stay in analysis.
    paper_codes = {"FORMAL_PREREGISTRATION_NOT_ESTABLISHED", "ROBUSTNESS_AXES_TOO_NARROW"}
    layout_only_figure_qa = bool(
        axes.get("publication_figure_visual_qa_layout_only_failure") is True
        and not axes.get("publication_figure_visual_qa_data_error_count")
    )
    for item in raw_maturity_findings[:30]:
        if not isinstance(item, Mapping):
            continue
        code = _text(item.get("code"), 160)
        severity = _text(item.get("severity"), 20)
        if code in duplicate_codes or severity not in {"blocker", "major", "minor"}:
            continue
        evidence_refs = [
            _text(value, 240)
            for value in list(item.get("evidence_refs") or [])[:20]
            if _text(value, 240)
        ]
        is_layout_only_fig = (
            code == "PUBLICATION_FIGURE_VISUAL_QA_NOT_PASSED" and layout_only_figure_qa
        )
        findings.append(
            ScientificReadinessFinding(
                code=code or "SCIENTIFIC_MATURITY_FINDING",
                domain=(
                    "manuscript"
                    if item.get("dimension") in {"novelty", "manuscript"}
                    or code in paper_codes
                    or is_layout_only_fig
                    else "analysis"
                ),
                severity="major" if is_layout_only_fig and severity == "blocker" else severity,
                message=_text(item.get("message"), 1_000),
                evidence_refs=evidence_refs,
                remediation=_text(item.get("remediation"), 1_000),
                requires_user_authorization=bool(
                    item.get("requires_user_authorization")
                ),
                authorization_question=(
                    _text(item.get("authorization_question"), 1_000) or None
                ),
            )
        )
    analysis_findings = [finding for finding in findings if finding.domain == "analysis"]
    maturity_blocker = any(finding.severity == "blocker" for finding in analysis_findings)
    maturity_major = any(finding.severity == "major" for finding in analysis_findings)
    blocked = (
        not analysis_validated
        or maturity_blocker
    )
    domain_state: DomainState = (
        "blocked" if blocked else ("review_required" if maturity_major else "passed")
    )
    domain = ScientificDomainReadiness(
        domain="analysis",
        status=domain_state,
        summary=(
            "Automated analysis validation passed with no open analysis findings."
            if domain_state == "passed"
            else (
                "The analysis is technically valid but requires major scientific revision."
                if domain_state == "review_required"
                else (
                    "Analysis completion has not been confirmed; the scientific assessment remains open."
                    if axes.get("execution_complete") is not True
                    else "Analysis completion does not establish validation or close open scientific design issues."
                )
            )
        ),
        evidence_refs=[
            "run_status.json",
            "reviewer_report.json",
            "scientific_maturity_audit.json",
        ],
    )
    return (
        domain,
        findings,
        {
            "analysis_validated": analysis_validated,
            "reviewer_recommendation": recommendation or "not_available",
            "reviewer_major_or_reject_count": major_count,
            "display_suite_complete": display_complete,
            "display_suite_errors": display_errors,
            "scientific_maturity_status": maturity_status or "not_available",
            "scientific_maturity_score": maturity_score,
            "scientific_maturity_dimension_scores": maturity.get("dimension_scores"),
            "user_authorization_requests": [
                {
                    "code": finding.code,
                    "question": finding.authorization_question,
                }
                for finding in findings
                if finding.domain == "analysis" and finding.requires_user_authorization
                and finding.authorization_question
            ],
        },
    )


def _manuscript_status(
    run_dir: Path | None,
    axes: Mapping[str, Any],
) -> tuple[ScientificDomainReadiness, list[ScientificReadinessFinding], dict[str, Any]]:
    checklist = _read_json(run_dir, "reporting_checklist_strobe.json")
    raw_items = checklist.get("items")
    raw_items = raw_items if isinstance(raw_items, list) else []
    addressed_items: list[str] = []
    researcher_to_complete_items: list[str] = []
    researcher_to_complete_details: list[dict[str, Any]] = []
    open_items: list[str] = []
    not_applicable_items: list[str] = []
    for item in raw_items:
        if not isinstance(item, Mapping):
            continue
        item_id = _text(item.get("item_id"), 40)
        status = _text(item.get("status"), 40).lower()
        if status in {"addressed", "complete", "completed"}:
            addressed_items.append(item_id)
        elif status in {"not_applicable", "na"}:
            not_applicable_items.append(item_id)
        elif status in {"researcher_to_complete", "researcher-to-complete"}:
            researcher_to_complete_items.append(item_id)
            researcher_to_complete_details.append(
                {
                    "item_id": item_id,
                    "section": _text(item.get("section"), 120) or None,
                    "statement": _text(item.get("statement"), 400) or None,
                    "completion_owner": (
                        _text(item.get("completion_owner"), 160)
                        or "Corresponding author / study investigators"
                    ),
                    "action_required": (
                        _text(item.get("action_required"), 600)
                        or _text(item.get("rationale"), 600)
                        or "Complete and verify this human-disclosure item before submission."
                    ),
                }
            )
        else:
            open_items.append(item_id)

    manuscript_ready = bool(axes.get("manuscript_ready"))
    publication_ready = bool(axes.get("publication_ready"))
    paper_authorized = bool(axes.get("paper_authorized"))
    from easyicu.research_agent.reporting.manuscript_draft_delivery import (
        project_draft_open_editorial_items,
    )

    draft_open_editorial_items = project_draft_open_editorial_items(run_dir, axes)
    draft_with_open_items = (
        bool(axes.get("manuscript_draft_with_open_items"))
        and not manuscript_ready
        and bool(draft_open_editorial_items)
    )
    findings: list[ScientificReadinessFinding] = []
    if draft_with_open_items:
        codes_preview = ", ".join(item["code"] for item in draft_open_editorial_items[:8])
        findings.append(
            ScientificReadinessFinding(
                code="MANUSCRIPT_DRAFT_RESEARCHER_TO_COMPLETE",
                domain="manuscript",
                severity="minor",
                message=(
                    f"Evidence-bound draft delivered with {len(draft_open_editorial_items)} "
                    f"open editorial item(s) marked researcher-to-complete ({codes_preview})."
                ),
                evidence_refs=["manuscript_audit_repair.json"],
                remediation=(
                    "Complete the open editorial items listed in the draft appendix "
                    "before external review or submission."
                ),
            )
        )
    if open_items:
        findings.append(
            ScientificReadinessFinding(
                code="REPORTING_CHECKLIST_ITEMS_OPEN",
                domain="manuscript",
                severity="major",
                message=(
                    f"Reporting checklist status: {len(addressed_items)} addressed, "
                    f"{len(researcher_to_complete_items)} researcher-to-complete, "
                    f"{len(open_items)} still open ({', '.join(open_items)})."
                ),
                evidence_refs=["reporting_checklist_strobe.json"],
                remediation=(
                    "Address each open reporting item with bound evidence or manuscript "
                    "prose, or record an evidence-backed not-applicable decision before "
                    "the researcher revises the draft for submission."
                ),
            )
        )
    if researcher_to_complete_items:
        owners = ", ".join(
            dict.fromkeys(
                row["completion_owner"] for row in researcher_to_complete_details
            )
        )
        actions = "; ".join(
            f"Item {row['item_id']} ({row['completion_owner']}): {row['action_required']}"
            for row in researcher_to_complete_details
        )
        findings.append(
            ScientificReadinessFinding(
                code="REPORTING_CHECKLIST_RESEARCHER_TO_COMPLETE",
                domain="manuscript",
                severity="minor",
                message=(
                    f"Reporting checklist status: {len(addressed_items)} addressed, "
                    f"{len(researcher_to_complete_items)} researcher-to-complete "
                    f"({', '.join(researcher_to_complete_items)}), "
                    f"{len(open_items)} still open. "
                    f"Human disclosure required by: {owners}."
                ),
                evidence_refs=["reporting_checklist_strobe.json"],
                remediation=actions,
            )
        )
    if not (publication_ready and paper_authorized):
        findings.append(
            ScientificReadinessFinding(
                code="PAPER_AUTHORITY_NOT_GRANTED",
                domain="manuscript",
                severity="blocker",
                message=(
                    "An evidence-bound draft exists at most; publication authority has "
                    "not been granted by the Research Agent gates."
                ),
                evidence_refs=["run_status.json", "manifest.json"],
                remediation=(
                    "Close scientific, display, reporting, provenance, and human-review "
                    "gates on one exact run authority before external use."
                ),
            )
        )
    passed = (
        manuscript_ready
        and publication_ready
        and paper_authorized
        and not open_items
        and not researcher_to_complete_items
    )
    human_disclosure_only_pending = (
        manuscript_ready
        and publication_ready
        and paper_authorized
        and not open_items
        and bool(researcher_to_complete_items)
    )
    domain_status: DomainState = (
        "passed"
        if passed
        else ("review_required" if human_disclosure_only_pending else "blocked")
    )
    domain_summary = (
        "The exact run is publication-ready and paper-authorized."
        if passed
        else (
            "Automated reporting items are closed, but researcher-to-complete "
            "disclosure items remain before submission."
            if human_disclosure_only_pending
            else (
                "Evidence-bound draft delivered with editorial items marked "
                "researcher-to-complete; publication authority has not been granted."
                if draft_with_open_items
                else "Draft generation is not equivalent to publication readiness."
            )
        )
    )
    domain_refs = ["run_status.json", "reporting_checklist_strobe.json"]
    if draft_with_open_items:
        domain_refs.append("manuscript_audit_repair.json")
    domain = ScientificDomainReadiness(
        domain="manuscript",
        status=domain_status,
        summary=domain_summary,
        evidence_refs=domain_refs,
    )
    return (
        domain,
        findings,
        {
            "evidence_bound_draft_generated": manuscript_ready,
            "evidence_bound_draft_available": manuscript_ready or draft_with_open_items,
            "draft_with_open_items": draft_with_open_items,
            "publication_ready": publication_ready,
            "paper_authorized": paper_authorized,
            "open_reporting_items": open_items,
            "n_researcher_to_complete": (
                len(researcher_to_complete_items) + len(draft_open_editorial_items)
            ),
            "draft_researcher_to_complete": {
                "n_items": len(draft_open_editorial_items),
                "items": draft_open_editorial_items,
            },
            "reporting_checklist": {
                "n_addressed": len(addressed_items),
                "n_researcher_to_complete": len(researcher_to_complete_items),
                "n_open": len(open_items),
                "n_not_applicable": len(not_applicable_items),
                "addressed_item_ids": addressed_items,
                "researcher_to_complete_item_ids": researcher_to_complete_items,
                "open_item_ids": open_items,
                "not_applicable_item_ids": not_applicable_items,
                "researcher_to_complete_items": researcher_to_complete_details,
            },
        },
    )


def build_scientific_readiness_projection(
    *,
    run_id: Any,
    run_dir: Path | None,
    axes: Mapping[str, Any],
    literature_evidence: Mapping[str, Any],
    study: Mapping[str, Any],
) -> ScientificReadinessProjection:
    """Compile source-owner receipts without creating a new readiness verdict."""

    idea_handoff = study.get("idea_handoff")
    idea_handoff = idea_handoff if isinstance(idea_handoff, Mapping) else {}
    pieces = [
        _idea_status(idea_handoff),
        _literature_status(literature_evidence),
        _data_status(run_dir),
        _analysis_status(run_dir, axes),
        _manuscript_status(run_dir, axes),
    ]
    domains = [piece[0] for piece in pieces]
    findings = [finding for piece in pieces for finding in piece[1]]
    # A manuscript receipt cannot hide paper findings projected from maturity
    # or reviewer artifacts, even if the supplied axes say it is ready.
    manuscript_findings = [finding for finding in findings if finding.domain == "manuscript"]
    if manuscript_findings and domains[-1].status == "passed":
        domains[-1] = domains[-1].model_copy(update={
            "status": "blocked" if any(finding.severity == "blocker" for finding in manuscript_findings) else "review_required",
            "summary": "Paper review findings remain open.",
        })
    facts = {
        domain.domain: piece[2] for domain, piece in zip(domains, pieces, strict=True)
    }
    facts["manuscript"]["user_authorization_requests"] = [
        {"code": finding.code, "question": finding.authorization_question}
        for finding in manuscript_findings
        if finding.requires_user_authorization and finding.authorization_question
    ]
    publication_ready = bool(axes.get("publication_ready"))
    paper_authorized = bool(axes.get("paper_authorized"))
    analysis_validated = bool(axes.get("analysis_validated"))
    manuscript_ready = bool(axes.get("manuscript_ready"))
    if publication_ready and paper_authorized and not findings:
        status = "publication_ready"
        claim_ceiling = "reportable"
    elif (
        manuscript_ready
        and analysis_validated
        and not any(finding.severity == "blocker" for finding in findings)
    ):
        status = "ready_for_human_review"
        claim_ceiling = "analysis_only"
    elif analysis_validated:
        status = "analysis_only"
        claim_ceiling = "analysis_only"
    else:
        status = "blocked"
        claim_ceiling = "unsupported"
    # A context label or an unregistered working file is not a reader link.
    # Use the preview owner's unique, digest-verified join and the consumer's
    # reference budgets; preserve findings even when no artifact can be cited.
    references = [ref for row in [*domains, *findings[:40]] for ref in row.evidence_refs[:8]]
    registered = {
        row["reference"] for row in project_review_evidence_refs(run_dir, references)[:40]
    } if run_dir is not None else set()
    domains = [row.model_copy(update={"evidence_refs": list(dict.fromkeys(
        ref for ref in row.evidence_refs[:8] if ref in registered
    ))}) for row in domains]
    findings = [row.model_copy(update={"evidence_refs": list(dict.fromkeys(
        ref for ref in row.evidence_refs[:8] if index < 40 and ref in registered
    ))}) for index, row in enumerate(findings)]
    return ScientificReadinessProjection(
        run_id=_text(run_id, 160) or "unknown_run",
        status=status,
        claim_ceiling=claim_ceiling,
        publication_ready=publication_ready,
        paper_authorized=paper_authorized,
        domains=domains,
        findings=findings,
        facts=facts,
    )


__all__ = [
    "ScientificDomainReadiness",
    "ScientificReadinessFinding",
    "ScientificReadinessProjection",
    "build_scientific_readiness_projection",
]
