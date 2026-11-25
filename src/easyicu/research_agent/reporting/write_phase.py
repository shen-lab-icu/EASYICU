"""[Layer 4: Evidence & Provenance / Layer 2: LLM Orchestration]
Write phase for the EasyICU research-agent pipeline.

This module is callable as ``run_write_phase(pipeline, ...)``. It reads
configuration and collaborators from the pipeline instance, matching the
``execution/phase.py`` free-function pattern, and returns the existing
``WritePhaseResult`` boundary object.

Boundary contract: consumes ``PlanPhaseResult`` + ``ExecutePhaseResult``
and emits ``WritePhaseResult``. The dataclasses live in ``contracts.py`` so
all phase modules share one handoff vocabulary.
"""

from __future__ import annotations
from easyicu.synthetic_source_provenance import write_report

import json
import re
import hashlib
from functools import cache, partial
from pathlib import Path
from dataclasses import dataclass, field as dataclass_field, replace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ..agents.core import CriticAgent, ManuscriptAgent
from ..audits.envelope_consumers import RegisteredOutputEnvelopeConsumer
from .bibtex import render_bibtex
from .descriptive_report_facts import (
    release_report_fact_labels,
    compile_primary_counts_only_report_facts,
    place_descriptive_report_facts,
    render_descriptive_report_claims,
    take_question_fact_tokens,
    writer_question_coverage,
)
from .manuscript_answer_coverage import bind_with_reader_coverage
from ..review.causal_audit import run_causal_audit
from ..contracts.runtime import (
    ValidationFinding,
    ExecutePhaseResult,
    PlanPhaseResult,
    WritePhaseResult,
)
from ..authority.evidence_store import (
    EvidenceEnforcementError,
    EvidenceEnforcementMode,
    sha256_of_file,
)
from ..authority.evidence_snapshot import EvidenceAuthorityIntegrityError, load_current_evidence_snapshot
from ..authority.manuscript_claim_policy import (
    missing_scientific_claims_in_results,
    place_scientific_claim_tokens_in_results,
)
from ..authority.reader_numeric_display import round_reader_numeric_display
from ..bounded_repair import RepairFeedback
from ..authority.runtime_artifacts import (
    current_step_records,
    verified_run_evidence_path,
)
from ..figures.skill import PublicationFigureSkill
from ..publication_skills import compile_publication_skill_activation
from .completion import MANUSCRIPT_TABLE_PROJECTION_BLOCKED, TABLE_PROJECTION_FORWARD_ACTION
from .latex import scaffold_to_latex
from .manuscript_tables import (
    ManuscriptTablePopulationMismatchError,
    ManuscriptTableProjectionError,
    ReaderTableCallout,
    build_manuscript_tables,
    declared_table_callouts,
    extract_primary_analysis_n,
    reader_table_digest,
    validate_manuscript_exposure_labels,
)
from .manuscript_figures import (
    ManuscriptFigureProjectionError,
    ReaderFigureCallout,
    build_manuscript_figures,
    declared_figure_callouts,
    project_figure_reader_labels,
    reader_figure_digest,
    register_manuscript_figure_projection,
    select_figure_exports,
)
from .publication_disclosure_review import persist_publication_disclosure_review
from .manuscript_literature import (
    audit_manuscript_literature,
    drop_unverified_literature_citations,
    normalize_literature_citation_wrappers,
    remove_sentences_with_unknown_literature_keys,
    repair_evidence_ids_mistyped_as_literature,
    repair_missing_context_section_citations,
    repair_missing_methods_method_citation,
    render_writer_literature_digest,
    verified_literature_bundle,
)
from .manuscript_quality import (
    ManuscriptQualityFinding,
    audit_manuscript_quality,
    expected_manuscript_display_labels,
    render_reader_manuscript,
)
from .manuscript_baseline import baseline_reporting_mentions
from .manuscript_audit_repair import (
    EVIDENCE_REMOVAL,
    FILTER_FINDING_CODES,
    NUMERIC_REMOVAL,
    UnregisteredEvidence,
    adjudicate_registered_sentences,
    preserve_bound_on_error,
    integrity_diagnostics,
    rejected_bound_manuscript,
    clean_strict_editorial_prose,
    enforce_after_evidence_removals,
    enforce_outside_stale_evidence,
    numeric_removal_feedback,
    reader_label_excerpts,
    remove_unsupported_editorial_prose,
    removal_losses,
    require_stale_citation_section_tokens,
    scaffold_without_removed_sentences,
    sentence_key,
    unregistered_evidence_feedback,
)
from .manuscript_labels import (
    CJK_READER_LABEL, MISSING_CATEGORY_DEFINITION, MISSING_READER_LABEL, RAW_READER_LABEL,
    UNREGISTERED_READER_CODE, ReaderLabelFinding,
    RegisteredLabelSpans,
    audit_reader_display_labels, normalize_paper_language, paper_display_text_projector,
    paper_language_display_labels, reader_claim_labels, replace_registered_reader_codes,
)
from .manuscript_finding_classes import (
    ADVISORY_STYLE_CODES,
    CAUSAL_ASSOCIATIONAL_CLAIM, CLINICAL_RECOMMENDATION, CRITIC_REVIEW_UNAVAILABLE, CRITIC_RESULT_CONCERN,
    CRITIQUE_UNCLASSIFIED, FINDING_INTEGRITY_BREACH, NUMERIC_PROVENANCE_FAILED, REGISTERED_LABEL_REPLACED,
    UNSUPPORTED_RESULT_CLAIM, UNVERIFIED_EVIDENCE, apply_binding_findings_to_critique,
    classify_finding, classify_finding_code,
    editorial_excerpt_hash, extract_bound_numeric_literals, is_writer_fallback_literature_pending,
)
from .manuscript_source_name import (
    ensure_registered_source_database_facts,
    mask_registered_demo_identifier,
    registered_demo_source,
    registered_source_database_name,
    strip_writer_demo_source_fields,
)
from .manuscript_surface import (
    _EVIDENCE_LINK_RE,
    repair_filtered_section_openers,
    write_manuscript_audit_appendix,
)
from .administrative_authority import load_manuscript_administrative_authority
from .manuscript_surface import place_executed_model_disclosure
from .manuscript_provenance import (
    ManuscriptProvenanceError,
)
from .manuscript_reader import (
    ManuscriptRegisteredLabelLeak, build_manuscript_reader, project_and_audit_reader_displays,
)
from .manuscript_projection import project_owner_issued_manuscript_claims, with_absent_target_repairs
from .manuscript_result_facts import (
    record_result_facts,
    result_fact_carriage,
    result_fact_rows,
)
from .manuscript_result_structure import planned_result_roles
from .novelty_positioning import build_unsigned_novelty_positioning_packet
from ..literature import LiteratureAgent, LiteratureBundle
from ..orchestration.profiles import is_paper_facing_profile
from ..providers.mocks import MockLLMClient
from ..providers.prompt_budget import budgeted_vlm_client
from .manuscript_post import (
    PREDICTION_SENTENCE_REPLACED,
    _apply_writer_evidence_repair_decisions,
    _writer_repair_target_span,
    bind_numeric_values,
    drop_untraceable_numeric_sentences,
    enforce_writer_claim_language,
    _demote_unresolved_evidence_placeholders,
    _remove_tbd_sentences,
    _remove_unregistered_evidence_placeholders,
    _repair_common_writer_citation_omissions,
    _repair_common_writer_placeholders,
    rebind_prediction_metric_citations,
    repair_miscited_numeric_citations,
    repair_single_variant_robustness_metric_prose,
)
from .population_selection import (
    POPULATION_STATEMENT_NOT_HOST_CITED,
    AnalyzedPopulation,
    analyzed_population,
)
from .readiness import _is_cosmetic_visual_error, current_validation_findings, execution_gate_status
from .writer_evidence import (
    _preferred_writer_evidence_names,
    _render_writer_evidence_digest,
    _render_writer_evidence_digest_v2,
    repair_writer_sensitivity_counts,
)
from .manuscript_state import (
    MANIFEST_COMMENT_RE as _MANIFEST_COMMENT_RE,
)
from .manuscript_state import (
    BlockedBody,
    ManuscriptState,
    persist_manuscript_critique as _persist_manuscript_critique,
    render_not_generated,
)
from .manuscript_repair_pass import ManuscriptRepairPass
from .manuscript_method_facts import (
    audit_bound_source_method_facts,
    method_fact_binding,
    place_manuscript_method_facts,
    prepare_baseline_availability,
    project_source_method_facts,
)
from .benchmark_report_facts import (
    benchmark_limitations_audit,
    benchmark_window_limitations,
)
from .plan_review_limitations import (
    PLAN_REVIEW_OUTCOME_RESULT_MISSING,
    audit_bound_plan_review_limitations,
    audit_reported_review_outcomes,
    writer_plan_review_limitations,
)
from .writer_evidence_repair import decide_writer_evidence_repairs
from ..contracts.control_signals import ProgressControlSignal
from .writer_stop import (
    persist_writer_request_receipts, typed_writer_failure, write_writer_failure_receipt, writer_failure_detail,
)
from ..replication.notebook import (
    NotebookStep,
    build_notebook,
    build_requirements_lockfile,
    write_notebook,
)
from .reporting_checklist import persist_reporting_checklists
from .reviewer import derive_reviewer_primary_result_bindings, run_reviewer_round
from ..schema import AnalysisPlan, CritiqueReport, EvidenceRef, ManuscriptDraftPacket, ResearchContext
from .side_findings import collect_side_findings
from ..robustness.panel import load_robustness_panel
from ..gates.figure_egress import (
    FigureEgressReceiptError,
    register_figure_egress_receipt,
)
from ..gates.visual_qa import VLMVisualQAAdapter, VisualQAAuditor
from .pdf_render import render_pdf_for_run
from .prediction_report_facts import audit_registered_manuscript_numeric_claims


class RuntimeProvenanceMismatchError(RuntimeError):
    """Docker steps disagree about the immutable execution environment."""


def _latex_figure_paths(
    evidence_records: Sequence[Any],
    *,
    run_dir: Optional[Path] = None,
) -> Tuple[List[Tuple[str, str]], Tuple[str, ...]]:
    """Compatibility export selector; production uses the typed projection."""
    if run_dir is None:
        records, omitted = select_figure_exports(evidence_records)
        return [(record.evidence_id, record.relative_path) for record in records], omitted
    projection = build_manuscript_figures(
        evidence_records=evidence_records, run_dir=run_dir,
    )
    return [
        (figure.caption, figure.relative_path) for figure in projection.figures
    ], projection.omitted_evidence_ids


def _manuscript_repair_pass() -> ManuscriptRepairPass:
    """Resolve collaborators at call time so tests and hosts may replace them."""

    return ManuscriptRepairPass(
        decision_provider=decide_writer_evidence_repairs,
        decision_applier=_apply_writer_evidence_repair_decisions,
        target_locator=_writer_repair_target_span,
    )


def _repair_rejected_writer_sentences(
    scaffold: str,
    *,
    llm: Any,
    evidence_ids: Sequence[str],
    evidence_digest: Optional[str],
    rejected_sentences: Sequence[str],
    scientific_claims: Dict[str, str],
    claim_required_sentences: Sequence[str],
    allowed_claim_refs: Sequence[str],
    language: str,
) -> tuple[str, List[Dict[str, object]], Optional[Dict[str, Any]]]:
    """Compatibility seam for callers of the former write-phase helper."""

    return _manuscript_repair_pass().repair_rejected(
        scaffold,
        llm=llm,
        evidence_ids=evidence_ids,
        evidence_digest=evidence_digest,
        rejected_sentences=rejected_sentences,
        scientific_claims=scientific_claims,
        claim_required_sentences=claim_required_sentences,
        allowed_claim_refs=allowed_claim_refs,
        language=language,
    )


def _drop_residual_strict_writer_sentences(
    scaffold: str,
    *,
    enforce_scaffold: Callable[[str], object],
) -> tuple[str, List[Dict[str, object]], Optional[Dict[str, Any]]]:
    """Compatibility seam for callers of the former write-phase helper."""

    return _manuscript_repair_pass().drop_residual(
        scaffold,
        enforce_scaffold=enforce_scaffold,
    )


_DEVELOPMENT_MUTABLE_PROVENANCE_FIELDS = frozenset(
    {
        "image_reference",
        "image_id",
        "repo_digests",
        "requirements_sha256",
        "execution_kernel_identity_sha256",
        "execution_kernel_source_sha256",
        "execution_kernel_files_sha256",
        "execution_kernel_file_count",
    }
)


def demote_cosmetic_publication_visual_findings(
    findings: Sequence[ValidationFinding],
) -> List[ValidationFinding]:
    """Demote only the cosmetic visual errors on the publication bundle.

    This used to demote *every* ``error`` from the final publication audit,
    and it ran before readiness — so ``readiness._is_cosmetic_visual_error``,
    which exists precisely to separate a text-spacing nit from a blank,
    cropped, unreadable or numerically inconsistent figure, never saw the
    original severity. A genuinely broken publication figure reached the
    readiness gate as a warning and could no longer block ``manuscript_ready``.

    Reusing the readiness predicate keeps one rule instead of two.
    """

    return [
        (
            finding.model_copy(update={"severity": "warning"})
            if _is_cosmetic_visual_error(finding)
            else finding
        )
        for finding in findings
    ]


def _runtime_dependency_rows(lock_bytes: bytes) -> Tuple[str, ...]:
    """Return only installable dependency pins from a runner lock."""

    return tuple(
        line.strip()
        for line in lock_bytes.decode("utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )


def _runtime_snapshot_entries(run_dir: Path) -> List[Dict[str, Any]]:
    """Load and self-validate every per-step Docker runtime snapshot."""

    lock_paths = sorted(run_dir.glob("steps/*/outputs/runner_requirements.lock.txt"))
    provenance_paths = sorted(run_dir.glob("steps/*/outputs/runner_provenance.json"))
    if not lock_paths and not provenance_paths:
        return []
    lock_by_parent = {path.parent.resolve(): path for path in lock_paths}
    provenance_by_parent = {path.parent.resolve(): path for path in provenance_paths}
    if set(lock_by_parent) != set(provenance_by_parent):
        raise RuntimeProvenanceMismatchError(
            "Docker runtime provenance is incomplete: every step output must "
            "contain both runner_requirements.lock.txt and runner_provenance.json"
        )

    entries: List[Dict[str, Any]] = []
    for parent in sorted(lock_by_parent, key=str):
        lock_path = lock_by_parent[parent]
        provenance_path = provenance_by_parent[parent]
        lock_bytes = lock_path.read_bytes()
        try:
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeProvenanceMismatchError(
                f"Invalid Docker runtime provenance: {provenance_path}"
            ) from exc
        if not isinstance(provenance, dict):
            raise RuntimeProvenanceMismatchError(
                f"Docker runtime provenance must be an object: {provenance_path}"
            )
        expected_lock_sha = provenance.get("requirements_sha256")
        actual_lock_sha = hashlib.sha256(lock_bytes).hexdigest()
        if expected_lock_sha != actual_lock_sha:
            raise RuntimeProvenanceMismatchError(
                f"Docker runtime lock hash mismatch for {lock_path}"
            )
        if provenance.get("runtime") != "docker" or provenance.get("network") != "none":
            raise RuntimeProvenanceMismatchError(
                f"Unsafe Docker runtime provenance for {provenance_path}"
            )
        canonical_provenance = json.dumps(
            provenance, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        entries.append(
            {
                "step_id": lock_path.parents[1].name,
                "lock_path": lock_path,
                "lock_bytes": lock_bytes,
                "lock_sha256": actual_lock_sha,
                "dependency_rows": _runtime_dependency_rows(lock_bytes),
                "provenance_path": provenance_path,
                "provenance": provenance,
                "canonical_provenance": canonical_provenance,
                "provenance_sha256": hashlib.sha256(
                    canonical_provenance.encode("utf-8")
                ).hexdigest(),
            }
        )
    return entries


def _validated_runtime_lock(
    run_dir: Path,
    *,
    allow_development_lineage: bool = False,
) -> Optional[Path]:
    """Return one runner lock after enforcing paper or development provenance.

    Paper-facing/default runs require byte-identical locks and provenance for
    every step. An explicitly non-paper development diagnostic may span images
    while framework fixes are tested, but only when package pins and all
    non-source runtime controls remain identical. Image and execution-kernel
    source fingerprints may change because they identify the framework build,
    not the installed dependency set or sandbox policy. The newest step lock
    is then selected for the diagnostic notebook and the full lineage is
    recorded separately by :func:`_write_development_runtime_lineage`.
    """

    entries = _runtime_snapshot_entries(run_dir)
    if not entries:
        return None

    reference = entries[0]
    reference_stable_provenance = {
        key: value
        for key, value in reference["provenance"].items()
        if key not in _DEVELOPMENT_MUTABLE_PROVENANCE_FIELDS
    }
    development_mismatch = False
    for entry in entries[1:]:
        exact_match = (
            entry["lock_bytes"] == reference["lock_bytes"]
            and entry["canonical_provenance"] == reference["canonical_provenance"]
        )
        if exact_match:
            continue
        if not allow_development_lineage:
            raise RuntimeProvenanceMismatchError(
                "Docker steps used inconsistent image provenance or dependency locks"
            )
        development_mismatch = True
        stable_provenance = {
            key: value
            for key, value in entry["provenance"].items()
            if key not in _DEVELOPMENT_MUTABLE_PROVENANCE_FIELDS
        }
        if (
            entry["dependency_rows"] != reference["dependency_rows"]
            or stable_provenance != reference_stable_provenance
        ):
            raise RuntimeProvenanceMismatchError(
                "Development resume changed dependency pins or immutable Docker "
                "runtime controls"
            )
    return entries[-1]["lock_path"] if development_mismatch else entries[0]["lock_path"]


def _write_development_runtime_lineage(run_dir: Path) -> Path:
    """Persist the exact multi-image lineage for a non-paper diagnostic run."""

    entries = _runtime_snapshot_entries(run_dir)
    if not entries:
        raise RuntimeProvenanceMismatchError(
            "Development runtime lineage requires Docker step snapshots"
        )
    selected = entries[-1]
    payload = {
        "schema_version": "easyicu.development_runtime_lineage/1",
        "paper_authority": False,
        "diagnostic_only": True,
        "mixed_runtime_snapshots": len(
            {entry["provenance_sha256"] for entry in entries}
        )
        > 1,
        "selected_notebook_lock": str(selected["lock_path"].relative_to(run_dir)),
        "selected_notebook_lock_sha256": selected["lock_sha256"],
        "steps": [
            {
                "step_id": entry["step_id"],
                "lock_path": str(entry["lock_path"].relative_to(run_dir)),
                "lock_sha256": entry["lock_sha256"],
                "dependency_rows_sha256": hashlib.sha256(
                    "\n".join(entry["dependency_rows"]).encode("utf-8")
                ).hexdigest(),
                "provenance_path": str(entry["provenance_path"].relative_to(run_dir)),
                "provenance_sha256": entry["provenance_sha256"],
                "provenance": entry["provenance"],
            }
            for entry in entries
        ],
    }
    lineage_path = run_dir / "development_runtime_lineage.json"
    lineage_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return lineage_path


def _assert_registered_runtime_lock_matches(evidence: Any, lockfile_path: Path) -> None:
    existing = evidence.get("requirements_lockfile")
    if existing is not None and existing.sha256 != sha256_of_file(lockfile_path):
        raise RuntimeProvenanceMismatchError(
            "Resume produced a requirements.lock.txt that differs from the "
            "already registered requirements_lockfile evidence"
        )


def _failed_step_labels_from_execution_gate(
    execution_gate: Dict[str, Any],
) -> Tuple[str, ...]:
    """Return human-readable failed/missing step labels for probe banners."""
    labels: List[str] = []
    for step_id in execution_gate.get("missing_steps") or []:
        labels.append(f"{step_id} (missing)")
    for item in execution_gate.get("failed_steps") or []:
        if isinstance(item, dict):
            step_id = item.get("step_id") or "unknown"
            status = item.get("status") or "failed"
            labels.append(f"{step_id} ({status})")
        else:
            labels.append(str(item))
    return tuple(labels)


def _writer_probe_banner(failed_steps: Sequence[str]) -> str:
    failed_text = ", ".join(failed_steps) if failed_steps else "unknown"
    return (
        "> ⚠️ DIAGNOSTIC PROBE ONLY — execution gate did not pass.\n"
        "> This draft was forced through for engineering triage. It is NOT\n"
        "> a reproducible analytic result, MUST NOT be cited, and SHOULD NOT\n"
        "> be used as a manuscript scaffold for publication.\n"
        f"> Failed steps: {failed_text}"
    )


def _manifest_comment_counts(text: str) -> Dict[str, int]:
    counts = {"warning": 0, "error": 0}
    for match in _MANIFEST_COMMENT_RE.finditer(text or ""):
        level = match.group("level").lower()
        counts[level] = counts.get(level, 0) + 1
    return counts


def _has_substantive_manuscript_text(text: str) -> bool:
    stripped = re.sub(r"<!--.*?-->", "", text or "", flags=re.S).strip()
    if not stripped:
        return False
    prose_lines = [
        line.strip()
        for line in stripped.splitlines()
        if line.strip() and not line.lstrip().startswith(("#", "[", "|", "<!--"))
    ]
    return any(re.search(r"[A-Za-z0-9]", line) for line in prose_lines)


def _blocked_manuscript_critique(
    reason: str,
    *,
    unsupported_claims: Sequence[str] = (),
    suggested_repairs: Sequence[str] = (),
) -> CritiqueReport:
    """Build an explicit non-passing review when no valid review is possible."""

    return CritiqueReport(
        status="blocked",
        reviewer="PipelineCritiqueFailSafe",
        concerns=[reason],
        unsupported_claims=list(unsupported_claims),
        suggested_repairs=list(suggested_repairs)
        or ["Resolve the blocking condition and rerun manuscript review."],
    )


def _review_manuscript_with_fail_safe(
    critic: CriticAgent,
    *,
    scaffold: str,
    available_evidence_ids: Sequence[str],
) -> Tuple[CritiqueReport, Optional[str]]:
    """Review a manuscript without ever converting a critic failure to pass."""

    try:
        return (
            critic.review_manuscript(
                scaffold=scaffold,
                available_evidence_ids=available_evidence_ids,
            ),
            None,
        )
    except Exception as exc:
        exception_type = type(exc).__name__
        return (
            _blocked_manuscript_critique(
                "CriticAgent could not complete manuscript review "
                f"({exception_type}); no passing review decision is available.",
                suggested_repairs=[
                    "Restore the manuscript critic and rerun review before treating "
                    "the manuscript as ready."
                ],
            ),
            exception_type,
        )


def _classify_critic_review(critic, bound, evidence_names):
    critique, error = _review_manuscript_with_fail_safe(
        critic, scaffold=bound, available_evidence_ids=evidence_names,
    )
    if error:
        return bound, critique, error, (RepairFeedback(CRITIC_REVIEW_UNAVAILABLE, "manuscript"),), ()
    if critique.missing_evidence_refs:
        return bound, critique, error, (), (UNVERIFIED_EVIDENCE,)
    other_concerns = set(critique.concerns) - {CRITIC_RESULT_CONCERN}
    cleaned, changes = remove_unsupported_editorial_prose(bound, critique.unsupported_claims)
    if changes and not other_concerns:
        return cleaned, critique.model_copy(update={"unsupported_claims": []}), error, changes, ()
    if critique.unsupported_claims:
        return bound, critique, error, (), (UNSUPPORTED_RESULT_CLAIM,)
    if critique.status != "pass":
        return bound, critique, error, (), (CRITIQUE_UNCLASSIFIED,)
    return bound, critique, error, (), ()


def _persist_manuscript_quality_artifacts(
    *,
    bound: str,
    bound_evidence_id: str,
    run_dir: Path,
    evidence: Any,
    findings: List[ValidationFinding],
    expected_display_labels: Sequence[str] = (),
    reader_display_labels: Mapping[str, str] | None = None,
    expected_baseline_mentions: Mapping[str, Sequence[str]] | None = None,
    expected_primary_result_facts: Sequence = (),
    analysis_plan: AnalysisPlan | None = None,
    registered_diagnostic_kinds: Sequence[str] | frozenset[str] | set[str] | None = None,
    context: ResearchContext | None = None,
    publish_reader: bool = True,
    review_findings: list[ManuscriptQualityFinding] | None = None,
) -> tuple[ManuscriptQualityFinding, ...]:
    """Persist a non-authoritative reader view and its deterministic audit."""

    from .manuscript_finding_classes import LANDMARK_REGISTRATION_MISSING

    audit = audit_manuscript_quality(
        bound,
        analysis_plan=analysis_plan,
        require_section_completeness=True,
        expected_primary_result_facts=expected_primary_result_facts,
        expected_display_labels=expected_display_labels,
        reader_display_labels=reader_display_labels,
        expected_baseline_mentions=expected_baseline_mentions,
        registered_diagnostic_kinds=registered_diagnostic_kinds,
        context=context,
    )
    if any(
        item.validator == "manuscript_figure_projection"
        and (item.detail or {}).get("reason_code") == LANDMARK_REGISTRATION_MISSING
        for item in findings
    ):
        audit = replace(audit, status="changes_required", findings=(*audit.findings, ManuscriptQualityFinding(
            code=LANDMARK_REGISTRATION_MISSING, severity="error", section="Figures",
            message="The cohort flow figure requires a registered landmark and observation clock.",
        )))
    quality_audit_path = run_dir / "manuscript_quality_audit.json"
    quality_audit_path.write_text(
        json.dumps(
            audit.to_dict(),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    reader_path = run_dir / "manuscript_reader.md"
    if publish_reader:
        reader_path.write_text(render_reader_manuscript(bound), encoding="utf-8")
    audit_record = evidence.register_file(
        kind="log",
        description=(
            "Deterministic reader-facing manuscript structure, terminology, "
            "and cross-section consistency audit."
        ),
        source_path=quality_audit_path,
        evidence_id="manuscript_quality_audit",
        producer="pipeline",
        generation_mode="system",
        on_sha_change="new_id",
    )
    audit_ids = [audit_record.evidence_id]
    if publish_reader:
        reader_record = evidence.register_file(
            kind="log",
            description=(
                "Non-authoritative reader view with audit links and numeric claim "
                "footnotes removed; the bound manuscript remains authoritative."
            ),
            source_path=reader_path,
            evidence_id="manuscript_reader",
            producer="pipeline",
            generation_mode="system",
            metadata={
                "authoritative_manuscript": False,
                "source_evidence_id": bound_evidence_id,
                "source_sha256": audit.source_sha256,
            },
            on_sha_change="new_id",
        )
        audit_ids.append(reader_record.evidence_id)
    if review_findings is not None:
        review_findings.extend(audit.findings)
    errors = tuple(item for item in audit.findings if item.severity == "error")
    style = [item for item in audit.findings if item.code in ADVISORY_STYLE_CODES]
    required = [item for item in errors if item.code not in ADVISORY_STYLE_CODES]
    if errors or style:
        findings.append(
            ValidationFinding(
                validator="manuscript_quality",
                severity="error" if required else "warning",
                message=(
                    ("Deterministic manuscript quality audit requires changes: " if required
                     else "Deterministic manuscript quality audit found presentation issues: ")
                    + "; ".join(f"{item.code} ({item.section})" for item in (required or style)[:8])
                ),
                evidence_ids=audit_ids,
                detail=audit.to_dict(),
            )
        )
    return errors


def _persist_manuscript_provenance_artifact(
    *,
    bound: str,
    numeric_binding_map: Mapping[str, Any],
    run_dir: Path,
    evidence: Any,
    findings: List[ValidationFinding],
    plan: AnalysisPlan | None = None,
    literature: LiteratureBundle | None = None,
    evidence_records: Sequence[Any] | None = None,
    untraced_numerics: Sequence[str] | None = None,
    context: ResearchContext | None = None,
    language: str = "en",
) -> None:
    """Persist the path-free number -> JSON -> code/data reader contract."""
    if isinstance(plan, AnalysisPlan) and plan.deliverables is not None:
        if "article_preview" not in plan.deliverables.requested:
            return

    try:
        payload = build_manuscript_reader(
            manuscript=bound,
            evidence=evidence,
            binding_map=numeric_binding_map,
            untraced_numerics=untraced_numerics,
            plan=plan, literature=literature, evidence_records=evidence_records,
            context=context, language=language,
        )
    except ManuscriptProvenanceError as exc:
        findings.append(
            ValidationFinding(
                validator="manuscript_provenance",
                severity="error",
                message=(
                    f"Interactive manuscript provenance could not be verified: {exc}"
                ),
                detail={"unresolved_numeric_claim": exc.numeric_claim} if exc.numeric_claim else {},
            )
        )
        return
    if isinstance(plan, AnalysisPlan):
        from ..canonical_json import canonical_sha256
        from ..contracts.product_files import host_delivery_owners

        plan_payload = plan.model_dump(mode="json")
        if "article_preview" in host_delivery_owners(plan_payload):
            payload["delivery_plan_sha256"] = canonical_sha256(plan_payload)
            payload["delivery_run_id"] = run_dir.name
    path = run_dir / "manuscript_provenance.json"
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    evidence.register_file(
        kind="log",
        description=(
            "Path-free interactive manuscript reader provenance: every bound "
            "number maps to its JSON field and registered code/data artefacts."
        ),
        source_path=path,
        evidence_id="manuscript_provenance",
        producer="pipeline",
        generation_mode="system",
        metadata={
            "schema_version": payload["schema_version"],
            "manuscript_sha256": payload["manuscript_sha256"],
            "claim_ceiling": payload["claim_ceiling"],
        },
        on_sha_change="new_id",
    )


def _persist_reader_artifacts(
    *,
    bound: str,
    numeric_binding_map: Mapping[str, Any],
    run_dir: Path,
    evidence: Any,
    findings: List[ValidationFinding],
    context: ResearchContext | None,
    plan: AnalysisPlan | None,
    literature: LiteratureBundle | None,
    evidence_records: Sequence[Any],
    untraced_numerics: Sequence[str] | None = None,
    language: str = "en",
    bound_path: Path | None = None,
) -> None:
    """Persist what the reader and the signing reviewer read beside the bound text."""

    if bound_path is not None:
        persisted = bound_path.read_bytes()
        if persisted != bound.encode("utf-8"):
            raise EvidenceEnforcementError(
                "MANUSCRIPT_REPAIR_AUTHORITY_CHANGED: the saved body differs from the bound manuscript.",
                detail={"code": "MANUSCRIPT_REPAIR_AUTHORITY_CHANGED"},
            )
        bound = persisted.decode("utf-8")
    _persist_manuscript_provenance_artifact(
        bound=bound, numeric_binding_map=numeric_binding_map, run_dir=run_dir,
        evidence=evidence, findings=findings, plan=plan, literature=literature,
        evidence_records=evidence_records,
        untraced_numerics=untraced_numerics,
        context=context, language=language,
    )
    persist_publication_disclosure_review(
        context=context, plan=plan, evidence_records=evidence_records,
        numeric_binding_map=numeric_binding_map, run_dir=run_dir,
        evidence=evidence, findings=findings,
        language=language,
    )


@dataclass(frozen=True)
class _DraftStageResult:
    """Immutable handoff from manuscript generation to evidence binding."""

    current_verified_evidence_records: Sequence[Any]
    current_evidence_names: Sequence[str]
    manuscript_packet: Optional[ManuscriptDraftPacket]
    writer_error_message: Optional[str]
    scaffold: str
    reader_tables: tuple[ReaderTableCallout, ...] = ()
    reader_figures: tuple[ReaderFigureCallout, ...] = ()
    absent_owner_claim_targets: tuple[Mapping[str, Any], ...] = ()
    unregistered_evidence: tuple[UnregisteredEvidence, ...] = ()
    host_refill_sections: tuple[str, ...] = ()
    writer_failure: Mapping[str, Any] | None = None
    writer_failure_request: dict | None = None
    label_repair_feedback: tuple[RepairFeedback, ...] = ()


@dataclass(frozen=True)
class _BindingStageResult:
    """Immutable handoff from manuscript binding to publication audits."""

    bound: str
    bound_path: Path
    manuscript_critique: CritiqueReport
    primary_result_facts: tuple[Any, ...] = ()
    numeric_binding_map: Mapping[str, Any] = dataclass_field(default_factory=dict)
    untraced_numerics: tuple[str, ...] = ()
    question_coverage_findings: tuple[ValidationFinding, ...] = ()
    filter_feedback: tuple[RepairFeedback, ...] = ()
    filter_loss: tuple[RepairFeedback, ...] = ()
    repair_scaffold: str | None = None
    reader_label_findings: tuple[ReaderLabelFinding, ...] = ()
    review_critique_blocked: bool = False
    editorial_feedback: tuple[RepairFeedback, ...] = ()
    integrity_codes: tuple[str, ...] = ()
    quality_findings: tuple[ManuscriptQualityFinding, ...] | None = None
    quality_source_sha256: str | None = None


def _record_reader_label_findings(
    findings: List[ValidationFinding], label_findings: Sequence[ReaderLabelFinding],
) -> None:
    messages = {
        CJK_READER_LABEL: "English reader displays contain unresolved CJK labels.",
        RAW_READER_LABEL: "Reader content exposes codes with a registered display label.",
        UNREGISTERED_READER_CODE: "Reader content exposes codes without a registered display label.",
        MISSING_READER_LABEL: "Reader content includes study labels that need a registered display name.",
        MISSING_CATEGORY_DEFINITION: "Displayed categories need registered operational definitions in Methods.",
    }
    for code in dict.fromkeys(finding.code for finding in label_findings):
        related = [finding for finding in label_findings if finding.code == code]
        blocking = related[0].blocking
        findings.append(ValidationFinding(
            validator="manuscript_reader_labels",
            severity="error" if blocking else "warning",
            message=messages[code],
            detail={
                "reason_code": code,
                "finding_class": "integrity" if blocking else "editorial",
                "surfaces": sorted({finding.surface for finding in related}),
                "keys": sorted({finding.key for finding in related if finding.key}),
            },
        ))


def _activate_publication_figure(
    pipeline: Any,
    *,
    execute_result: ExecutePhaseResult,
    context: Any,
    evidence: Any,
    findings: List[ValidationFinding],
    role_resolver: Callable[[str], Any],
    prompt_version: str,
    run_dir: Path,
    run_id: str,
    emit_progress: Callable[..., None],
) -> None:
    """Build the deterministic publication figure after successful execution.

    Figure promotion is an analysis-output suffix, not manuscript drafting. It
    must therefore run before a requested ``stop_after_analysis`` pause. This
    keeps the pause provider-free while still closing the source-backed article
    display bundle from already registered evidence.
    """
    publication_skill_activation = compile_publication_skill_activation(
        nature_figure_enabled=pipeline._enable_publication_figure_skill,
        nature_writing_enabled=pipeline._enable_nature_writing_skill,
    )
    activation_payload = publication_skill_activation.to_dict()
    if evidence.get("publication_skill_activation") is None:
        evidence.register_json(
            kind="log",
            description=(
                "Run-bound activation receipt for the built-in Nature Figure "
                "and Nature Writing publication skills."
            ),
            payload=activation_payload,
            filename="publication_skill_activation.json",
            evidence_id="publication_skill_activation",
            aliases=["publication_skill_activation"],
            producer="publication_skill_registry",
            generation_mode="deterministic_skill",
            prompt_pack_version=prompt_version,
            metadata={
                "active_skill_ids": activation_payload["active_skill_ids"],
                "activation_sha256": activation_payload["activation_sha256"],
            },
        )
    if pipeline._enable_publication_figure_skill:
        try:
            emit_progress(
                "figure",
                "Nature Figure is rendering a manuscript-facing bundle from registered evidence.",
                run_id=run_id,
            )
            figure_result = PublicationFigureSkill().run(
                context=context,
                plan=execute_result.plan,
                evidence=evidence,
                run_dir=run_dir,
                prompt_pack_version=prompt_version,
            )
            findings.extend(figure_result.findings)
            if pipeline._enable_visual_qa and figure_result.figure_evidence_ids:
                fig_paths = []
                for evidence_id in figure_result.figure_evidence_ids:
                    record = evidence.get(evidence_id)
                    if record is not None:
                        fig_paths.append(run_dir / record.relative_path)
                if fig_paths:
                    vlm_adapter = pipeline._visual_qa_adapter
                    egress_policy = None
                    if vlm_adapter is None and pipeline._enable_vlm_visual_qa:
                        # An injected client is still a consumer of the
                        # role, so it gets the same envelope; `or` used to let
                        # it past unwrapped and unattributed.
                        client = budgeted_vlm_client(
                            pipeline, role_resolver, "vlm_visual_qa"
                        )
                        if client is not None:
                            egress_policy = pipeline._figure_egress_policy(
                                evidence=evidence, run_dir=run_dir
                            )
                            vlm_adapter = VLMVisualQAAdapter(
                                client, egress_policy=egress_policy
                            )
                    if egress_policy is not None:
                        # Phase 1 of the egress record, written *before* any
                        # byte can leave. If the upload succeeds and the host
                        # then dies, the run still carries the intent and its
                        # authority; a completed receipt that is missing is
                        # then a detectable gap rather than silence.
                        register_figure_egress_receipt(
                            policy=egress_policy,
                            evidence=evidence,
                            run_dir=run_dir,
                            phase="intent",
                        )
                    try:
                        publication_visual_findings = VisualQAAuditor(
                            vlm_adapter=vlm_adapter
                        ).audit(figure_paths=fig_paths)
                    finally:
                        # Phase 2 runs even when visual QA raised, because the
                        # upload may already have happened. Failure to write it
                        # is not demotable: an unrecorded egress is exactly the
                        # state this receipt exists to make impossible.
                        if egress_policy is not None:
                            register_figure_egress_receipt(
                                policy=egress_policy,
                                evidence=evidence,
                                run_dir=run_dir,
                                phase="completed",
                            )
                    findings.extend(
                        demote_cosmetic_publication_visual_findings(
                            publication_visual_findings
                        )
                    )
        except FigureEgressReceiptError:
            # Deliberately not caught by the blanket handler below: the run
            # sent (or may have sent) image bytes off the host and cannot say
            # so in its own evidence.
            raise
        except Exception as exc:
            findings.append(
                ValidationFinding(
                    validator="publication_figure_skill",
                    severity="warning",
                    message=(
                        "Publication figure skill failed; downstream reporting "
                        f"will use existing evidence only: {exc}"
                    ),
                )
            )


def _activate_publication_inputs(
    pipeline: Any,
    *,
    plan_result: PlanPhaseResult,
    agent_context: Any,
    evidence: Any,
    findings: List[ValidationFinding],
    role_resolver: Callable[[str], Any],
    prompt_version: str,
    run_dir: Path,
    run_id: str,
    emit_progress: Callable[..., None],
) -> Optional[LiteratureBundle]:
    """Produce the run-bound literature bundle for manuscript drafting."""
    literature: Optional[LiteratureBundle] = plan_result.preplan_literature

    if pipeline._enable_literature and literature is None:
        try:
            emit_progress(
                "literature",
                "Building literature bundle for manuscript drafting.",
                run_id=run_id,
            )
            lit_client = role_resolver("literature")
            if hasattr(lit_client, "_inner") and isinstance(
                getattr(lit_client, "_inner", None), MockLLMClient
            ):
                lit_client = None
            if isinstance(lit_client, MockLLMClient):
                lit_client = None
            pubmed_client = None
            if pipeline._enable_pubmed:
                from ..literature import PubMedLiteratureClient

                pubmed_client = PubMedLiteratureClient(
                    email=pipeline._pubmed_email,
                    api_key=pipeline._pubmed_api_key,
                )
            tavily_client = None
            if pipeline._enable_tavily:
                from ..literature import TavilyLiteratureClient

                tavily_client = TavilyLiteratureClient(
                    api_key=pipeline._tavily_api_key,
                    include_domains=pipeline._tavily_include_domains,
                    exclude_domains=pipeline._tavily_exclude_domains,
                )
            literature = LiteratureAgent(
                lit_client,
                bound_seed=pipeline._bound_preplan_literature,
                enable_pubmed=pipeline._enable_pubmed,
                pubmed_client=pubmed_client,
                enable_tavily=pipeline._enable_tavily,
                tavily_client=tavily_client,
                tavily_retmax=pipeline._tavily_retmax,
            ).run(agent_context)
            lit_path = run_dir / "literature_bundle.json"
            lit_path.write_text(literature.model_dump_json(indent=2), encoding="utf-8")
            if evidence.get("literature_bundle") is None:
                evidence.register_file(
                    kind="log",
                    description="LiteratureBundle (citation registry for this run).",
                    source_path=lit_path,
                    evidence_id="literature_bundle",
                    producer="literature",
                    generation_mode=(
                        "llm" if lit_client is not None else "deterministic_skill"
                    ),
                    prompt_pack_version=prompt_version,
                    metadata={
                        "enable_pubmed": pipeline._enable_pubmed,
                        "enable_tavily": pipeline._enable_tavily,
                    },
                )
            # O21 — PRISMA 2020 counts. Registered as a separate
            # evidence id so the manuscript can cite
            # ``{evidence:literature_prisma}`` without pulling the
            # whole citation table into the binder.
            # The artifact is always written; what changed is that it stops
            # claiming a search happened when none did.  A run with no retrieval
            # source enabled used to publish "identified 4 ... included 4",
            # which reads as a systematic search that found four papers rather
            # than four preset references passing through untouched.
            prisma_path = run_dir / "literature_prisma.json"
            prisma_md_path = run_dir / "literature_prisma.md"
            provenance = literature.search_provenance
            prisma_path.write_text(
                json.dumps(
                    {
                        "research_question": literature.research_question,
                        "prisma": literature.prisma,
                        "search_provenance": (
                            provenance.model_dump() if provenance is not None else None
                        ),
                    },
                    indent=2,
                    default=str,
                ),
                encoding="utf-8",
            )
            if literature.prisma is not None:
                p = literature.prisma
                prisma_md = (
                    "# PRISMA 2020 flow (O21)\n\n"
                    f"- Records identified: **{p.get('identified', 0)}**\n"
                    f"- Duplicates removed: **{p.get('duplicates_removed', 0)}**\n"
                    f"- Records screened: **{p.get('screened', 0)}**\n"
                    f"- Records eligible: **{p.get('eligible', 0)}**\n"
                    f"- Records included in review: **{p.get('included', 0)}**\n"
                )
            else:
                sources = ", ".join(provenance.sources_enabled) if provenance else ""
                prisma_md = (
                    "# Literature provenance (O21)\n\n"
                    "**No PRISMA flow is reported: no literature search was "
                    "conducted for this run.**\n\n"
                    f"- Retrieval sources enabled: **{sources or 'none'}**\n"
                    "- Curated references carried through: "
                    f"**{provenance.curated_seed_count if provenance else 0}**\n\n"
                    "A PRISMA flow describes screening and selection. Reporting "
                    "one for a preset reference list would overstate what was "
                    "done.\n"
                )
            prisma_md_path.write_text(prisma_md, encoding="utf-8")
            if evidence.get("literature_prisma") is None:
                evidence.register_file(
                    kind="statistic",
                    description=(
                        "Literature search provenance, with PRISMA 2020 flow "
                        "counts when a retrieval source actually ran (O21)."
                    ),
                    source_path=prisma_path,
                    evidence_id="literature_prisma",
                    producer="literature",
                    generation_mode="system",
                )
            if evidence.get("literature_prisma_summary") is None:
                evidence.register_file(
                    kind="log",
                    description="Human-readable literature provenance summary (O21).",
                    source_path=prisma_md_path,
                    evidence_id="literature_prisma_summary",
                    producer="literature",
                    generation_mode="system",
                )
        except Exception as exc:
            findings.append(
                ValidationFinding(
                    validator="literature_agent",
                    severity="warning",
                    message=f"Literature agent failed: {exc}",
                )
            )
    return literature


def _writer_execution_checkpoint_sha256(
    records: Sequence[Dict[str, Any]],
) -> str:
    """Digest the final record for every execution step."""

    # Finalization sorts independent steps into plan order.  Deduplicate first
    # (a later failure still supersedes success), then canonicalize only that
    # presentation order; every field of each current attempt remains bound.
    payload = sorted(current_step_records(records), key=lambda row: str(row.get("step_id") or ""))
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _verified_resume_writer_scaffold(
    *,
    resume_state: Optional[Dict[str, Any]],
    evidence: Any,
    run_dir: Path,
    per_step_records: Sequence[Dict[str, Any]],
) -> Optional[tuple[str, Dict[str, Any]]]:
    """Return the prior Writer draft only for an unchanged execution ledger.

    A report-only resume should not pay for or introduce a second free-form
    manuscript when every analysis checkpoint is unchanged. Reuse is denied
    when the prior step ledger differs, the registered raw draft is absent, or
    its immutable EvidenceStore copy fails path/digest verification. The
    caller still runs every current host-owned manuscript gate.
    """

    if not isinstance(resume_state, dict):
        return None
    prior_records = resume_state.get("per_step_records")
    if not isinstance(prior_records, list) or not prior_records:
        return None
    current_records = list(per_step_records)
    if not current_records:
        return None
    prior_digest = _writer_execution_checkpoint_sha256(prior_records)
    current_digest = _writer_execution_checkpoint_sha256(current_records)
    if prior_digest != current_digest:
        return None
    from .manuscript_sections import manuscript_writer_contract_sha256

    current_contract_sha256 = manuscript_writer_contract_sha256()
    records = [
        record
        for record in evidence.current_verified_records(per_step_records)
        if record.evidence_id == "manuscript_scaffold_raw"
        or (record.metadata or {}).get("resume_supersedes") == "manuscript_scaffold_raw"
    ]
    record = next(
        (
            candidate
            for candidate in reversed(records)
            if (candidate.metadata or {}).get("writer_contract_sha256")
            == current_contract_sha256
        ),
        None,
    )
    if record is None:
        return None
    verified_path = verified_run_evidence_path(run_dir, record)
    if verified_path is None:
        return None
    try:
        scaffold = verified_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None
    if not scaffold.strip():
        return None
    return scaffold, {
        "reason_code": "verified_prior_writer_scaffold_reused",
        "source_evidence_id": str(record.evidence_id),
        "source_sha256": str(record.sha256),
        "execution_checkpoint_sha256": current_digest,
        "source_relative_path": str(record.relative_path),
        "writer_contract_sha256": current_contract_sha256,
    }


def _verified_resume_writer_scaffold_for_quality_migration(
    *,
    resume_state: Optional[Dict[str, Any]],
    evidence: Any,
    run_dir: Path,
    per_step_records: Sequence[Dict[str, Any]],
) -> Optional[tuple[str, Dict[str, Any]]]:
    """Return a verified older-contract or rejected scaffold for targeted repair."""

    if not isinstance(resume_state, dict):
        return None
    prior_records = resume_state.get("per_step_records")
    if not isinstance(prior_records, list) or not prior_records:
        return None
    current_records = list(per_step_records)
    if not current_records:
        return None
    prior_digest = _writer_execution_checkpoint_sha256(prior_records)
    current_digest = _writer_execution_checkpoint_sha256(current_records)
    if prior_digest != current_digest:
        return None

    from .manuscript_sections import manuscript_writer_contract_sha256

    current_contract_sha256 = manuscript_writer_contract_sha256()
    candidates = [
        record
        for record in evidence.current_verified_records(per_step_records)
        if record.evidence_id == "manuscript_scaffold_raw"
        or (record.metadata or {}).get("resume_supersedes") == "manuscript_scaffold_raw"
        or (record.metadata or {}).get("writer_repair_candidate") is True
    ]
    for record in reversed(candidates):
        prior_contract = str(
            (record.metadata or {}).get("writer_contract_sha256") or ""
        )
        metadata = record.metadata or {}
        rejected = metadata.get("writer_repair_candidate") is True
        if rejected and metadata.get("execution_checkpoint_sha256") != current_digest:
            continue
        if prior_contract == current_contract_sha256 and not rejected:
            continue
        verified_path = verified_run_evidence_path(run_dir, record)
        if verified_path is None:
            continue
        try:
            scaffold = verified_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            continue
        if not scaffold.strip():
            continue
        return scaffold, {
            "reason_code": "verified_prior_writer_scaffold_quality_migration",
            "source_evidence_id": str(record.evidence_id),
            "source_sha256": str(record.sha256),
            "execution_checkpoint_sha256": current_digest,
            "source_relative_path": str(record.relative_path),
            "source_writer_contract_sha256": prior_contract or None,
            "target_writer_contract_sha256": current_contract_sha256,
        }
    return None


def _preserve_rejected_writer_candidate(exc, *, evidence, per_step_records):
    """Seal a failed quality candidate for diagnosis/repair, never for publication."""
    from .manuscript_sections import ManuscriptReaderQualityContractError

    if not isinstance(exc, ManuscriptReaderQualityContractError) or not exc.manuscript.strip():
        return None
    return _preserve_writer_checkpoint(
        exc.manuscript, evidence=evidence, per_step_records=per_step_records,
        quality_findings=exc.findings,
    )


def _preserve_writer_checkpoint(scaffold, *, evidence, per_step_records, quality_findings=()):
    """Keep unreviewed progress across transport failures, outside claim authority."""
    from uuid import uuid4
    from .manuscript_sections import manuscript_writer_contract_sha256

    record = evidence.register_text(
        kind="log", description="Unreviewed Writer checkpoint; requires quality and evidence revalidation.",
        text=scaffold, filename="writer_draft_checkpoint.md",
        evidence_id="writer_draft_checkpoint_" + uuid4().hex,
        producer="writer", generation_mode="llm", publish_aliases=False,
        metadata={
            "writer_repair_candidate": True,
            "writer_contract_sha256": manuscript_writer_contract_sha256(),
            "execution_checkpoint_sha256": _writer_execution_checkpoint_sha256(per_step_records),
            "quality_findings": list(quality_findings),
            "publication_authorized": False,
        },
    )
    evidence.update_record(
        record.evidence_id, finding_severity="error",
        finding_messages=["Unreviewed manuscript candidate; not a source for scientific claims."],
    )
    return record.evidence_id


def _render_or_resume_writer_scaffold(
    *,
    writer: Any,
    resume_state: Optional[Dict[str, Any]],
    evidence: Any,
    run_dir: Path,
    per_step_records: Sequence[Dict[str, Any]],
    execute_result: ExecutePhaseResult,
    literature: Optional[LiteratureBundle],
    agent_context: Any,
    preferred_evidence_names: Sequence[str],
    writer_evidence_digest: str,
    findings: List[ValidationFinding],
) -> str:
    """Select exact reuse, bounded section migration, or a fresh Writer draft."""

    resume_scaffold = _verified_resume_writer_scaffold(
        resume_state=resume_state,
        evidence=evidence,
        run_dir=run_dir,
        per_step_records=per_step_records,
    )
    if resume_scaffold is not None:
        scaffold, resume_detail = resume_scaffold
        findings.append(
            ValidationFinding(
                validator="writer_resume",
                severity="info",
                message=(
                    "Reused the digest-verified prior Writer scaffold because "
                    "the current execution checkpoint is unchanged. Current "
                    "evidence, numeric, literature, and critique gates still "
                    "revalidate the manuscript."
                ),
                evidence_ids=["manuscript_scaffold_raw"],
                detail=resume_detail,
            )
        )
        return scaffold

    administrative_authority = load_manuscript_administrative_authority(run_dir)
    reader_display_labels = dict(
        getattr(execute_result.plan, "display_labels", {}) or {}
    )
    literature_digest = render_writer_literature_digest(
        literature,
        plan=execute_result.plan,
    )
    migration_scaffold = _verified_resume_writer_scaffold_for_quality_migration(
        resume_state=resume_state,
        evidence=evidence,
        run_dir=run_dir,
        per_step_records=per_step_records,
    )
    def checkpoint(scaffold):
        _preserve_writer_checkpoint(scaffold, evidence=evidence, per_step_records=per_step_records)

    if migration_scaffold is None:
        return writer.run(
            checkpoint=checkpoint,
            analysis_plan=execute_result.plan,
            context=agent_context,
            evidence_ids=preferred_evidence_names,
            evidence_digest=writer_evidence_digest,
            literature_digest=literature_digest,
            reader_display_labels=reader_display_labels,
            administrative_authority=administrative_authority,
        )

    prior_scaffold, migration_detail = migration_scaffold
    try:
        scaffold, repaired_section_keys = writer.repair_existing(
            prior_scaffold,
            checkpoint=checkpoint,
            analysis_plan=execute_result.plan,
            context=agent_context,
            evidence_ids=preferred_evidence_names,
            evidence_digest=writer_evidence_digest,
            literature_digest=literature_digest,
            reader_display_labels=reader_display_labels,
            administrative_authority=administrative_authority,
        )
    except Exception as exc:
        findings.append(
            ValidationFinding(
                validator="writer_resume",
                severity="error",
                message=(
                    "Writer quality migration failed; the last digest-verified "
                    "non-empty scaffold was preserved and remains unpromoted."
                ),
                evidence_ids=[migration_detail["source_evidence_id"]],
                detail={
                    **migration_detail,
                    "reason_code": "WRITER_QUALITY_MIGRATION_FAILED_PRIOR_PRESERVED",
                    "exception_type": type(exc).__name__,
                },
            )
        )
        return prior_scaffold
    findings.append(
        ValidationFinding(
            validator="writer_resume",
            severity="warning",
            message=(
                "Migrated the digest-verified prior Writer scaffold by "
                "regenerating only deterministic error-owning sections under "
                "the current Writer contract."
            ),
            evidence_ids=[migration_detail["source_evidence_id"]],
            detail={
                **migration_detail,
                "repaired_section_keys": list(repaired_section_keys),
            },
        )
    )
    return scaffold


def _rehydrate_step_numeric_authority(
    *,
    pipeline: Any,
    evidence: Any,
    per_step_records: Sequence[Dict[str, Any]],
) -> None:
    """Idempotently reapply the current headline-priority numeric cap."""

    max_leaves = (
        pipeline._max_numeric_claims_per_step
        if pipeline._max_numeric_claims_per_step > 0
        else None
    )
    for record in current_step_records(per_step_records):
        summary = record.get("step_summary")
        evidence_id = record.get("step_summary_evidence_id")
        step_id = record.get("step_id")
        if isinstance(summary, dict) and evidence_id and step_id:
            evidence.register_step_summary_numerics(
                step_id=str(step_id),
                evidence_id=str(evidence_id),
                summary=summary,
                max_leaves=max_leaves,
            )


def _repair_robustness_reader_prose(
    *,
    scaffold: str,
    run_dir: Path,
    findings: List[ValidationFinding],
    evidence: Any,
    per_step_records: Sequence[Mapping[str, Any]],
    language: str = "en",
) -> tuple[str, bool]:
    """Repair robustness totals and single-variant estimates before Writer validation."""

    sensitivity_findings: list[ValidationFinding] = []
    reconciled = repair_writer_sensitivity_counts(
        scaffold, evidence=evidence, records=per_step_records, findings=sensitivity_findings, language=language,
    )
    if any(item.severity == "error" for item in sensitivity_findings):
        # Keep the rejected sentence intact for the audit's section repair.
        return scaffold, True
    findings.extend(sensitivity_findings)
    repaired, repairs = repair_single_variant_robustness_metric_prose(
        reconciled,
        panel=load_robustness_panel(run_dir / "robustness_panel.json"),
    )
    if repairs:
        findings.append(
            ValidationFinding(
                validator="manuscript_robustness_prose",
                severity="warning",
                message=(
                    "Replaced a one-variant robustness envelope with the "
                    "registered point estimate and confidence interval."
                ),
                detail={"repairs": repairs},
            )
        )
    return repaired, False


def _project_and_report_owner_manuscript_claims(
    scaffold: str,
    per_step_records: Sequence[Dict[str, Any]],
    findings: List[ValidationFinding],
) -> tuple[str, tuple[Dict[str, Any], ...]]:
    """Project typed owner claims before the unchanged STRICT gates rerun.

    Also returns the owner targets the Writer draft lacks.  A missing section
    is the Writer's failure, not the owner's: the repair loop asks the Writer
    to restore it, and a final draft that still lacks it fails closed there.
    """

    if not scaffold.strip():
        # No Writer draft, so no target to project into. The Writer's own
        # failure is already a finding and the run closes as not generated;
        # a projection error here would replace that cause with a false one.
        return scaffold, ()
    absent: List[Dict[str, Any]] = []
    projected, repairs = project_owner_issued_manuscript_claims(
        scaffold,
        per_step_records=current_step_records(per_step_records),
        absent_targets=absent,
    )
    if repairs:
        findings.append(
            ValidationFinding(
                validator="evidence_bound_writer",
                severity="warning",
                message=(
                    "Projected deterministic owner-issued manuscript claim(s) "
                    "omitted by Writer; the unchanged STRICT numeric and evidence "
                    "gates revalidate them."
                ),
                detail={"repairs": repairs},
            )
        )
    return projected, tuple(absent)


def _report_absent_owner_claim_targets(
    absent: Sequence[Mapping[str, Any]], findings: List[ValidationFinding],
) -> None:
    """Fail closed on a final draft without the sections owners place claims in."""

    if absent:
        findings.append(
            ValidationFinding(
                validator="manuscript_result_sufficiency",
                severity="error",
                message=(
                    "The Writer draft lacks the section(s) in which a signed owner "
                    "places its result claims, so those claims are not in the manuscript."
                ),
                detail={
                    "reason_code": "writer_draft_lacks_owner_claim_target",
                    "targets": [dict(target) for target in absent],
                },
            )
        )


def _ensure_unsigned_novelty_positioning_packet(
    *,
    evidence: Any,
    context: Any,
    plan: Any,
    literature: Optional[LiteratureBundle],
    run_dir: Path,
) -> None:
    """Write and register the novelty appraisal surface before the Writer runs.

    The packet is deliberately unsigned and leaves comparator/difference cells
    blank: an abstract search hit cannot authorize the Agent to declare its own
    work novel. An existing independently reviewed packet is never overwritten,
    so a resumed attempt cannot downgrade a signed appraisal back to blank.
    """

    novelty_path = run_dir / "novelty_positioning_audit.json"
    if not novelty_path.exists():
        novelty_packet = build_unsigned_novelty_positioning_packet(
            context=context,
            plan=plan,
            literature=literature,
        )
        novelty_path.write_text(
            novelty_packet.model_dump_json(indent=2),
            encoding="utf-8",
        )
    # Register the bytes that are actually on disk.  The unsigned packet is
    # registered first; when an independent reviewer later completes the same
    # file, the registered record would otherwise keep pointing at the blank
    # version.  ``new_id`` preserves both records instead of overwriting one,
    # and the digest scan keeps repeated write phases from versioning the same
    # content again.
    current_digest = hashlib.sha256(novelty_path.read_bytes()).hexdigest()
    registered_digests: set[str] = set()
    try:
        registered_digests = {
            str(getattr(record, "sha256", ""))
            for record in evidence.current_verified_records(None)
            if str(getattr(record, "evidence_id", "")).startswith(
                "novelty_positioning_audit"
            )
        }
    except (AttributeError, TypeError):
        registered = evidence.get("novelty_positioning_audit")
        if registered is not None:
            registered_digests = {str(getattr(registered, "sha256", ""))}
    if current_digest not in registered_digests:
        evidence.register_file(
            kind="log",
            description=(
                "Source-bound novelty comparison packet for independent "
                "clinical and methods appraisal (unsigned until a reviewer "
                "completes every dimension)."
            ),
            source_path=novelty_path,
            evidence_id="novelty_positioning_audit",
            producer="pipeline",
            generation_mode="system",
            on_sha_change="new_id",
        )


def _place_host_claims_in_results(
    scaffold: str,
    *,
    claims: Sequence[Any],
    plan: Optional[AnalysisPlan],
    findings: List[ValidationFinding],
) -> str:
    """Place host claims where the reviewed plan's Results structure needs them."""
    claim_placement = place_scientific_claim_tokens_in_results(
        scaffold,
        claims=claims,
        planned_step_roles=planned_result_roles(plan),
    )
    if claim_placement.inserted_claim_refs:
        findings.append(
            ValidationFinding(
                validator="manuscript_result_sufficiency",
                severity="warning",
                message=(
                    "Inserted host-authorized scientific claim token(s) omitted "
                    "from the Results section by the Writer."
                ),
                detail={
                    "inserted_claim_refs": list(claim_placement.inserted_claim_refs)
                },
            )
        )
    if claim_placement.role_subsection_claim_refs:
        findings.append(
            ValidationFinding(
                validator="manuscript_result_sufficiency",
                severity="warning",
                message=(
                    "Repeated host-authorized scientific claim token(s) in the "
                    "Results subsection that the reviewed plan assigns to their "
                    "step; the Writer reported them only elsewhere in Results."
                ),
                detail={
                    "role_subsection_claim_refs": list(
                        claim_placement.role_subsection_claim_refs
                    )
                },
            )
        )
    if claim_placement.missing_claim_refs:
        findings.append(
            ValidationFinding(
                validator="manuscript_result_sufficiency",
                severity="error",
                message=(
                    "The manuscript has no Results section in which to place "
                    "host-authorized scientific claims."
                ),
                detail={"missing_claim_refs": list(claim_placement.missing_claim_refs)},
            )
        )
    return claim_placement.scaffold


def _place_host_claims_and_restore_structure(
    pipeline: Any,
    scaffold: str,
    *,
    evidence: Any,
    per_step_records: Sequence[Dict[str, Any]],
    plan: Optional[AnalysisPlan],
    findings: List[ValidationFinding],
    defer_validation: bool = False,
) -> str:
    """Place the run's host claims, then restore structure from the draft's prose.

    A restored Conclusion reads the same claims, so it states every primary
    estimate rather than the first token it meets.
    """

    claims = evidence.authoritative_scientific_claims(per_step_records)
    scaffold = _place_host_claims_in_results(
        scaffold,
        claims=claims,
        plan=plan,
        findings=findings,
    )
    from .manuscript_quality import repair_reader_structure_from_existing_prose

    scaffold, structural_repairs = repair_reader_structure_from_existing_prose(
        scaffold, analysis_plan=plan, claims=claims,
    )
    if structural_repairs:
        if not defer_validation and pipeline._evidence_enforcement_mode is EvidenceEnforcementMode.STRICT:
            evidence.enforce_evidence_bound_scaffold(scaffold, per_step_records=per_step_records)
        findings.append(
            ValidationFinding(
                validator="manuscript_quality",
                severity="warning",
                message=(
                    "Restored reader structure using only existing "
                    "evidence-bound manuscript prose."
                ),
                detail={"repairs": list(structural_repairs)},
            )
        )
    return scaffold


def _citation_repair_findings(
    citation_repairs: Sequence[Mapping[str, str]],
    *,
    population: AnalyzedPopulation | None,
) -> List[ValidationFinding]:
    """Report the citations the host appended and the population statements it did not cite."""

    appended = [dict(item) for item in citation_repairs if "evidence_id" in item]
    declined = [item["sentence"] for item in citation_repairs if "reason_code" in item]
    findings: List[ValidationFinding] = []
    if appended:
        findings.append(
            ValidationFinding(
                validator="evidence_bound_writer",
                severity="warning",
                message=(
                    "Repaired common uncited manuscript methods sentence(s): "
                    f"{len(appended)} citation(s) appended."
                ),
                detail={"citation_repairs": appended},
            )
        )
    if declined:
        findings.append(
            ValidationFinding(
                validator="evidence_bound_writer",
                severity="warning",
                message=(
                    f"Left {len(declined)} population statement(s) with only the "
                    "Writer's own citations: the host vouches for one only when "
                    "the plan's predicates selected the rows."
                ),
                detail={
                    "reason_code": POPULATION_STATEMENT_NOT_HOST_CITED,
                    "source_scope": (
                        population.source_scope if population is not None else None
                    ),
                    "sentences": declined,
                },
            )
        )
    return findings


def _build_and_register_writer_evidence_digest(
    pipeline: Any,
    *,
    context: Any,
    evidence: Any,
    per_step_records: Sequence[Dict[str, Any]],
    run_dir: Path,
    population: AnalyzedPopulation | None,
    extra_digests: Sequence[str] = (),
) -> str:
    """Build, persist, and register the authoritative Writer evidence digest."""
    writer_authority_records = (
        RegisteredOutputEnvelopeConsumer().authoritative_writer_records(
            current_step_records(per_step_records),
            evidence_store=evidence,
        )
    )
    if pipeline._writer_digest_widened:
        writer_evidence_digest = _render_writer_evidence_digest_v2(
            writer_authority_records,
            context=context,
            run_dir=run_dir,
            evidence=evidence,
            secondary_cap_per_step=pipeline._writer_digest_secondary_cap_per_step,
            population=population,
        )
    else:
        writer_evidence_digest = _render_writer_evidence_digest(
            context=context,
            run_dir=run_dir,
            per_step_records=writer_authority_records,
            evidence=evidence,
            population=population,
        )
    for digest_block in extra_digests:
        if digest_block:
            writer_evidence_digest = (
                writer_evidence_digest.rstrip("\n") + "\n\n" + digest_block + "\n"
            )
    writer_digest_path = run_dir / "writer_evidence_digest.md"
    writer_digest_path.write_text(writer_evidence_digest, encoding="utf-8")
    evidence.register_text(
        kind="log",
        description=(
            "Writer evidence digest "
            f"({'v2 widened' if pipeline._writer_digest_widened else 'v1 primary-only'})."
        ),
        text=writer_evidence_digest,
        filename="writer_evidence_digest.md",
        evidence_id="writer_evidence_digest",
        on_sha_change="new_id",
        producer="pipeline",
        generation_mode="system",
        metadata={
            "writer_digest_widened": bool(pipeline._writer_digest_widened),
            "step_result_envelope_authority": True,
            "writer_digest_secondary_cap_per_step": int(
                pipeline._writer_digest_secondary_cap_per_step
            ),
        },
    )
    return writer_evidence_digest


def _audit_registered_sentences(scaffold, evidence, per_step_records, run_dir) -> None:
    """Record the registered-sentence audit of a raw Writer scaffold (no edits)."""
    if scaffold:
        adjudicate_registered_sentences(
            scaffold, evidence=evidence, per_step_records=per_step_records,
            run_dir=run_dir, audit_only=True, host_model_rosters=True,
        )


def _adjudicate_writer_scaffold(
    scaffold, *, evidence, per_step_records, run_dir, findings,
    unregistered_evidence, host_model_rosters, plan=None, language="en",
):
    from .manuscript_method_facts import project_registered_estimand_methods

    sensitivity_findings: list[ValidationFinding] = []
    scaffold = repair_writer_sensitivity_counts(
        scaffold, evidence=evidence, records=per_step_records, findings=sensitivity_findings, language=language,
    )
    findings.extend(item for item in sensitivity_findings if item.severity == "warning")
    if mismatches := [item.model_dump() for item in sensitivity_findings if item.severity == "error"]:
        from .manuscript_draft_delivery import stop_for_integrity_codes

        raise stop_for_integrity_codes(
            (NUMERIC_REMOVAL,), {"numeric_mismatches": mismatches}, body=BlockedBody(scaffold, "writer_scaffold"),
        )
    scaffold, feedback = adjudicate_registered_sentences(
        scaffold, evidence=evidence, per_step_records=per_step_records, run_dir=run_dir,
        unregistered_evidence=unregistered_evidence, host_model_rosters=host_model_rosters, plan=plan,
    )
    scaffold, open_items = project_registered_estimand_methods(scaffold, evidence=evidence)
    return scaffold, feedback + open_items


def _registered_edits_or_rejections(
    scaffold, evidence, per_step_records, unregistered_evidence, strict_enforce,
) -> bool:
    """True when registered-sentence adjudication or strict editorial cleaning would edit the scaffold."""
    preview, record_edits = adjudicate_registered_sentences(
        scaffold, evidence=evidence, per_step_records=per_step_records, run_dir=None,
        unregistered_evidence=unregistered_evidence, host_model_rosters=True,
    )
    _, _, _, editorial_rejections = clean_strict_editorial_prose(preview, strict_enforce)
    return bool(record_edits or editorial_rejections)


def _strict_writer_rejections(error: EvidenceEnforcementError) -> tuple[list[str], list[str]]:
    if error.detail.get("integrity_findings"):
        raise error
    def sentences(key: str) -> list[str]:
        rows = error.detail.get(key)
        if not isinstance(rows, list):
            return []
        return [str(sentence).strip() for sentence in rows if str(sentence).strip()]

    return sentences("removed_sentences"), sentences("unsupported_scientific_claim_sentences")


def _draft_manuscript(
    pipeline: Any,
    *,
    context: Any,
    agent_context: Any,
    evidence: Any,
    findings: List[ValidationFinding],
    literature: Optional[LiteratureBundle],
    per_step_records: Sequence[Dict[str, Any]],
    resume_state: Optional[Dict[str, Any]],
    prompt_version: str,
    role_resolver: Callable[[str], Any],
    runtime_state: Any,
    execute_result: ExecutePhaseResult,
    run_dir: Path,
    run_id: str,
    run_language: str,
    emit_progress: Callable[..., None],
    section_repair: tuple[str, dict[str, tuple[str, ...]]] | None = None,
    request_receipts: list[dict] | None = None,
    defer_text_integrity_repair: bool = False,
) -> _DraftStageResult:
    """Generate and minimally repair the evidence-aware manuscript scaffold."""
    if evidence.get("first_observed_source_flow") is not None:
        raise RuntimeError("first_observed_source_flow_already_sealed_for_local_report")
    _rehydrate_step_numeric_authority(
        pipeline=pipeline,
        evidence=evidence,
        per_step_records=per_step_records,
    )
    # The evidence store is append-only across resume attempts. Freeze one
    # digest-verified view after the optional literature inputs are registered
    # and use it for every analysis-facing writer consumer; otherwise an old
    # failed figure, code file, or statistic can leak back through a reader
    # that walks ``evidence.records``.
    current_verified_evidence_records = evidence.current_verified_records(
        per_step_records
    )
    current_evidence_names = evidence.current_resolvable_names(per_step_records)
    # The reader numbers an owner's declared tables after the plan's Table 1.
    # The Writer is told them; the host restores any callout the draft lacks.
    reader_tables = declared_table_callouts(
        plan=execute_result.plan, evidence_records=current_verified_evidence_records, run_dir=run_dir,
        context=context, language=run_language,
    )
    reader_figures = declared_figure_callouts(
        evidence_records=current_verified_evidence_records,
        run_dir=run_dir,
        analysis_plan=execute_result.plan,
        context=context,
        language=run_language,
    )
    preferred_writer_evidence_names = _preferred_writer_evidence_names(
        evidence,
        per_step_records,
    )
    population = analyzed_population(plan=execute_result.plan, context=context)
    _ensure_unsigned_novelty_positioning_packet(
        evidence=evidence,
        context=context,
        plan=execute_result.plan,
        literature=literature,
        run_dir=run_dir,
    )
    emit_progress(
        "writer",
        "Drafting manuscript scaffold.",
        run_id=run_id,
    )
    writer = ManuscriptAgent(
        role_resolver("writer"),
        language=run_language,
        nature_writing_enabled=pipeline._enable_nature_writing_skill,
        user_writing_advisory=(pipeline._user_extension_activation.writing_advisory),
        request_receipts=request_receipts,
    )
    manuscript_packet: Optional[ManuscriptDraftPacket] = None
    if runtime_state.semantics is not None:
        manuscript_packet = writer.build_packet(
            context=context,
            semantics=runtime_state.semantics,
            evidence_refs=[
                EvidenceRef(
                    evidence_id=record.evidence_id,
                    kind=record.kind,
                    description=record.description,
                    relative_path=record.relative_path,
                )
                for record in current_verified_evidence_records
            ],
            findings=[
                f.message for f in findings if f.severity in {"warning", "error"}
            ],
            caveats=list(runtime_state.semantics.safety_guardrails),
        )
        packet_path = run_dir / "manuscript_packet.json"
        packet_path.write_text(
            manuscript_packet.model_dump_json(indent=2),
            encoding="utf-8",
        )
        evidence.register_file(
            kind="log",
            description="Typed manuscript draft packet passed into the manuscript agent.",
            source_path=packet_path,
            evidence_id="manuscript_packet",
            producer="manuscript_agent",
            generation_mode="system",
            prompt_pack_version=prompt_version,
            on_sha_change="new_id",
        )
    writer_error_message: Optional[str] = None
    writer_failure = None
    review_limitations, review_finding = writer_plan_review_limitations(evidence)
    omitted_outcomes = [item.text for item in review_limitations if item.omitted_outcome_aliases]
    unmet_design_clauses = [item.text for item in review_limitations if item.design_clause_unmet]
    try:
        extra_digests = tuple(
            block
            for block in (
                reader_table_digest(reader_tables) if reader_tables else "",
                reader_figure_digest(reader_figures) if reader_figures else "",
                (
                    "## Scope approved at plan review\n"
                    "In the Abstract, describe only the outcomes that were analysed and do not claim an unmet design clause was met. "
                    "State the research objective within the analysed scope. "
                    "The host supplies the partial-answer statements in Limitations.\n"
                    + "\n".join([*omitted_outcomes, *unmet_design_clauses])
                ) if omitted_outcomes or unmet_design_clauses else "",
            )
            if block
        )
        writer_evidence_digest = _build_and_register_writer_evidence_digest(
            pipeline,
            context=context,
            evidence=evidence,
            per_step_records=per_step_records,
            run_dir=run_dir,
            population=population,
            extra_digests=extra_digests,
        )
        if section_repair is None:
            scaffold = _render_or_resume_writer_scaffold(
                writer=writer,
                resume_state=resume_state,
                evidence=evidence,
                run_dir=run_dir,
                per_step_records=per_step_records,
                execute_result=execute_result,
                literature=literature,
                agent_context=agent_context,
                preferred_evidence_names=preferred_writer_evidence_names,
                writer_evidence_digest=writer_evidence_digest,
                findings=findings,
            )
        else:
            from .manuscript_sections import completed_section_repair_candidate

            try:
                scaffold, repaired_keys = writer.repair_sections(
                    section_repair[0], section_errors=section_repair[1],
                    analysis_plan=execute_result.plan, context=agent_context,
                    evidence_ids=preferred_writer_evidence_names,
                    evidence_digest=writer_evidence_digest,
                    literature_digest=render_writer_literature_digest(literature, plan=execute_result.plan),
                    reader_display_labels=dict(execute_result.plan.display_labels or {}),
                    administrative_authority=load_manuscript_administrative_authority(run_dir),
                )
            except Exception as exc:
                candidate = completed_section_repair_candidate(
                    exc, expected_section_keys=tuple(section_repair[1]),
                )
                if candidate is None:
                    raise
                scaffold, repaired_keys = candidate
            findings.append(ValidationFinding(
                validator="writer_recovery", severity="info",
                message="Regenerated section owners rejected by final manuscript checks; all evidence and numeric gates run again.",
                detail={"reason_code": "post_binding_section_repair", "section_keys": list(repaired_keys)},
            ))
    except ProgressControlSignal:
        raise
    except Exception as exc:
        from .manuscript_sections import ManuscriptSectionContractError, completed_section_repair_candidate

        if section_repair is not None and isinstance(exc, ManuscriptSectionContractError):
            raise
        candidate = completed_section_repair_candidate(exc)
        if candidate is not None:
            scaffold, repaired_keys = candidate
            findings.append(ValidationFinding(
                validator="writer_recovery", severity="info",
                message="Completed Writer draft retained for authoritative claim expansion and final manuscript audits.",
                detail={"reason_code": "completed_draft_requires_final_audit", "section_keys": list(repaired_keys)},
            ))
        else:
            validation = isinstance(exc, ManuscriptSectionContractError)
            if section_repair is None and (validation or getattr(exc, "writer_attempt_count", None) is not None):
                writer_failure = typed_writer_failure(exc, validation=validation)
                write_writer_failure_receipt(run_dir, writer_failure)
            writer_error_message = "WriterAgent failed before producing a manuscript scaffold."
            rejected_candidate = _preserve_rejected_writer_candidate(
                exc, evidence=evidence, per_step_records=per_step_records,
            )
            scaffold = ""
            findings.append(
                ValidationFinding(
                    validator="writer_agent",
                    severity="error",
                    message=writer_error_message,
                    detail=writer_failure_detail(
                        exc,
                        exception_type=type(exc).__name__,
                        writer_digest_widened=bool(pipeline._writer_digest_widened),
                        rejected_candidate_evidence_id=rejected_candidate,
                        **({"writer_failure": writer_failure} if writer_failure else {}),
                    ),
                )
            )
    if writer_failure:
        _store_raw_scaffold(run_dir, "", evidence=evidence, prompt_version=prompt_version)
        return _DraftStageResult(
            current_verified_evidence_records, current_evidence_names, manuscript_packet,
            writer_error_message, "", reader_tables=reader_tables, reader_figures=reader_figures,
            writer_failure=writer_failure, writer_failure_request=getattr(writer, "failed_request_receipt", None),
        )
    if section_repair is not None and not writer_error_message:
        from .manuscript_audit_repair import require_preserved_section_tokens, splice_manuscript_sections

        before, requested = section_repair
        scaffold, spliced_keys = splice_manuscript_sections(before, scaffold, tuple(requested))
        try:
            require_preserved_section_tokens(before, scaffold, tuple(requested))
        except EvidenceEnforcementError as exc:
            exc.detail["spliced_section_keys"] = spliced_keys
            raise
    if repair_receipts := getattr(writer, "structural_repair_receipts", ()):
        findings.append(ValidationFinding(
            validator="writer_recovery", severity="info",
            message="Recorded Writer section structure repair attempts.",
            detail={"reason_code": "writer_section_structure_repairs", "receipts": repair_receipts},
        ))
    _audit_registered_sentences(scaffold, evidence, per_step_records, None)
    scaffold, sensitivity_mismatches = _repair_robustness_reader_prose(
        scaffold=scaffold,
        run_dir=run_dir,
        findings=findings, evidence=evidence, per_step_records=per_step_records, language=run_language,
    )
    scaffold, placeholder_repairs = _repair_common_writer_placeholders(
        scaffold,
        context=context,
        evidence=evidence,
        allowed_evidence_names=current_evidence_names,
    )
    if placeholder_repairs:
        findings.append(
            ValidationFinding(
                validator="evidence_bound_writer",
                severity="warning",
                message=(
                    "Repaired common manuscript evidence placeholder(s): "
                    + ", ".join(f"{old}->{new}" for old, new in placeholder_repairs)
                ),
                detail={
                    "repairs": [
                        {"from": old, "to": new} for old, new in placeholder_repairs
                    ]
                },
            )
        )
    scaffold, absent_owner_claim_targets = _project_and_report_owner_manuscript_claims(
        scaffold,
        per_step_records,
        findings,
    )
    before_evidence_removal = scaffold
    unregistered_locations = []
    scaffold, removed_unregistered_placeholders = (
        _remove_unregistered_evidence_placeholders(
            scaffold,
            allowed_evidence_ids=current_evidence_names,
            on_remove=lambda offset, evidence_id: unregistered_locations.append((offset, evidence_id)),
        )
    )
    strict = pipeline._evidence_enforcement_mode is EvidenceEnforcementMode.STRICT
    unregistered_evidence = (
        unregistered_evidence_feedback(before_evidence_removal, unregistered_locations)
        if strict and unregistered_locations else ()
    )
    if removed_unregistered_placeholders and not strict:
        findings.append(
            ValidationFinding(
                validator="evidence_bound_writer",
                severity="warning",
                message=(
                    "Removed unregistered manuscript evidence placeholder(s) "
                    "before the unchanged STRICT sentence and binding gates."
                ),
                detail={
                    "reason_code": "unregistered_evidence_placeholder_removed",
                    "evidence_ids": removed_unregistered_placeholders,
                },
            )
        )
    scaffold, citation_repairs = _repair_common_writer_citation_omissions(
        scaffold,
        evidence=evidence,
        allowed_evidence_names=current_evidence_names,
        population=population,
    )
    findings.extend(_citation_repair_findings(citation_repairs, population=population))
    scaffold, miscitation_repairs = repair_miscited_numeric_citations(
        scaffold,
        evidence=evidence,
    )
    if miscitation_repairs:
        findings.append(
            ValidationFinding(
                validator="manuscript_numeric_auditor",
                severity="warning",
                message=(
                    "Appended the owning step's citation to "
                    f"{len(miscitation_repairs)} number(s) cited to a step that "
                    "registered no such value; the writer's own citation was "
                    "kept."
                ),
                detail={"miscitation_repairs": miscitation_repairs},
            )
        )
    scaffold, method_citation_repair = repair_missing_methods_method_citation(
        scaffold,
        literature,
        plan=execute_result.plan,
    )
    if method_citation_repair is not None:
        findings.append(
            ValidationFinding(
                validator="manuscript_literature",
                severity="warning",
                message=(
                    "Restored one omitted Methods citation from the exact "
                    "Planner-bound reporting authority."
                ),
                detail={"repair": method_citation_repair},
            )
        )
    scaffold, context_citation_repairs = repair_missing_context_section_citations(
        scaffold,
        literature,
    )
    if context_citation_repairs:
        findings.append(
            ValidationFinding(
                validator="manuscript_literature",
                severity="warning",
                message=(
                    "Restored neutral section citation(s) from the exact "
                    "run-bound contextual literature authority."
                ),
                detail={"repairs": context_citation_repairs},
            )
        )
    # Let the final audit own sensitivity mismatches, stale citations, and resumed host slots.
    resumed_host_slots = "{claim:" in scaffold and ".report_fact_" in scaffold
    defer_preflight = resumed_host_slots or sensitivity_mismatches
    defer_validation = section_repair is not None or bool(unregistered_evidence) or defer_preflight
    # A stale citation defers only its own sentence; the rest of the draft
    # still gets STRICT and the one bounded repair pass.
    strict_enforce = enforce_outside_stale_evidence(
        unregistered_evidence,
        partial(evidence.enforce_evidence_bound_scaffold, per_step_records=per_step_records),
    )
    if scaffold and strict and section_repair is None and not defer_preflight:
        strict_missing_sentences: List[str] = []
        strict_scientific_claim_sentences: List[str] = []
        try:
            if _registered_edits_or_rejections(
                scaffold, evidence, per_step_records, unregistered_evidence, strict_enforce,
            ):
                # Keep the original checkpoint so the binder can log each
                # deletion on both first execution and resume.
                defer_validation = True
        except EvidenceEnforcementError as exc:
            if (defer_text_integrity_repair and not unregistered_evidence
                    and set(exc.detail.get("reason_codes") or ()) == {CLINICAL_RECOMMENDATION}):
                defer_validation = True
            else:
                strict_missing_sentences, strict_scientific_claim_sentences = _strict_writer_rejections(exc)
        if (defer_text_integrity_repair and not unregistered_evidence
                and (strict_scientific_claim_sentences
                     or any(re.search(r"\d|%", sentence) for sentence in strict_missing_sentences))
                and not any("{claim:" in sentence for sentence in (
                    *strict_scientific_claim_sentences, *strict_missing_sentences,
                ))):
            defer_validation = True
            strict_missing_sentences = []
            strict_scientific_claim_sentences = []
        # Keep duplicate sentences: the same unsupported prose can appear in
        # Abstract, Results and Conclusion, and each occurrence must be removed
        # or replaced before the unchanged STRICT gate can pass.
        rejected_sentences = [
            *strict_missing_sentences,
            *strict_scientific_claim_sentences,
        ]
        if rejected_sentences:
            authoritative_claims = evidence.authoritative_scientific_claims(
                per_step_records
            )
            claim_text_by_ref = {
                claim.claim_ref: claim.render_text() for claim in authoritative_claims
            }
            repair_result = _manuscript_repair_pass().run(
                scaffold,
                llm=writer.llm,
                evidence_ids=preferred_writer_evidence_names,
                evidence_digest=writer_evidence_digest,
                rejected_sentences=rejected_sentences,
                scientific_claims=claim_text_by_ref,
                claim_required_sentences=strict_scientific_claim_sentences,
                allowed_claim_refs=tuple(claim_text_by_ref),
                language=run_language,
                enforce_scaffold=strict_enforce,
            )
            scaffold = repair_result.scaffold
            repair_message_prefix = (
                "Applied deterministic drop fallback after an invalid bounded "
                "writer evidence repair decision for "
                if repair_result.fallback_detail is not None
                else "Applied one bounded writer evidence repair pass to "
            )
            residual_message = (
                " "
                f"STRICT still rejected {len(repair_result.residual_strict_drops)} "
                "cited or "
                "unsupported sentence(s), which the host removed before "
                "binding."
                if repair_result.residual_strict_drops
                else ""
            )
            findings.append(
                ValidationFinding(
                    validator="evidence_bound_writer",
                    severity="warning",
                    message=(
                        repair_message_prefix
                        + f"{len(repair_result.evidence_repairs)} sentence(s); "
                        "the unchanged "
                        "STRICT gate revalidated the result." + residual_message
                    ),
                    detail=repair_result.finding_detail(),
                )
            )
    # The limitations the approved plan review left to the study, then each
    # benchmark comparator's information window, follow the source facts at
    # the top of Limitations.
    if review_finding is not None:
        findings.append(review_finding)
    benchmark_limitations = benchmark_window_limitations(
        per_step_records, evidence=evidence, context=context, manuscript_language=run_language,
        reader_display_labels=dict(execute_result.plan.display_labels or {}),
    )
    scaffold, method_finding = project_source_method_facts(
        scaffold, evidence=evidence, per_step_records=per_step_records,
        extra_facts=(*review_limitations, *benchmark_limitations),
    )
    if method_finding is not None:
        findings.append(method_finding)
    if scaffold and context is not None and not writer_error_message and registered_demo_source(context) is None:
        scaffold, _source_db_repairs = ensure_registered_source_database_facts(
            scaffold,
            database=getattr(getattr(context, "cohort", None), "database", None),
            language=run_language,
        )
    scaffold = _place_host_claims_and_restore_structure(
        pipeline,
        scaffold,
        evidence=evidence,
        per_step_records=per_step_records,
        plan=execute_result.plan,
        findings=findings,
        defer_validation=defer_validation,
    )
    if section_repair is None and (not defer_text_integrity_repair or unregistered_evidence):
        # Keep stale tokens in the checkpoint until a repair passes. A resume
        # must observe the same removal and loss guard as the original run.
        checkpoint = before_evidence_removal if unregistered_evidence else scaffold
        _store_raw_scaffold(run_dir, checkpoint, evidence=evidence, prompt_version=prompt_version)
    return _DraftStageResult(
        current_verified_evidence_records=current_verified_evidence_records,
        current_evidence_names=current_evidence_names,
        manuscript_packet=manuscript_packet,
        writer_error_message=writer_error_message,
        scaffold=scaffold,
        reader_tables=reader_tables,
        reader_figures=reader_figures,
        absent_owner_claim_targets=absent_owner_claim_targets,
        unregistered_evidence=unregistered_evidence,
        writer_failure=writer_failure,
    )


def _store_raw_scaffold(run_dir: Path, scaffold: str, *, evidence, prompt_version) -> None:
    """Write and seal the Writer's raw draft.

    A Writer that never reached its service returns an empty draft.  An
    earlier draft already sealed here stays in place with its live copy:
    blanking that copy alone left the two unequal, and the report-only
    rewrite offered for exactly this stop then refused every attempt
    (11-03 MIMIC walk).
    """

    if evidence.get("manuscript_scaffold_raw") is not None and not scaffold.strip():
        return
    from .manuscript_sections import manuscript_writer_contract_sha256

    scaffold_path = run_dir / "manuscript_scaffold.md"
    scaffold_path.write_text(scaffold, encoding="utf-8")
    evidence.register_file(
        kind="log",
        description="Manuscript scaffold (raw, with {evidence:*} placeholders).",
        source_path=scaffold_path,
        evidence_id="manuscript_scaffold_raw",
        producer="writer",
        generation_mode="llm",
        prompt_pack_version=prompt_version,
        metadata={
            "writer_contract_sha256": manuscript_writer_contract_sha256(),
        },
        on_sha_change="new_id",
    )


def _repair_bound_reader_prose(
    bound: str,
    *,
    reader_display_labels: Mapping[str, str],
    manuscript_language: str,
    findings: List[ValidationFinding],
    plan: AnalysisPlan | None,
) -> str:
    from ..planning.analysis_types import canonical_analysis_family
    from ..review.causal_audit import repair_estimator_interpretation
    from .manuscript_quality import repair_incompatible_reader_labels

    design = plan.design_selection.selected if plan and plan.design_selection else plan
    family = canonical_analysis_family(design.analysis_type) if design else None
    bound, interpretation_repairs = repair_estimator_interpretation(bound, analysis_family=family)
    if interpretation_repairs:
        findings.append(ValidationFinding(
            validator="causal_audit", severity="warning",
            message="Repaired reader interpretation to match the registered estimator.",
            detail={"interpretation_repairs": [
                {"code": item.code, "section": item.section} for item in interpretation_repairs
            ]},
        ))
    repaired, repairs = repair_incompatible_reader_labels(
        bound,
        reader_display_labels=reader_display_labels,
        manuscript_language=manuscript_language,
    )
    if repairs:
        findings.append(
            ValidationFinding(
                validator="manuscript_display_language",
                severity="warning",
                message=(
                    "Preserved source-bound clinical labels in their supplied "
                    "language because no verified translation was available."
                ),
                detail={"repairs": list(repairs)},
            )
        )
    return repaired


def _manifest_caveat_finding(bound: str) -> ValidationFinding | None:
    """Keep unresolved manifest caveats visible at the publication boundary."""
    counts = _manifest_comment_counts(bound)
    if not sum(counts.values()):
        return None
    return ValidationFinding(
        validator="evidence_bound_writer", severity="error",
        message=(
            "Bound manuscript cites evidence records with unresolved "
            f"manifest caveats: {counts['error']} error "
            f"and {counts['warning']} warning comment(s)."
        ),
        detail={"manifest_comment_counts": counts},
    )


def _persist_literature_audit(
    scaffold: str,
    *,
    literature: Optional[LiteratureBundle],
    evidence: Any,
    run_dir: Path,
    findings: List[ValidationFinding],
    host_writer_fallback: bool = False,
) -> None:
    """Persist the exact-bundle audit and preserve any blocking finding."""
    audit = audit_manuscript_literature(scaffold, literature)
    path = run_dir / "manuscript_literature_audit.json"
    path.write_text(audit.model_dump_json(indent=2), encoding="utf-8")
    audit_record = evidence.register_file(
        kind="log",
        description="Exact run-bound manuscript literature citation audit.",
        source_path=path,
        evidence_id="manuscript_literature_audit",
        producer="pipeline",
        generation_mode="system",
        on_sha_change="new_id",
    )
    if audit.status != "pass":
        from .manuscript_finding_classes import WRITER_FALLBACK_LITERATURE_PENDING

        detail = audit.model_dump(mode="json")
        if host_writer_fallback and not audit.unknown_keys:
            detail["reason_code"] = WRITER_FALLBACK_LITERATURE_PENDING
        findings.append(ValidationFinding(
            validator="manuscript_literature",
            severity="error",
            message=audit.message,
            evidence_ids=[audit_record.evidence_id],
            detail=detail,
        ))


def _restore_binding_context_citations(
    scaffold: str,
    *,
    literature: Optional[LiteratureBundle],
    findings: List[ValidationFinding],
) -> str:
    """Re-apply the claim-free comparator citation repair at binding time.

    Binding-stage filtering and the strict writer repair pass can rewrite
    sections after the write-phase citation repair, dropping the neutral
    screened-comparator sentence while the comparative citation survives
    elsewhere (2026-09-13 E2 validation 8).  Re-applying the same deterministic
    repair to the exact text the audit and bound manuscript will carry keeps
    the repair idempotent and claim-free.
    """

    scaffold, repairs = repair_missing_context_section_citations(
        scaffold,
        literature,
    )
    if repairs:
        findings.append(
            ValidationFinding(
                validator="manuscript_literature",
                severity="warning",
                message=(
                    "Restored neutral section citation(s) from the exact "
                    "run-bound contextual literature authority at binding time."
                ),
                detail={"repairs": repairs},
            )
        )
    return scaffold


def _result_claim_sufficiency_finding(
    bound: str,
    *,
    evidence: Any,
    per_step_records: Sequence[Dict[str, Any]],
    primary_result_facts: Sequence[Any],
    claim_labels: Mapping[str, str],
) -> ValidationFinding | None:
    """Report host claims that final filtering removed from the Results.

    A claim that a verified primary result fact carries is reported by that
    fact instead, by the rule the claims gate applies to the recorded facts
    (:func:`.manuscript_result_facts.result_fact_carriage`).  The claims are
    read with the labels they were bound with.
    """
    authoritative_claims = evidence.authoritative_scientific_claims(per_step_records)
    carried = result_fact_carriage(
        bound,
        facts=result_fact_rows(primary_result_facts),
        claims=authoritative_claims,
        evidence=evidence,
    ).carried
    missing_result_claims = missing_scientific_claims_in_results(
        bound,
        claims=[
            claim for claim in authoritative_claims if claim.claim_ref not in carried
        ],
        reader_labels=claim_labels,
    )
    if not missing_result_claims:
        return None
    return ValidationFinding(
        validator="manuscript_result_sufficiency",
        severity="error",
        message=(
            "Final evidence/numeric filtering removed or failed to bind "
            "host-authorized scientific claim(s) from the Results section."
        ),
        detail={"missing_claim_refs": list(missing_result_claims)},
    )


def _bound_host_fact_findings(
    bound: Any,
    evidence: Any,
    per_step_records: Any,
    reader_display_labels: Any,
    context: Any,
    manuscript_language: str,
) -> list:
    """What each host-fact owner finds missing from the bound manuscript."""

    audits = (
        audit_bound_source_method_facts,
        audit_bound_plan_review_limitations,
        benchmark_limitations_audit(reader_display_labels, context, manuscript_language),
    )
    found = (audit(bound, evidence=evidence, per_step_records=per_step_records) for audit in audits)
    return [finding for finding in found if finding is not None]


def _headline_sentence_keys(plan, claims, facts, claim_labels):
    primary_steps = {step.step_id for step in plan.steps if step.planned_analysis_role == "primary"} if plan else set()
    primary_claims = [claim for claim in claims if claim.step_id in primary_steps and claim.analysis_role == "primary"]
    texts = [claim.placeholder for claim in primary_claims]
    texts.extend(
        round_reader_numeric_display(
            claim.render_reader_text(labels=claim_labels, include_estimate=include_estimate),
        )[0]
        for claim in primary_claims for include_estimate in (True, False)
    )
    texts.extend(
        text for fact in facts if fact.required_result_sections
        for text in (fact.text, fact.abstract_text) if text
    )
    return tuple(sentence_key(text).rstrip(".!?。！？") for text in texts)


def _record_binding_filter(findings, feedback, *, validator, reason_code, removed_count, evidence_ids=()):
    findings.append(ValidationFinding(
        validator=validator, severity="warning",
        message=f"{len(feedback)} binding-filter finding(s) recorded; {removed_count} sentence(s) removed.",
        evidence_ids=list(evidence_ids),
        detail={
            "reason_code": reason_code, "removed_sentence_count": removed_count,
            "removals": [item.as_dict() for item in feedback],
        },
    ))


def _append_binding_audit_notes(bound, findings, metric_citation_findings):
    notes = []
    counts = [
        finding.detail["removed_sentence_count"] for finding in findings
        if (finding.detail or {}).get("reason_code") in FILTER_FINDING_CODES
    ]
    if counts:
        notes.append(f"{sum(counts)} sentence(s) were removed for unbindable values.")
    if any((finding.detail or {}).get("reason_code") == PREDICTION_SENTENCE_REPLACED
           for finding in metric_citation_findings):
        notes.append("The host replaced unresolved prediction claims with verified primary performance.")
    return bound.rstrip() + "\n\n## Audit\n\n" + "\n\n".join(notes) + "\n" if notes else bound


def _filter_manuscript_numbers(
    bound, *, strict, writer_scaffold, evidence_drops, evidence, per_step_records,
    literature, plan, primary_result_facts, claim_labels, run_dir, findings, numeric_sources, unregistered_evidence,
):
    if not strict:
        return bound, (), (), None
    numeric_spans = []
    filtered, removed = drop_untraceable_numeric_sentences(
        bound, evidence=evidence, per_step_records=per_step_records, literature=literature,
        removal_spans=numeric_spans, **numeric_sources,
    )
    if removed:
        filtered = repair_filtered_section_openers(filtered, before_filter=bound)
    if not (removed or evidence_drops):
        return filtered, (), (), None
    before, numeric_drops, feedback = numeric_removal_feedback(bound, numeric_spans)
    all_drops = [*evidence_drops, *numeric_drops]
    headline_keys = _headline_sentence_keys(
        plan, evidence.authoritative_scientific_claims(per_step_records), primary_result_facts, claim_labels,
    )
    loss = removal_losses([*evidence_drops, *before], all_drops, headline_keys)
    repair_scaffold = writer_scaffold
    if evidence_drops:
        repair_scaffold = repair_filtered_section_openers(
            scaffold_without_removed_sentences(writer_scaffold, evidence_drops),
            before_filter=writer_scaffold,
        )
    repair_scaffold = scaffold_without_removed_sentences(repair_scaffold, numeric_drops)
    require_stale_citation_section_tokens(writer_scaffold, repair_scaffold, unregistered_evidence)
    if removed:
        numeric_filtered_path = run_dir / "manuscript_scaffold_numeric_filtered.md"
        numeric_filtered_path.write_text(numeric_sources["label_spans"].release(filtered), encoding="utf-8")
        evidence.register_file(
            kind="log", description="Manuscript after STRICT numeric provenance sentence filtering.",
            source_path=numeric_filtered_path, evidence_id="manuscript_scaffold_numeric_filtered",
            producer="pipeline", generation_mode="system", on_sha_change="new_id",
        )
        _record_binding_filter(
            findings, feedback, validator="manuscript_numeric_auditor",
            reason_code=NUMERIC_REMOVAL, removed_count=len(numeric_drops),
            evidence_ids=("manuscript_scaffold_numeric_filtered",),
        )
    return filtered, feedback, loss, repair_scaffold


def _apply_binding_literature_hygiene(
    scaffold: str,
    *,
    literature: Optional[LiteratureBundle],
    current_evidence_names: Sequence[str],
    evidence: Any,
    run_dir: Path,
    findings: List[ValidationFinding],
    context: ResearchContext | None = None,
    plan: AnalysisPlan | None = None,
    host_writer_fallback: bool = False,
) -> str:
    """Sanitize literature citation syntax and verify cited keys before binding."""
    scaffold = normalize_literature_citation_wrappers(scaffold)
    scaffold, mistyped_literature_repairs = repair_evidence_ids_mistyped_as_literature(
        scaffold,
        literature,
        evidence_ids=tuple(current_evidence_names),
    )
    if mistyped_literature_repairs:
        findings.append(
            ValidationFinding(
                validator="manuscript_literature",
                severity="warning",
                message=(
                    "Removed evidence id(s) mistyped as literature keys: "
                    + ", ".join(mistyped_literature_repairs)
                ),
                detail={"evidence_ids": mistyped_literature_repairs},
            )
        )
    scaffold, removed_unknown_keys, removed_unknown_sentences = (
        remove_sentences_with_unknown_literature_keys(scaffold, literature)
    )
    if removed_unknown_keys:
        findings.append(
            ValidationFinding(
                validator="manuscript_literature",
                severity="warning",
                message=(
                    "Deleted sentence(s) that cited keys outside the exact "
                    "run-bound literature bundle; no replacement source was inferred."
                ),
                detail={
                    "unknown_keys": removed_unknown_keys,
                    "removed_sentence_count": removed_unknown_sentences,
                },
            )
        )
    unverified_drop = drop_unverified_literature_citations(
        scaffold,
        literature,
        plan=plan,
        database=getattr(getattr(context, "cohort", None), "database", None),
        require_venue_or_identifier=False,
    )
    if unverified_drop.dropped_keys:
        scaffold = unverified_drop.manuscript
        findings.append(
            ValidationFinding(
                validator="manuscript_literature",
                severity="warning",
                message=(
                    "Dropped literature/plan citation(s) failing completeness "
                    "verification: " + ", ".join(unverified_drop.dropped_keys)
                ),
                detail={
                    "dropped_keys": list(unverified_drop.dropped_keys),
                    "reasons_by_key": {
                        k: list(v) for k, v in unverified_drop.reasons_by_key.items()
                    },
                    "editorial_open_items": list(unverified_drop.editorial_open_items),
                },
            )
        )
    # Rewrites after the write-phase repair can drop the comparator citation.
    scaffold = _restore_binding_context_citations(
        scaffold, literature=literature, findings=findings
    )
    _persist_literature_audit(
        scaffold, literature=literature, evidence=evidence,
        run_dir=run_dir, findings=findings,
        host_writer_fallback=host_writer_fallback and not removed_unknown_keys and not unverified_drop.dropped_keys,
    )
    return scaffold


def _project_registered_report_content(
    scaffold: str, *, evidence: Any, records: Sequence[Dict[str, Any]],
    plan: AnalysisPlan | None, context: ResearchContext | None,
    primary_result_facts: tuple[Any, ...], selected_question_facts: Sequence[Any],
    reader_display_labels: Mapping[str, str], claim_labels: Mapping[str, str],
    host_refill_sections: Sequence[str], current_evidence_names: Sequence[str],
    reader_tables: Sequence[ReaderTableCallout], reader_figures: Sequence[ReaderFigureCallout],
    label_spans: RegisteredLabelSpans, language: str = "en",
) -> tuple[str, tuple[Any, ...], frozenset[str]]:
    """Project verified host content after Writer filtering and before binding."""
    from .cohort_and_diagnostic_facts import (
        place_methods_promised_result_facts,
        registered_diagnostic_kinds_from_records,
    )
    from .descriptive_report_facts import ORDERED_CONTINUOUS_TREND_PRODUCT
    from .manuscript_quality import repair_registered_display_callouts
    from .manuscript_draft_delivery import project_adjusted_model_disclosures
    from .prediction_manuscript_methods import place_prediction_methods

    host_facts = tuple(fact for fact in primary_result_facts
                       if fact.product_id in {"landmark_population", ORDERED_CONTINUOUS_TREND_PRODUCT})
    scaffold = render_descriptive_report_claims(
        place_descriptive_report_facts(scaffold, (*selected_question_facts, *host_facts)), primary_result_facts,
    )
    scaffold = place_prediction_methods(scaffold, evidence=evidence, records=records, plan=plan, roster_projected=True)
    scaffold, placed_diagnostic_facts = place_methods_promised_result_facts(
        scaffold, records=records, evidence=evidence, reader_display_labels=reader_display_labels,
        context=context, place=place_descriptive_report_facts, label_spans=label_spans,
    )
    primary_result_facts = (*primary_result_facts, *placed_diagnostic_facts)
    if host_refill_sections:
        from .manuscript_host_convergence import refill_registered_result_sections

        scaffold = refill_registered_result_sections(
            scaffold, sections=host_refill_sections, primary_result_facts=primary_result_facts,
            evidence=evidence, records=records, plan=plan, claim_labels=claim_labels,
        )
    diagnostic_kinds = registered_diagnostic_kinds_from_records(records, evidence=evidence)
    # Filtering can remove model-authored callouts. Reapply the registered ones.
    scaffold, _ = repair_registered_display_callouts(
        scaffold, analysis_plan=plan, reader_tables=reader_tables, reader_figures=reader_figures,
        expected_display_labels=expected_manuscript_display_labels(
            current_evidence_names, reader_tables, reader_figures=reader_figures,
        ),
    )
    scaffold = project_adjusted_model_disclosures(
        scaffold, plan=plan, records=records, evidence=evidence, language=language,
    )
    return scaffold, primary_result_facts, diagnostic_kinds


def _adjusted_model_open_feedback(plan, records):
    from .manuscript_draft_delivery import adjusted_model_open_feedback

    return adjusted_model_open_feedback(plan, records)


def _audit_bound_reader_labels(
    bound: str, *, plan: AnalysisPlan | None, context: ResearchContext | None, evidence: Any,
    per_step_records: Sequence[Dict[str, Any]], run_dir: Path, language: str,
    findings: List[ValidationFinding],
) -> tuple[ReaderLabelFinding, ...]:
    from .manuscript_figures import ManuscriptFigureProjectionError
    from .manuscript_finding_classes import LANDMARK_REGISTRATION_MISSING

    try:
        _, gallery, label_findings = project_and_audit_reader_displays(
            bound, plan=plan, context=context, records=evidence.current_verified_records(per_step_records),
            run_dir=run_dir, language=language,
        )
    except (ManuscriptTableProjectionError, ManuscriptFigureProjectionError):
        # The existing provenance and document projection audits own these failures.
        return ()
    findings.extend(finding for finding in gallery.findings
                    if (finding.detail or {}).get("reason_code") == LANDMARK_REGISTRATION_MISSING)
    _record_reader_label_findings(findings, label_findings)
    return label_findings


def _registered_label_repairs(before, after, context, labels, language):
    if before == after:
        return ()
    registered = paper_language_display_labels(context, labels, language=language, include_unlabeled=True)
    raw = audit_reader_display_labels(before, registered, context=context, language=language)
    remaining = set(audit_reader_display_labels(after, registered, context=context, language=language))
    return tuple(
        RepairFeedback(REGISTERED_LABEL_REPLACED, "manuscript", {
            "host_replaced": True, "excerpt_hash": editorial_excerpt_hash(item.key),
        })
        for item in raw if item.code == RAW_READER_LABEL and item not in remaining
    )


def _reject_repairable_bound_text(
    bound, *, critique_codes, critique, label_findings,
    evidence, per_step_records, run_dir, numeric_binding_map,
):
    from .manuscript_draft_delivery import stop_for_integrity_codes

    codes = set(critique_codes) | {item.code for item in label_findings if item.blocking}
    # Match post-projection labels back to entire Writer sentences in the repair owner.
    excerpts = reader_label_excerpts(bound, label_findings)
    if UNSUPPORTED_RESULT_CLAIM in critique_codes and not (set(critique.concerns) - {CRITIC_RESULT_CONCERN}):
        excerpts[UNSUPPORTED_RESULT_CLAIM] = critique.unsupported_claims
    if not critique_codes or set(critique_codes) == {UNSUPPORTED_RESULT_CLAIM}:
        causal = _causal_delivery_blockers(
            bound=bound, evidence_records=evidence.current_verified_records(per_step_records), run_dir=run_dir,
            numeric_binding_map=numeric_binding_map, evidence_aliases=evidence.aliases(),
        )
        if causal:
            codes.add(CAUSAL_ASSOCIATIONAL_CLAIM)
            excerpts[CAUSAL_ASSOCIATIONAL_CLAIM] = [item.sentence for item in causal]
    if codes and codes <= excerpts.keys():
        raise stop_for_integrity_codes(
            codes, {"text_integrity_sentences": excerpts}, body=BlockedBody(bound, "bound"),
        )


def _binding_integrity_codes(quality_errors, findings, *, bound, numeric_binding_map):
    literals = extract_bound_numeric_literals(bound, numeric_binding_map)
    codes = set()
    for item in quality_errors:
        verdict = classify_finding(item.code, excerpts=item.excerpts, bound_literals=literals)
        if verdict.blocking:
            code = FINDING_INTEGRITY_BREACH if classify_finding_code(verdict.code) == "editorial" else verdict.code
            codes.add(code)
    for finding in findings:
        if finding.severity != "error":
            continue
        if finding.validator == "manuscript_numeric_auditor":
            codes.add(NUMERIC_PROVENANCE_FAILED)
        if finding.validator in {"manuscript_provenance", "evidence_bound_writer"}:
            codes.add(UNVERIFIED_EVIDENCE)
        if finding.validator == "manuscript_literature" and not is_writer_fallback_literature_pending(finding.detail):
            codes.add("MANUSCRIPT_EXACT_LITERATURE_BINDING_INCOMPLETE")
        if finding.validator == "manuscript_reader_labels":
            codes.add(finding.detail["reason_code"])
    return tuple(sorted(codes))


def _bound_review_baseline_mentions(context, labels, plan):
    return baseline_reporting_mentions(
        context, labels,
        table_one_variables=tuple(
            item.name for step in plan.steps if step.table_one_spec is not None
            for item in step.table_one_spec.variables
        ) if plan is not None and any(step.table_one_spec is not None for step in plan.steps) else None,
    )


def _links_match_verified_evidence(bound, records, resolve):
    by_path = {record.relative_path: record for record in records}
    for link in _EVIDENCE_LINK_RE.finditer(bound):
        label, _, target = link[0][1:-1].partition("](")
        path, marker, stamp = target.partition(' "sha256=')
        record = by_path.get(path)
        if record is None:
            return False
        if marker:
            labelled = resolve(label)
            if labelled is None or labelled.evidence_id != record.evidence_id or stamp != record.sha256[:8] + '"':
                return False
    return True


def _register_bound_scaffold(
    bound: str, *, evidence: Any, run_dir: Path, context: ResearchContext | None,
    writer_probe_mode: bool, writer_probe_failed_steps: Sequence[str],
) -> tuple[str, Path, str]:
    evidence_id = "manuscript_scaffold_writer_probe" if writer_probe_mode else "manuscript_scaffold_bound"
    path = run_dir / f"{evidence_id}.md"
    bound = write_report(path, bound, context.cohort.provenance if context is not None else None)
    record = evidence.register_file(
        kind="log",
        description=(
            "Diagnostic writer-probe manuscript scaffold forced past a failed execution gate."
            if writer_probe_mode
            else "Manuscript scaffold with evidence ids resolved to file links + sha256."
        ),
        source_path=path,
        evidence_id=evidence_id,
        producer="pipeline",
        generation_mode="system",
        metadata={
            "writer_probe_mode": True,
            "writer_probe_failed_steps": list(writer_probe_failed_steps),
        } if writer_probe_mode else None,
        on_sha_change="new_id",
    )
    return bound, path, record.evidence_id


def _record_writer_scaffold_filter(run_dir, evidence, findings, scaffold, removed_sentences):
    findings.append(ValidationFinding(
        validator="evidence_bound_writer", severity="warning",
        message=f"Filtered {len(removed_sentences)} result-like sentence(s) without evidence placeholders before manuscript binding.",
        detail={"removed_sentences": removed_sentences},
    ))
    path = run_dir / "manuscript_scaffold_filtered.md"
    path.write_text(scaffold, encoding="utf-8")
    evidence.register_file(
        kind="log", description="Manuscript scaffold after evidence-bound filtering.",
        source_path=path, evidence_id="manuscript_scaffold_filtered", producer="pipeline",
        generation_mode="system", on_sha_change="new_id",
    )


def _bind_and_review_manuscript(
    pipeline: Any,
    *,
    critic: CriticAgent,
    evidence: Any,
    findings: List[ValidationFinding],
    literature: Optional[LiteratureBundle],
    per_step_records: Sequence[Dict[str, Any]],
    current_evidence_names: Sequence[str],
    scaffold: str,
    writer_error_message: Optional[str],
    writer_probe_mode: bool,
    writer_probe_failed_steps: Sequence[str],
    run_dir: Path,
    reader_display_labels: Mapping[str, str],
    manuscript_language: str,
    executed_models: Sequence[str] | Mapping[str, str] = (),
    context: ResearchContext | None = None,
    plan: AnalysisPlan | None = None,
    reader_tables: Sequence[ReaderTableCallout] = (),
    reader_figures: Sequence[ReaderFigureCallout] = (),
    unregistered_evidence: Sequence[UnregisteredEvidence] = (),
    host_refill_sections: Sequence[str] = (),
    host_writer_fallback: bool = False,
    review_critic: Callable | None = None,
    repair_text_integrity: bool = False,
) -> _BindingStageResult:
    """Bind manuscript claims to current evidence and persist the critique."""
    finding_start = len(findings)
    label_spans = RegisteredLabelSpans()
    writer_scaffold, availability = prepare_baseline_availability(
        scaffold, evidence=evidence, records=per_step_records, context=context,
        labels=reader_display_labels, language=manuscript_language, label_spans=label_spans, plan=plan,
    )
    scaffold, editorial_feedback = _adjudicate_writer_scaffold(
        writer_scaffold, evidence=evidence, per_step_records=per_step_records, run_dir=None, findings=findings,
        unregistered_evidence=unregistered_evidence, host_model_rosters=True, plan=plan, language=manuscript_language,
    )
    demo_source = registered_demo_source(context)
    if demo_source is not None:
        scaffold = strip_writer_demo_source_fields(scaffold)
    claim_labels = reader_claim_labels(context, reader_display_labels)
    primary_result_facts = compile_primary_counts_only_report_facts(
        per_step_records, evidence=evidence, reader_display_labels=reader_display_labels,
        context=context, manuscript_language=manuscript_language, plan=plan,
        include_repair_facts=True, label_spans=label_spans,
        include_ordered_outcome_facts=host_writer_fallback,
    )
    scaffold, selected_question_facts = take_question_fact_tokens(scaffold, primary_result_facts)
    scaffold = _apply_binding_literature_hygiene(
        scaffold,
        literature=literature,
        current_evidence_names=current_evidence_names,
        evidence=evidence,
        run_dir=run_dir,
        findings=findings,
        context=context,
        plan=plan,
        host_writer_fallback=host_writer_fallback,
    )

    enforce = partial(evidence.enforce_evidence_bound_scaffold, per_step_records=per_step_records)
    evidence_drops, evidence_feedback = (), ()
    try:
        if unregistered_evidence or writer_probe_mode:
            evidence_bound_scaffold, removed_sentences, evidence_drops, evidence_feedback = (
                enforce_after_evidence_removals(scaffold, unregistered_evidence, enforce)
            )
        else:
            scaffold, evidence_bound_scaffold, removed_sentences, strict_editorial_feedback = (
                clean_strict_editorial_prose(scaffold, enforce)
            )
            editorial_feedback += strict_editorial_feedback
    except EvidenceEnforcementError as exc:
        detail = exc.detail or {}
        removed = detail.get("removed_sentences", ())
        codes = {UNSUPPORTED_RESULT_CLAIM} if detail.get("unsupported_scientific_claim_sentences") else set()
        if any(re.search(r"\d|%", sentence) for sentence in removed):
            codes.add(NUMERIC_PROVENANCE_FAILED)
        elif removed:
            codes.add(UNSUPPORTED_RESULT_CLAIM)
        if codes:
            from .manuscript_draft_delivery import stop_for_integrity_codes

            raise stop_for_integrity_codes(codes, detail, body=BlockedBody(scaffold, "writer_scaffold")) from exc
        raise
    if evidence_feedback:
        _record_binding_filter(
            findings, evidence_feedback, validator="evidence_bound_writer",
            reason_code=EVIDENCE_REMOVAL, removed_count=len(evidence_drops),
        )
    evidence_bound_scaffold = repair_filtered_section_openers(
        evidence_bound_scaffold, before_filter=scaffold,
    )
    if removed_sentences:
        _record_writer_scaffold_filter(run_dir, evidence, findings, evidence_bound_scaffold, removed_sentences)

    plan_limitations, _ = writer_plan_review_limitations(evidence)
    protected_facts = (*evidence.manuscript_method_facts(per_step_records), *plan_limitations)
    project_text = paper_display_text_projector(
        context, reader_display_labels, language=manuscript_language, registered_codes=True,
        protected_lines=tuple(fact.scaffold for fact in (*protected_facts, *availability)), label_spans=label_spans,
    )
    projected = project_text(evidence_bound_scaffold)
    editorial_feedback += _registered_label_repairs(
        evidence_bound_scaffold, projected, context, reader_display_labels, manuscript_language,
    )
    projected, metric_citation_findings = rebind_prediction_metric_citations(
        projected, evidence=evidence, per_step_records=per_step_records, plan=plan, registered_facts=primary_result_facts,
    )
    findings.extend(metric_citation_findings)
    evidence_bound_scaffold, primary_result_facts, registered_diagnostic_kinds = _project_registered_report_content(
        projected, evidence=evidence, records=per_step_records, plan=plan, context=context,
        primary_result_facts=primary_result_facts, selected_question_facts=selected_question_facts,
        reader_display_labels=reader_display_labels, claim_labels=claim_labels,
        host_refill_sections=host_refill_sections, current_evidence_names=current_evidence_names,
        reader_tables=reader_tables, reader_figures=reader_figures, label_spans=label_spans, language=manuscript_language,
    )
    evidence_bound_scaffold, _ = place_manuscript_method_facts(evidence_bound_scaffold, availability)
    numeric_sources = method_fact_binding(evidence, per_step_records, extra_facts=availability, label_spans=label_spans)
    try:
        bound_unfiltered = evidence.bind_manuscript(
            evidence_bound_scaffold, per_step_records=per_step_records,
            reader_labels={key: label_spans.mark(label) for key, label in claim_labels.items()},
        )
    except EvidenceEnforcementError as exc:
        from .manuscript_draft_delivery import stop_for_integrity_codes

        raise stop_for_integrity_codes((UNVERIFIED_EVIDENCE,), exc.detail, body=BlockedBody(evidence_bound_scaffold, "writer_scaffold")) from exc
    bound, demoted_missing_ids = _demote_unresolved_evidence_placeholders(
        bound_unfiltered
    )
    bound, removed_tbd_sentences = _remove_tbd_sentences(bound)
    if (
        removed_tbd_sentences
        and pipeline._evidence_enforcement_mode is EvidenceEnforcementMode.STRICT
    ):
        raise rejected_bound_manuscript(
            bound_unfiltered, f"STRICT evidence mode: writer emitted {len(removed_tbd_sentences)} "
            f"sentence(s) containing [TBD]/[TODO]/[TK] placeholder(s). "
            f"The bound manuscript must not carry unresolved writer "
            f"placeholders before submission.",
            detail={"tbd_sentences": removed_tbd_sentences},
        )
    with preserve_bound_on_error(bound):
        bound, numeric_feedback, filter_loss, repair_scaffold = _filter_manuscript_numbers(
            bound, strict=pipeline._evidence_enforcement_mode is EvidenceEnforcementMode.STRICT,
            writer_scaffold=writer_scaffold, evidence_drops=evidence_drops, evidence=evidence,
            per_step_records=per_step_records, literature=literature, plan=plan, primary_result_facts=primary_result_facts,
            claim_labels=claim_labels, run_dir=run_dir, findings=findings,
            numeric_sources=numeric_sources, unregistered_evidence=unregistered_evidence,
        )
    # A Writer that failed wrote no sections for the host's sentences to survive in.
    if not writer_error_message:
        findings.extend(_bound_host_fact_findings(
            label_spans.release(bound), evidence, per_step_records, reader_display_labels, context, manuscript_language))
    bound = _repair_bound_reader_prose(
        bound,
        reader_display_labels=reader_display_labels,
        manuscript_language=manuscript_language,
        findings=findings, plan=plan,
    )
    if bound and context is not None and not writer_error_message and demo_source is None:
        bound, _bound_source_db_repairs = ensure_registered_source_database_facts(
            bound,
            database=getattr(getattr(context, "cohort", None), "database", None),
            language=manuscript_language,
        )
    from .manuscript_quality import repair_reader_structure_from_existing_prose

    bound, post_filter_structural_repairs = repair_reader_structure_from_existing_prose(
        bound, analysis_plan=plan,
    )
    if post_filter_structural_repairs:
        findings.append(
            ValidationFinding(
                validator="manuscript_quality",
                severity="warning",
                message=(
                    "Restored post-filter reader structure using only prose "
                    "that already survived the evidence and numeric gates."
                ),
                detail={"repairs": list(post_filter_structural_repairs)},
            )
        )
    result_claim_finding = _result_claim_sufficiency_finding(
        label_spans.release(bound), evidence=evidence, per_step_records=per_step_records,
        primary_result_facts=release_report_fact_labels(primary_result_facts, label_spans), claim_labels=claim_labels,
    )
    if result_claim_finding is not None:
        findings.append(result_claim_finding)
    side_findings = collect_side_findings(per_step_records)
    with preserve_bound_on_error(bound):
        bound, language_guard_detail = enforce_writer_claim_language(
            bound,
            enforcement_mode=pipeline._evidence_enforcement_mode,
            side_findings=side_findings,
        )
    if language_guard_detail:
        findings.append(
            ValidationFinding(
                validator="manuscript_language_guard",
                severity="warning",
                message=(
                    "Annotated post-hoc claim language or side-finding leakage "
                    "in SOFT evidence mode."
                ),
                detail=language_guard_detail,
            )
        )
    caveat_finding = _manifest_caveat_finding(bound)
    if caveat_finding is not None:
        findings.append(caveat_finding)
    manuscript_output_blockers: List[str] = []
    if writer_error_message:
        manuscript_output_blockers.append(
            "WriterAgent failed before producing a manuscript scaffold."
        )
    if not _has_substantive_manuscript_text(bound):
        manuscript_output_blockers.append(
            "Bound manuscript has no substantive evidence-bound prose after filtering."
        )
    if manuscript_output_blockers:
        findings.append(
            ValidationFinding(
                validator="evidence_bound_writer",
                severity="error",
                message=(
                    "Bound manuscript is empty or non-substantive after writer "
                    "execution and evidence filtering."
                ),
                detail={"blockers": manuscript_output_blockers},
            )
        )
        bound = render_not_generated(
            ManuscriptState.blocked(
                "writer_failed_before_draft" if writer_error_message
                else "writer_produced_no_bindable_prose"
            ),
            "The manuscript writer failed or produced no substantive "
            "evidence-bound prose for this run. See manifest findings for the "
            "writer and evidence-binding errors.",
        )
    with preserve_bound_on_error(bound):
        original_binding = bind_numeric_values(
            bound, evidence=evidence, enforcement_mode=pipeline._evidence_enforcement_mode,
            per_step_records=per_step_records, literature=literature, **numeric_sources)
        bound, numeric_binding_map, untraced_numerics, coverage_feedback = bind_with_reader_coverage(
            bound, evidence=evidence, per_step_records=per_step_records, literature=literature,
            enforcement_mode=pipeline._evidence_enforcement_mode, numeric_sources=numeric_sources,
            facts=primary_result_facts, plan=plan, context=context, claim_labels=claim_labels,
            bind_numeric=bind_numeric_values, original_binding=original_binding,
        )
    editorial_feedback += coverage_feedback
    primary_result_facts = release_report_fact_labels(primary_result_facts, label_spans)
    bound = _append_binding_audit_notes(bound, findings, metric_citation_findings)
    numeric_binding_findings: List[ValidationFinding] = []
    if untraced_numerics:
        numeric_binding_findings.append(
            ValidationFinding(
                validator="manuscript_numeric_auditor",
                severity="error",
                message=(
                    "Bound manuscript contains numeric values that are not "
                    "traceable to registered evidence."
                ),
                detail={"untraced_numerics": list(untraced_numerics)},
            )
        )
        findings.extend(numeric_binding_findings)
    if writer_probe_mode:
        bound = _writer_probe_banner(writer_probe_failed_steps) + "\n\n" + bound
    # Source lines keep their exact spelling through numeric binding. Apply
    # reader names to the bound lines and to host prose inserted after the
    # first projection. The projector preserves numbers and authority markup.
    bound = label_spans.release(project_text(bound))
    bound = place_executed_model_disclosure(bound, executed_models, language=manuscript_language)
    # Review the scientific draft before projecting the registered demo metadata.
    if host_writer_fallback:
        manuscript_critique = CritiqueReport(
            status="needs_revision", reviewer="HostWriterFallback",
            concerns=["Researcher review and manuscript writing remain open."],
        )
        critic_review_error, critic_changes, critique_integrity_codes = None, (), ()
    else:
        bound, manuscript_critique, critic_review_error, critic_changes, critique_integrity_codes = (
            review_critic or partial(_classify_critic_review, critic)
        )(
            bound, tuple(current_evidence_names),
        )
    editorial_feedback += critic_changes
    if demo_source is not None and not manuscript_output_blockers:
        bound, _ = ensure_registered_source_database_facts(
            bound, database=context.cohort.database, language=manuscript_language, context=context,
        )
    audited_reader_labels = None
    if repair_text_integrity and not manuscript_output_blockers:
        audited_reader_labels = _audit_bound_reader_labels(
            bound, plan=plan, context=context, evidence=evidence, findings=findings,
            per_step_records=per_step_records, run_dir=run_dir, language=manuscript_language,
        )
        _reject_repairable_bound_text(
            bound, critique_codes=critique_integrity_codes, critique=manuscript_critique,
            label_findings=audited_reader_labels, evidence=evidence, per_step_records=per_step_records,
            run_dir=run_dir, numeric_binding_map=numeric_binding_map,
        )
    bound, bound_path, bound_evidence_id = _register_bound_scaffold(
        bound, evidence=evidence, run_dir=run_dir, context=context,
        writer_probe_mode=writer_probe_mode, writer_probe_failed_steps=writer_probe_failed_steps,
    )
    if not writer_probe_mode:
        record_result_facts(
            bound, primary_result_facts, run_dir=run_dir, evidence=evidence
        )
    if demoted_missing_ids:
        unfiltered_path = run_dir / "manuscript_scaffold_bound_unfiltered.md"
        unfiltered_path.write_text(bound_unfiltered, encoding="utf-8")
        evidence.register_file(
            kind="log",
            description=(
                "Manuscript scaffold prior to demoting unresolved "
                "[evidence missing: …] placeholders to HTML comments."
            ),
            source_path=unfiltered_path,
            evidence_id="manuscript_scaffold_bound_unfiltered",
            producer="pipeline",
            generation_mode="system",
            on_sha_change="new_id",
        )
        findings.append(
            ValidationFinding(
                validator="evidence_bound_writer",
                severity="warning",
                message=(
                    f"Demoted {len(demoted_missing_ids)} unresolved "
                    f"[evidence missing: …] placeholder(s) to HTML "
                    f"comments so the manuscript still renders cleanly; "
                    f"see manuscript_scaffold_bound_unfiltered.md for "
                    f"the original."
                ),
                detail={"missing_evidence_ids": sorted(set(demoted_missing_ids))},
            )
        )
    if removed_tbd_sentences:
        findings.append(
            ValidationFinding(
                validator="evidence_bound_writer",
                severity="warning",
                message=(
                    f"Removed {len(removed_tbd_sentences)} sentence(s) containing "
                    "[TBD] from the bound manuscript; the writer must omit "
                    "unsupported values instead of leaving placeholders."
                ),
                detail={"removed_sentences": removed_tbd_sentences},
            )
        )
    manuscript_value_findings = audit_registered_manuscript_numeric_claims(bound, evidence, per_step_records)
    findings.extend(manuscript_value_findings)
    manuscript_numeric_findings = [
        *numeric_binding_findings,
        *(finding for finding in metric_citation_findings if finding.severity == "error"),
        *manuscript_value_findings,
    ]

    question_coverage_findings = writer_question_coverage(
        bound, plan=plan, facts=primary_result_facts, evidence=evidence,
        claims=evidence.authoritative_scientific_claims(per_step_records), claim_labels=claim_labels,
    )
    if not writer_error_message:
        outcome_finding = audit_reported_review_outcomes(
            bound, root=evidence.root, review_records=evidence.records(),
            verified_result_records=lambda: evidence.current_verified_records(per_step_records),
        )
        if outcome_finding is not None:
            question_coverage_findings.append(outcome_finding)
    findings.extend(question_coverage_findings)
    reader_label_findings = (
        audited_reader_labels if audited_reader_labels is not None else
        _audit_bound_reader_labels(bound, plan=plan, context=context, evidence=evidence, findings=findings,
                                  per_step_records=per_step_records, run_dir=run_dir, language=manuscript_language)
        if not writer_probe_mode and not manuscript_output_blockers else ()
    )
    reader_label_blocked = any(finding.blocking for finding in reader_label_findings)
    review_findings: list[ManuscriptQualityFinding] = []
    manuscript_quality_errors = _persist_manuscript_quality_artifacts(
        bound=bound,
        analysis_plan=plan,
        expected_primary_result_facts=primary_result_facts,
        bound_evidence_id=bound_evidence_id,
        run_dir=run_dir,
        evidence=evidence,
        findings=findings,
        expected_display_labels=expected_manuscript_display_labels(
            current_evidence_names, reader_tables, reader_figures=reader_figures
        ),
        reader_display_labels=reader_display_labels,
        expected_baseline_mentions=_bound_review_baseline_mentions(context, reader_display_labels, plan),
        registered_diagnostic_kinds=registered_diagnostic_kinds,
        context=context, publish_reader=not reader_label_blocked, review_findings=review_findings,
    )
    if not writer_probe_mode and not reader_label_blocked and not manuscript_output_blockers and not host_writer_fallback:
        _persist_reader_artifacts(
            bound=bound, numeric_binding_map=numeric_binding_map, run_dir=run_dir,
            evidence=evidence, findings=findings, context=context, plan=plan, literature=literature,
            evidence_records=evidence.current_verified_records(per_step_records),
            untraced_numerics=untraced_numerics, language=manuscript_language, bound_path=bound_path,
        )

    if demoted_missing_ids or caveat_finding:
        critique_integrity_codes += (UNVERIFIED_EVIDENCE,)
    manuscript_critique = apply_binding_findings_to_critique(
        manuscript_critique,
        manuscript_output_blockers=manuscript_output_blockers,
        caveat_finding=caveat_finding,
        manuscript_numeric_findings=manuscript_numeric_findings,
        reader_label_blocked=reader_label_blocked,
        manuscript_quality_repairs=[
            item.message for item in manuscript_quality_errors if item.code not in ADVISORY_STYLE_CODES
        ][:8],
        question_coverage_findings=question_coverage_findings,
    )
    _persist_manuscript_critique(
        critique=manuscript_critique,
        run_dir=run_dir,
        evidence=evidence,
        producer="pipeline" if critic_review_error or host_writer_fallback else "critic",
    )
    return _BindingStageResult(
        bound=bound,
        bound_path=bound_path,
        manuscript_critique=manuscript_critique,
        primary_result_facts=tuple(primary_result_facts),
        numeric_binding_map=numeric_binding_map,
        untraced_numerics=tuple(untraced_numerics),
        question_coverage_findings=tuple(question_coverage_findings),
        filter_feedback=evidence_feedback + numeric_feedback,
        filter_loss=filter_loss,
        repair_scaffold=repair_scaffold,
        reader_label_findings=reader_label_findings,
        review_critique_blocked=bool(critique_integrity_codes),
        editorial_feedback=editorial_feedback + _adjusted_model_open_feedback(plan, per_step_records),
        quality_findings=tuple(review_findings),
        quality_source_sha256=hashlib.sha256(bound.encode("utf-8")).hexdigest(),
        integrity_codes=() if manuscript_output_blockers else critique_integrity_codes + _binding_integrity_codes(
            (*manuscript_quality_errors, *(item for item in review_findings
                                           if item.severity == "warning" and item.code in ADVISORY_STYLE_CODES)),
            findings[finding_start:], bound=bound, numeric_binding_map=numeric_binding_map,
        ),
    )


def _audit_appendix_receipt_entry(run_dir: Path) -> Optional[Dict[str, str]]:
    """Return a digest-bound receipt row for ``manuscript_audit_appendix.md`` if safely present."""
    import stat as _stat
    from ..contracts.product_files import RUN_DOCUMENT_SPECS

    appendix_path = run_dir / "manuscript_audit_appendix.md"
    try:
        info = appendix_path.lstat()
    except OSError:
        return None
    max_bytes = int(RUN_DOCUMENT_SPECS["manuscript_audit_appendix.md"]["max_bytes"])
    if _stat.S_ISLNK(info.st_mode) or not _stat.S_ISREG(info.st_mode) or info.st_size > max_bytes:
        return None
    try:
        raw = appendix_path.read_bytes()
    except OSError:
        return None
    if len(raw) > max_bytes:
        return None
    return {
        "name": appendix_path.name,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _bind_pdf_receipt_to_bound_manuscript(
    *, receipt_path: Path, bound_path: Path, bound: str, run_dir: Path,
    bind_empty_bibliography: bool = False,
) -> None:
    """Bind a newly rendered PDF receipt to the exact current draft."""
    from ..authority.evidence_store import _atomic_write_text
    from ..contracts.product_files import EMPTY_BIBTEX

    expected = bound.encode("utf-8")
    if bound_path.read_bytes() != expected:
        raise ValueError("manuscript_bound_changed_during_pdf_render")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if not isinstance(receipt, dict) or receipt.get("schema_version") != "easyicu.manuscript_pdf_receipt.v1":
        raise ValueError("manuscript_pdf_receipt_invalid")
    receipt["bound_manuscript_sha256"] = hashlib.sha256(expected).hexdigest()
    appendix_entry = _audit_appendix_receipt_entry(run_dir)
    if appendix_entry is not None:
        receipt["audit_appendix"] = appendix_entry
    if bind_empty_bibliography:
        # The compiler skips BibTeX when there are no citations, but the
        # downloadable bibliography still belongs to the rendered draft.
        receipt["bibliography"] = {
            "name": "manuscript_scaffold.bib",
            "sha256": hashlib.sha256(EMPTY_BIBTEX.encode()).hexdigest(),
        }
    _atomic_write_text(receipt_path, json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n", expected_root=run_dir)


def _bind_audit_appendix_to_pdf_receipt(*, run_dir: Path) -> None:
    """Bind an optional ``manuscript_audit_appendix.md`` digest into an existing PDF receipt."""
    from ..authority.evidence_store import _atomic_write_text

    appendix_entry = _audit_appendix_receipt_entry(run_dir)
    if appendix_entry is None:
        return
    receipt_path = run_dir / "manuscript_pdf_receipt.json"
    if not receipt_path.is_file():
        return
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(receipt, dict) or receipt.get("schema_version") != "easyicu.manuscript_pdf_receipt.v1":
        return
    if receipt.get("audit_appendix") == appendix_entry:
        return
    receipt["audit_appendix"] = appendix_entry
    _atomic_write_text(receipt_path, json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n", expected_root=run_dir)


def _causal_delivery_blockers(*, bound: str, evidence_records: Sequence[Any], run_dir: Path,
                              numeric_binding_map: Optional[Mapping[str, Any]] = None,
                              evidence_aliases: Mapping[str, str] | None = None) -> list[Any]:
    """Detect a causal assertion linked to a current associational result."""
    import re
    from ..review.causal_audit import CausalLanguageHit, _EVIDENCE_ID_RE, _iter_sentences

    text = re.sub(r"(?m)^\s*\[\^[^\]]+\]:.*$", " ", bound)
    for alias, canonical in (evidence_aliases or {}).items():
        text = text.replace(f"[{alias}](evidence/", f"[{canonical}](evidence/")
    for footnote, claim in (numeric_binding_map or {}).items():
        evidence_id = str(getattr(claim, "evidence_id", "") or "")
        if evidence_id:
            text = text.replace(f"[^{footnote}]", "{evidence:" + evidence_id + "}")
    sentences = []
    for sentence in _iter_sentences(text):
        # A bare negative is not a causal assertion; never remove it across a
        # contrast, where the second clause may assert another cause.
        if not re.search(r"\b(?:but|however|rather|instead)\b|但|而是|却|反而", sentence, re.I):
            sentence = re.sub(r"\b(?:not|never)\s+(?:(?:directly|necessarily)\s+)?(?:cause[sd]?|caused|causing|reduce[sd]?|led to|leads to)\b", " ", sentence, flags=re.I)
            sentence = re.sub(r"(?:未|不|没有|并非|不能)(?:直接|显著|明显)?(?:导致|造成|引起|致使|降低|减少|提高|增加)", " ", sentence)
        sentences.append(sentence)
    text = "\n".join(sentences)
    audit = run_causal_audit(evidence_records=evidence_records, run_dir=run_dir, bound_manuscript=text)
    hits = [hit for hit in audit.language_hits if "associational" in hit.linked_effect_labels]
    labels = {item.evidence_id: item.label for item in audit.effect_labels}
    for sentence in sentences:
        ids = [a or b for a, b in _EVIDENCE_ID_RE.findall(sentence)]
        assoc = [eid for eid in ids if labels.get(eid) == "associational"]
        if assoc and re.search(r"导致|造成|引起|致使|(?:降低|减少|提高|增加).{0,24}(?:死亡|风险|发生率|病死率)", sentence):
            hits.append(CausalLanguageHit(sentence=sentence, pattern="Chinese causal assertion",
                strength="strong", severity="warning", linked_evidence_ids=assoc,
                linked_effect_labels=["associational"] * len(assoc)))
    return hits


def _append_deferred_source_flow(
    pipeline: Any, *, binding: _BindingStageResult, draft: _DraftStageResult,
    context: Any, plan: AnalysisPlan, evidence: Any, run_dir: Path,
    findings: List[ValidationFinding], literature: Optional[LiteratureBundle],
    per_step_records: Sequence[Dict[str, Any]], language: str,
) -> _BindingStageResult:
    """Publish private source counts only after all manuscript model calls.

    Re-entry with this evidence is stopped by the execution and writer owners.
    This suffix uses local readers/auditors only and grants no new execution.
    """
    from ..orchestration.human_review_checkpoint import load_checkpoint
    from ..canonical_json import canonical_sha256
    from .writer_evidence import render_local_first_observed_source_flow
    from .descriptive_report_facts import render_local_outcome_missingness
    from .manuscript_provenance import verified_evidence_json

    recipe_path = run_dir / "first_observed_deferred_recipe.json"
    if not recipe_path.exists() and not recipe_path.is_symlink():
        return binding
    if "[^source_flow_" in binding.bound:
        raise ValueError("first_observed_local_report_marker_collision")
    checkpoint = load_checkpoint(run_dir / "human_review_checkpoint.json", require_pending=False)
    plan_sha = canonical_sha256(plan.model_dump(mode="json"))
    decision_sha = checkpoint.consumed_decision_sha256
    pipeline._services.publish_deferred_source_flow(
        run_dir=run_dir, evidence=evidence, approved_plan_sha256=plan_sha,
        decision_set_sha256=decision_sha,
    )
    section, new_claims = render_local_first_observed_source_flow(
        evidence=evidence, approved_plan_sha256=plan_sha,
        decision_set_sha256=decision_sha, language=language,
    )
    recipe = verified_evidence_json(evidence, "first_observed_deferred_recipe", exact_evidence_id=True)
    outcome_section, outcome_claims = "", {}
    if recipe.get("source_flow_report", {}).get("unknown_outcome_count_required") is True:
        outcome_section, outcome_claims = render_local_outcome_missingness(
            plan=plan, records=per_step_records, evidence=evidence, language=language,
        )
    bound = binding.bound.rstrip() + section + outcome_section
    claims = {**binding.numeric_binding_map, **new_claims, **outcome_claims}
    current_records = evidence.current_verified_records(per_step_records)
    # Raise on a broken link before replacing any reader-facing manuscript.
    try:
        build_manuscript_reader(manuscript=bound, evidence=evidence, binding_map=claims,
            plan=plan, literature=literature, evidence_records=current_records,
            untraced_numerics=binding.untraced_numerics, context=context, language=language)
    except ManuscriptRegisteredLabelLeak as exc:
        from .manuscript_draft_delivery import stop_for_integrity_codes

        _record_reader_label_findings(findings, exc.findings)
        raise stop_for_integrity_codes(
            (finding.code for finding in exc.findings if finding.blocking), run_dir=run_dir, evidence=evidence,
            diagnostics=integrity_diagnostics(bound, {}, label_findings=exc.findings), body=BlockedBody(bound, "bound"),
        ) from exc
    bound = write_report(binding.bound_path, bound, context.cohort.provenance)
    record = evidence.register_file(kind="log", description="Manuscript with locally verified source-population counts.",
        source_path=binding.bound_path, evidence_id="manuscript_scaffold_bound", producer="pipeline",
        generation_mode="system", on_sha_change="new_id")
    record_result_facts(bound, binding.primary_result_facts, run_dir=run_dir, evidence=evidence)
    _persist_reader_artifacts(bound=bound, numeric_binding_map=claims, run_dir=run_dir,
        evidence=evidence, findings=findings, context=context, plan=plan, literature=literature,
        evidence_records=current_records, untraced_numerics=binding.untraced_numerics,
        language=language, bound_path=binding.bound_path)
    _persist_manuscript_quality_artifacts(bound=bound, bound_evidence_id=record.evidence_id,
        run_dir=run_dir, evidence=evidence, findings=findings, analysis_plan=plan,
        context=context,
        expected_primary_result_facts=binding.primary_result_facts,
        expected_display_labels=expected_manuscript_display_labels(
            draft.current_evidence_names, draft.reader_tables, reader_figures=draft.reader_figures
        ),
        reader_display_labels=dict(plan.display_labels or {}),
        expected_baseline_mentions=baseline_reporting_mentions(
            context,
            plan.display_labels,
            table_one_variables=(
                tuple(
                    item.name
                    for step in plan.steps
                    if step.table_one_spec is not None
                    for item in step.table_one_spec.variables
                )
                if any(step.table_one_spec is not None for step in plan.steps)
                else None
            ),
        ))
    findings.append(ValidationFinding(validator="first_observed_local_report", severity="info",
        message="Source population counts were bound locally after model review; no model reviewed or received this host-generated section.",
        evidence_ids=["first_observed_source_flow", record.evidence_id]))
    from .manuscript_draft_delivery import sync_delivered_editorial_draft_sha256

    sync_delivered_editorial_draft_sha256(run_dir, evidence, bound)
    return replace(binding, bound=bound, numeric_binding_map=claims)


def _record_host_deliveries(
    *, plan: AnalysisPlan, run_dir: Path, bound: str, published: set[str],
) -> None:
    """Record this producer's outputs under the persisted run directory's identity."""
    from ..canonical_json import canonical_sha256
    from ..contracts.product_files import (
        HOST_DELIVERY_SOURCES,
        host_delivery_owners, host_delivery_source_digests, read_host_delivery_source,
    )
    from .host_delivery_receipt import write_host_delivery_receipt

    plan_payload = plan.model_dump(mode="json")
    owners = host_delivery_owners(plan_payload)
    if not owners:
        return
    plan_sha256 = canonical_sha256(plan_payload)
    deliveries = {}
    for kind, step_id in owners.items():
        names = HOST_DELIVERY_SOURCES[kind]
        if kind != "article_preview" and not set(names).difference({"manuscript_scaffold_bound.md"}) <= published:
            continue
        try:
            sources = {name: read_host_delivery_source(run_dir, name) for name in names}
            digests = host_delivery_source_digests(sources)
            if kind == "article_preview":
                provenance = json.loads(sources["manuscript_provenance.json"])
                if not (
                    isinstance(provenance, dict) and provenance.get("schema_version") == "easyicu.manuscript-provenance/1"
                    and provenance.get("manuscript_sha256") == digests["manuscript_scaffold_bound.md"]
                    and provenance.get("delivery_run_id") == run_dir.name
                    and provenance.get("delivery_plan_sha256") == plan_sha256
                ):
                    continue
            elif kind == "manuscript_pdf":
                receipt = json.loads(sources["manuscript_pdf_receipt.json"])
                pdf = receipt.get("pdf") if isinstance(receipt, dict) else None
                if not (
                    isinstance(pdf, dict) and receipt.get("status") == "rendered"
                    and receipt.get("bound_manuscript_sha256") == digests["manuscript_scaffold_bound.md"]
                    and pdf.get("sha256") == digests["manuscript_scaffold.pdf"]
                    and sources["manuscript_scaffold.pdf"].startswith(b"%PDF")
                ):
                    continue
            if kind != "references" and sources["manuscript_scaffold_bound.md"] != bound.encode("utf-8"):
                continue
        except (OSError, ValueError):
            continue
        deliveries[kind] = {"step_id": step_id, "sha256_by_artifact": digests}
    write_host_delivery_receipt(
        run_dir, plan_sha256=plan_sha256, owners=owners, deliveries=deliveries, selection=plan.deliverables,
    )


def _run_post_binding_causal_audit(
    *,
    enabled: bool,
    bound_manuscript: str,
    evidence_records: Sequence[Any],
    evidence: Any,
    findings: list[ValidationFinding],
    run_dir: Path,
) -> None:
    """Audit verified effect records and any manuscript available after binding."""
    causal_json = run_dir / "causal_audit_report.json"
    causal_md = run_dir / "causal_audit_report.md"
    if not enabled:
        causal_json.unlink(missing_ok=True)
        causal_md.unlink(missing_ok=True)
        return

    report = run_causal_audit(
        evidence_records=evidence_records, run_dir=run_dir, bound_manuscript=bound_manuscript,
    )
    report.write_json(causal_json)
    report.write_markdown(causal_md)
    audit_record = evidence.register_file(
        kind="statistic",
        description=(
            "Causal-claim audit (O18): effect labels "
            "(associational / causal_explicit / causal_overclaimed) and causal-language hits."
        ),
        source_path=causal_json, evidence_id="causal_audit_report",
        producer="pipeline", generation_mode="system", on_sha_change="new_id",
    )
    evidence.register_file(
        kind="log", description="Human-readable causal-audit summary (O18).",
        source_path=causal_md, evidence_id="causal_audit_summary",
        producer="pipeline", generation_mode="system", on_sha_change="new_id",
    )
    audit_id = audit_record.evidence_id
    summary = report.summary()
    if summary["n_effects_labelled"] > 0 or summary["n_language_errors"] > 0:
        findings.append(
            ValidationFinding(
                validator="causal_audit",
                severity="info",
                message=(
                    f"Labelled {summary['n_effects_labelled']} effect(s); "
                    f"{summary['n_associational']} associational, "
                    f"{summary['n_causal_explicit']} causal_explicit, "
                    f"{summary['n_causal_overclaimed']} causal_overclaimed."
                ),
                evidence_ids=[audit_id],
                detail=summary,
            )
        )
    for hit in report.language_hits:
        findings.append(
            ValidationFinding(
                validator="causal_audit",
                severity=hit.severity,
                message=(
                    f"Causal language over {hit.strength} pattern "
                    f"`{hit.pattern}` cited "
                    f"{hit.linked_effect_labels or 'no labelled effect'}."
                ),
                evidence_ids=[*hit.linked_evidence_ids, audit_id],
                detail={"sentence": hit.sentence[:280]},
            )
        )


def _require_pdf_source_bytes(path: Path, expected: bytes, *, run_dir: Path, evidence: Any) -> None:
    """Require the persisted render input to match the audited projection."""
    from .manuscript_draft_delivery import stop_for_integrity_codes

    try:
        matches = path.read_bytes() == expected
    except OSError:
        matches = False
    if not matches:
        for name in ("manuscript_scaffold.tex", "manuscript_scaffold.pdf", "manuscript_pdf_receipt.json"):
            (run_dir / name).unlink(missing_ok=True)
        raise stop_for_integrity_codes(
            ("MANUSCRIPT_REPAIR_AUTHORITY_CHANGED",), run_dir=run_dir, evidence=evidence,
        )


def _publish_and_audit_manuscript(
    pipeline: Any,
    *,
    bound: str,
    bound_path: Path,
    context: Any,
    plan: AnalysisPlan,
    current_verified_evidence_records: Sequence[Any],
    evidence: Any,
    findings: List[ValidationFinding],
    literature: Optional[LiteratureBundle],
    manuscript_authors: Optional[Sequence[str]],
    manuscript_title: Optional[str],
    per_step_records: Sequence[Dict[str, Any]],
    repro_envelope: Any,
    run_dir: Path,
    run_id: str,
    emit_progress: Callable[..., None],
    run_language: str = "en",
) -> None:
    """Render publication artifacts and run post-binding scientific audits."""
    from ..contracts.product_files import EMPTY_BIBTEX, host_delivery_owners
    from ..gates.visual_qa_classes import has_open_layout_visual_qa_findings
    from .manuscript_draft_delivery import ManuscriptIntegrityError, is_delivered_with_open_items

    requested = host_delivery_owners(plan.model_dump(mode="json")) if isinstance(plan, AnalysisPlan) else {}
    written: set[str] = set()
    layout_draft = has_open_layout_visual_qa_findings(findings)
    review_draft = is_delivered_with_open_items(run_dir, bound) or layout_draft
    pdf_requested = "manuscript_pdf" in requested
    selection = getattr(plan, "deliverables", None)
    export_bibtex = review_draft or "references" in requested or (selection is None and pipeline._enable_latex)
    bib_path = run_dir / "manuscript_scaffold.bib"
    bibtex = ""
    verified_lit = verified_literature_bundle(
        literature,
        plan=plan,
        database=getattr(getattr(context, "cohort", None), "database", None),
        require_venue_or_identifier=False,
    )
    if export_bibtex:
        try:
            bibtex = render_bibtex(verified_lit)
            if bibtex or review_draft or "references" in requested:
                bib_path.write_text(bibtex or EMPTY_BIBTEX, encoding="utf-8")
                if evidence.get("manuscript_bibliography") is None:
                    evidence.register_file(
                        kind="log", description=(
                            "BibTeX file rendered from the literature bundle." if bibtex
                            else "Empty BibTeX file. This run has no citable references."
                        ),
                        source_path=bib_path, evidence_id="manuscript_bibliography",
                        producer="pipeline", generation_mode="system",
                    )
                written.add(bib_path.name)
        except Exception as exc:
            findings.append(ValidationFinding(
                validator="latex_export", severity="warning", message=f"BibTeX export failed: {exc}",
            ))

    if pipeline._enable_latex or pdf_requested or review_draft:
        try:
            draft_watermark = pdf_requested or review_draft or pipeline._latex_draft_watermark
            emit_progress(
                "latex",
                "Rendering LaTeX and BibTeX scaffold.",
                run_id=run_id,
            )
            bib_basename = "manuscript_scaffold"
            # EvidenceRecord paths are already run-root-relative (normally
            # ``evidence/<file>``).  Select exactly one compile-safe export per
            # logical figure; publication TIFF remains registered for release
            # but is not a LaTeX input.
            paper_language = normalize_paper_language(run_language)
            demo_source = registered_demo_source(context)
            source_database = demo_source.label if demo_source is not None else registered_source_database_name(
                getattr(getattr(context, "cohort", None), "database", None),
                include_demo_release=False,
            )
            figure_projection = build_manuscript_figures(
                evidence_records=current_verified_evidence_records,
                run_dir=run_dir,
                language=paper_language,
            )
            findings.extend(figure_projection.findings)
            register_manuscript_figure_projection(evidence, figure_projection)
            figure_projection = project_figure_reader_labels(
                figure_projection, context=context, plan=plan, language=paper_language,
            )
            figures_without_latex_export = figure_projection.omitted_evidence_ids
            if figures_without_latex_export:
                findings.append(
                    ValidationFinding(
                        validator="latex_figure_selection",
                        severity="warning",
                        message=(
                            "Registered figures own no LaTeX-safe (PDF/PNG) "
                            "export and were omitted from the review document: "
                            + ", ".join(figures_without_latex_export)
                        ),
                        evidence_ids=list(figures_without_latex_export),
                    )
                )
            primary_analysis_n = extract_primary_analysis_n(
                per_step_records, plan=plan
            )
            reader_tables_built = build_manuscript_tables(
                plan=plan,
                evidence_records=current_verified_evidence_records,
                run_dir=run_dir,
                context=context,
                language=paper_language,
                primary_analysis_n=primary_analysis_n,
            )
            effective_title = (
                manuscript_title
                or f"EasyICU research-agent: {context.research_question}"
            )
            if paper_language == "en":
                project_text = paper_display_text_projector(
                    context, plan.display_labels if plan else {}, language=paper_language,
                )
                effective_title = project_text(effective_title)
            _require_pdf_source_bytes(bound_path, bound.encode("utf-8"), run_dir=run_dir, evidence=evidence)
            write_manuscript_audit_appendix(
                run_dir,
                bound_text=bound,
                tables=reader_tables_built,
                figures=figure_projection.figures,
                title=effective_title,
                evidence=evidence,
            )
            tex = scaffold_to_latex(
                # The bound manuscript remains the auditable authority on
                # disk.  The PDF is a reader artifact, so render the existing
                # deterministic reader projection rather than exposing raw
                # numeric-footnote definitions, audit sections, hashes, and
                # evidence identifiers (relocated to manuscript_audit_appendix.md).
                markdown=render_reader_manuscript(bound),
                title=effective_title,
                authors=manuscript_authors or ["EasyICU research-agent"],
                bibliography=verified_lit,
                bibliography_basename=bib_basename,
                inline_bibliography=not export_bibtex,
                venue_template=pipeline._latex_venue_template,
                figures=figure_projection.figures,
                figure_context=[note["text"] for note in figure_projection.context_notes],
                tables=reader_tables_built,
                draft_watermark=draft_watermark,
                language=paper_language,
                source_database=source_database,
                reader_hygiene=True,
            )
            tex_path = run_dir / "manuscript_scaffold.tex"
            tex_path.write_text(tex, encoding="utf-8")
            checked_tex = tex.encode("utf-8")
            _require_pdf_source_bytes(tex_path, checked_tex, run_dir=run_dir, evidence=evidence)
            if evidence.get("manuscript_scaffold_tex") is None:
                evidence.register_file(
                    kind="log",
                    description="LaTeX manuscript scaffold generated from the bound markdown.",
                    source_path=tex_path,
                    evidence_id="manuscript_scaffold_tex",
                    producer="pipeline",
                    generation_mode="system",
                )
            if review_draft or pdf_requested or (selection is None and pipeline._enable_pdf_render):
                bib_full = bib_path if bibtex and bib_path.name in written else None
                pdf_result = render_pdf_for_run(
                    tex_path=tex_path,
                    bib_path=bib_full,
                    output_dir=run_dir,
                    draft_watermark=draft_watermark,
                )
                if pdf_result.success and pdf_result.pdf_path is not None:
                    if pdf_result.receipt_path is None:
                        raise ValueError("manuscript_pdf_receipt_missing")
                    _require_pdf_source_bytes(tex_path, checked_tex, run_dir=run_dir, evidence=evidence)
                    _require_pdf_source_bytes(bound_path, bound.encode("utf-8"), run_dir=run_dir, evidence=evidence)
                    _bind_pdf_receipt_to_bound_manuscript(
                        receipt_path=pdf_result.receipt_path, bound_path=bound_path, bound=bound, run_dir=run_dir,
                        bind_empty_bibliography=layout_draft and not bibtex and bib_path.name in written,
                    )
                    if evidence.get("manuscript_scaffold_pdf") is None:
                        evidence.register_file(
                            kind="log",
                            description=(
                                f"Compiled manuscript PDF (engine={pdf_result.engine})."
                            ),
                            source_path=pdf_result.pdf_path,
                            evidence_id="manuscript_scaffold_pdf",
                            producer="pipeline",
                            generation_mode="system",
                        )
                    if (
                        pdf_result.receipt_path is not None
                        and evidence.get("manuscript_pdf_receipt") is None
                    ):
                        evidence.register_file(
                            kind="log",
                            description=(
                                "Digest-bound receipt for the sandboxed manuscript "
                                "PDF render."
                            ),
                            source_path=pdf_result.receipt_path,
                            evidence_id="manuscript_pdf_receipt",
                            producer="pipeline",
                            generation_mode="system",
                        )
                    written.update({pdf_result.pdf_path.name, pdf_result.receipt_path.name})
                    findings.append(
                        ValidationFinding(
                            validator="pdf_render",
                            severity="info",
                            message=(
                                f"Rendered manuscript PDF via {pdf_result.engine}."
                            ),
                            evidence_ids=["manuscript_scaffold_pdf"],
                        )
                    )
                else:
                    findings.append(
                        ValidationFinding(
                            validator="pdf_render",
                            severity="warning",
                            message=(
                                "PDF render failed or no LaTeX "
                                "engine found: " + "; ".join(pdf_result.notes)
                            ),
                        )
                    )
        except ManuscriptFigureProjectionError as exc:
            findings.append(ValidationFinding(
                validator="manuscript_figure_projection", severity="error",
                message=f"Source-bound figure projection failed: {exc}",
            ))
        except ManuscriptTablePopulationMismatchError as exc:
            findings.append(ValidationFinding(
                validator="manuscript_table_projection",
                severity="error",
                message=str(exc),
                detail={
                    "reason_code": exc.code,
                    "table_one_n": exc.table_one_n,
                    "primary_analysis_n": exc.primary_analysis_n,
                    "step_id": exc.step_id,
                },
            ))
        except ManuscriptIntegrityError:
            raise
        except ManuscriptTableProjectionError as exc:
            findings.append(ValidationFinding(
                validator="manuscript_table_projection", severity="error", message=str(exc),
            ))
        except Exception as exc:
            findings.append(
                ValidationFinding(
                    validator="latex_export",
                    severity="warning",
                    message=f"LaTeX export failed: {exc}",
                )
            )

    _run_post_binding_causal_audit(
        enabled=pipeline._enable_causal_audit,
        bound_manuscript=bound,
        evidence_records=current_verified_evidence_records,
        evidence=evidence,
        findings=findings,
        run_dir=run_dir,
    )

    # Methodological-rigor gate: does the analysis METHOD match the locked
    # study-design family? Catches a survival question answered with a static
    # odds ratio, discrimination without calibration, clusters without
    # stability, and a complete-case estimate under material missingness. The
    # causal family is deliberately delegated to the causal audit above; this
    # covers the families it does not. Advisory and best-effort: findings feed
    # the readiness gate but a rigor-audit exception never crashes the write
    # phase.
    try:
        from ..review.methodological_rigor import (
            MethodologicalRigorAuditor,
            extract_method_signals,
        )

        rigor_findings = MethodologicalRigorAuditor().audit(
            context=context,
            evidence=evidence,
            evidence_records=current_verified_evidence_records,
        )
        signals = extract_method_signals(
            context,
            evidence,
            evidence_records=current_verified_evidence_records,
        )
        if evidence.get("methodological_rigor_report") is None:
            evidence.register_json(
                kind="statistic",
                description=(
                    "Methodological-rigor audit: does the analysis method match "
                    "the locked study-design family?"
                ),
                payload={
                    "family": signals.family,
                    "signals": dict(signals.__dict__),
                    "findings": [f.model_dump(mode="json") for f in rigor_findings],
                },
                filename="methodological_rigor_report.json",
                evidence_id="methodological_rigor_report",
                producer="pipeline",
                generation_mode="system",
            )
        findings += rigor_findings
    except Exception as exc:  # pragma: no cover - defensive
        findings.append(
            ValidationFinding(
                validator="methodological_rigor",
                severity="info",
                message=f"Methodological-rigor audit skipped: {exc}",
            )
        )

    _write_reporting_checklists(
        pipeline, bound_manuscript=bound, plan=plan, context=context, evidence=evidence,
        findings=findings, per_step_records=per_step_records, run_dir=run_dir,
    )

    if pipeline._enable_reviewer_round:
        _run_drafting_reviewer_round(
            pipeline, plan=plan, per_step_records=per_step_records,
            evidence=evidence, findings=findings, bound=bound,
            repro_envelope=repro_envelope, run_dir=run_dir, context=context,
        )
    if "manuscript_pdf_receipt.json" in written:
        _bind_audit_appendix_to_pdf_receipt(run_dir=run_dir)
    if requested:
        _record_host_deliveries(plan=plan, run_dir=run_dir, bound=bound, published=written)


def _run_drafting_reviewer_round(
    pipeline: Any, *, plan: AnalysisPlan,
    per_step_records: Sequence[Dict[str, Any]], evidence: Any,
    findings: List[ValidationFinding], bound: str, repro_envelope: Any, run_dir: Path,
    context: ResearchContext | None,
) -> None:
    """Review current executed evidence without replaying historical failures."""
    _register_reproducibility_envelope_for_review(
        repro_envelope=repro_envelope,
        evidence=evidence,
        run_dir=run_dir,
    )
    reviewer_evidence_records = evidence.current_verified_records(per_step_records)
    active_review_findings, _, _ = current_validation_findings(
        plan=plan, per_step_records=per_step_records, findings=findings,
        evidence=evidence, run_dir=run_dir, manuscript_text=bound,
        context=context,
    )
    primary_bindings = derive_reviewer_primary_result_bindings(
        evidence_store=evidence, per_step_records=per_step_records,
        current_case_scientific_runtime_authority=getattr(
            getattr(pipeline, "_scientific_runtime_authorities", None), "current_case", None,
        ),
        scientific_runtime_projection_sha256=getattr(
            pipeline, "_scientific_runtime_projection_sha256", None,
        ),
    )
    reviewer_report = run_reviewer_round(
        evidence_records=reviewer_evidence_records,
        findings=[f for f in active_review_findings if f.validator != "reviewer_round"],
        per_step_records=per_step_records,
        primary_result_bindings=primary_bindings,
        run_dir=run_dir,
        round_index=0,
    )
    reviewer_md = run_dir / "reviewer_report.md"
    reviewer_json = run_dir / "reviewer_report.json"
    from hashlib import sha256

    source_digest = sha256(bound.encode("utf-8")).hexdigest()
    reviewer_md.write_text(reviewer_report.to_markdown(), encoding="utf-8")
    reviewer_json.write_text(
        json.dumps({**reviewer_report.to_json(), "source_manuscript_sha256": source_digest}, indent=2, default=str),
        encoding="utf-8",
    )
    reviewer_record = evidence.register_file(
            kind="log",
            description=(
                "Three-role simulated reviewer report (O15): "
                "statistician / clinician / methodologist."
            ),
            source_path=reviewer_md,
            evidence_id="reviewer_report",
            producer="pipeline",
            generation_mode="system",
            on_sha_change="new_id",
        )
    reviewer_json_record = evidence.register_file(
            kind="log",
            description="Structured reviewer report (O15).",
            source_path=reviewer_json,
            evidence_id="reviewer_report_json",
            producer="pipeline",
            generation_mode="system",
            on_sha_change="new_id",
            metadata={"source_manuscript_sha256": source_digest},
        )
    summary = reviewer_report.summary()
    rec = summary["aggregated_recommendation"]
    severity = {
        "accept": "info",
        "minor_revision": "info",
        "major_revision": "warning",
        "reject": "error",
    }.get(rec, "info")
    findings.append(
        ValidationFinding(
            validator="reviewer_round",
            severity=severity,
            message=(
                f"Simulated reviewers returned `{rec}` "
                f"(info={summary['counts'].get('info', 0)}, "
                f"minor={summary['counts'].get('minor', 0)}, "
                f"major={summary['counts'].get('major', 0)}, "
                f"reject={summary['counts'].get('reject', 0)})."
            ),
            evidence_ids=[reviewer_record.evidence_id, reviewer_json_record.evidence_id],
            detail={**summary, "source_manuscript_sha256": source_digest},
        )
    )


def _register_reproducibility_envelope_for_review(
    *,
    repro_envelope: Any,
    evidence: Any,
    run_dir: Path,
) -> None:
    """Publish the completed call envelope before the reviewer reads evidence.

    Planning and manuscript generation are the stochastic stages.  By this
    point both are complete; the remaining review and finalisation code is
    deterministic.  Registering the envelope here prevents the reviewer from
    reporting it missing merely because finalisation has not run yet.
    """

    if repro_envelope is None:
        return
    envelope_path = run_dir / "reproducibility_envelope.json"
    repro_envelope.to_disk(envelope_path)
    evidence.register_file(
        kind="log",
        description=(
            "LLM reproducibility envelope (O20): per-call prompt/response "
            "sha256, requested seed, temperature, provider/model, and a "
            "PHI-safe environment snapshot."
        ),
        source_path=envelope_path,
        evidence_id="reproducibility_envelope",
        producer="pipeline",
        generation_mode="system",
        on_sha_change="new_id",
    )


def _development_runtime_lineage_allowed(pipeline: Any) -> bool:
    """Allow mixed-image lineage only for explicitly non-paper coordinates."""

    if bool(getattr(pipeline, "_development_diagnostic", False)):
        return True
    submission_profile_name = str(
        getattr(pipeline, "_submission_profile_name", "") or ""
    ).strip()
    return bool(
        submission_profile_name and not is_paper_facing_profile(submission_profile_name)
    )


def _write_reproducibility_artifacts(
    pipeline: Any,
    *,
    plan_result: PlanPhaseResult,
    evidence: Any,
    findings: List[ValidationFinding],
    current_verified_evidence_records: Sequence[Any],
    run_dir: Path,
    plan: AnalysisPlan | None = None,
) -> None:
    """Persist the notebook, dependency lock, and development lineage."""
    # O26 — Notebook + lockfile. Concatenates every per-step
    # generated script in plan order into a single runnable
    # ``run.ipynb`` and captures the interpreter's installed
    # packages in ``requirements.lock.txt``. Runs regardless of
    # reviewer / checklist flags so the reproducibility artefacts
    # are always present.
    development_lineage_allowed = _development_runtime_lineage_allowed(pipeline)
    captured_runtime_lock = _validated_runtime_lock(
        run_dir,
        allow_development_lineage=development_lineage_allowed,
    )
    try:
        if development_lineage_allowed and captured_runtime_lock is not None:
            lineage_path = _write_development_runtime_lineage(run_dir)
            lineage_record = evidence.register_file(
                kind="log",
                description=(
                    "Exact per-step Docker image and lock lineage for an "
                    "explicitly non-paper development diagnostic."
                ),
                source_path=lineage_path,
                evidence_id="development_runtime_lineage",
                producer="pipeline",
                generation_mode="system",
                metadata={
                    "paper_authority": False,
                    "diagnostic_only": True,
                },
                on_sha_change="new_id",
            )
            findings.append(
                ValidationFinding(
                    validator="development_runtime_lineage",
                    severity="warning",
                    message=(
                        "This explicitly non-paper diagnostic resumed across "
                        "framework images. Exact per-step runtime lineage was "
                        "retained; a fresh single-image run is required for "
                        "paper authority."
                    ),
                    evidence_ids=[lineage_record.evidence_id],
                    detail={
                        "paper_authority": False,
                        "diagnostic_only": True,
                    },
                )
            )
        notebook_steps: List[NotebookStep] = []
        plan = plan if plan is not None else plan_result.plan
        # Preserve plan order: iterate plan, pick first 'code'
        # evidence per step.
        code_records_by_step: Dict[str, Any] = {}
        for rec in current_verified_evidence_records:
            if rec.kind != "code":
                continue
            step_id = rec.produced_by_step or ""
            if step_id and step_id not in code_records_by_step:
                code_records_by_step[step_id] = rec
        for step in plan.steps:
            rec = code_records_by_step.get(step.step_id)
            if rec is None:
                continue
            candidates = [
                run_dir / "evidence" / rec.relative_path,
                run_dir / rec.relative_path,
            ]
            path = next((p for p in candidates if p.exists()), None)
            if path is None:
                continue
            try:
                code_text = path.read_text(encoding="utf-8")
            except Exception:
                continue
            notebook_steps.append(
                NotebookStep(
                    step_id=step.step_id,
                    intent=step.intent,
                    code=code_text,
                )
            )
        nb_path = run_dir / "run.ipynb"
        if notebook_steps:
            notebook = build_notebook(
                research_question=plan_result.context.research_question,
                cohort_relative_path="cohort.parquet",
                steps=notebook_steps,
            )
            write_notebook(nb_path, notebook)
            evidence.register_file(
                kind="code", description="Auto-generated Jupyter notebook re-running every plan step top-to-bottom (O26).",
                source_path=nb_path, evidence_id="run_notebook",
                producer="pipeline", generation_mode="system", on_sha_change="new_id",
            )
        else:
            nb_path.unlink(missing_ok=True)
        lockfile_path = run_dir / "requirements.lock.txt"
        lockfile_path.write_text(
            build_requirements_lockfile(captured_runtime_lock), encoding="utf-8"
        )
        if not development_lineage_allowed:
            _assert_registered_runtime_lock_matches(evidence, lockfile_path)
        existing_lock_record = evidence.get("requirements_lockfile")
        if existing_lock_record is None or development_lineage_allowed:
            evidence.register_file(
                kind="log",
                description=(
                    "Execution-runtime requirements lockfile captured at run "
                    "time (O26)."
                ),
                source_path=lockfile_path,
                evidence_id="requirements_lockfile",
                producer="pipeline",
                generation_mode="system",
                metadata={
                    "runtime_source": (
                        "docker_runner"
                        if captured_runtime_lock is not None
                        else "host_interpreter"
                    ),
                    "paper_authority": not development_lineage_allowed,
                    "diagnostic_only": development_lineage_allowed,
                },
                on_sha_change=("new_id" if development_lineage_allowed else "raise"),
            )
    except RuntimeProvenanceMismatchError:
        raise
    except Exception as exc:
        findings.append(
            ValidationFinding(
                validator="repro_artifacts",
                severity="warning",
                message=(
                    f"Failed to build run.ipynb / lockfile: {type(exc).__name__}: {exc}"
                ),
            )
        )


def _draft_bind_and_repair_manuscript(
    pipeline: Any, *, context: Any, agent_context: Any, evidence: Any,
    findings: List[ValidationFinding], literature: Optional[LiteratureBundle],
    per_step_records: Sequence[Dict[str, Any]], plan_result: PlanPhaseResult,
    execute_result: ExecutePhaseResult, critic: CriticAgent,
    role_resolver: Callable[[str], Any], prompt_version: str, runtime_state: Any,
    run_dir: Path, run_id: str, run_language: str,
    writer_probe_mode: bool, writer_probe_failed_steps: Sequence[str],
    emit_progress: Callable[..., None],
) -> tuple[_DraftStageResult, _BindingStageResult]:
    """Feed final audit feedback to the existing bounded section repair owner."""
    from .manuscript_audit_repair import REPAIRABLE_MANUSCRIPT_CODES, run_manuscript_audit_repair
    from .manuscript_sections import quality_repair_section_errors

    initial_draft = None
    request_receipts: list[dict] = []
    review_critic = cache(partial(_classify_critic_review, critic))
    supplied_labels = execute_result.plan.display_labels or {}
    registered_labels = paper_language_display_labels(
        context, supplied_labels, language=run_language, include_unlabeled=True, allow_code_fallback=False,
    )
    project_text = paper_display_text_projector(context, supplied_labels, language=run_language, registered_codes=True)

    def draft_candidate(section_repair):
        nonlocal initial_draft
        if section_repair is not None:
            emit_progress(
                "writer", "Repairing sections rejected by final manuscript checks.",
                run_id=run_id, section_keys=list(section_repair[1]),
            )
        candidate = _draft_manuscript(
            pipeline,
            context=context,
            agent_context=agent_context,
            evidence=evidence,
            findings=findings,
            literature=literature,
            per_step_records=per_step_records,
            resume_state=plan_result.resume_state,
            prompt_version=prompt_version,
            role_resolver=role_resolver,
            runtime_state=runtime_state,
            execute_result=execute_result,
            run_dir=run_dir,
            run_id=run_id,
            run_language=run_language,
            emit_progress=emit_progress,
            section_repair=section_repair,
            request_receipts=request_receipts,
            defer_text_integrity_repair=not writer_probe_mode,
        )
        if not writer_probe_mode and candidate.scaffold and not getattr(candidate, "unregistered_evidence", ()):
            label_findings = audit_reader_display_labels(
                candidate.scaffold, registered_labels, context=context, language=run_language,
            )
            repaired = replace_registered_reader_codes(
                candidate.scaffold, label_findings, registered_labels, language=run_language,
            )
            if repaired != candidate.scaffold:
                candidate = replace(candidate, scaffold=repaired, label_repair_feedback=_registered_label_repairs(
                    candidate.scaffold, repaired, context, supplied_labels, run_language,
                ))
        if section_repair is None:
            if getattr(candidate, "writer_failure", None) and not writer_probe_mode:
                from .manuscript_host_convergence import build_registered_writer_fallback

                if scaffold := build_registered_writer_fallback(
                    evidence=evidence, records=per_step_records, context=context,
                    claim_labels=dict(execute_result.plan.display_labels or {}), language=run_language,
                ):
                    if request_receipts:
                        (getattr(candidate, "writer_failure_request", None) or request_receipts[-1])["fallback"] = True
                    candidate = replace(
                        candidate, scaffold=scaffold, host_refill_sections=("abstract", "results", "conclusion"),
                    )
                    _store_raw_scaffold(run_dir, scaffold, evidence=evidence, prompt_version=prompt_version)
            initial_draft = candidate
        return candidate

    def bind_candidate(draft):
        host_fallback = bool(getattr(draft, "writer_failure", None) and draft.host_refill_sections)
        binding = _bind_and_review_manuscript(
            pipeline,
            critic=critic,
            evidence=evidence,
            findings=findings,
            literature=literature,
            per_step_records=per_step_records,
            current_evidence_names=draft.current_evidence_names,
            scaffold=draft.scaffold,
            writer_error_message=None if host_fallback else draft.writer_error_message,
            writer_probe_mode=writer_probe_mode,
            writer_probe_failed_steps=writer_probe_failed_steps,
            run_dir=run_dir,
            reader_display_labels=dict(execute_result.plan.display_labels or {}),
            manuscript_language=run_language,
            executed_models=(
                getattr(plan_result, "repro_envelope", None).executed_model_display_names()
                if getattr(plan_result, "repro_envelope", None) else ()
            ),
            context=context,
            plan=execute_result.plan,
            reader_tables=draft.reader_tables,
            reader_figures=draft.reader_figures,
            unregistered_evidence=getattr(draft, "unregistered_evidence", ()),
            host_refill_sections=getattr(draft, "host_refill_sections", ()),
            host_writer_fallback=host_fallback,
            review_critic=review_critic,
            repair_text_integrity=not writer_probe_mode,
        )
        if feedback := getattr(draft, "label_repair_feedback", ()):
            binding = replace(binding, editorial_feedback=(*binding.editorial_feedback, *feedback))
        return binding

    def repair_text(sentences, codes, feedback):
        from ..providers.structured_retry import StructuredResponseFailure

        try:
            llm = role_resolver("writer")
        except ProgressControlSignal:
            raise
        except Exception:
            return None
        if llm is None:
            return None
        claims = evidence.authoritative_scientific_claims(per_step_records)
        claim_text = {claim.claim_ref: claim.render_text() for claim in claims}
        label_indexes = tuple(
            index for index, code in enumerate(codes) if code in {RAW_READER_LABEL, UNREGISTERED_READER_CODE}
        )
        claim_sentences = tuple(
            sentence for index, sentence in enumerate(sentences)
            if index not in label_indexes and codes[index] != CLINICAL_RECOMMENDATION
        )
        try:
            decisions = decide_writer_evidence_repairs(
                llm, evidence_ids=initial_draft.current_evidence_names, evidence_digest=None,
                missing_sentences=sentences, scientific_claims=claim_text if claim_sentences else {},
                claim_required_sentences=claim_sentences, language=run_language,
                repair_feedback=(*feedback, RepairFeedback(UNSUPPORTED_RESULT_CLAIM, "decisions", {
                    "instruction": "Choose a claim only for the same result, population, and analysis. Otherwise drop.",
                })),
                **({"label_repair_indexes": label_indexes} if label_indexes else {}),
            )
        except StructuredResponseFailure as exc:
            raise ValueError("Writer did not supply a valid result repair.") from exc
        except (ProgressControlSignal, ValueError):
            raise
        except Exception:
            return None
        return decisions, claim_text

    def section_errors(draft, binding):
        from .cohort_and_diagnostic_facts import registered_diagnostic_kinds_from_records

        review_findings = getattr(binding, "quality_findings", None)
        if review_findings is not None and binding.quality_source_sha256 != hashlib.sha256(
            binding.bound.encode("utf-8")
        ).hexdigest():
            review_findings = None
        errors = quality_repair_section_errors(
            mask_registered_demo_identifier(binding.bound, context),
            analysis_plan=execute_result.plan,
            require_section_completeness=True,
            repairable_warning_codes=REPAIRABLE_MANUSCRIPT_CODES,
            expected_primary_result_facts=binding.primary_result_facts,
            expected_display_labels=expected_manuscript_display_labels(
                draft.current_evidence_names, draft.reader_tables, reader_figures=draft.reader_figures,
            ),
            reader_display_labels=dict(execute_result.plan.display_labels or {}),
            expected_baseline_mentions=_bound_review_baseline_mentions(
                context, execute_result.plan.display_labels, execute_result.plan,
            ),
            registered_diagnostic_kinds=None if review_findings is not None else registered_diagnostic_kinds_from_records(
                per_step_records, evidence=evidence
            ),
            review_findings=review_findings,
        )
        for finding in binding.question_coverage_findings:
            if finding.detail.get("reason_code") == PLAN_REVIEW_OUTCOME_RESULT_MISSING:
                errors["results"] = (
                    *errors.get("results", ()),
                    "MANUSCRIPT_REQUESTED_OUTCOME_RESULT_MISSING: " + finding.message
                    + " State the verified result for each named outcome and cite its own analysis evidence.",
                )
        return with_absent_target_repairs(errors, draft.absent_owner_claim_targets)

    def write_editorial_body(binding, bound):
        _, path, _ = _register_bound_scaffold(
            bound, evidence=evidence, run_dir=run_dir, context=context,
            writer_probe_mode=False, writer_probe_failed_steps=(),
        )
        record_result_facts(bound, binding.primary_result_facts, run_dir=run_dir, evidence=evidence)
        _persist_reader_artifacts(
            bound=bound, numeric_binding_map=binding.numeric_binding_map, run_dir=run_dir,
            evidence=evidence, findings=findings, context=context, plan=execute_result.plan,
            literature=literature, evidence_records=evidence.current_verified_records(per_step_records),
            untraced_numerics=binding.untraced_numerics, language=run_language, bound_path=path,
        )

    try:
        draft, binding = run_manuscript_audit_repair(
            draft=draft_candidate, bind=bind_candidate, section_errors=section_errors,
            findings=findings, run_dir=run_dir, evidence=evidence, skip_repair=writer_probe_mode, context=context,
            write_editorial_body=write_editorial_body,
            repair_text=repair_text, project_text=project_text,
        )
    finally:
        persist_writer_request_receipts(run_dir, evidence, request_receipts)
    from .manuscript_draft_delivery import is_delivered_with_open_items

    if (getattr(draft, "writer_failure", None) and draft.host_refill_sections
            and not is_delivered_with_open_items(run_dir, binding.bound)):
        from .manuscript_finding_classes import _blocked_critique

        critique = _blocked_critique(
            binding.manuscript_critique,
            concerns=["The registered scaffold did not pass editorial draft delivery checks."],
        )
        _persist_manuscript_critique(critique=critique, run_dir=run_dir, evidence=evidence, producer="pipeline")
        binding = replace(binding, manuscript_critique=critique)
    if evidence is not None and (not writer_probe_mode or draft.scaffold != initial_draft.scaffold):
        _store_raw_scaffold(run_dir, draft.scaffold, evidence=evidence, prompt_version=prompt_version)
    _report_absent_owner_claim_targets(draft.absent_owner_claim_targets, findings)
    return draft, binding


def _prepare_manuscript_delivery(
    pipeline: Any, *, binding: _BindingStageResult, draft: _DraftStageResult,
    context: ResearchContext | None, plan: AnalysisPlan, evidence: Any, run_dir: Path,
    findings: List[ValidationFinding], literature: Optional[LiteratureBundle],
    per_step_records: Sequence[Dict[str, Any]], language: str,
) -> tuple[_BindingStageResult, str | None]:
    """Apply delivery gates and re-audit any deferred source flow."""
    from .manuscript_draft_delivery import stop_for_integrity_codes

    def stop(codes, detail=None, *, store=evidence):
        body = BlockedBody(binding.bound, "bound")
        codes = tuple(codes)
        diagnostics = integrity_diagnostics(
            body.text, {**(detail or {}), "reason_codes": codes},
            label_findings=binding.reader_label_findings, audit_findings=findings,
        )
        return stop_for_integrity_codes(
            codes, detail, run_dir=run_dir, evidence=store, diagnostics=diagnostics, body=body,
        )

    if binding.integrity_codes:
        raise stop(binding.integrity_codes)
    try:
        bound_matches = binding.bound_path.read_text(encoding="utf-8") == binding.bound
    except (OSError, UnicodeError):
        bound_matches = False
    if not bound_matches:
        raise stop(("MANUSCRIPT_REPAIR_AUTHORITY_CHANGED",))
    if any(finding.blocking for finding in binding.reader_label_findings):
        raise stop(finding.code for finding in binding.reader_label_findings if finding.blocking)
    try:
        load_current_evidence_snapshot(run_dir)
    except EvidenceAuthorityIntegrityError as exc:
        raise stop((UNVERIFIED_EVIDENCE,), store=None) from exc
    current_records = evidence.current_verified_records(per_step_records)
    if not _links_match_verified_evidence(binding.bound, current_records, evidence.get):
        raise stop((UNVERIFIED_EVIDENCE,))
    causal_blockers = _causal_delivery_blockers(
        bound=binding.bound,
        evidence_records=current_records,
        run_dir=run_dir, numeric_binding_map=binding.numeric_binding_map, evidence_aliases=evidence.aliases(),
    )
    if causal_blockers:
        reason = "The draft asserts causation for a linked associational result; revise the claim before delivery."
        findings.append(ValidationFinding(
            validator="causal_delivery_gate", severity="error",
            message=reason,
            evidence_ids=sorted({eid for hit in causal_blockers for eid in hit.linked_evidence_ids}),
            detail={"reportability_allowed": False, "hits": [hit.to_json() for hit in causal_blockers]},
        ))
        _persist_manuscript_critique(
            critique=_blocked_manuscript_critique(reason),
            run_dir=run_dir, evidence=evidence, producer="pipeline",
        )
        raise stop((CAUSAL_ASSOCIATIONAL_CLAIM,), findings[-1].detail)

    binding = _append_deferred_source_flow(
        pipeline, binding=binding, draft=draft, context=context, plan=plan,
        evidence=evidence, run_dir=run_dir, findings=findings, literature=literature,
        per_step_records=per_step_records, language=language,
    )
    return binding, None


def _write_reporting_checklists(
    pipeline: Any, *, bound_manuscript: str, plan: AnalysisPlan, context: ResearchContext | None,
    evidence: Any, findings: list[ValidationFinding], per_step_records: Sequence[Mapping[str, Any]],
    run_dir: Path,
) -> None:
    persist_reporting_checklists(
        enabled=getattr(pipeline, "_enable_reporting_checklist", False),
        causal_audit_enabled=getattr(pipeline, "_enable_causal_audit", False),
        requested_names=getattr(pipeline, "_reporting_checklist_names", None),
        task_kind=getattr(pipeline, "_benchmark_task_kind", None),
        bound_manuscript=bound_manuscript, plan=plan, context=context, evidence=evidence,
        findings=findings, per_step_records=per_step_records, run_dir=run_dir,
    )


def _persist_analysis_audits_for_blocked_manuscript(
    pipeline: Any,
    plan_result: PlanPhaseResult,
    execute_result: ExecutePhaseResult,
    run_dir: Path,
    *,
    bound_manuscript: str = "",
) -> None:
    """Keep verified analysis outputs available when article delivery stops."""
    evidence = plan_result.evidence
    findings = plan_result.findings
    records = evidence.current_verified_records(execute_result.per_step_records)
    _run_post_binding_causal_audit(
        enabled=getattr(pipeline, "_enable_causal_audit", False),
        bound_manuscript=bound_manuscript,
        evidence_records=records,
        evidence=evidence,
        findings=findings,
        run_dir=run_dir,
    )
    _write_reporting_checklists(
        pipeline, bound_manuscript=bound_manuscript, plan=execute_result.plan,
        context=plan_result.context, evidence=evidence, findings=findings,
        per_step_records=execute_result.per_step_records, run_dir=run_dir,
    )
    _write_reproducibility_artifacts(
        pipeline,
        plan_result=plan_result,
        evidence=evidence,
        findings=findings,
        current_verified_evidence_records=records,
        run_dir=run_dir,
        plan=execute_result.plan,
    )


def _write_analysis_only_result(
    pipeline: Any,
    plan_result: PlanPhaseResult,
    execute_result: ExecutePhaseResult,
    run_dir: Path,
) -> WritePhaseResult:
    # Typed tables/figures and results_report are the desktop deliverable.
    # Return before figure publication, Writer/Critic, BibTeX or LaTeX.
    bound_path = run_dir / "manuscript_scaffold_bound.md"
    bound_path.write_text(
        render_not_generated(
            ManuscriptState.paused("desktop_first_result"),
            "Typed analysis results are available in results_report.md and the step outputs.",
        ), encoding="utf-8",
    )
    records = getattr(execute_result, "per_step_records", None)
    if records is not None and execution_gate_status(
        plan=execute_result.plan, per_step_records=records, context=plan_result.context,
    )["execution_complete"]:
        _persist_analysis_audits_for_blocked_manuscript(pipeline, plan_result, execute_result, run_dir)
    return WritePhaseResult(literature=None, bound_path=bound_path)


def _blocked_write_result(
    bound_path: Path, reason: str, *, run_dir: Path, evidence: Any,
) -> WritePhaseResult:
    critique = _blocked_manuscript_critique(reason)
    _persist_manuscript_critique(
        critique=critique,
        run_dir=run_dir,
        evidence=evidence,
        producer="pipeline",
    )
    return WritePhaseResult(
        literature=None,
        bound_path=bound_path,
        manuscript_critique=critique,
    )

def run_write_phase(
    pipeline,
    *,
    plan_result: PlanPhaseResult,
    execute_result: ExecutePhaseResult,
    run_dir: Path,
    run_id: str,
    stop_after_analysis: bool,
    manuscript_title: Optional[str],
    manuscript_authors: Optional[Sequence[str]],
    run_language: str,
    emit_progress: Callable[..., None],
    force_writer_probe: bool = False,
) -> WritePhaseResult:
    """Draft manuscript-facing outputs after analysis is complete."""
    from ..contracts.claim_ceiling import manuscript_disabled
    from ..contracts.product_files import HOST_DELIVERY_RECEIPT

    # A resumed Writer may stop before publishing. Its older receipt must
    # never stand in for the artifacts of this invocation.
    delivery_plan = getattr(execute_result, "plan", None)
    if delivery_plan is not None and any(step.host_delivery_kind is not None for step in delivery_plan.steps):
        (run_dir / HOST_DELIVERY_RECEIPT).unlink(missing_ok=True)
    if manuscript_disabled(pipeline, plan_result, execute_result):
        return _write_analysis_only_result(pipeline, plan_result, execute_result, run_dir)
    context = plan_result.context
    agent_context = plan_result.agent_context
    evidence = plan_result.evidence
    findings = plan_result.findings
    role_resolver = plan_result.role_resolver
    prompt_version = plan_result.prompt_version
    runtime_state = execute_result.runtime_state
    per_step_records = execute_result.per_step_records
    critic = CriticAgent(role_resolver("analyzer"))
    user_extension_receipt = pipeline._user_extension_activation.receipt
    if evidence.get("user_extension_activation") is None:
        evidence.register_json(
            kind="log",
            description=(
                "Run-bound, path-free activation receipt for user-installed "
                "Skills and MCP descriptors. MCP output is not scientific evidence."
            ),
            payload=user_extension_receipt,
            filename="user_extension_activation.json",
            evidence_id="user_extension_activation",
            aliases=["user_extension_activation"],
            producer="easyicu.extensions",
            generation_mode="system",
            prompt_pack_version=prompt_version,
            metadata={
                "activation_sha256": user_extension_receipt["activation_sha256"],
                "active_skill_count": len(user_extension_receipt["skills"]),
                "active_mcp_server_count": len(user_extension_receipt["mcp_servers"]),
                "scientific_evidence_authority": False,
            },
        )

    blocked_write_result = partial(_blocked_write_result, run_dir=run_dir, evidence=evidence)

    execution_gate = execution_gate_status(
        plan=execute_result.plan,
        per_step_records=per_step_records,
        context=context,
    )
    writer_probe_mode = bool(force_writer_probe) and not execution_gate["execution_complete"]
    writer_probe_failed_steps = _failed_step_labels_from_execution_gate(execution_gate)
    if not execution_gate["execution_complete"]:
        if writer_probe_mode:
            findings.append(
                ValidationFinding(
                    validator="manuscript_gate",
                    severity="warning",
                    message=(
                        "Diagnostic writer probe forced manuscript drafting even "
                        "though the execution gate did not pass. This output is "
                        "for engineering triage only and must not be cited."
                    ),
                    detail={
                        **execution_gate,
                        "writer_probe_mode": True,
                        "writer_probe_failed_steps": list(writer_probe_failed_steps),
                    },
                )
            )
        elif stop_after_analysis:
            findings.append(
                ValidationFinding(
                    validator="manuscript_gate",
                    severity="info",
                    message=(
                        "Manuscript generation skipped after a planned analysis "
                        "pause before the execution gate completed."
                    ),
                    detail={
                        **execution_gate,
                        "planned_pause": True,
                    },
                )
            )
            emit_progress(
                "pause",
                "Analysis paused before all planned steps completed; manuscript generation skipped.",
                status="paused",
                run_id=run_id,
            )
            bound_path = run_dir / "manuscript_scaffold_bound.md"
            bound_path.write_text(
                render_not_generated(
                    ManuscriptState.paused("paused_before_all_steps_completed"),
                    "This run stopped after a requested analysis checkpoint "
                    "before all planned analysis steps completed. Review the "
                    "completed step outputs and resume from the next step when "
                    "ready.",
                ),
                encoding="utf-8",
            )
            return blocked_write_result(
                bound_path,
                "Manuscript review was not run because execution paused before "
                "all planned analysis steps completed.",
            )
        else:
            findings.append(
                ValidationFinding(
                    validator="manuscript_gate",
                    severity="error",
                    message=(
                        "Formal manuscript generation skipped because the execution "
                        "gate did not pass. Review author_review_note.md and the "
                        "diagnostic artefacts before rerunning."
                    ),
                    detail=execution_gate,
                )
            )
            bound_path = run_dir / "manuscript_scaffold_bound.md"
            bound_path.write_text(
                render_not_generated(
                    ManuscriptState.blocked("execution_gate_did_not_pass"),
                    "Strict fail-closed policy blocked manuscript drafting "
                    "because one or more required analysis steps did not "
                    "complete successfully.\n\n"
                    "Review `author_review_note.md`, `run_status.json`, "
                    "`evidence_audit.json`, `numeric_audit.json`, and "
                    "`claim_ledger.csv` for the diagnostic record.",
                ),
                encoding="utf-8",
            )
            return blocked_write_result(
                bound_path,
                "Manuscript review was not run because the analysis execution "
                "gate did not pass.",
            )

    if not stop_after_analysis:
        try:
            validate_manuscript_exposure_labels(execute_result.plan, context)
        except ManuscriptTableProjectionError as exc:
            if execution_gate["execution_complete"]:
                _persist_analysis_audits_for_blocked_manuscript(pipeline, plan_result, execute_result, run_dir)
            reason = MANUSCRIPT_TABLE_PROJECTION_BLOCKED
            findings.append(ValidationFinding(
                validator="manuscript_gate", severity="error", message=str(exc),
                detail={"reason_code": reason},
            ))
            bound_path = run_dir / "manuscript_scaffold_bound.md"
            bound_path.write_text(
                render_not_generated(
                    ManuscriptState.blocked(reason), f"{exc}\n\n{TABLE_PROJECTION_FORWARD_ACTION}",
                ),
                encoding="utf-8",
            )
            return blocked_write_result(bound_path, str(exc))

    _activate_publication_figure(
        pipeline,
        execute_result=execute_result,
        context=context,
        evidence=evidence,
        findings=findings,
        role_resolver=role_resolver,
        prompt_version=prompt_version,
        run_dir=run_dir,
        run_id=run_id,
        emit_progress=emit_progress,
    )

    if stop_after_analysis:
        if execution_gate["execution_complete"]:
            _persist_analysis_audits_for_blocked_manuscript(pipeline, plan_result, execute_result, run_dir)
        emit_progress(
            "pause",
            "Analysis phase complete; manuscript generation skipped by user setting.",
            status="paused",
            run_id=run_id,
        )
        bound_path = run_dir / "manuscript_scaffold_bound.md"
        bound_path.write_text(
            render_not_generated(
                ManuscriptState.paused("stop_after_analysis_requested"),
                "This run stopped after the analysis phase. Review the "
                "`results_report.md`, tables, figures and manifest, then "
                "rerun with manuscript drafting enabled when the analysis "
                "is ready.",
            ),
            encoding="utf-8",
        )
        return blocked_write_result(
            bound_path,
            "Manuscript review was not run because manuscript drafting was "
            "explicitly paused after analysis.",
        )

    try:
        literature = _activate_publication_inputs(
            pipeline,
            plan_result=plan_result,
            agent_context=agent_context,
            evidence=evidence,
            findings=findings,
            role_resolver=role_resolver,
            prompt_version=prompt_version,
            run_dir=run_dir,
            run_id=run_id,
            emit_progress=emit_progress,
        )
        draft, binding = _draft_bind_and_repair_manuscript(
            pipeline, context=context, agent_context=agent_context, evidence=evidence,
            findings=findings, literature=literature, per_step_records=per_step_records,
            plan_result=plan_result, execute_result=execute_result, critic=critic,
            role_resolver=role_resolver, prompt_version=prompt_version, runtime_state=runtime_state,
            run_dir=run_dir, run_id=run_id, run_language=run_language,
            writer_probe_mode=writer_probe_mode, writer_probe_failed_steps=writer_probe_failed_steps,
            emit_progress=emit_progress,
        )
        delivery, blocker = _prepare_manuscript_delivery(
            pipeline, binding=binding, draft=draft, context=context, plan=execute_result.plan,
            evidence=evidence, run_dir=run_dir, findings=findings, literature=literature,
            per_step_records=per_step_records, language=run_language,
        )
    except EvidenceEnforcementError:
        if execution_gate["execution_complete"]:
            try:
                _persist_analysis_audits_for_blocked_manuscript(pipeline, plan_result, execute_result, run_dir)
            except Exception as exc:
                findings.append(ValidationFinding(
                    validator="analysis_artifacts", severity="error",
                    message="Failed to persist completed-analysis diagnostics after a manuscript integrity stop.",
                    detail={"error_type": type(exc).__name__},
                ))
        raise
    if blocker is not None:
        if execution_gate["execution_complete"]:
            _persist_analysis_audits_for_blocked_manuscript(pipeline, plan_result, execute_result, run_dir)
        return blocked_write_result(delivery.bound_path, blocker)
    result = WritePhaseResult(
        literature=literature,
        bound_path=delivery.bound_path,
        manuscript_packet=draft.manuscript_packet,
        manuscript_critique=delivery.manuscript_critique,
        writer_probe_mode=writer_probe_mode,
        writer_probe_failed_steps=tuple(writer_probe_failed_steps),
    )
    if delivery.manuscript_critique.status == "blocked":
        if execution_gate["execution_complete"]:
            _persist_analysis_audits_for_blocked_manuscript(
                pipeline, plan_result, execute_result, run_dir, bound_manuscript=delivery.bound,
            )
        return result
    current_verified_evidence_records = (
        evidence.current_verified_records(per_step_records)
        if delivery is not binding else draft.current_verified_evidence_records
    )
    _publish_and_audit_manuscript(
        pipeline,
        bound=delivery.bound,
        bound_path=delivery.bound_path,
        context=context,
        plan=execute_result.plan,
        current_verified_evidence_records=current_verified_evidence_records,
        evidence=evidence,
        findings=findings,
        literature=literature,
        manuscript_authors=manuscript_authors,
        manuscript_title=manuscript_title,
        per_step_records=per_step_records,
        repro_envelope=plan_result.repro_envelope,
        run_dir=run_dir,
        run_id=run_id,
        emit_progress=emit_progress,
        run_language=run_language,
    )
    _write_reproducibility_artifacts(
        pipeline,
        plan_result=plan_result,
        evidence=evidence,
        findings=findings,
        current_verified_evidence_records=current_verified_evidence_records,
        run_dir=run_dir,
    )
    return result
