"""Pure projections for execution, scientific, and paper completion state."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from easyicu.synthetic_source_provenance import active_provenance

from ..contracts.executor_stop import executor_stop_codes
from ..contracts.association_execution import (
    adjusted_model_non_estimability,
    is_adjusted_model_dependency_skip,
    is_completed_adjusted_model_non_estimability,
)
from ..contracts.declared_product import typed_product
from ..contracts.execution_result import runtime_failure_codes, standard_executor_failure_codes
from ..gates.visual_qa_classes import LAYOUT_VISUAL_QA_CODES
from ..planning.figure_step_contract import _output_declares_figure, _parent_step_id_for_figure_step
from ..schema import AnalysisPlan
from .manuscript_finding_classes import classify_finding_code
from .manuscript_surface import WRITER_REWRITE_ACTION
from .writer_stop import WriterFailureCode, writer_stop


MANUSCRIPT_TABLE_PROJECTION_BLOCKED = "manuscript_table_projection_blocked"
MANUSCRIPT_CRITIQUE_BLOCKED = "manuscript_critique_blocked"
MANUSCRIPT_INTEGRITY_BLOCKED = "strict_evidence_enforcement_failed"
CRITIQUE_FORWARD_ACTION = "Resolve the critique concern and regenerate the manuscript from the verified analysis."
TABLE_PROJECTION_FORWARD_ACTION = (
    "Recompile and approve the plan with the registered event labels, then rerun the analysis and regenerate the manuscript."
)


class AnalysisOutcome(BaseModel):
    """Execution and analysis validation, independent of derived writing."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    status: Literal["completed", "blocked", "pending"]
    reason_code: Literal[
        "execution_complete_not_satisfied", "analysis_validated_not_satisfied",
        "human_plan_review_required", "planned_products_missing",
    ] | None = None


class ManuscriptOutcome(BaseModel):
    """A deliverable verdict; passing never grants publication authority."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    status: Literal["passed", "draft_with_open_items", "not_passed", "not_requested", "pending"]
    reason_code: Literal[
        "manuscript_checks_not_passed", "evidence_complete_not_satisfied",
        "numeric_verified_not_satisfied", "writer_provider_transport_unavailable",
        "execution_complete_not_satisfied", "analysis_validated_not_satisfied",
        "planned_products_missing",
        "manuscript_table_projection_blocked",
        "manuscript_critique_blocked",
        "strict_evidence_enforcement_failed",
        "research_pipeline_article_preview_delivery_unverified",
        "research_pipeline_manuscript_pdf_delivery_unverified",
        "research_pipeline_references_delivery_unverified",
    ] | WriterFailureCode | None = None
    reason_codes: tuple[str, ...] = Field(default=(), exclude_if=lambda value: not value)
    concern: str | None = Field(default=None, exclude_if=lambda value: value is None)
    forward_action: str | None = Field(default=None, exclude_if=lambda value: value is None)


def invalid_plan_execution_status(plan: AnalysisPlan | None) -> dict[str, Any] | None:
    """Return a fail-closed execution verdict for missing or empty plans."""
    if plan is None:
        return {
            "execution_complete": False,
            "required_step_count": 0,
            "completed_step_count": 0,
            "missing_steps": [],
            "failed_steps": [{"step_id": "plan", "status": "not_available"}],
        }
    if not getattr(plan, "execution_steps", plan.steps):
        return {
            "execution_complete": False,
            "step_scientific_requirements_complete": False,
            "required_step_count": 0,
            "completed_step_count": 0,
            "missing_steps": [],
            "failed_steps": [{"step_id": "plan", "status": "no_steps"}],
            "optional_render_failures": [],
            "scientific_incomplete_steps": [],
            "step_completion_states": [],
        }
    return None


def host_delivery_checks_apply(axes: Mapping[str, Any]) -> bool:
    """Reach delivery after validated analysis and an unblocked table projection."""
    return (
        axes.get("execution_complete") is True
        and axes.get("analysis_validated") is True
        and axes.get("plan_truncated") is not True
        and axes.get("manuscript_requested") is not False
        and not axes.get("manuscript_table_projection_concern")
    )


def completion_outcomes(
    axes: Mapping[str, Any], *, pending: bool = False,
) -> dict[str, Any]:
    """Separate outcomes using only host verdicts and registered Writer stops.

    Evidence/numeric axes concern the manuscript. The analysis validator owns
    the executed outputs and still fails closed on evidence/integrity errors.
    """

    analysis_reason = next((
        f"{axis}_not_satisfied"
        for axis in ("execution_complete", "analysis_validated")
        if axes.get(axis) is not True
    ), None)
    # The completed surviving steps cannot stand in for products that were
    # dropped by a plan cap and never restored by a later revision.
    if analysis_reason is None and axes.get("plan_truncated") is True:
        analysis_reason = "planned_products_missing"
    analysis = AnalysisOutcome(
        status="pending" if pending else "blocked" if analysis_reason else "completed",
        reason_code="human_plan_review_required" if pending else analysis_reason,
    )
    concern = axes.get("manuscript_table_projection_concern")
    stop = writer_stop(axes.get("writer_stop"))
    write_stop = stop if stop and stop.get("stage") == "write" else None
    draft_recorded = axes.get("manuscript_draft_with_open_items") is True
    if pending:
        manuscript = ManuscriptOutcome(status="pending")
    elif axes.get("manuscript_requested") is False:
        manuscript = ManuscriptOutcome(status="not_requested")
    elif analysis.status == "completed" and isinstance(concern, str) and concern:
        manuscript = ManuscriptOutcome(
            status="not_passed", reason_code=MANUSCRIPT_TABLE_PROJECTION_BLOCKED,
            concern=concern, forward_action=TABLE_PROJECTION_FORWARD_ACTION,
        )
    elif axes.get("execution_complete") is True and (integrity_stop := axes.get("manuscript_integrity_stop")):
        manuscript = ManuscriptOutcome(
            status="not_passed", reason_code=MANUSCRIPT_INTEGRITY_BLOCKED,
            reason_codes=integrity_stop["reason_codes"], forward_action=integrity_stop["forward_action"],
        )
    elif (analysis.status == "completed" and isinstance(concern := axes.get("manuscript_critique_concern"), str)
          and concern):
        manuscript = ManuscriptOutcome(
            status="not_passed", reason_code=MANUSCRIPT_CRITIQUE_BLOCKED,
            concern=concern, forward_action=CRITIQUE_FORWARD_ACTION,
        )
    elif host_delivery_checks_apply(axes) and (reason := axes.get("host_delivery_failure")):
        manuscript = ManuscriptOutcome(status="not_passed", reason_code=reason)
    elif (
        analysis.status == "completed"
        and draft_recorded
        and axes.get("numeric_verified") is True
        and axes.get("missing_evidence_count") in (0, None)
    ):
        codes = tuple(dict.fromkeys(
            code for code in axes.get("manuscript_editorial_reason_codes", ())
            if isinstance(code, str) and (classify_finding_code(code) == "editorial" or code in LAYOUT_VISUAL_QA_CODES)
        ))
        manuscript = ManuscriptOutcome(
            status="draft_with_open_items", reason_codes=codes,
            reason_code=write_stop["reason_code"] if write_stop else None,
            forward_action=WRITER_REWRITE_ACTION if write_stop else None,
        )
    elif write_stop:
        manuscript = ManuscriptOutcome(
            status="not_passed", reason_code=write_stop["reason_code"], forward_action=WRITER_REWRITE_ACTION,
        )
    elif (
        analysis.status == "completed" and not draft_recorded and axes.get("manuscript_ready") is True
        and axes.get("evidence_complete") is True and axes.get("numeric_verified") is True
    ):
        manuscript = ManuscriptOutcome(status="passed")
    else:
        reason = analysis_reason or (stop or {}).get("reason_code")
        if reason is None:
            if axes.get("evidence_complete") is not True:
                reason = (
                    "manuscript_checks_not_passed"
                    if axes.get("missing_evidence_count") == 0
                    and (axes.get("evidence_error_count") or 0) > 0
                    else "evidence_complete_not_satisfied"
                )
            elif axes.get("numeric_verified") is not True:
                reason = "numeric_verified_not_satisfied"
            else:
                reason = "manuscript_checks_not_passed"
        manuscript = ManuscriptOutcome(status="not_passed", reason_code=reason)
    return {
        "analysis_outcome": analysis.model_dump(),
        "manuscript_outcome": manuscript.model_dump(),
    }


def _strict_article_preview_stop(run_dir: Path, axes: Mapping[str, Any]) -> dict[str, Any]:
    """Diagnose a strict Writer stop from the final, machine-readable manuscript state."""
    from ..contracts.product_files import HOST_DELIVERY_SOURCES, read_host_delivery_source
    from .manuscript_state import read_manuscript_state

    if axes.get("manuscript_generated") is not False:
        return {}
    bound_name, provenance_name = HOST_DELIVERY_SOURCES["article_preview"]
    try:
        bound = read_host_delivery_source(run_dir, bound_name)
        state = read_manuscript_state(bound.decode("utf-8"))
    except (OSError, ValueError):
        return {}
    if state is None or state.kind != "blocked" or state.reason_code != "strict_evidence_enforcement_failed":
        return {}

    detail: dict[str, Any] = {
        "reason_code": state.reason_code,
        "document": bound_name,
        "field": "manuscript_state.reason_code",
    }
    if reasons := axes.get("manuscript_integrity_stop"):
        detail.update(reasons)
    try:
        provenance = json.loads(read_host_delivery_source(run_dir, provenance_name))
    except (OSError, ValueError):
        return detail
    if isinstance(provenance, dict) and provenance.get("schema_version") == "easyicu.manuscript-provenance/1":
        digest = provenance.get("manuscript_sha256")
        if (
            isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)
            and digest != hashlib.sha256(bound).hexdigest()
        ):
            try:
                withheld = read_host_delivery_source(run_dir, "manuscript_scaffold_bound.blocked.md")
            except (OSError, ValueError):
                withheld = None
            if withheld is not None and digest == hashlib.sha256(withheld).hexdigest():
                detail["provenance_describes_withheld_draft"] = True
                return detail
            detail["binding_failure"] = {
                "reason_code": "manuscript_provenance_digest_mismatch",
                "document": provenance_name,
                "field": "manuscript_sha256",
            }
    return detail


def blocked_manuscript_critique_detail(run_dir: Path) -> dict[str, Any]:
    """Read the Writer's persisted critique verdict, including from older runs."""
    from ..contracts.product_files import read_host_delivery_source
    from ..schema import CritiqueReport
    from .manuscript_state import read_manuscript_state

    name = "manuscript_critique.json"
    try:
        critique = CritiqueReport.model_validate_json(read_host_delivery_source(run_dir, name))
    except (OSError, ValueError):
        return {}
    if critique.status != "blocked":
        return {}
    try:
        bound = read_host_delivery_source(run_dir, "manuscript_scaffold_bound.md")
        state = read_manuscript_state(bound.decode("utf-8"))
    except (OSError, ValueError):
        state = None
    if state is not None and (state.kind == "paused" or state.reason_code == "strict_evidence_enforcement_failed"):
        return {}
    concerns = critique.concerns or critique.unsupported_claims or critique.suggested_repairs
    return {
        "reason_code": MANUSCRIPT_CRITIQUE_BLOCKED, "document": name, "field": "status",
        "concern": "\n".join(concerns) or "The manuscript critique blocked delivery.",
        "forward_action": CRITIQUE_FORWARD_ACTION,
    }


def blocked_article_preview_detail(run_dir: Path, axes: Mapping[str, Any]) -> dict[str, Any]:
    return _strict_article_preview_stop(run_dir, axes) or blocked_manuscript_critique_detail(run_dir)


def recorded_manuscript_integrity_stop(run_dir: Path, axes: Mapping[str, Any]) -> dict[str, Any]:
    """Recover the Writer's registered stop after completed execution."""
    if (
        axes.get("execution_complete") is not True or axes.get("manuscript_generated") is not False
        or axes.get("manuscript_requested") is False or axes.get("plan_truncated") is True
    ):
        return {}
    from ..contracts.product_files import HOST_DELIVERY_SOURCES, read_host_delivery_source
    from .manuscript_state import read_manuscript_state

    try:
        bound = read_host_delivery_source(run_dir, HOST_DELIVERY_SOURCES["article_preview"][0])
        state = read_manuscript_state(bound.decode("utf-8"))
        if state is None or state.kind != "blocked" or state.reason_code != MANUSCRIPT_INTEGRITY_BLOCKED:
            return {}
        receipt = json.loads(read_host_delivery_source(run_dir, "manuscript_audit_repair.json"))
        stop = receipt.get("integrity_stop") if isinstance(receipt, dict) else None
    except (OSError, ValueError):
        return {}
    if not isinstance(stop, dict) or not isinstance(stop.get("reason_codes"), list):
        return {}
    action = stop.get("forward_action")
    codes = [code for code in stop["reason_codes"] if isinstance(code, str) and classify_finding_code(code) == "integrity"]
    return {"reason_codes": codes, "forward_action": action} if codes and isinstance(action, str) else {}


def _editorial_delivery_failure(run_dir: Path) -> str | None:
    from ..contracts.product_files import EMPTY_BIBTEX, host_delivery_failure_code, read_host_delivery_source

    try:
        bibliography = read_host_delivery_source(run_dir, "manuscript_scaffold.bib")
    except (OSError, ValueError):
        return host_delivery_failure_code("references")
    try:
        receipt = json.loads(read_host_delivery_source(run_dir, "manuscript_pdf_receipt.json"))
        bound = read_host_delivery_source(run_dir, "manuscript_scaffold_bound.md")
        pdf = read_host_delivery_source(run_dir, "manuscript_scaffold.pdf")
        appendix = read_host_delivery_source(run_dir, "manuscript_audit_appendix.md")
        bib_receipt = receipt.get("bibliography", {}) or {}
        if bibliography != EMPTY_BIBTEX.encode() and bib_receipt.get("sha256") != hashlib.sha256(bibliography).hexdigest():
            return host_delivery_failure_code("references")
        if (
            receipt["draft_watermark"] is True and receipt["status"] == "rendered"
            and receipt["bound_manuscript_sha256"] == hashlib.sha256(bound).hexdigest()
            and pdf.startswith(b"%PDF") and receipt["pdf"]["sha256"] == hashlib.sha256(pdf).hexdigest()
            and receipt["audit_appendix"]["sha256"] == hashlib.sha256(appendix).hexdigest()
        ):
            return None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return host_delivery_failure_code("manuscript_pdf")


def apply_host_delivery_completion(gates: dict[str, Any], *, plan: AnalysisPlan | None, run_dir: Path) -> None:
    """Recheck promised document products before making the run final."""
    from ..canonical_json import canonical_sha256
    from ..contracts.product_files import (
        HOST_DELIVERY_RECEIPT, confirmed_host_delivery_kinds, host_delivery_failure_code,
        host_delivery_owners, verified_host_deliveries,
    )
    from .host_delivery_receipt import write_host_delivery_receipt

    selection = plan.deliverables if plan is not None else None
    if selection is not None and selection.source == "system_default":
        gates["deliverables_selection"] = selection.model_dump(mode="json")
    if integrity_stop := recorded_manuscript_integrity_stop(run_dir, gates):
        gates.update(
            manuscript_integrity_stop=integrity_stop,
            manuscript_ready=False, manuscript_draft_with_open_items=False,
            publication_ready=False, submission_ready=False, publication_artifacts_ready=False,
            paper_authorized=False,
        )
    if not host_delivery_checks_apply(gates):
        return
    if gates.get("manuscript_draft_with_open_items"):
        if failure := _editorial_delivery_failure(run_dir):
            gates.update(
                host_delivery_failure=failure, manuscript_draft_with_open_items=False,
                forced_diagnostic_only=True, completion_status="diagnostic_only",
            )
        elif "manuscript_editorial_reason_codes" not in gates:
            # Standalone figure findings become delivery reasons once the draft render is verified.
            layout_codes = [
                item["code"] for item in gates.get("manuscript_open_editorial_items", ())
                if item["code"] in LAYOUT_VISUAL_QA_CODES
            ]
            if layout_codes:
                gates["manuscript_editorial_reason_codes"] = list(dict.fromkeys(layout_codes))
    critique_stop = blocked_manuscript_critique_detail(run_dir)
    if critique_stop:
        gates.update(
            manuscript_critique_concern=critique_stop["concern"], manuscript_ready=False,
            manuscript_draft_with_open_items=False, publication_ready=False, submission_ready=False,
            publication_artifacts_ready=False, paper_authorized=False,
            completion_status=_content_status(
                diagnostic=bool(gates.get("forced_diagnostic_only") or gates.get("replan_budget_exhausted")),
                publication=False, manuscript=False, execution=True,
            ),
        )
    if plan is None:
        return
    payload = plan.model_dump(mode="json")
    owners = host_delivery_owners(payload)
    requested = confirmed_host_delivery_kinds(payload) if "deliverables" in payload else tuple(owners)
    if not requested:
        return
    plan_sha256 = canonical_sha256(payload)
    verified = verified_host_deliveries(run_dir, run_id=run_dir.name, plan_sha256=plan_sha256, owners=owners)
    preview_stop = (_strict_article_preview_stop(run_dir, gates) or critique_stop) if "article_preview" in requested else {}
    if preview_stop:
        verified.pop("article_preview", None)
    failures = {kind: {"reason_code": host_delivery_failure_code(kind)} for kind in requested if kind not in verified}
    if preview_stop:
        failures["article_preview"] = preview_stop
    if critique_stop and "manuscript_pdf" in requested:
        verified.pop("manuscript_pdf", None)
        failures["manuscript_pdf"] = critique_stop
    if (preview_stop or critique_stop) and not (run_dir / HOST_DELIVERY_RECEIPT).exists():
        write_host_delivery_receipt(
            run_dir, plan_sha256=plan_sha256, owners=owners, deliveries={}, failures=failures,
            selection=selection,
        )
    gates["host_delivery_steps"] = [
        {"step_id": step_id, "kind": kind, "status": "verified" if kind in verified else "unverified",
         **failures.get(kind, {"reason_code": None})}
        for kind, step_id in owners.items()
    ]
    if failures:
        gates.update(
            host_delivery_failure=(preview_stop or critique_stop or next(iter(failures.values())))["reason_code"], completion_status="diagnostic_only",
            forced_diagnostic_only=True, manuscript_ready=False, manuscript_draft_with_open_items=False,
            publication_ready=False, submission_ready=False, publication_artifacts_ready=False,
            paper_authorized=False,
        )


def run_status_payload(
    *, gates: dict[str, Any], research_question: str, code_version: Any,
    stop_after_analysis: bool, writer_probe_mode: bool,
    writer_probe_failed_steps: Sequence[str] | None, force_diagnostic_only: bool,
) -> dict[str, Any]:
    """Persist outcomes beside the unchanged content/publication gates."""

    gates["manuscript_requested"] = not (stop_after_analysis or writer_probe_mode)
    gates.update(completion_outcomes(gates))
    return {
        "schema_version": "easyicu.run_status/2",
        **active_provenance(),
        "status": gates["completion_status"],
        "analysis_outcome": gates["analysis_outcome"],
        "manuscript_outcome": gates["manuscript_outcome"],
        "strict_fail_closed": True,
        "forced_diagnostic_only": bool(force_diagnostic_only),
        "writer_probe_mode": bool(writer_probe_mode),
        "writer_probe_failed_steps": list(writer_probe_failed_steps or []),
        "research_question": research_question,
        "code_version": code_version,
        "gates": gates,
        "canonical_outputs": {},
    }


def count_missing_evidence_markers(text: str) -> int:
    """Count unresolved evidence placeholders in manuscript text."""

    return len(
        re.findall(
            r"(?:\[evidence missing:\s*[^\]]+\]|<!--\s*evidence missing:\s*[^>]+-->)",
            text or "",
            flags=re.IGNORECASE,
        )
    )


def count_writer_attempts(run_dir: Path) -> int | None:
    """Count writer passes from the append-only run audit stream."""

    audit_path = run_dir / "audit_log.jsonl"
    if not audit_path.exists():
        return None
    count = 0
    try:
        for line in audit_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except Exception:
                continue
            if str(event.get("event", "")).startswith("Drafting manuscript scaffold"):
                count += 1
    except Exception:
        return None
    return count


def has_figure_only_output_contract(step: Any) -> bool:
    """Return whether every declared output is a figure-like product."""

    outputs = [
        str(output or "").strip()
        for output in (getattr(step, "expected_outputs", None) or [])
        if str(output or "").strip()
    ]
    if not outputs:
        return False
    for output in outputs:
        kind, separator, _product = output.lower().partition(":")
        if separator:
            if kind.strip() not in {"figure", "plot", "chart", "fig", "heatmap"}:
                return False
        elif not _output_declares_figure(output):
            return False
    return True


def adjusted_model_completion_projection(plan, records):
    """Credit only host-owned no-estimate receipts and their exact dependency chain."""
    steps = {step.step_id: step for step in getattr(plan, "execution_steps", plan.steps)}
    absent = []
    skipped = set()
    for step_id, step in steps.items():
        record = records.get(step_id, {})
        if is_completed_adjusted_model_non_estimability(record):
            result = adjusted_model_non_estimability(step, record.get("step_summary"))
            if result is not None:
                absent.append({
                    "step_id": step_id, "requirement_id": result.requirement_id,
                    "analysis_role": result.analysis_role, "reason_code": result.reason_code,
                })
        elif is_adjusted_model_dependency_skip(record):
            parent_id = record.get("dependency_step_id")
            parent = steps.get(parent_id)
            if parent is None or (parent_id not in skipped and not any(row["step_id"] == parent_id for row in absent)):
                continue
            products = {typed_product(value) for value in parent.expected_outputs} - {None}
            if parent_id == _parent_step_id_for_figure_step(step) or products.intersection(map(typed_product, step.inputs)):
                skipped.add(step_id)
    return absent, skipped


def step_completion_projection(
    *,
    required_step_ids: Sequence[str],
    record_by_step: Mapping[str, Mapping[str, Any]],
    status_by_step: Mapping[str, str],
    step_ok: Callable[[str], bool],
    plan: AnalysisPlan | None = None,
) -> dict[str, object]:
    """Project outer execution and closed scientific terminal states.

    A failed step carries the stop its executor named, as codes
    (``contracts.executor_stop``). Host failures also carry the approved
    plan's step intent as their title, never a runner-supplied title.
    """

    failed: list[dict[str, Any]] = []
    incomplete: list[dict[str, str]] = []
    states: list[dict[str, Any]] = []
    step_titles = {step.step_id: step.intent for step in plan.steps} if plan else {}
    for step_id in required_step_ids:
        record = record_by_step.get(step_id, {})
        if step_id in status_by_step and not step_ok(step_id):
            standard_failure = standard_executor_failure_codes(record)
            failed.append(
                {"step_id": step_id, "status": status_by_step.get(step_id)}
                | standard_failure
                | executor_stop_codes(record)
                | runtime_failure_codes(record)
            )
            if standard_failure and step_titles.get(step_id):
                failed[-1]["step_title"] = step_titles[step_id]
        summary = record.get("step_summary")
        summary_status = (
            str(summary.get("status") or "").strip().lower()
            if isinstance(summary, Mapping)
            else ""
        )
        # Closed, host-recognised scientific terminal. Generated prose or an
        # arbitrary status-like token cannot create or clear this state.
        scientific_complete = summary_status != "completed_feasibility_failure"
        if not scientific_complete:
            incomplete.append({"step_id": step_id, "summary_status": summary_status})
        states.append(
            {
                "schema_version": "easyicu.step_completion_state/1",
                "step_id": step_id,
                "execution_ok": step_ok(step_id),
                "outer_status": status_by_step.get(step_id),
                "summary_status": summary_status or None,
                "scientific_requirement_complete": scientific_complete,
            }
        )
    return {
        "failed_steps": failed,
        "scientific_incomplete_steps": incomplete,
        "step_completion_states": states,
    }


def publication_authorized(
    *,
    manuscript_ready: bool,
    publication_figure_bundle_ready: bool,
    publication_provenance_ready: bool,
    display_suite_complete: bool,
    article_contract_complete: bool,
    article_figure_strategy_complete: bool,
    plan_not_truncated: bool = True,
) -> bool:
    """Legacy name for the publication-content conjunction, not paper authority.

    ``plan_not_truncated`` closes a gap the other terms cannot see. They all
    ask whether what the run *did* is sound; none asks whether the run did
    what it planned. When a plan exceeds ``max_total_steps`` the host drops
    steps and records a warning, and every remaining step can then complete,
    bind its evidence and verify its numerics — so a run that quietly lost its
    calibration figure or its PH diagnostic reaches this conjunction looking
    exactly like one that never needed them. The dropped products are named in
    the truncation finding; this is what makes naming them binding.

    It stays out of ``manuscript_ready`` on purpose: a truncated run is still
    worth reading, iterating on, and diagnosing. It is not a paper.
    """

    return bool(
        manuscript_ready
        and publication_figure_bundle_ready
        and publication_provenance_ready
        and display_suite_complete
        and article_contract_complete
        and article_figure_strategy_complete
        and plan_not_truncated
    )


@dataclass(frozen=True, slots=True)
class RunCompletionFacts:
    """Verdicts supplied by the existing validators, never inferred from prose."""

    execution_complete: bool
    evidence_complete: bool
    numeric_verified: bool
    analysis_validated: bool
    publication_figure_bundle_ready: bool
    publication_provenance_ready: bool
    display_suite_complete: bool
    article_contract_complete: bool
    article_figure_strategy_complete: bool
    scientific_maturity_article_grade: bool
    plan_truncated: bool
    replan_budget_exhausted: bool
    administrative_metadata_verified: bool
    publication_figure_layout_qa_open: bool = False

    def __post_init__(self) -> None:
        for field in fields(self):
            if type(getattr(self, field.name)) is not bool:
                raise TypeError(f"completion_fact_requires_boolean: {field.name}")


def _content_status(
    *, diagnostic: bool, publication: bool, manuscript: bool, execution: bool
) -> str:
    if diagnostic:
        return "diagnostic_only"
    if publication:
        return "publication_ready"
    if manuscript:
        return "manuscript_ready"
    return "analysis_only" if execution else "diagnostic_only"


@dataclass(frozen=True, slots=True)
class RunCompletionDecision:
    """One final completion decision, including content and execution authority.

    The default execution identity cannot authorize a paper. Reporting hosts
    consume the finished projection; there is no intermediate paper permission
    for an artifact writer to correct later. This composes existing verdicts,
    and does not replace plan approval, validation, or human sign-off owners.
    """

    facts: RunCompletionFacts
    forced_diagnostic_only: bool = False
    execution_paper_eligible: bool = False
    plan_authority_verified: bool = False
    plan_authority_sha256: str | None = None
    manuscript_editorial_draft_delivered: bool = False
    registered_primary_adjusted_model_unavailable: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.facts, RunCompletionFacts):
            raise TypeError("completion_requires_typed_facts")
        for name in (
            "forced_diagnostic_only",
            "execution_paper_eligible",
            "plan_authority_verified",
            "manuscript_editorial_draft_delivered",
            "registered_primary_adjusted_model_unavailable",
        ):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"completion_authority_requires_boolean: {name}")
        digest = str(self.plan_authority_sha256 or "").strip().lower()
        bound = bool(
            self.plan_authority_verified and re.fullmatch(r"[0-9a-f]{64}", digest)
        )
        object.__setattr__(self, "plan_authority_verified", bound)
        object.__setattr__(self, "plan_authority_sha256", digest if bound else None)

    @property
    def manuscript_ready(self) -> bool:
        return (
            self.facts.execution_complete
            and self.facts.evidence_complete
            and self.facts.numeric_verified
            and self.facts.analysis_validated
            and not self.facts.publication_figure_layout_qa_open
            and not self.manuscript_editorial_draft_delivered
            and not self.registered_primary_adjusted_model_unavailable
        )

    @property
    def publication_ready(self) -> bool:
        return (
            publication_authorized(
                manuscript_ready=self.manuscript_ready,
                publication_figure_bundle_ready=self.facts.publication_figure_bundle_ready,
                publication_provenance_ready=self.facts.publication_provenance_ready,
                display_suite_complete=self.facts.display_suite_complete,
                article_contract_complete=self.facts.article_contract_complete,
                article_figure_strategy_complete=self.facts.article_figure_strategy_complete,
                plan_not_truncated=not self.facts.plan_truncated,
            )
            and self.facts.scientific_maturity_article_grade
        )

    @property
    def status(self) -> str:
        return _content_status(
            diagnostic=self.forced_diagnostic_only
            or self.facts.replan_budget_exhausted,
            publication=self.publication_ready,
            manuscript=self.manuscript_ready,
            execution=self.facts.execution_complete,
        )

    @property
    def publication_artifacts_ready(self) -> bool:
        return self.publication_ready and self.status == "publication_ready"

    @property
    def paper_authorized(self) -> bool:
        return (
            self.publication_artifacts_ready
            and self.execution_paper_eligible
            and self.plan_authority_verified
        )

    def to_gates(self) -> dict[str, object]:
        return {
            **{
                field.name: getattr(self.facts, field.name)
                for field in fields(self.facts)
            },
            "completion_schema_version": "easyicu.run_completion_axes/1",
            "completion_status": self.status,
            "execution_ok": self.facts.execution_complete,
            "artifact_valid": self.facts.evidence_complete,
            "scientific_requirement_complete": self.facts.analysis_validated,
            "manuscript_ready": self.manuscript_ready,
            "publication_ready": self.publication_ready,
            # Existing content + administrative-metadata readiness; final
            # scientific permission is exposed separately as paper_authorized.
            "submission_ready": self.publication_ready
            and self.facts.administrative_metadata_verified,
            "publication_artifacts_ready": self.publication_artifacts_ready,
            "execution_paper_eligible": self.execution_paper_eligible,
            "plan_authority_verified": self.plan_authority_verified,
            "plan_authority_sha256": self.plan_authority_sha256,
            "paper_authorized": self.paper_authorized,
            "forced_diagnostic_only": self.forced_diagnostic_only,
        }


def readiness_status(gates: Mapping[str, Any]) -> str:
    """Read a completed projection, with the same ladder for legacy reports."""
    expected = _content_status(
        diagnostic=bool(
            gates.get("forced_diagnostic_only") or gates.get("replan_budget_exhausted")
        ),
        publication=bool(gates.get("publication_ready")),
        manuscript=bool(gates.get("manuscript_ready")),
        execution=bool(gates.get("execution_complete")),
    )
    if "completion_status" in gates and gates["completion_status"] != expected:
        raise ValueError("completion_status_projection_mismatch")
    return expected


__all__ = [
    "AnalysisOutcome",
    "ManuscriptOutcome",
    "completion_outcomes",
    "run_status_payload",
    "count_missing_evidence_markers",
    "count_writer_attempts",
    "has_figure_only_output_contract",
    "RunCompletionDecision",
    "RunCompletionFacts",
    "publication_authorized",
    "readiness_status",
    "step_completion_projection",
]
