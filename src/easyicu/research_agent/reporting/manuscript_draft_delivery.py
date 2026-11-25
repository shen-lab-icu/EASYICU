"""Editorial-only manuscript draft delivery when audit repair exhausts.

When the bounded manuscript audit repair loop exhausts with ONLY editorial
findings remaining, and the best evidence-bound attempt satisfies every
unchanged numeric and evidence integrity check, this module delivers that
evidence-bound attempt as a watermarked DRAFT with a bounded
``Items for the researcher to complete`` appendix and receipt metadata.

It never weakens STRICT evidence/numeric enforcement, never ships an integrity
finding or unknown code, and never marks ``manuscript_ready`` or ``passed``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import re
import stat
from typing import TYPE_CHECKING, Any

from ..gates.visual_qa_classes import (
    LAYOUT_VISUAL_QA_CODES,
    VISUAL_QA_VALIDATORS,
    classify_visual_qa_code,
    classify_visual_qa_finding,
    is_layout_only_visual_qa_finding,
    visual_qa_layout_open_item_instruction,
)
from ..authority.evidence_store import EvidenceEnforcementError
from ..authority.plan_review import PlanReviewOpenItem
from ..bounded_repair import BoundedRepair, RepairFeedback, bound_feedback_excerpt
from ..authority.runtime_artifacts import current_step_records
from ..contracts.association_execution import (
    PRIMARY_ADJUSTED_MODEL_OPEN_ITEM,
    adjusted_model_non_estimability,
)
from .administrative_authority import render_manuscript_administrative_sections
from .completion import adjusted_model_completion_projection, count_missing_evidence_markers
from .writer_stop import writer_stop
from .manuscript_finding_classes import (
    ADVISORY_STYLE_CODES,
    CAUSAL_ASSOCIATIONAL_CLAIM,
    CLINICAL_RECOMMENDATION,
    COHORT_RECORD_CONTRADICTION,
    CRITIC_REVIEW_UNAVAILABLE,
    EDITORIAL_FINDING_CODES,
    FINDING_INTEGRITY_BREACH,
    METHOD_RECORD_CONTRADICTION,
    NUMERIC_PROVENANCE_FAILED,
    OUTCOME_RECORD_CONTRADICTION,
    PER_CHANGE_EDITORIAL_CODES,
    REQUIRED_SECTION_INCOMPLETE,
    RESULT_CLAIM_REMOVED,
    SOURCE_RECORD_CONTRADICTION,
    UNVERIFIED_EVIDENCE,
    WRITER_FALLBACK_LITERATURE_PENDING,
    FindingClassification,
    canonical_section_label,
    classify_finding,
    editorial_excerpt_hash as _excerpt_hash,
    editorial_open_item_instruction,
    extract_bound_numeric_literals,
    has_unbound_prose_numbers,
    is_writer_fallback_literature_pending,
)
from .manuscript_host_convergence import fill_empty_slots_for_delivered_draft
from .manuscript_provenance import verified_evidence_json
from .manuscript_labels import (
    DEFINITION_ABSENT_FROM_DICTIONARY,
    MISSING_CATEGORY_DEFINITION,
    MISSING_READER_LABEL,
    recorded_definition_section_errors,
)
from .manuscript_state import BlockedBody, IntegrityFinding, is_not_generated
from .manuscript_surface import EDITORIAL_APPENDIX_TITLE, _EVIDENCE_LINK_RE, render_reader_manuscript

if TYPE_CHECKING:
    from ..schema import CritiqueReport

EDITORIAL_DRAFT_SCHEMA_VERSION = "easyicu.manuscript_editorial_draft/1"
EDITORIAL_DRAFT_OUTCOME_STATUS = "draft_with_open_items"
EDITORIAL_DRAFT_RECEIPT_STATUS = "delivered_with_open_items"
OPEN_ITEMS_APPENDIX_HEADING = EDITORIAL_APPENDIX_TITLE
PLAN_REVIEW_OPEN_ITEM = "MANUSCRIPT_PLAN_REVIEW_OPEN_ITEM"

_RAW_UNBOUND_TOKEN_RE = re.compile(
    r"\{(?:evidence|claim):[^{}\s]+\}|\[(?:TBD|TODO|TK)\b[^\]]*\]",
    flags=re.IGNORECASE,
)
_FOOTNOTE_BLOCK_START_RE = re.compile(r"(?m)^\[\^[A-Za-z0-9_-]+\]:")
_EXISTING_APPENDIX_RE = re.compile(
    rf"(?ms)\n*^##\s+{re.escape(OPEN_ITEMS_APPENDIX_HEADING)}\s*\n.*?(?=^##\s+|\[\^[A-Za-z0-9_-]+\]:|\Z)"
)
_ALLOWED_EDITORIAL_ERROR_VALIDATORS = frozenset(
    {"manuscript_quality", "writer_question_coverage", "critic_agent"}
)


_NON_ESTIMABILITY_REASONS = {
    "adjusted_model_not_estimable_separation": ("separation of the binary outcome", "二分类结局出现分离"),
    "adjusted_model_not_estimable_insufficient_events": ("too few outcome events or non-events for the number of model parameters", "结局事件或非事件数不足以支持模型参数数量"),
    "adjusted_model_not_estimable_nonconvergence": ("the regression did not converge", "回归模型未收敛"),
    "adjusted_model_not_estimable_singular_cluster_covariance": ("the cluster-robust covariance was singular", "聚类稳健协方差矩阵奇异"),
}


def _current_adjusted_model_dispositions(plan, records):
    latest = {row["step_id"]: row for row in current_step_records(records)}
    unavailable, _ = adjusted_model_completion_projection(plan, latest) if plan is not None else ((), ())
    return latest, unavailable


def adjusted_model_open_feedback(plan, records):
    _, unavailable = _current_adjusted_model_dispositions(plan, records)
    return (RepairFeedback(PRIMARY_ADJUSTED_MODEL_OPEN_ITEM, "results"),) if any(
        item["analysis_role"] == "primary" for item in unavailable
    ) else ()


def project_adjusted_model_disclosures(scaffold, *, plan, records, evidence, language="en"):
    """Add verified qualitative no-estimate statements before manuscript binding."""
    if plan is None:
        return scaffold
    latest, unavailable = _current_adjusted_model_dispositions(plan, records)
    if not unavailable:
        return scaffold
    steps = {step.step_id: step for step in getattr(plan, "execution_steps", plan.steps)}
    results, limitations, primary_results = [], [], []
    for state in unavailable:
        step_id = state["step_id"]
        record = latest[step_id]
        evidence_id = record.get("step_summary_evidence_id")
        result = adjusted_model_non_estimability(steps[step_id], record["step_summary"])
        try:
            source = evidence.get(evidence_id) if evidence_id else None
            if source is None or source.produced_by_step != step_id or evidence_id not in record.get("evidence_ids", ()):
                raise RuntimeError("adjusted model receipt is not bound to its step")
            payload = verified_evidence_json(evidence, evidence_id, exact_evidence_id=True, expected_kind="statistic")
            if adjusted_model_non_estimability(steps[step_id], payload) != result:
                raise RuntimeError("adjusted model receipt disagrees with the execution record")
        except RuntimeError as exc:
            raise stop_for_integrity_codes((UNVERIFIED_EVIDENCE,), body=BlockedBody(scaffold, "writer_scaffold")) from exc
        role = result.analysis_role
        reason, reason_zh = _NON_ESTIMABILITY_REASONS[result.reason_code]
        role_zh = {"primary": "主要", "secondary": "次要", "sensitivity": "敏感性分析"}[role]
        citation = f"{{evidence:{evidence_id}}}"
        results.append(
            f"预先登记的{role_zh}调整模型无法估计，原因是{reason_zh}。 {citation}"
            if language == "zh" else
            f"The registered {role} adjusted model could not be estimated owing to {reason}. {citation}"
        )
        limitations.append(
            f"{role_zh}调整模型缺少可报告的效应估计，原因是{reason_zh}。 {citation}"
            if language == "zh" else
            f"The {role} adjusted effect could not be reported because of {reason}. {citation}"
        )
        if role == "primary":
            primary_results.append(results[-1])
    for heading, new_lines in (
        (r"## Results", results),
        (r"#{2,3} Limitations" if re.search(r"^#{2,3} Limitations[ \t]*$", scaffold, re.M) else r"## Discussion", limitations),
    ):
        if new_lines:
            lines = [line for line in new_lines if line not in scaffold]
            if lines:
                disclosure = "\n\n" + "\n\n".join(lines)
                scaffold, inserted = re.subn(rf"^(?:{heading})[ \t]*$", lambda match: match[0] + disclosure,
                                              scaffold, count=1, flags=re.M)
                if not inserted:
                    scaffold = scaffold.rstrip() + "\n\n" + heading + disclosure + "\n"
    if primary_results:
        from .descriptive_report_facts import _primary_result_regions

        for section, start, end in _primary_result_regions(scaffold):
            if section == "Abstract":
                lines = [line for line in primary_results if line not in scaffold[start:end]]
                if lines:
                    scaffold = scaffold[:start] + " " + " ".join(lines) + " " + scaffold[start:].lstrip(" ")
                break
    return scaffold

_MAX_OPEN_EDITORIAL_ITEMS = 32
_DISCARDED_ATTEMPT_HISTORY_CODES = frozenset(
    {
        "MANUSCRIPT_AUDIT_REPAIR_FAILED",
        "MANUSCRIPT_AUDIT_NON_REPAIRABLE",
        "MANUSCRIPT_UNBINDABLE_NUMERIC_SENTENCE",
        "MANUSCRIPT_UNREGISTERED_EVIDENCE_PLACEHOLDER_REMOVED",
        "MANUSCRIPT_BINDING_DEPENDENT_SENTENCE_REMOVED",
        "MANUSCRIPT_BINDING_FILTER_REPAIR_EXHAUSTED",
    }
)
_HARD_AUTHORITY_REJECTION_CODES = frozenset(
    {
        "MANUSCRIPT_REPAIR_AUTHORITY_CHANGED",
        "MANUSCRIPT_BINDING_FILTER_LOSS_STOP",
        "MANUSCRIPT_DEFINITION_NOT_FROM_DICTIONARY",
    }
)


@dataclass(frozen=True, slots=True)
class OpenEditorialItem:
    """One bounded open editorial item surfaced in the draft appendix and UI."""

    code: str
    section: str
    instruction: str
    slot: str | None = None
    excerpt_hash: str | None = None
    plan_review_item: PlanReviewOpenItem | None = None
    removal_reason: str | None = None

    def as_dict(self) -> dict[str, str]:
        item = {
            "code": self.code,
            "section": self.section,
            "instruction": self.instruction,
        }
        if self.slot:
            item["slot"] = self.slot
        if self.removal_reason:
            item["claim_kind"] = self.slot
            item["reason_code"] = self.removal_reason
        if self.excerpt_hash:
            item["excerpt_hash"] = self.excerpt_hash
        if self.plan_review_item is not None:
            item.update(self.plan_review_item.model_dump())
        return item


@dataclass(frozen=True, slots=True)
class EditorialDraftEligibility:
    """Result of evaluating whether an exhausted draft may ship with open items."""

    eligible: bool
    reason: str
    open_items: tuple[OpenEditorialItem, ...] = ()
    blocking_findings: tuple[FindingClassification, ...] = ()
    forward_action: str | None = None


def forward_action_for_delivery_stop(
    reason: str,
    blocking_codes: Sequence[str] = (),
) -> str:
    """Return a concise, digit-free next action explaining how to clear a delivery stop."""

    codes = {str(code or "").strip() for code in blocking_codes if str(code or "").strip()}
    if CAUSAL_ASSOCIATIONAL_CLAIM in codes:
        return "Use associational wording for the linked result and rerun the manuscript audit."
    if CLINICAL_RECOMMENDATION in codes:
        return "Remove the clinical recommendation and limit the conclusion to the registered study results."
    if codes & {METHOD_RECORD_CONTRADICTION, SOURCE_RECORD_CONTRADICTION,
                COHORT_RECORD_CONTRADICTION, OUTCOME_RECORD_CONTRADICTION}:
        return "Reconcile the disputed study statement with the registered plan or execution record and rerun the manuscript audit."
    if "MANUSCRIPT_UNREGISTERED_READER_CODE" in codes:
        return "Register an approved reader display label for the exposed code and regenerate the manuscript."
    if NUMERIC_PROVENANCE_FAILED in codes:
        return "Bind the numeric claim to its exact registered result or remove it and rerun the manuscript audit."
    if UNVERIFIED_EVIDENCE in codes:
        return "Restore the verified evidence binding and rerun the manuscript audit."
    if "MANUSCRIPT_REPAIR_AUTHORITY_CHANGED" in codes or reason == "repair_authority_changed":
        return "Restore the original host-bound evidence and numeric authority tokens and retry manuscript generation."
    if "MANUSCRIPT_ADJUSTMENT_SET_CONFLICT" in codes:
        return "Reconcile the Methods adjustment-set statement with the registered model covariates and re-run the manuscript audit."
    if "MANUSCRIPT_DEFINITION_NOT_FROM_DICTIONARY" in codes or reason == "definition_not_from_dictionary":
        return "Replace the altered variable definition with the sealed dictionary wording and re-run manuscript binding."
    if "MANUSCRIPT_BINDING_FILTER_LOSS_STOP" in codes or reason == "binding_filter_loss_stop":
        return "Regenerate the affected Results section using only verified step outputs and claim placeholders."
    if reason in {"untraced_numerics_present", "unbound_number_in_bound_manuscript", "binding_authority_failure"}:
        return "Remove or re-bind the surviving unbound numeric claim against registered step outputs before retrying manuscript delivery."
    if reason in {"missing_evidence_markers", "unresolved_tokens_in_bound", "manuscript_not_evidence_bound"}:
        return "Bind every remaining evidence placeholder to a verified registered artifact and retry manuscript generation."
    if reason in {"bound_manuscript_missing_on_disk", "bound_manuscript_disk_mismatch", "bound_manuscript_unreadable"}:
        return "Re-run the final manuscript binding stage so the persisted bound manuscript matches the verified digest."
    if reason == "binding_filter_removals_present":
        return "Re-run host sentence removal and full binding verification so no uncleaned filter removals remain."
    return "Resolve the remaining integrity finding in the manuscript audit receipt and re-run the final manuscript check."


class ManuscriptIntegrityError(EvidenceEnforcementError):
    """Carry the candidate privately until its stop is terminal."""

    def __init__(self, message: str, *, detail: dict[str, Any], body: BlockedBody | None):
        super().__init__(message, detail=detail)
        self.blocked_body = body


def persist_integrity_error(
    error: EvidenceEnforcementError, *, run_dir: Path | None, evidence: Any,
    receipt: dict[str, Any] | None = None, body: BlockedBody | None = None,
    diagnostics: Sequence[IntegrityFinding] = (),
) -> None:
    """Keep the repair history and exact rejected candidate at a terminal stop."""
    if run_dir is None:
        return
    if receipt is None:
        receipt = _read_regular_json(run_dir / "manuscript_audit_repair.json") or {}
    for key, default in BoundedRepair().receipt.items():
        receipt.setdefault(key, default)
    receipt.setdefault("schema_version", "easyicu.manuscript_audit_repair/1")
    detail = error.detail
    reasons = detail.get("reason_codes")
    if not reasons:
        if detail.get("code"):
            reasons = [detail["code"]]
        elif detail.get("untraced"):
            reasons = [NUMERIC_PROVENANCE_FAILED]
        else:
            reasons = receipt.get("remaining_codes") or ["MANUSCRIPT_AUDIT_NON_REPAIRABLE"]
    reasons = sorted({code for code in reasons if classify_finding(code).blocking})
    if not reasons:
        reasons = ["MANUSCRIPT_AUDIT_NON_REPAIRABLE"]
    rows = detail.get("integrity_findings") or [finding.as_dict() for finding in diagnostics]
    rows = [row for row in rows if row["code"] in reasons]
    found_codes = {row["code"] for row in rows}
    rows.extend(IntegrityFinding(code).as_dict() for code in reasons if code not in found_codes)
    action = detail.get("forward_action") or receipt.get("forward_action") or forward_action_for_delivery_stop(
        detail.get("stop_reason") or "integrity_finding_present", reasons,
    )
    stop = {"reason_codes": reasons, "forward_action": action, "findings": rows}
    candidate = getattr(error, "blocked_body", None) or body
    if candidate is not None and candidate.text.strip() and not is_not_generated(candidate.text):
        stop["blocked_body"] = candidate.persist(run_dir)
    if detail.get("reason_codes") or receipt.get("status") not in {"exhausted", "rejected"}:
        receipt["status"] = "non_repairable"
    if detail.get("reason_codes") or not receipt.get("remaining_codes"):
        receipt["remaining_codes"] = reasons
    receipt["integrity_stop"] = stop
    receipt.pop("delivered_with_open_items", None)
    (run_dir / "manuscript_reader.md").unlink(missing_ok=True)
    (run_dir / "manuscript_provenance.json").unlink(missing_ok=True)
    _persist_receipt(run_dir, evidence, receipt)


def stop_for_integrity_codes(
    codes, detail=None, *, run_dir: Path | None = None, evidence: Any = None,
    diagnostics: Sequence[IntegrityFinding] = (), body: BlockedBody | None = None,
) -> EvidenceEnforcementError:
    reasons = sorted({code for code in codes if classify_finding(code).blocking})
    action = forward_action_for_delivery_stop("integrity_finding_present", reasons)
    for finding in diagnostics:
        if (comparison := finding.comparison) and comparison.record:
            field = f"{comparison.record.id}.{comparison.record.field}"
            action = (
                f"Reconcile the {comparison.coordinate.replace('_', ' ')} statement in {finding.section} "
                f"with {field} and rerun the manuscript audit."
            )
            action = bound_feedback_excerpt(action, max_chars=300)
            break
    if leak := next((finding for finding in diagnostics if finding.leaked_codes), None):
        code = ", ".join(leak.leaked_codes)
        location = f" in {leak.section}" if leak.sentence_index is None else f" in {leak.section} sentence {leak.sentence_index}"
        action = bound_feedback_excerpt(
            f"Replace {code}{location} with its approved reader display label and rerun the manuscript audit.",
            max_chars=300,
        )
    details = {
        **(detail or {}), "reason_codes": reasons, "stop_reason": "integrity_finding_present",
        "forward_action": action,
    }
    active_findings = tuple(dict.fromkeys(finding for finding in diagnostics if finding.code in reasons))
    if active_findings:
        details["integrity_findings"] = [finding.as_dict() for finding in active_findings]
    error = ManuscriptIntegrityError(
        "Manuscript integrity checks blocked delivery: " + ", ".join(reasons), detail=details, body=body,
    )
    if run_dir is not None:
        persist_integrity_error(error, run_dir=run_dir, evidence=evidence)
    return error


def _blocked_critique(
    critique: CritiqueReport,
    *,
    unsupported_claims: Sequence[str] | None = None,
    concerns: Sequence[str] | None = None,
    suggested_repairs: Sequence[str] | None = None,
) -> CritiqueReport:
    """Block a critique and append the deterministic reasons to the named lists."""

    update: dict[str, Any] = {"status": "blocked"}
    for field, extra in (
        ("unsupported_claims", unsupported_claims),
        ("concerns", concerns),
        ("suggested_repairs", suggested_repairs),
    ):
        if extra is not None:
            update[field] = list(getattr(critique, field)) + list(extra)
    return critique.model_copy(update=update)


def _bounded_open_item(
    code: str, section: str | None, slot: str | None = None, *, excerpt_hash: str | None = None,
    removal_reason: str | None = None,
) -> OpenEditorialItem:
    normalized = str(code or "").strip()
    if not isinstance(excerpt_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", excerpt_hash):
        excerpt_hash = None
    if normalized in LAYOUT_VISUAL_QA_CODES:
        return OpenEditorialItem(
            code=normalized,
            section="Figures",
            instruction=visual_qa_layout_open_item_instruction(normalized),
        )
    instruction = editorial_open_item_instruction(normalized, section=section)
    missing_authority = {
        "numeric result": "a verified, registered numeric result supporting the claim",
        "qualitative result": "a verified, registered result supporting the claim",
        "reader terminology": "a registered reader display label for the term",
        "clinical recommendation": "evidence authorizing the clinical recommendation",
        "causal interpretation": "a registered causal result supporting the interpretation",
    }
    if (normalized == RESULT_CLAIM_REMOVED and slot in missing_authority
            and removal_reason and classify_finding(removal_reason).blocking):
        return OpenEditorialItem(
            normalized, canonical_section_label(section),
            f"A {slot} sentence was removed because it lacked {missing_authority[slot]}.",
            slot=slot, excerpt_hash=excerpt_hash, removal_reason=removal_reason,
        )
    if normalized in {"MANUSCRIPT_ABSTRACT_LABEL_MISSING_OR_EMPTY", "MANUSCRIPT_SUBSECTION_MISSING_OR_EMPTY"}:
        if isinstance(slot, str) and re.fullmatch(r"[A-Za-z][A-Za-z /-]{0,79}", slot):
            return OpenEditorialItem(
                normalized, canonical_section_label(section),
                f"Complete {slot} using only registered study evidence.", slot=slot, excerpt_hash=excerpt_hash,
            )
    return OpenEditorialItem(
        code=normalized,
        section=canonical_section_label(section),
        instruction=instruction,
        excerpt_hash=excerpt_hash,
    )


def _writer_fallback_item(finding: Any) -> OpenEditorialItem | None:
    validator = getattr(finding, "validator", None)
    detail = getattr(finding, "detail", None)
    if not isinstance(detail, Mapping):
        return None
    if validator == "writer_agent":
        stop = writer_stop(detail.get("writer_failure"))
        if stop and stop.get("stage") == "write":
            return _bounded_open_item(stop["reason_code"], None)
    if validator == "manuscript_literature" and is_writer_fallback_literature_pending(detail):
        return _bounded_open_item(WRITER_FALLBACK_LITERATURE_PENDING, None)
    return None


def _dedupe_open_items(items: Sequence[OpenEditorialItem]) -> tuple[OpenEditorialItem, ...]:
    seen: set[tuple[str, str, str | None]] = set()
    ordered: list[OpenEditorialItem] = []
    bounded = 0
    for item in items:
        key = (item.code, item.section, item.excerpt_hash or _excerpt_hash(item.slot))
        per_change = item.code in PER_CHANGE_EDITORIAL_CODES or item.code == PLAN_REVIEW_OPEN_ITEM
        if key in seen or (not per_change and bounded >= _MAX_OPEN_EDITORIAL_ITEMS):
            continue
        seen.add(key)
        if not per_change:
            bounded += 1
        ordered.append(item)
    return tuple(ordered)


def _plan_review_item(slot: str, item: PlanReviewOpenItem) -> OpenEditorialItem:
    # The full question and reason remain in typed metadata. The appendix only
    # uses a generated locator, so question wording cannot add numeric claims.
    if not re.fullmatch(r"Plan review item [A-Z]+", slot):
        raise ValueError("invalid plan review item locator")
    return OpenEditorialItem(
        code=PLAN_REVIEW_OPEN_ITEM, section="Results", slot=slot, plan_review_item=item,
        instruction=f"{slot} remains unanswered. Complete the outstanding clause using registered evidence.",
    )


def confirmed_plan_review_items(evidence: Any) -> tuple[OpenEditorialItem, ...]:
    get = getattr(evidence, "get", None)
    record = get("human_review_decisions") if callable(get) else None
    if record is None or not record.metadata.get("contains_plan_review_open_items"):
        return ()
    try:
        payload = verified_evidence_json(
            evidence, "human_review_decisions", exact_evidence_id=True,
            expected_kind="log", expected_producer="pipeline",
        )
        items = []
        for decision in payload["decisions"]:
            if decision["decision"] != "approved":
                continue
            for raw in decision.get("plan_review_open_items", ()):
                label = ""
                index = len(items) + 1
                while index:
                    index, letter = divmod(index - 1, 26)
                    label = chr(ord("A") + letter) + label
                items.append(_plan_review_item(f"Plan review item {label}", PlanReviewOpenItem.model_validate(raw)))
        if not items:
            raise ValueError("partial-plan confirmation has no registered open items")
        return tuple(items)
    except (RuntimeError, KeyError, TypeError, ValueError) as exc:
        raise stop_for_integrity_codes((UNVERIFIED_EVIDENCE,)) from exc


def _active_quality_error_entries(findings: Sequence[Any]) -> list[Mapping[str, Any]]:
    """Return actionable entries from the latest manuscript audit."""

    style_items: list[Mapping[str, Any]] | None = None
    for finding in reversed(findings):
        if getattr(finding, "validator", None) != "manuscript_quality":
            continue
        detail = getattr(finding, "detail", None)
        entries = detail.get("findings") if isinstance(detail, Mapping) else None
        if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
            continue
        rows = [entry for entry in entries if isinstance(entry, Mapping)]
        if style_items is None:
            style_items = [
                entry for entry in rows if entry.get("code") in ADVISORY_STYLE_CODES
                and entry.get("severity") in {"error", "warning"}
            ]
        if getattr(finding, "severity", None) == "error":
            errors = [entry for entry in rows if entry.get("severity") == "error"]
            return [*errors, *(entry for entry in style_items if entry not in errors)]
    return style_items or []


def _classify_rejection_item(
    item: Any,
    *,
    bound_literals: frozenset[str],
    untraced_numerics: frozenset[str],
) -> FindingClassification:
    code = str(getattr(item, "code", "") or "").strip()
    facts = getattr(item, "facts", None)
    facts_map: Mapping[str, Any] = facts if isinstance(facts, Mapping) else {}
    if code == "MANUSCRIPT_REPAIR_REGRESSION":
        regressed = str(facts_map.get("finding") or "").strip()
        if regressed:
            return classify_finding(
                regressed,
                facts_map,
                bound_literals=bound_literals,
                untraced_numerics=untraced_numerics,
            )
    return classify_finding(
        code,
        facts_map,
        bound_literals=bound_literals,
        untraced_numerics=untraced_numerics,
    )


def _reject_delivery(
    reason: str,
    *,
    blocking_findings: tuple[FindingClassification, ...] = (),
) -> EditorialDraftEligibility:
    return EditorialDraftEligibility(
        False,
        reason,
        blocking_findings=blocking_findings,
        forward_action=forward_action_for_delivery_stop(
            reason,
            blocking_codes=tuple(item.code for item in blocking_findings),
        ),
    )


def evaluate_editorial_draft_eligibility(
    *,
    binding: Any,
    prior_feedback: Sequence[Any],
    last_rejection: Sequence[Any] = (),
    findings: Sequence[Any] = (),
    run_dir: Path | None = None,
    evidence: Any = None,
    context: Any = None,
    cleaned_by_host_removal: bool = False,
    delivered_authority_changed: bool = False,
) -> EditorialDraftEligibility:
    """Decide strictly whether the best accepted attempt may ship as an open-items draft."""

    if delivered_authority_changed:
        return _reject_delivery("repair_authority_changed")
    if codes := getattr(binding, "integrity_codes", ()):
        return _reject_delivery(
            "integrity_finding_present", blocking_findings=tuple(classify_finding(code) for code in codes),
        )
    bound = str(getattr(binding, "bound", "") or "")
    if not bound.strip() or is_not_generated(bound):
        return _reject_delivery("manuscript_not_generated")
    if count_missing_evidence_markers(bound) > 0:
        return _reject_delivery("missing_evidence_markers")
    if _RAW_UNBOUND_TOKEN_RE.search(bound):
        return _reject_delivery("unresolved_tokens_in_bound")
    if getattr(binding, "untraced_numerics", ()):
        return _reject_delivery("untraced_numerics_present")
    if getattr(binding, "filter_feedback", ()) or getattr(binding, "filter_loss", ()):
        return _reject_delivery("binding_filter_removals_present")

    numeric_map = getattr(binding, "numeric_binding_map", None)
    has_numeric_map = isinstance(numeric_map, Mapping) and bool(numeric_map)
    has_evidence_links = bool(_EVIDENCE_LINK_RE.search(bound))
    if not (has_evidence_links or has_numeric_map):
        return _reject_delivery("manuscript_not_evidence_bound")

    if run_dir is not None:
        bound_path = getattr(binding, "bound_path", None)
        if bound_path is None or not Path(bound_path).is_file():
            return _reject_delivery("bound_manuscript_missing_on_disk")
        try:
            if Path(bound_path).read_text(encoding="utf-8") != bound:
                return _reject_delivery("bound_manuscript_disk_mismatch")
        except OSError:
            return _reject_delivery("bound_manuscript_unreadable")

    if not has_numeric_map and has_unbound_prose_numbers(
        bound,
        numeric_binding_map={},
        require_inline_markers=True,
    ):
        return _reject_delivery("unbound_number_in_bound_manuscript")

    critique = getattr(binding, "manuscript_critique", None)
    if critique is not None and getattr(critique, "unsupported_claims", ()):
        return _reject_delivery("critique_unsupported_claims")
    if getattr(binding, "review_critique_blocked", False) or getattr(critique, "missing_evidence_refs", ()):
        return _reject_delivery("critique_blocked")

    if context is not None and recorded_definition_section_errors(bound, context, evidence=evidence):
        return _reject_delivery("definition_not_from_dictionary")

    plan_review_items = confirmed_plan_review_items(evidence)
    open_items: list[OpenEditorialItem] = []
    for finding in findings:
        validator = str(getattr(finding, "validator", "") or "")
        severity = str(getattr(finding, "severity", "") or "")
        detail = getattr(finding, "detail", None)
        detail_map = detail if isinstance(detail, Mapping) else {}
        if is_layout_only_visual_qa_finding(finding):
            open_items.append(_bounded_open_item(classify_visual_qa_finding(finding).code, "Figures"))
            continue
        if validator in {"manuscript_numeric_auditor", "evidence_bound_writer"} and (
            severity == "error"
            or detail_map.get("missing_evidence_ids")
            or detail_map.get("removed_sentences")
            or detail_map.get("reason_code") == "unregistered_evidence_placeholder_removed"
        ):
            return _reject_delivery("binding_authority_failure")
        if severity == "error":
            if item := _writer_fallback_item(finding):
                open_items.append(item)
                continue
            if validator not in _ALLOWED_EDITORIAL_ERROR_VALIDATORS:
                return _reject_delivery(f"blocking_validator:{validator}")
            if validator == "critic_agent" and detail_map.get("exception_type") and detail_map.get(
                "reason_code"
            ) != CRITIC_REVIEW_UNAVAILABLE:
                return _reject_delivery("critic_agent_exception")

    bound_literals = extract_bound_numeric_literals(
        bound, numeric_map if isinstance(numeric_map, Mapping) else None
    )
    untraced = frozenset(str(x) for x in (getattr(binding, "untraced_numerics", ()) or ()))

    blocking: list[FindingClassification] = []

    for item in (*prior_feedback, *getattr(binding, "editorial_feedback", ())):
        code = str(getattr(item, "code", "") or "").strip()
        facts = getattr(item, "facts", None)
        verdict = classify_finding(
            code,
            facts if isinstance(facts, Mapping) else None,
            bound_literals=bound_literals,
            untraced_numerics=untraced,
            cleaned_by_host_removal=cleaned_by_host_removal,
        )
        if verdict.blocking:
            blocking.append(verdict)
        elif verdict.reason != "resolved_filter_history":
            metadata = facts if isinstance(facts, Mapping) else {}
            open_items.append(_bounded_open_item(
                code, getattr(item, "path", None),
                slot=metadata.get("claim_kind"),
                excerpt_hash=metadata.get("excerpt_hash") or _excerpt_hash(metadata.get("excerpts") or metadata.get("excerpt")),
                removal_reason=metadata.get("reason_code"),
            ))

    for finding in findings:
        detail = getattr(finding, "detail", None)
        if (
            getattr(finding, "validator", None) == "manuscript_reader_labels"
            and isinstance(detail, Mapping) and detail.get("reason_code") in {
                MISSING_READER_LABEL, MISSING_CATEGORY_DEFINITION,
            }
        ):
            code = detail["reason_code"]
            open_items.append(_bounded_open_item(code, "Methods" if code == MISSING_CATEGORY_DEFINITION else None))

    for entry in _active_quality_error_entries(findings):
        code = str(entry.get("code") or "").strip()
        verdict = classify_finding(
            code,
            entry,
            bound_literals=bound_literals,
            untraced_numerics=untraced,
            cleaned_by_host_removal=cleaned_by_host_removal,
        )
        if verdict.blocking:
            blocking.append(verdict)
        elif verdict.reason != "resolved_filter_history":
            excerpts = entry.get("excerpts")
            slot = excerpts[0] if isinstance(excerpts, (list, tuple)) and len(excerpts) == 1 else None
            open_items.append(_bounded_open_item(code, entry.get("section"), slot, excerpt_hash=_excerpt_hash(excerpts)))

    for coverage in getattr(binding, "question_coverage_findings", ()) or ():
        detail = getattr(coverage, "detail", None)
        detail_map = detail if isinstance(detail, Mapping) else {}
        code = str(detail_map.get("reason_code") or "writer_question_part_uncovered").strip()
        verdict = classify_finding(
            code,
            detail_map,
            bound_literals=bound_literals,
            untraced_numerics=untraced,
            cleaned_by_host_removal=cleaned_by_host_removal,
        )
        if verdict.blocking:
            blocking.append(verdict)
        else:
            open_items.append(_bounded_open_item(code, "Results"))

    # Rejected LLM repair candidates were discarded and never modified the
    # delivered ``binding`` checked above. They remain attempt history and
    # never block delivery on their own; editorial rejections can still surface
    # as bounded open items if no other open items were collected.
    rejection_editorial_items: list[OpenEditorialItem] = []
    for item in last_rejection:
        code = str(getattr(item, "code", "") or "").strip()
        if code not in EDITORIAL_FINDING_CODES:
            continue
        verdict = _classify_rejection_item(
            item,
            bound_literals=bound_literals,
            untraced_numerics=untraced,
        )
        if not verdict.blocking:
            rejection_editorial_items.append(
                _bounded_open_item(code, getattr(item, "path", None))
            )

    if blocking:
        return _reject_delivery(
            "integrity_finding_present",
            blocking_findings=tuple(blocking),
        )

    # Keep every required-section gap visible within the bounded appendix.
    deduped = _dedupe_open_items(sorted(
        [*plan_review_items, *(open_items or rejection_editorial_items)],
        key=lambda item: (item.code != PRIMARY_ADJUSTED_MODEL_OPEN_ITEM, item.code != REQUIRED_SECTION_INCOMPLETE),
    ))
    if not deduped:
        return _reject_delivery("no_open_editorial_items")

    return EditorialDraftEligibility(True, "editorial_only", open_items=deduped)


def _coerce_open_item(item: OpenEditorialItem | Mapping[str, Any]) -> OpenEditorialItem:
    if isinstance(item, OpenEditorialItem):
        return item
    if item.get("code") == PLAN_REVIEW_OPEN_ITEM:
        return _plan_review_item(
            str(item.get("slot") or ""),
            PlanReviewOpenItem.model_validate({key: item.get(key) for key in ("clause", "reason", "reason_code")}),
        )
    return _bounded_open_item(
        item.get("code"), item.get("section"), item.get("slot"),
        excerpt_hash=item.get("excerpt_hash"), removal_reason=item.get("reason_code"),
    )


def render_open_items_appendix(
    items: Sequence[OpenEditorialItem | Mapping[str, Any]],
) -> str:
    """Render the bounded appendix with each logged code, section, and instruction."""

    coerced = _dedupe_open_items([_coerce_open_item(item) for item in items])
    lines = [
        f"## {OPEN_ITEMS_APPENDIX_HEADING}",
        "",
        "This evidence-bound draft has open editorial items for the researcher to complete before external review or submission.",
        "",
    ]
    for item in coerced:
        lines.append(f"- `{item.code}` ({item.section}): {item.instruction}")
    rendered = "\n".join(lines).strip()
    if re.search(r"\d", rendered):
        raise ValueError("open_items_appendix_must_not_contain_digits")
    return rendered


def append_open_items_appendix(
    bound_text: str,
    items: Sequence[OpenEditorialItem | Mapping[str, Any]],
) -> str:
    """Insert or replace the open-items appendix before trailing footnote definitions."""

    appendix = render_open_items_appendix(items)
    cleaned = _EXISTING_APPENDIX_RE.sub("", str(bound_text or "")).rstrip()
    footnote_match = _FOOTNOTE_BLOCK_START_RE.search(cleaned)
    if footnote_match is not None:
        head = cleaned[: footnote_match.start()].rstrip()
        tail = cleaned[footnote_match.start() :].lstrip("\n")
        return f"{head}\n\n{appendix}\n\n{tail}\n"
    return f"{cleaned}\n\n{appendix}\n"


def _persist_receipt(run_dir: Path | None, evidence: Any, receipt: Mapping[str, Any]) -> None:
    if run_dir is None:
        return
    path = run_dir / "manuscript_audit_repair.json"
    path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if evidence is not None:
        evidence.register_file(
            kind="log",
            description="Bounded final manuscript audit repair attempts and authority checks.",
            source_path=path,
            evidence_id="manuscript_audit_repair",
            producer="pipeline",
            generation_mode="system",
            on_sha_change="new_id",
        )


def _fill_writer_fallback_templates(bound: str, open_items: Sequence[OpenEditorialItem]) -> str:
    if any(item.code == "MANUSCRIPT_KEYWORDS_MISSING" for item in open_items):
        heading, _, body = bound.partition("\n")
        bound = f"{heading}\n\n**Keywords:** [to be completed by the researcher: Keywords]\n{body}"
    existing = set(re.findall(r"(?m)^## (.+)$", bound))
    administrative = "\n\n".join(
        section for section in render_manuscript_administrative_sections(None).split("\n\n")
        if section.splitlines()[0][3:] not in existing
    )
    if not administrative:
        return bound
    footnotes = _FOOTNOTE_BLOCK_START_RE.search(bound)
    end = footnotes.start() if footnotes else len(bound)
    return f"{bound[:end].rstrip()}\n\n{administrative}\n\n{bound[end:]}"


def maybe_deliver_editorial_draft(
    *,
    current: Any,
    binding: Any,
    prior_feedback: Sequence[Any],
    last_rejection: Sequence[Any],
    findings: list[Any],
    start: int,
    run_dir: Path | None,
    evidence: Any,
    receipt: dict[str, Any],
    context: Any = None,
    cleaned_by_host_removal: bool = False,
    placeholder_open_feedback: Sequence[Any] = (),
    delivered_authority_changed: bool = False,
    write_body: Callable[[Any, str], None] | None = None,
) -> tuple[bool, Any]:
    """Deliver the best accepted draft with open editorial items when eligible."""

    verdict = evaluate_editorial_draft_eligibility(
        binding=binding,
        prior_feedback=prior_feedback,
        last_rejection=last_rejection,
        findings=findings[start:],
        run_dir=run_dir,
        evidence=evidence,
        context=context,
        cleaned_by_host_removal=cleaned_by_host_removal,
        delivered_authority_changed=delivered_authority_changed,
    )
    host_fallback = bool(getattr(current, "writer_failure", None) and getattr(current, "host_refill_sections", ()))
    if not verdict.eligible:
        if host_fallback and verdict.blocking_findings:
            raise stop_for_integrity_codes(
                (
                    item.code if classify_finding(item.code).blocking else FINDING_INTEGRITY_BREACH
                    for item in verdict.blocking_findings
                ),
                body=BlockedBody(binding.bound, "bound"),
            )
        receipt["stop_reason"] = verdict.reason
        if verdict.forward_action:
            receipt["forward_action"] = verdict.forward_action
        return False, binding

    active_quality = _active_quality_error_entries(findings[start:])
    filled_bound, post_bind_placeholders = fill_empty_slots_for_delivered_draft(
        binding.bound,
        quality_entries=active_quality,
    )
    if host_fallback:
        filled_bound = _fill_writer_fallback_templates(filled_bound, verdict.open_items)
    updated_bound = append_open_items_appendix(filled_bound, verdict.open_items)
    bound_sha = hashlib.sha256(updated_bound.encode("utf-8")).hexdigest()

    updated_critique = getattr(binding, "manuscript_critique", None)
    if updated_critique is not None and getattr(updated_critique, "status", None) != "needs_revision":
        concerns = list(getattr(updated_critique, "concerns", ()) or ())
        if not concerns:
            concerns = ["Open editorial items remain for researcher completion before review."]
        updated_critique = updated_critique.model_copy(
            update={"status": "needs_revision", "concerns": concerns}
        )

    open_item_dicts = [item.as_dict() for item in verdict.open_items]
    quality_error_codes = {
        str(entry.get("code") or "").strip()
        for entry in active_quality
    }
    placeholder_codes = {
        str(getattr(item, "code", "") or "").strip()
        for item in (*placeholder_open_feedback, *prior_feedback)
        if isinstance(getattr(item, "facts", None), Mapping)
        and (
            getattr(item, "facts", {}).get("placeholder_inserted")
            or getattr(item, "facts", {}).get("host_removed")
            or getattr(item, "facts", {}).get("host_replaced")
        )
    }
    missing_quality_items = [
        item
        for item in verdict.open_items
        if (item.code == DEFINITION_ABSENT_FROM_DICTIONARY or item.code in placeholder_codes)
        and item.code not in quality_error_codes
    ]
    if missing_quality_items:
        from ..schema import ValidationFinding

        synthesized_entries = [
            {
                "code": item.code,
                "severity": "error",
                "section": item.section,
                "message": item.instruction,
                "excerpts": [],
            }
            for item in missing_quality_items
        ]
        findings.append(
            ValidationFinding(
                validator="manuscript_quality",
                severity="error",
                message=(
                    "Deterministic manuscript quality audit requires changes before review "
                    "(open editorial items remain for researcher completion)."
                ),
                detail={"findings": synthesized_entries},
            )
        )
        if run_dir is not None:
            qa_path = run_dir / "manuscript_quality_audit.json"
            existing_qa = _read_regular_json(qa_path) or {}
            existing_rows = existing_qa.get("findings")
            merged_rows = (
                list(existing_rows)
                if isinstance(existing_rows, list)
                else []
            )
            existing_pairs = {
                (str(row.get("code") or ""), str(row.get("section") or ""))
                for row in merged_rows
                if isinstance(row, Mapping)
            }
            for row in synthesized_entries:
                pair = (row["code"], row["section"])
                if pair not in existing_pairs:
                    merged_rows.append(row)
                    existing_pairs.add(pair)
            qa_payload = {
                **existing_qa,
                "status": "changes_required",
                "findings": merged_rows,
            }
            qa_path.write_text(
                json.dumps(qa_payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            if evidence is not None:
                evidence.register_file(
                    kind="log",
                    description="Deterministic manuscript quality audit (open editorial items remain).",
                    source_path=qa_path,
                    evidence_id="manuscript_quality_audit",
                    producer="pipeline",
                    generation_mode="system",
                    on_sha_change="new_id",
                )

    if run_dir is not None:
        if write_body is not None:
            write_body(binding, updated_bound)
        else:
            bound_path = getattr(binding, "bound_path", None)
            target_bound = Path(bound_path) if bound_path is not None else (run_dir / "manuscript_scaffold_bound.md")
            target_bound.write_text(updated_bound, encoding="utf-8")
            if evidence is not None:
                evidence.register_file(
                    kind="log",
                    description="Evidence-bound manuscript draft with open editorial items appendix.",
                    source_path=target_bound,
                    evidence_id="manuscript_scaffold_bound",
                    producer="pipeline",
                    generation_mode="system",
                    on_sha_change="new_id",
                )
        reader_path = run_dir / "manuscript_reader.md"
        reader_path.write_text(render_reader_manuscript(updated_bound), encoding="utf-8")
        if evidence is not None:
            evidence.register_file(
                kind="log",
                description="Non-authoritative reader view for draft with open editorial items.",
                source_path=reader_path,
                evidence_id="manuscript_reader",
                producer="pipeline",
                generation_mode="system",
                metadata={"authoritative_manuscript": False, "source_sha256": bound_sha},
                on_sha_change="new_id",
            )
        if updated_critique is not None:
            critique_path = run_dir / "manuscript_critique.json"
            critique_path.write_text(updated_critique.model_dump_json(indent=2), encoding="utf-8")
            if evidence is not None:
                evidence.register_file(
                    kind="log",
                    description="CriticAgent manuscript review report (editorial draft needs revision).",
                    source_path=critique_path,
                    evidence_id="manuscript_critique",
                    producer="pipeline",
                    generation_mode="system",
                    on_sha_change="new_id",
                )

    for index in range(start, len(findings)):
        finding = findings[index]
        if (
            getattr(finding, "validator", None) == "critic_agent"
            and getattr(finding, "severity", None) == "error"
            and "marked manuscript as blocked:" in str(getattr(finding, "message", ""))
        ):
            findings[index] = finding.model_copy(
                update={
                    "message": str(finding.message).replace(
                        "marked manuscript as blocked:",
                        "marked manuscript as needs_revision:",
                        1,
                    )
                }
            )

    receipt.pop("stop_reason", None)
    receipt.pop("forward_action", None)
    receipt["status"] = EDITORIAL_DRAFT_RECEIPT_STATUS
    delivered_block: dict[str, Any] = {
        "schema_version": EDITORIAL_DRAFT_SCHEMA_VERSION,
        "delivered": True,
        "manuscript_outcome": EDITORIAL_DRAFT_OUTCOME_STATUS,
        "open_item_count": len(open_item_dicts),
        "items": open_item_dicts,
        "reason_codes": list(dict.fromkeys(item.code for item in verdict.open_items)),
        "delivered_bound_sha256": bound_sha,
    }
    if any(item.code == RESULT_CLAIM_REMOVED and item.slot for item in verdict.open_items):
        delivered_block["result_cleanup_scaffold_sha256"] = hashlib.sha256(current.scaffold.encode()).hexdigest()
    if post_bind_placeholders:
        delivered_block["placeholders_inserted"] = [dict(row) for row in post_bind_placeholders]
    receipt["delivered_with_open_items"] = delivered_block
    _persist_receipt(run_dir, evidence, receipt)

    updates: dict[str, Any] = {"bound": updated_bound}
    if updated_critique is not None:
        updates["manuscript_critique"] = updated_critique
    updated_binding = replace(binding, **updates)
    return True, updated_binding


def _read_regular_json(path: Path) -> dict[str, Any] | None:
    try:
        info = path.lstat()
    except OSError:
        return None
    if not stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode):
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    return payload if isinstance(payload, dict) else None


def is_delivered_with_open_items(
    run_dir: Path | None,
    bound_text: str | None = None,
) -> bool:
    """Return True iff the persisted repair receipt certifies an editorial draft for ``bound_text``."""

    if run_dir is None:
        return False
    receipt = _read_regular_json(Path(run_dir) / "manuscript_audit_repair.json")
    if not receipt or receipt.get("status") != EDITORIAL_DRAFT_RECEIPT_STATUS:
        return False
    block = receipt.get("delivered_with_open_items")
    if not isinstance(block, Mapping) or block.get("delivered") is not True:
        return False
    declared = str(block.get("delivered_bound_sha256") or "").strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", declared):
        return False
    if bound_text is not None:
        actual = hashlib.sha256(bound_text.encode("utf-8")).hexdigest()
        return actual == declared
    return True


def sync_delivered_editorial_draft_sha256(
    run_dir: Path | None,
    evidence: Any,
    bound_text: str,
) -> bool:
    """Update the receipt's bound digest after host-local post-binding suffixes."""

    if run_dir is None:
        return False
    receipt = _read_regular_json(Path(run_dir) / "manuscript_audit_repair.json")
    if not receipt or receipt.get("status") != EDITORIAL_DRAFT_RECEIPT_STATUS:
        return False
    block = receipt.get("delivered_with_open_items")
    if not isinstance(block, dict) or block.get("delivered") is not True:
        return False
    block["delivered_bound_sha256"] = hashlib.sha256(bound_text.encode("utf-8")).hexdigest()
    _persist_receipt(Path(run_dir), evidence, receipt)
    return True


def _validated_receipt_items(
    raw_items: Any,
    *,
    bound_literals: frozenset[str] | None = None,
) -> list[dict[str, str]] | None:
    if not isinstance(raw_items, Sequence) or isinstance(raw_items, (str, bytes)) or not raw_items:
        return None
    normalized: list[OpenEditorialItem] = []
    for entry in raw_items:
        if not isinstance(entry, Mapping):
            return None
        code = str(entry.get("code") or "").strip()
        if code == PLAN_REVIEW_OPEN_ITEM:
            try:
                normalized.append(_coerce_open_item(entry))
            except ValueError:
                return None
            continue
        if code in LAYOUT_VISUAL_QA_CODES:
            if classify_visual_qa_code(code) != "layout":
                return None
            normalized.append(_bounded_open_item(code, "Figures"))
            continue
        # Use code classification; editorial items only carry code/section/instruction.
        if code not in EDITORIAL_FINDING_CODES:
            return None
        if code == "writer_question_part_uncovered":
            # Receipt item itself is a bounded summary; full coverage check happens
            # on active_findings below.
            pass
        else:
            verdict = classify_finding(code, {}, bound_literals=bound_literals)
            if verdict.blocking:
                return None
        normalized.append(_coerce_open_item(entry))
    deduped = _dedupe_open_items(normalized)
    return [item.as_dict() for item in deduped] if deduped else None


def readiness_editorial_draft_state(
    *,
    run_dir: Path,
    manuscript_text: str,
    active_findings: Sequence[Any],
    execution_complete: bool,
    analysis_validated: bool,
    plan_truncated: bool,
    manuscript_generated: bool,
    numeric_verified: bool,
    missing_evidence_count: int,
    manuscript_ready: bool,
    stop_after_analysis: bool,
    writer_probe_mode: bool,
    force_diagnostic_only: bool,
    evidence_complete: bool = False,
    publication_figure_layout_errors: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Compute digest-verified readiness axes for an editorial-only or figure-layout draft."""

    empty = {
        "manuscript_draft_with_open_items": False,
        "manuscript_open_editorial_items": [],
        "manuscript_open_editorial_item_count": 0,
    }
    if (
        manuscript_ready
        or stop_after_analysis
        or writer_probe_mode
        or force_diagnostic_only
        or plan_truncated
        or not execution_complete
        or not analysis_validated
        or not manuscript_generated
        or not numeric_verified
        or missing_evidence_count != 0
        or not manuscript_text.strip()
        or is_not_generated(manuscript_text)
    ):
        return empty

    critique = _read_regular_json(Path(run_dir) / "manuscript_critique.json")
    if critique is not None:
        if critique.get("status") == "blocked" or critique.get("unsupported_claims"):
            return empty

    figure_layout_items: list[OpenEditorialItem] = []
    for finding in active_findings:
        if is_layout_only_visual_qa_finding(finding):
            figure_layout_items.append(_bounded_open_item(classify_visual_qa_finding(finding).code, "Figures"))
            continue
        if getattr(finding, "severity", None) != "error":
            continue
        if _writer_fallback_item(finding) is not None:
            continue
        validator = str(getattr(finding, "validator", "") or "")
        if validator in VISUAL_QA_VALIDATORS:
            return empty
        if validator not in _ALLOWED_EDITORIAL_ERROR_VALIDATORS:
            return empty
        detail = getattr(finding, "detail", None)
        detail_map = detail if isinstance(detail, Mapping) else {}
        if validator == "critic_agent" and detail_map.get("exception_type") and detail_map.get(
            "reason_code"
        ) != CRITIC_REVIEW_UNAVAILABLE:
            return empty
        if validator == "writer_question_coverage":
            code = str(detail_map.get("reason_code") or "writer_question_part_uncovered")
            if classify_finding(code, detail_map).blocking:
                return empty

    for entry in publication_figure_layout_errors or ():
        if not isinstance(entry, Mapping):
            continue
        code = str(entry.get("code") or entry.get("reason") or "").strip()
        if code in LAYOUT_VISUAL_QA_CODES and classify_visual_qa_code(code) == "layout":
            figure_layout_items.append(_bounded_open_item(code, "Figures"))

    bound_literals = extract_bound_numeric_literals(manuscript_text)
    quality_audit = _read_regular_json(Path(run_dir) / "manuscript_quality_audit.json")
    if quality_audit is not None:
        raw_findings = quality_audit.get("findings")
        if isinstance(raw_findings, Sequence) and not isinstance(raw_findings, (str, bytes)):
            for entry in raw_findings:
                if not isinstance(entry, Mapping):
                    continue
                if str(entry.get("severity") or "") != "error":
                    continue
                code = str(entry.get("code") or "").strip()
                verdict = classify_finding(code, entry, bound_literals=bound_literals)
                if verdict.blocking:
                    return empty

    prose_items: list[dict[str, str]] = []
    typed_reasons = False
    receipt = _read_regular_json(Path(run_dir) / "manuscript_audit_repair.json")
    has_valid_editorial_receipt = False
    if receipt and receipt.get("status") == EDITORIAL_DRAFT_RECEIPT_STATUS:
        block = receipt.get("delivered_with_open_items")
        if isinstance(block, Mapping) and block.get("delivered") is True:
            declared_sha = str(block.get("delivered_bound_sha256") or "").strip().lower()
            actual_sha = hashlib.sha256(manuscript_text.encode("utf-8")).hexdigest()
            if re.fullmatch(r"[0-9a-f]{64}", declared_sha) and declared_sha == actual_sha:
                validated = _validated_receipt_items(
                    block.get("items"), bound_literals=bound_literals
                )
                if validated:
                    prose_items = validated
                    has_valid_editorial_receipt = True
                    typed_reasons = block.get("reason_codes") == list(dict.fromkeys(item["code"] for item in validated))

    if not evidence_complete and not has_valid_editorial_receipt:
        return empty

    combined = _dedupe_open_items(
        [*(_coerce_open_item(item) for item in prose_items), *figure_layout_items]
    )
    if not combined:
        return empty
    items = [item.as_dict() for item in combined]
    return {
        "manuscript_draft_with_open_items": True,
        "manuscript_open_editorial_items": items,
        "manuscript_open_editorial_item_count": len(items),
        **({"manuscript_editorial_reason_codes": list(dict.fromkeys(item["code"] for item in prose_items))}
           if typed_reasons else {}),
    }


def project_draft_open_editorial_items(
    run_dir: Path | None,
    axes: Mapping[str, Any],
) -> list[dict[str, str]]:
    """Read bounded researcher-to-complete editorial items for UI/readiness projections."""

    if not axes.get("manuscript_draft_with_open_items") or axes.get("manuscript_ready"):
        return []
    raw_items = axes.get("manuscript_open_editorial_items")
    items = _validated_receipt_items(raw_items)
    if items:
        return items
    if run_dir is None:
        return []
    receipt = _read_regular_json(Path(run_dir) / "manuscript_audit_repair.json")
    if not receipt or receipt.get("status") != EDITORIAL_DRAFT_RECEIPT_STATUS:
        return []
    block = receipt.get("delivered_with_open_items")
    if not isinstance(block, Mapping) or block.get("delivered") is not True:
        return []
    return _validated_receipt_items(block.get("items")) or []


__all__ = [
    "EDITORIAL_DRAFT_OUTCOME_STATUS",
    "EDITORIAL_DRAFT_RECEIPT_STATUS",
    "EDITORIAL_DRAFT_SCHEMA_VERSION",
    "EditorialDraftEligibility",
    "OPEN_ITEMS_APPENDIX_HEADING",
    "OpenEditorialItem",
    "append_open_items_appendix",
    "evaluate_editorial_draft_eligibility",
    "forward_action_for_delivery_stop",
    "is_delivered_with_open_items",
    "maybe_deliver_editorial_draft",
    "project_draft_open_editorial_items",
    "readiness_editorial_draft_state",
    "render_open_items_appendix",
    "sync_delivered_editorial_draft_sha256",
]
