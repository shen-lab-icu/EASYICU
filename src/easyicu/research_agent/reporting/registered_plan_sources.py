"""Registered plan and research-context sources read from verified run evidence (leaf)."""

from __future__ import annotations

import hashlib
import json
import re

from ..authority.evidence_store import EvidenceEnforcementError
from ..authority.plan_scope import verified_plan_evidence_rank
from ..authority.runtime_artifacts import verified_run_evidence_path
from ..planning.cohort_contract import cohort_concept_id_scope, sealed_cohort_concept_ids
from ..research_context.typed import parse_research_context_json
from ..schema import AnalysisPlan


def _registered_plan(evidence, records, *, include_approved=True, with_model=False):
    candidates = []
    for record in records:
        approved = re.fullmatch(r"approved_executable_plan_revision_(\d+)", record.evidence_id)
        rank = verified_plan_evidence_rank(record.model_dump(mode="json"))
        if approved:
            if not include_approved or (
                record.producer, record.generation_mode
            ) != ("plan_lifecycle_authority", "human_confirmed"):
                continue
            key = (1, int(approved[1]))
        elif rank is not None and record.kind == "log":
            key = (0, rank)
        else:
            continue
        candidates.append((key, record))
    if not candidates:
        return None
    latest = max(key for key, _ in candidates)
    selected = [record for key, record in candidates if key == latest]
    if len(selected) != 1:
        raise EvidenceEnforcementError("Study definition plan authority is ambiguous.")
    record = selected[0]
    path = verified_run_evidence_path(evidence.root, record)
    if path is None:
        raise EvidenceEnforcementError("Study definition plan authority failed digest verification.")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != record.sha256:
        raise EvidenceEnforcementError("Study definition plan authority changed while being read.")
    payload = json.loads(raw)
    prefix = ""
    approval = None
    if latest[0]:
        from ..authority.plan_lifecycle import ApprovedExecutablePlan

        approval = ApprovedExecutablePlan.model_validate(payload)
        payload = approval.plan_payload
        prefix = "plan_payload."
    source = (record, payload, prefix)
    if not with_model:
        return source
    if approval is not None:
        return source, approval.analysis_plan()
    _, context = _registered_context(evidence, records)
    concept_ids = sealed_cohort_concept_ids(context) if context is not None else ()
    with cohort_concept_id_scope(concept_ids):
        return source, AnalysisPlan.model_validate(payload)


def _registered_context(evidence, records):
    record = next((row for row in records if row.evidence_id == "research_context"), None)
    if record is None:
        return None, None
    if (record.kind, record.producer, record.generation_mode,
        record.produced_by_step) != ("log", "pipeline", "system", None):
        return record, None
    path = verified_run_evidence_path(evidence.root, record)
    if path is None:
        return record, None
    try:
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() == record.sha256:
            return record, parse_research_context_json(payload)
    except (OSError, ValueError):
        pass
    return record, None
