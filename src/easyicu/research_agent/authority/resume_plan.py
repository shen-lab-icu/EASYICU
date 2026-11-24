"""Digest-verified analysis-plan selection for step-level resume."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ..canonical_json import canonical_sha256
from ..cohort.schema import (
    COHORT_LOCK_FILENAME,
    _load_locked_cohort_definition,
    registered_run_cohort_concept_ids,
)
from ..planning.cohort_contract import (
    cohort_concept_id_scope,
    cohort_definition_concept_ids,
    cohort_definition_sha,
    ensure_cohort_definition,
    sealed_cohort_concept_ids,
)
from ..schema import AnalysisPlan, ResearchContext
from .evidence_snapshot import load_current_evidence_snapshot
from .evidence_store import EvidenceStore
from .plan_input_closure import (
    close_measurement_companion_inputs,
    register_measurement_companion_input_closure,
)
from .plan_scope import (
    _serializable_plan_scientific_scope_signature,
    completed_step_record_matches_plan,
    verified_plan_evidence_rank,
)
from .runtime_artifacts import (
    current_successful_step_records,
    verified_run_evidence_path,
)

__all__ = [
    "read_verified_run_evidence",
    "load_compatible_resume_plan",
    "resume_plan_candidate_paths",
    "review_bound_plan_sha256",
]


def read_verified_run_evidence(
    run_dir: str | Path, record: Any,
) -> tuple[Path, bytes] | None:
    """Return a verified evidence path with the exact bytes the caller parses.

    ``verified_run_evidence_path`` (sealed owner) checks location and digest;
    the bytes read here are hashed again so a file replaced between that check
    and this read is refused instead of parsed.  ``None`` is fail-closed.
    """

    path = verified_run_evidence_path(run_dir, record)
    if path is None:
        return None
    expected = record.get("sha256") if isinstance(record, Mapping) else getattr(record, "sha256", None)
    try:
        content = path.read_bytes()
    except OSError:
        return None
    if hashlib.sha256(content).hexdigest() != str(expected or "").strip().lower():
        return None
    return path, content


def resume_plan_candidate_paths(
    *,
    run_dir: Path,
    resume_state: Optional[Dict[str, Any]],
) -> List[Path]:
    """Return digest-verified immutable plan evidence, newest first."""

    del resume_state  # Evidence authority supersedes a mutable manifest path.
    return [
        path for path, _ in _ranked_plan_candidates(run_dir, load_current_evidence_snapshot(run_dir).records)
    ]


def _ranked_plan_candidates(run_dir: Path, records: Sequence[Any]) -> list[tuple[Path, bytes]]:
    ranked: list[tuple[int, int, dict[str, Any]]] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            continue
        revision = verified_plan_evidence_rank(record)
        if revision is None:
            continue
        ranked.append((revision, index, record))

    unique: list[tuple[Path, bytes]] = []
    seen: set[Path] = set()
    read: set[tuple[str, str]] = set()
    for _revision, _index, record in sorted(ranked, reverse=True):
        identity = str(record.get("relative_path")), str(record.get("sha256"))
        if identity in read:
            continue
        read.add(identity)
        verified = read_verified_run_evidence(run_dir, record)
        if verified is not None and (candidate := verified[0]) not in seen:
            seen.add(candidate)
            unique.append(verified)
    return unique


def _plan_matches_completed_steps(
    *,
    plan: AnalysisPlan,
    completed_records: Sequence[Dict[str, Any]],
    completed_step_ids: set[str],
    plan_scope_count: int,
    locked_cohort_sha256: Optional[str],
) -> bool:
    # Cohort locking and execution both define ``plan.cohort is None`` as the
    # canonical implicit primary cohort.  Resume must compare that same
    # normalized contract; treating the shorthand as a missing authority makes
    # a digest-verified, already executed plan impossible to resume.  A plan
    # that actually drops or changes a non-default cohort still fails because
    # its normalized digest differs from the immutable lock.
    # The plan was validated when it was read; its own cohort ids stay known
    # while it is normalized.
    with cohort_concept_id_scope(cohort_definition_concept_ids(plan.cohort)):
        normalized_plan = ensure_cohort_definition(plan)
    if locked_cohort_sha256 is not None and (
        cohort_definition_sha(normalized_plan.cohort) != locked_cohort_sha256
    ):
        return False
    step_by_id = {step.step_id: step for step in plan.steps}
    if not plan.steps or not completed_step_ids <= set(step_by_id):
        return False
    expected_plan_scope = _serializable_plan_scientific_scope_signature(plan)
    return all(
        completed_step_record_matches_plan(
            record,
            step=step_by_id[str(record.get("step_id") or "")],
            expected_plan_scope=expected_plan_scope,
            plan_scope_count=plan_scope_count,
            completed_records=completed_records,
        )
        for record in completed_records
    )


def _read_candidate(
    payload: bytes, cohort_concept_ids: Sequence[str] = (),
) -> Optional[AnalysisPlan]:
    try:
        with cohort_concept_id_scope(cohort_concept_ids):
            return AnalysisPlan.model_validate_json(payload)
    except (TypeError, ValueError):
        return None


def _run_cohort_concept_ids(
    run_dir: Path, context: Optional[ResearchContext]
) -> tuple[str, ...]:
    """The roster the stored plans of this run are read with.

    A cohort may filter on a column the run materialized, which validation
    knows only inside the run's concept scope; resume reads the plans after
    that scope closed.  The roster comes from the run's sealed context: the
    caller's, or the one the run registered.
    """

    if context is None:
        return registered_run_cohort_concept_ids(run_dir)
    return sealed_cohort_concept_ids(context)


def review_bound_plan_sha256(run_dir: Path) -> Optional[str]:
    """Return the exact plan digest already reviewed for this run.

    A failed resume attempt can leave a newer immutable migration artifact
    behind before the scientific review gate rejects it.  Ranking that file by
    revision alone would make every later retry select the same unreviewed
    plan.  The registered review is the authority: once present, crash recovery
    may only select a candidate bound by that review.
    """

    return _review_bound_plan_digest(run_dir, load_current_evidence_snapshot(run_dir).records)


def _review_bound_plan_digest(run_dir: Path, records: Sequence[Any]) -> Optional[str]:
    for record in reversed(records):
        if not isinstance(record, dict) or str(record.get("evidence_id") or "") != (
            "scientific_plan_review"
        ):
            continue
        verified = read_verified_run_evidence(run_dir, record)
        if verified is None:
            continue
        try:
            payload = json.loads(verified[1])
        except (OSError, TypeError, ValueError):
            return None
        digest = str(payload.get("plan_sha256") or "").strip().lower()
        return digest if re.fullmatch(r"[0-9a-f]{64}", digest) else None
    return None


def load_compatible_resume_plan(
    *,
    run_dir: Path,
    resume_state: Optional[Dict[str, Any]],
    context: Optional[ResearchContext] = None,
    evidence: Optional[EvidenceStore] = None,
    prompt_pack_version: Optional[str] = None,
) -> tuple[Optional[AnalysisPlan], Optional[Path]]:
    """Select exact plan authority, migrating only deterministic input closure.

    The optional migration is fail-closed: it starts from digest-verified plan
    evidence, applies the canonical structural closure, and persists the result
    only if it then matches every successful sealed step exactly.
    """

    cohort_concept_ids = _run_cohort_concept_ids(run_dir, context)
    locked_cohort_sha256 = None
    if (run_dir / COHORT_LOCK_FILENAME).exists():
        locked_cohort_sha256 = cohort_definition_sha(
            _load_locked_cohort_definition(run_dir)
        )
    completed_records = [
        dict(record)
        for record in current_successful_step_records(
            (resume_state or {}).get("per_step_records") or []
        )
        if record.get("step_id") and record.get("step_id") != "00_probe"
    ]
    completed_step_ids = {str(record.get("step_id")) for record in completed_records}
    records = load_current_evidence_snapshot(run_dir).records
    parsed_candidates = [
        (plan, candidate)
        for candidate, content in _ranked_plan_candidates(run_dir, records)
        if (plan := _read_candidate(content, cohort_concept_ids)) is not None
    ]
    plan_scope_count = len({
        tuple(_serializable_plan_scientific_scope_signature(plan))
        for plan, _ in parsed_candidates
    })
    reviewed_plan_sha256 = _review_bound_plan_digest(run_dir, records)
    if reviewed_plan_sha256 is not None:
        parsed_candidates = [
            (plan, candidate)
            for plan, candidate in parsed_candidates
            if canonical_sha256(plan.model_dump(mode="json")) == reviewed_plan_sha256
        ]
    for plan, candidate in parsed_candidates:
        if _plan_matches_completed_steps(
            plan=plan,
            completed_records=completed_records,
            completed_step_ids=completed_step_ids,
            plan_scope_count=plan_scope_count,
            locked_cohort_sha256=locked_cohort_sha256,
        ):
            return plan, candidate

    if context is None or evidence is None:
        return None, None
    for plan, _candidate in parsed_candidates:
        closed_plan, closure_findings = close_measurement_companion_inputs(
            plan=plan,
            context=context,
        )
        if not closure_findings or not _plan_matches_completed_steps(
            plan=closed_plan,
            completed_records=completed_records,
            completed_step_ids=completed_step_ids,
            plan_scope_count=plan_scope_count,
            locked_cohort_sha256=locked_cohort_sha256,
        ):
            continue
        registered = register_measurement_companion_input_closure(
            run_dir=run_dir,
            evidence=evidence,
            plan=closed_plan,
            prompt_pack_version=prompt_pack_version,
        )
        return closed_plan, registered.evidence_path
    return None, None
