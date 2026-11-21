"""The analysis family a study's approved plan used, kept so the same question is planned the same way.

Owner of one rule beside ``study_family_design``: when a question's own words
read no analysis family and the study states no design, the planner's keyword
routing picks one, and the same question can be routed differently on the next
run.  Once the researcher approves a plan, the host remembers that plan's
family (``study_family_pin``).  The next launch for the same question and the
same study, with still no stated design, plans on it by recording it as the
study's design before the plan is made, over that run's own reading of the
question's words.

What this does not do:

* It records only after a plan was approved, never from a proposed plan.
* It is not part of the scientific configuration: the pin is written after the
  approval, so the approved run's digest is unchanged, and the pin becomes the
  study's ``analysis_design`` only at the next launch, before its plan exists.
* It never overrides a family the researcher states.  A study with a design
  keeps it; a family the researcher settled in the conversation comes first
  (the question's own words do not: they are what flips); a changed question ends the pin
  (the question's digest no longer matches); and a researcher who edits the
  design's family states another one, which then stands.
* Only the families whose design is the family itself are pinned.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

from easyicu.webserver.study_question_wording import question_sha256

__all__ = [
    "STUDY_FAMILY_PIN_FIELD",
    "family_pin_record",
    "normalize_study_family_pin",
    "pinned_family",
    "record_approved_plan_family",
]

STUDY_FAMILY_PIN_FIELD = "study_family_pin"
APPROVED_PLAN = "approved_plan"
_PINNED_FAMILIES = frozenset(
    {"association_study", "descriptive_epidemiology", "prediction_model", "dynamic_prediction"}
)
_KEYS = frozenset({"family", "question_sha256", "run_id", "source"})
_MAX_RUN_ID = 160


def family_pin_record(*, family: Any, question: Any, run_id: Any) -> Optional[Dict[str, str]]:
    """The stored pin, or ``None`` when the family is not pinned or no question is stated."""

    clean = str(family or "").strip()
    run = str(run_id or "").strip()[:_MAX_RUN_ID]
    if clean not in _PINNED_FAMILIES or not " ".join(str(question or "").split()) or not run:
        return None
    return {
        "family": clean,
        "question_sha256": question_sha256(str(question)),
        "run_id": run,
        "source": APPROVED_PLAN,
    }


def normalize_study_family_pin(value: Any) -> Optional[Dict[str, str]]:
    """The stored shape of a pin; ``None`` clears it.  Raises ``ValueError`` for any other."""

    if value is None or value == {}:
        return None
    if not isinstance(value, Mapping) or set(value) != _KEYS:
        raise ValueError("a family pin states its family, question digest, run and source")
    family, digest, run_id = value["family"], value["question_sha256"], value["run_id"]
    if family not in _PINNED_FAMILIES or value["source"] != APPROVED_PLAN:
        raise ValueError("a family pin is a pinned family from an approved plan")
    if not (
        isinstance(digest, str)
        and len(digest) == 64
        and all(char in "0123456789abcdef" for char in digest)
    ):
        raise ValueError("a family pin's question digest is a sha256")
    if not isinstance(run_id, str) or not run_id.strip() or len(run_id) > _MAX_RUN_ID:
        raise ValueError("a family pin names the approved run")
    return {"family": family, "question_sha256": digest, "run_id": run_id, "source": APPROVED_PLAN}


def pinned_family(study: Mapping[str, Any], question: Any) -> Optional[str]:
    """The family the study's approved plan used for this exact question, or ``None``."""

    try:
        pin = normalize_study_family_pin(study.get(STUDY_FAMILY_PIN_FIELD))
    except ValueError:
        return None
    if pin is None or pin["question_sha256"] != question_sha256(str(question)):
        return None
    return pin["family"]


def record_approved_plan_family(
    study: Mapping[str, Any], *, plan: Mapping[str, Any], run_id: Any
) -> bool:
    """Pin the family of the plan just approved.  Best effort: never stops an approval.

    Skipped when the study states a design family (its own statement stands),
    when the plan's family is not a pinned one, and when the pin already holds.
    Returns whether a pin was written.
    """

    from easyicu.research_agent.planning.analysis_types import canonical_analysis_family
    from easyicu.webserver import study_contexts

    try:
        study_id = str(study.get("id") or "")
        current = study_contexts.get_context(study_id) if study_id else None
        if current is None:
            return False
        design = current.get("analysis_design")
        if isinstance(design, Mapping) and str(design.get("analysis_family") or "").strip():
            return False
        raw = str(plan.get("analysis_type") or "").strip()
        family = canonical_analysis_family(raw) if raw else ""
        pin = family_pin_record(family=family, question=current.get("question"), run_id=run_id)
        if pin is None or current.get(STUDY_FAMILY_PIN_FIELD) == pin:
            return False
        study_contexts.upsert_context(
            {"id": study_id, STUDY_FAMILY_PIN_FIELD: pin},
            expected_revision=int(current.get("revision") or 0),
            require_revision=True,
            lifecycle_write=False,
            _server_study_family_reading_write=True,
        )
    except Exception:  # noqa: BLE001 - a pin must never stop an approval
        return False
    return True
