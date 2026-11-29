"""Runtime availability signals emitted by concept loading.

These records explain why a concept did or did not produce usable rows for a
specific database.  They deliberately separate structural availability from
true data missingness so downstream agents do not turn unmapped concepts or
missing source tables into misleading "100% missing" claims.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from threading import Lock
from typing import Literal, Optional


ConceptAvailabilityReason = Literal[
    "mapped_present",
    "data_missing",
    "source_unavailable",
    "unmapped",
]
ConceptAvailabilityStatus = Literal["full", "degraded", "blocked"]
ConceptEvaluationStatus = Literal["evaluated", "not_evaluable"]
ConceptEvaluationReason = Literal[
    "no_qualifying_events_observed",
    "required_source_table_missing",
    "required_component_missing",
    "antibiotic_time_index_missing",
    "component_time_index_missing",
    "producer_returned_no_physical_output",
    "no_icd_diagnosis_source",
    "no prior-history diagnosis source",
    "single_principal_diagnosis_only",
    "carevue_view_required",
]


_REASON_TO_STATUS: dict[ConceptAvailabilityReason, ConceptAvailabilityStatus] = {
    "mapped_present": "full",
    "data_missing": "degraded",
    "source_unavailable": "blocked",
    "unmapped": "blocked",
}


@dataclass(frozen=True)
class ConceptAvailabilityRecord:
    """Availability of one concept/database pair from the runtime load path."""

    concept: str
    database: str
    reason: ConceptAvailabilityReason
    status: ConceptAvailabilityStatus = field(init=False)
    n_rows: Optional[int] = None
    sources_defined: tuple[str, ...] = ()
    missing_tables: tuple[str, ...] = ()
    note: Optional[str] = None
    evaluation_status: Optional[ConceptEvaluationStatus] = None
    reason_code: Optional[ConceptEvaluationReason] = None
    prior_window: Optional[Literal["view_admissions_only"]] = None
    prior_window_note: Optional[Literal["prior_window CareVue-era not guaranteed"]] = None
    n_rejected_rows: Optional[int] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", _REASON_TO_STATUS[self.reason])


def table_availability(table: object, concept: str) -> Optional[ConceptAvailabilityRecord]:
    """Read a producer receipt preserved by pandas copies and table wrappers."""
    frame = getattr(table, "data", table)
    payload = getattr(frame, "attrs", {}).get("easyicu_availability")
    if not isinstance(payload, dict) or payload.get("concept") != concept:
        return None
    fields = {key: value for key, value in payload.items() if key != "status"}
    return ConceptAvailabilityRecord(**fields)


def set_table_availability(table: object, record: ConceptAvailabilityRecord) -> None:
    """Keep receipts JSON serializable, including when pandas writes Parquet."""
    frame = getattr(table, "data", table)
    frame.attrs["easyicu_availability"] = asdict(record)


_ABSENCE_LOCK = Lock()


class TypedAbsenceSink:
    """Keep a reason only when every load of that concept agrees on it."""

    def __init__(self) -> None:
        self._observed: dict[str, str | None] = {}

    def observe(self, concepts: Iterable[str], reasons: Mapping[str, str]) -> None:
        with _ABSENCE_LOCK:
            for concept in concepts:
                reason = reasons.get(concept)
                if self._observed.setdefault(concept, reason) != reason:
                    self._observed[concept] = None

    def codes(self) -> dict[str, str]:
        with _ABSENCE_LOCK:
            return {concept: reason for concept, reason in self._observed.items() if reason is not None}


def status_for_availability_reason(
    reason: ConceptAvailabilityReason,
) -> ConceptAvailabilityStatus:
    """Map a fine-grained runtime reason onto the existing RA status terms."""

    return _REASON_TO_STATUS[reason]
