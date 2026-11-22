"""Reader labels for the registered representative of a positive-only event."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from ..schema import AnalysisStep, ConceptDescriptor


def is_positive_only_event_representative(variable: ConceptDescriptor | None) -> bool:
    if variable is None:
        return False
    semantics = variable.observation_semantics
    return (
        semantics is not None
        and semantics.kind == "positive_only_event"
        and semantics.representative_column == variable.name
    )


@dataclass(frozen=True)
class RegisteredEventGroupLabels:
    description: str
    term: str

    @classmethod
    def from_variable(cls, variable: ConceptDescriptor) -> RegisteredEventGroupLabels | None:
        if not is_positive_only_event_representative(variable):
            return None
        description = (variable.description or "").strip()
        clinical = variable.clinical_definition
        term = (clinical.definition if clinical else "").strip()
        return cls(description=description, term=term) if description and term else None

    @property
    def levels(self) -> dict[str, str]:
        return {"0": f"No recorded {self.term} event", "1": f"Recorded {self.term} event"}


def event_grouping_columns(steps: Sequence[AnalysisStep]) -> set[str]:
    """Columns used to group planned baseline and exposure distribution tables."""
    groups = set()
    for step in steps:
        if step.table_one_spec is not None:
            groups.add(step.table_one_spec.group_by)
        if step.exposure_outcome_distribution_spec is not None:
            groups.add(step.exposure_outcome_distribution_spec.exposure)
    return groups


def display_level_code(level: str) -> str:
    """Read a boolean or integral display-level spelling as its code."""
    token = str(level or "").strip().casefold()
    if token in {"false", "true"}:
        return "1" if token == "true" else "0"
    try:
        number = Decimal(level)
        if number.is_finite() and number == number.to_integral_value():
            return str(int(number))
    except InvalidOperation:
        pass
    return level
