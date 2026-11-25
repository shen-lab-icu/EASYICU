"""Reader labels for the registered representative of a positive-only event."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, Sequence

from easyicu.concept.catalog import registered_concept_short_label

if TYPE_CHECKING:
    from ..schema import AnalysisStep, ConceptDescriptor


def is_positive_only_event_representative(variable: ConceptDescriptor | None) -> bool:
    if variable is None:
        return False
    semantics = getattr(variable, "observation_semantics", None)
    return (
        semantics is not None
        and semantics.kind == "positive_only_event"
        and getattr(semantics, "representative_column", None) == variable.name
    )


@dataclass(frozen=True)
class RegisteredEventGroupLabels:
    description: str
    term: str
    concept: str | None = None
    definition_description: str = ""
    definition_term: str = ""

    @classmethod
    def from_variable(cls, variable: ConceptDescriptor) -> RegisteredEventGroupLabels | None:
        if not is_positive_only_event_representative(variable):
            return None
        concept = variable.source_concept
        short = registered_concept_short_label(concept, source_bound=True) if concept else None
        clinical = variable.clinical_definition
        # The registered clinical term can be more specific than a catalog
        # heading. Keep it when it is already a compact event name.
        definition_term = (clinical.definition if clinical else "").strip()
        definition_description = (variable.description or "").strip()
        term = definition_term
        if short and (not term or len(term.split()) > 5 or "_" in term):
            term = short
        description = short or definition_description
        if not description or not term:
            return None
        return cls(description, term, concept, definition_description, definition_term)

    @property
    def levels(self) -> dict[str, str]:
        return self.levels_for("en")

    def levels_for(self, language: str) -> dict[str, str]:
        if language == "zh" and self.concept:
            term = registered_concept_short_label(self.concept, language=language, source_bound=True)
            if term:
                return {"0": f"未记录{term}事件", "1": f"记录到{term}事件"}
        return self._recorded_levels(self.term)

    @property
    def definition_levels(self) -> dict[str, str]:
        """Names in earlier approved plans generated from the exact definition."""
        return self._recorded_levels(self.definition_term) if self.definition_term else {}

    @staticmethod
    def _recorded_levels(term: str) -> dict[str, str]:
        return {"0": f"No recorded {term} event", "1": f"Recorded {term} event"}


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
