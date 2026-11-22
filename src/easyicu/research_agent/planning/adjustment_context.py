"""Context readers shared by the adjustment-set owner and the host confounder menu.

Leaf module: it reads a ``ResearchContext`` and holds the menu's exclusion-clause text
helpers, so ``adjustment_authority`` and ``confounder_menu`` depend on it and never on each other.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Literal, Mapping, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from ..contracts.exposure_group_rules import EXPOSURE_GROUP_TRANSFORMS, read_grouping_rules
from ..research_context.materialization_window import bound_feature_window_end_hours

ConfounderExclusionReason = Literal[
    "collinear_with_included_confounder",
    "clinical_mediator_or_post_exposure_risk",
    "excessive_missingness_or_measurement_bias",
    "irrelevant_to_exposure_outcome_pathway",
    "redundant_severity_or_comorbidity_measure",
]
CONFOUNDER_EXCLUSION_REASONS: tuple[ConfounderExclusionReason, ...] = (
    "collinear_with_included_confounder",
    "clinical_mediator_or_post_exposure_risk",
    "excessive_missingness_or_measurement_bias",
    "irrelevant_to_exposure_outcome_pathway",
    "redundant_severity_or_comorbidity_measure",
)


StatedVariableField = Literal["stated_adjustments", "stated_subgroups"]


class StatedVariable(BaseModel):
    """A model-read variable and quote whose identity the host checked.

    The containing field states its role. Availability never proves baseline
    timing; unresolved means no source concept was matched to the words.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    variable: str = Field(min_length=1, max_length=160)
    words: str = Field(min_length=1, max_length=240)
    concept: str | None = Field(default=None, min_length=1, max_length=128)
    source_status: Literal["available", "unavailable", "unbound", "unresolved"]


def normalize_stated_variables(value: Any) -> list[dict[str, Any]]:
    """Validate receipts without inferring a scientific role from keywords."""

    items = TypeAdapter(list[StatedVariable]).validate_python([] if value is None else value)
    if len(items) > 16 or len({(item.variable, item.words) for item in items}) != len(items):
        raise ValueError("stated variables must be distinct and contain at most 16 entries")
    return [item.model_dump(mode="json") for item in items]


def context_stated_variables(context: Any, field: StatedVariableField) -> tuple[StatedVariable, ...]:
    """Read a required subset from the existing data-constraints channel."""

    raw = getattr(getattr(context, "user_preferences", None), "data_constraints", None)
    try:
        constraints = json.loads(raw) if raw else {}
    except (TypeError, ValueError):
        return ()  # Legacy free-form constraints carry no structured requirements.
    if not isinstance(constraints, Mapping):
        return ()
    return tuple(StatedVariable.model_validate(item) for item in
                 normalize_stated_variables(constraints.get(field)))


def primary_landmark_hours(context: Any) -> Optional[float]:
    """Return the typed landmark (hours after ICU admission) or ``None``.

    The landmark is a study-context fact: an explicit ``landmark_hours``
    preference or the prespecified landmark timing sensitivity.  Prose is not
    authority, so no text is parsed here.
    """

    preferences = getattr(context, "user_preferences", None)
    if preferences is None:
        return None
    declared = getattr(preferences, "landmark_hours", None)
    if declared is not None:
        return float(declared)
    for spec in getattr(preferences, "sensitivity_specs", ()) or ():
        if (
            str(getattr(spec, "axis", "") or "") == "timing"
            and str(getattr(spec, "strategy", "") or "") == "landmark"
            and getattr(spec, "landmark_hours", None) is not None
        ):
            return float(spec.landmark_hours)
    return None


def host_outer_feature_window_end_hours(context: Any) -> Optional[float]:
    """Return the end (hours after ICU admission) of the feature window that binds the run.

    The cohort carries no measurement outside it.  The materialization owner
    answers: the host's materialization record, else the windows the run's
    caller declared.  A window the context builder synthesized -- its default
    roster, or one inferred from the question's wording -- binds nothing, so
    the answer is then ``None``.
    """

    return bound_feature_window_end_hours(context)


def exposure_adjustment_columns(context: Any) -> frozenset[str]:
    """The exposure and the input columns of its declared grouping are not adjustments."""
    exposure = str(context.primary_exposure or "")
    variable = context.variable(exposure)
    columns = {exposure}
    if variable is not None and variable.unit_normalization in EXPOSURE_GROUP_TRANSFORMS:
        concepts = set(variable.derived_from_concepts)
        columns.update(v.name for v in context.variables if v.name in concepts or v.source_concept in concepts)
        for group in (context.cohort.provenance or {}).get("exposure_groups", ()):
            if group.get("variable") == exposure and group.get("parameters"):
                columns.update(read_grouping_rules(group["parameters"]).read_columns)
    return frozenset(columns)


def concept_relatives(context: Any) -> Callable[[str], frozenset[str]]:
    """The run's columns the concept dictionary relates to a column.

    A column's identity is its name, its source concept and the concepts it
    derives from; two columns are related when their identities meet.
    """

    identities = {
        str(variable.name): frozenset(
            str(value)
            for value in (
                variable.name,
                getattr(variable, "source_concept", None),
                *(getattr(variable, "derived_from_concepts", None) or ()),
            )
            if str(value or "").strip()
        )
        for variable in context.variables
    }

    def relatives(column: str) -> frozenset[str]:
        own = identities.get(column, frozenset({column}))
        return frozenset(
            {column, *(name for name, ids in identities.items() if ids & own)}
        )

    return relatives


FAMILY_MINIMAL_ADJUSTMENT_RULE = "family_minimal_adjustment/1"


def stated_subgroup_columns(context: Any) -> frozenset[str]:
    """Resolve stated modifiers to analysis columns through concept lineage."""
    relatives = concept_relatives(context)
    return frozenset(
        name
        for item in context_stated_variables(context, "stated_subgroups")
        if item.concept
        for name in relatives(item.concept)
    )


CONFOUNDER_MENU_EXCLUSIONS_PREFIX = "Confounder menu typed exclusions:"


_EXCLUSION_TOKEN_RE = re.compile(r"([a-zA-Z0-9_.-]+)=([a-z0-9_]+)")


def format_menu_exclusions_clause(
    exclusions: Sequence[Any],
) -> str:
    """Format validated typed Planner menu exclusions for plan rationale."""

    tokens: list[str] = []
    for item in exclusions:
        name = str(getattr(item, "name", None) or (item.get("name") if isinstance(item, Mapping) else "") or "").strip()
        code = str(
            getattr(item, "exclusion_reason_code", None)
            or (item.get("exclusion_reason_code") if isinstance(item, Mapping) else "")
            or ""
        ).strip()
        if name and code in CONFOUNDER_EXCLUSION_REASONS:
            tokens.append(f"{name}={code}")
    if not tokens:
        return ""
    return f"{CONFOUNDER_MENU_EXCLUSIONS_PREFIX} " + ", ".join(tokens) + "."


def parse_recorded_menu_exclusions(rationale: Optional[str]) -> dict[str, str]:
    """Parse validated host-recorded menu exclusions from a compiled plan rationale."""

    text = str(rationale or "")
    index = text.find(CONFOUNDER_MENU_EXCLUSIONS_PREFIX)
    if index < 0:
        return {}
    tail = text[index + len(CONFOUNDER_MENU_EXCLUSIONS_PREFIX) :].strip()
    segment = tail.split(".", 1)[0]
    parsed: dict[str, str] = {}
    for name, code in _EXCLUSION_TOKEN_RE.findall(segment):
        if code in CONFOUNDER_EXCLUSION_REASONS:
            parsed[name] = code
    return parsed
