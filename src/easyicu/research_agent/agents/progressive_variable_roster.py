"""Executable and complete-case variable selection for progressive planning."""

from __future__ import annotations

from typing import Sequence

from ..cohort.schema import materialized_input_column_authority
from ..schema import ResearchContext


def _complete_case_variable_roster(
    context: ResearchContext,
    variable_names: Sequence[str],
) -> tuple[str, ...]:
    """Return analysis fields eligible to determine complete-case membership."""

    executable_variables = _executable_analysis_variable_roster(
        context,
        variable_names,
    )
    return tuple(
        name
        for name in executable_variables
        if (
            (descriptor := context.variable(name)) is None
            or descriptor.observation_semantics is None
            or descriptor.observation_semantics.kind != "conditional_event_time"
        )
    )


def _executable_analysis_variable_roster(
    context: ResearchContext,
    variable_names: Sequence[str],
) -> tuple[str, ...]:
    """Exclude host navigation coordinates from statistical field rosters."""

    column_authority = materialized_input_column_authority(context)
    executable_columns = set(column_authority.executable_columns)
    return tuple(
        name
        for name in variable_names
        if (not column_authority.sealed_columns or name in executable_columns)
    )
