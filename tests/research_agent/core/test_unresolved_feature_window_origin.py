"""An unresolved clinical clock cannot bind an ICU feature window."""

from easyicu.research_agent.research_context.materialization_window import (
    bound_feature_window_end_hours,
)
from easyicu.research_agent.schema import (
    CohortDescriptor,
    ResearchContext,
    TemporalConstraint,
    TimeWindow,
    UserPreferences,
)


def _context(question: str) -> ResearchContext:
    return ResearchContext(
        research_question=question,
        cohort=CohortDescriptor(cohort_name="synthetic", database="synthetic", n_stays=0),
        variables=[],
        time_windows=[TimeWindow(name="declared_features", end_hours=12)],
    )


def test_recorded_unresolved_origin_has_no_bound_feature_window() -> None:
    preferences = UserPreferences(
        data_constraints='{"materialization_window": {"role": "outer_observation_window", '
        '"anchor": "icu_admission", "hours": 12}}',
    )
    constraint = TemporalConstraint(
        raw_text="from one of the unit transfers",
        relation="first_window",
        anchor_event="icu_admission",
        end_hours=6,
        executable_repr="first_window|anchor=icu_admission|hours=6",
    )
    context = _context("Summarize sensor noise against inspection delay.").model_copy(
        update={"user_preferences": preferences, "temporal_constraints": [constraint]},
    )
    assert bound_feature_window_end_hours(context) == 12.0

    unresolved_constraint = constraint.model_copy(update={
        "anchor_event": "unresolved",
        "executable_repr": "first_window|anchor=unresolved|hours=6",
    })
    unresolved = context.model_copy(update={"temporal_constraints": [unresolved_constraint]})
    assert bound_feature_window_end_hours(unresolved) is None


def test_legacy_unresolved_origin_has_no_bound_feature_window() -> None:
    question = "Summarize sensor noise in the first 6 hours after "
    resolved = _context(question + "ICU admission.")
    assert bound_feature_window_end_hours(resolved) == 12.0

    unresolved = _context(question + "transfer to ICU or intermediate care.")
    assert bound_feature_window_end_hours(unresolved) is None
