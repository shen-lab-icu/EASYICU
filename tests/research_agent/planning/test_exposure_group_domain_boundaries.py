"""Operator-aware domain boundary checks for exposure groupings and population criteria.

A declared closed interval ``[low, high]`` is separated by:
- ``>=`` and ``<`` iff ``low < value <= high`` (the upper bound can be split off);
- ``<=`` and ``>`` iff ``low <= value < high`` (the lower bound can be split off).

Synthetic concepts only (no benchmark names or patient rows).
"""

from __future__ import annotations

import json
from typing import Any

import pyarrow as pa
import pytest

from easyicu.research_agent.contracts.exposure_group_rules import (
    evaluate_grouping,
    read_grouping_rules,
)
from easyicu.research_agent.planning.exposure_group_compile import (
    compile_exposure_groupings,
)
from easyicu.research_agent.planning.exposure_group_spec import (
    read_stated_exposure_groupings,
)
from easyicu.research_agent.planning.population_compile import compile_population
from easyicu.research_agent.planning.population_spec import PopulationSpec
from easyicu.research_agent.schema import (
    CohortDescriptor,
    ConceptDescriptor,
    ResearchContext,
    UserPreferences,
    VariableRole,
)

_WINDOW = {"start_hours": 0, "end_hours": 24}


def _context(*variables: ConceptDescriptor) -> ResearchContext:
    constraints = json.dumps(
        {
            "materialization_window": {
                "role": "outer_observation_window",
                "anchor": "ICU admission",
                "hours": 24.0,
            }
        }
    )
    base_vars = [
        ConceptDescriptor(name="stay_id", role=VariableRole.ID, dtype="int64"),
        ConceptDescriptor(
            name="event_flag",
            role=VariableRole.OUTCOME,
            dtype="int64",
            observed_domain={"n_unique": 2, "is_binary": True, "levels": [0, 1]},
        ),
        *variables,
    ]
    return ResearchContext(
        research_question="Compare event_flag across synthetic score bands.",
        cohort=CohortDescriptor(
            cohort_name="synthetic_boundary_cohort",
            database="miiv",
            n_stays=120,
            id_columns=["stay_id"],
            outcome_columns=["event_flag"],
        ),
        variables=base_vars,
        target_outcome="event_flag",
        user_preferences=UserPreferences(data_constraints=constraints),
    )


def _grade_descriptor(
    *,
    name: str = "severity_grade_max",
    concept: str = "severity_grade",
    valid_range: list[float] | None = None,
    is_ordinal: bool = True,
    ordinal_levels: list[int] | None = None,
) -> ConceptDescriptor:
    return ConceptDescriptor(
        name=name,
        role=VariableRole.ORDINAL_SCORE if is_ordinal else VariableRole.LAB,
        dtype="int64" if is_ordinal else "float64",
        source_concept=concept,
        unit_normalization="window_numeric_max",
        analysis_window="icu_admission[0,24]h",
        valid_range=valid_range,
        is_ordinal=is_ordinal,
        ordinal_levels=ordinal_levels,
    )


def _assay_descriptor(
    *, low: float = 10.0, high: float = 50.0
) -> ConceptDescriptor:
    return ConceptDescriptor(
        name="synthetic_assay",
        role=VariableRole.LAB,
        dtype="float64",
        unit="units",
        source_concept="synthetic_assay",
        unit_normalization="stay_level_unique_value",
        valid_range=[low, high],
    )


def _compile_one(
    context: ResearchContext,
    *,
    concept: str,
    window: dict[str, Any] | None,
    groups: list[dict[str, Any]],
    scale: str = "ordinal",
):
    stated = read_stated_exposure_groupings(
        {
            "groupings": [
                {
                    "id": "x1",
                    "concept": concept,
                    "window": window,
                    "scale": scale,
                    "groups": groups,
                    "unmeasured": {"handling": "exclude"},
                    "quote": "synthetic grouping bands",
                    "source": "question",
                }
            ]
        }
    )
    (compiled,) = compile_exposure_groupings(stated, context).groupings
    return compiled


def test_upper_bound_inclusive_three_band_ordinal_grouping_applies_and_evaluates() -> None:
    """Reproduces the [0, 3] ordinal max<1 / max>=3 / otherwise grouping defect."""
    descriptor = _grade_descriptor(
        valid_range=[0.0, 3.0],
        is_ordinal=True,
        ordinal_levels=[0, 1, 2, 3],
    )
    compiled = _compile_one(
        _context(descriptor),
        concept="severity_grade",
        window=_WINDOW,
        groups=[
            {
                "id": "g1",
                "label": "grade 0",
                "rule": {"summary": "max", "op": "<", "value": 1},
            },
            {
                "id": "g3",
                "label": "grade 3",
                "rule": {"summary": "max", "op": ">=", "value": 3},
            },
            {"id": "g2", "label": "grades 1-2", "rule": "otherwise"},
        ],
    )

    assert compiled.disposition == "applied"
    assert compiled.reason is None
    assert compiled.variable == "severity_grade_group_x1"

    rules = read_grouping_rules(compiled.derivation())
    table = pa.table({"severity_grade_max": [0, 1, 2, 3, None]})
    levels = evaluate_grouping(rules, table).to_pylist()
    assert levels == [1, 2, 2, 3, None]


@pytest.mark.parametrize(
    ("op", "value", "expected_applied", "expected_codes"),
    [
        # Upper-bound boundary on [0, 3]: >=3 and <3 separate {3} from {0,1,2}.
        (">=", 3.0, True, [1, 1, 1, 2]),
        ("<", 3.0, True, [1, 1, 1, 2]),
        (">", 3.0, False, None),
        ("<=", 3.0, False, None),
        (">=", 4.0, False, None),
        ("<", 4.0, False, None),
        # Mirrored lower-bound boundary on [0, 3]: <=0 and >0 separate {0} from {1,2,3}.
        ("<=", 0.0, True, [1, 2, 2, 2]),
        (">", 0.0, True, [1, 2, 2, 2]),
        ("<", 0.0, False, None),
        (">=", 0.0, False, None),
        ("<=", -1.0, False, None),
        (">", -1.0, False, None),
    ],
    ids=[
        "ge-high-applies",
        "lt-high-applies",
        "gt-high-rejected",
        "le-high-rejected",
        "ge-above-high-rejected",
        "lt-above-high-rejected",
        "le-low-applies",
        "gt-low-applies",
        "lt-low-rejected",
        "ge-low-rejected",
        "le-below-low-rejected",
        "gt-below-low-rejected",
    ],
)
def test_operator_boundary_semantics_on_declared_range(
    op: str,
    value: float,
    expected_applied: bool,
    expected_codes: list[int] | None,
) -> None:
    from easyicu.research_agent.planning.cohort_predicate_domain import (
        threshold_separates_range,
    )

    assert threshold_separates_range(op, value, 0.0, 3.0) is expected_applied

    descriptor = _grade_descriptor(
        valid_range=[0.0, 3.0],
        is_ordinal=True,
        ordinal_levels=[0, 1, 2, 3],
    )
    compiled = _compile_one(
        _context(descriptor),
        concept="severity_grade",
        window=_WINDOW,
        groups=[
            {
                "id": "g1",
                "label": "target band",
                "rule": {"summary": "max", "op": op, "value": value},
            },
            {"id": "g2", "label": "other band", "rule": "otherwise"},
        ],
    )

    if expected_applied:
        assert compiled.disposition == "applied"
        assert compiled.reason is None
        rules = read_grouping_rules(compiled.derivation())
        observed = evaluate_grouping(
            rules, pa.table({"severity_grade_max": [0, 1, 2, 3]})
        ).to_pylist()
        assert observed == expected_codes
    else:
        assert compiled.disposition == "not_applied"
        assert compiled.reason == "exposure_group_threshold_outside_domain"


def test_continuous_valid_range_and_ordinal_without_valid_range_follow_same_owner() -> None:
    from easyicu.research_agent.planning.cohort_predicate_domain import (
        threshold_separates_range,
    )

    # Degenerate ranges never separate.
    for op in ("<", "<=", ">", ">="):
        assert not threshold_separates_range(op, 5.0, 5.0, 5.0)
        assert not threshold_separates_range(op, 5.0, 10.0, 5.0)

    # Continuous column declared [10, 50]: boundary operators match inclusive/exclusive split.
    assay_ctx = _context(_assay_descriptor(low=10.0, high=50.0))
    for op, threshold, ok in (
        (">=", 50.0, True),
        ("<", 50.0, True),
        (">", 50.0, False),
        ("<=", 50.0, False),
        ("<=", 10.0, True),
        (">", 10.0, True),
        ("<", 10.0, False),
        (">=", 10.0, False),
    ):
        compiled = _compile_one(
            assay_ctx,
            concept="synthetic_assay",
            window=None,
            groups=[
                {
                    "id": "g1",
                    "label": "band a",
                    "rule": {"summary": "value", "op": op, "value": threshold},
                },
                {"id": "g2", "label": "band b", "rule": "otherwise"},
            ],
        )
        assert compiled.applied is ok, (op, threshold)
        if not ok:
            assert compiled.reason == "exposure_group_threshold_outside_domain"

    # Ordinal column declaring ordinal_levels without valid_range rejects trivial rules too.
    ordinal_only = _grade_descriptor(
        valid_range=None,
        is_ordinal=True,
        ordinal_levels=[0, 1, 2, 3],
    )
    ordinal_ctx = _context(ordinal_only)
    for op, threshold, ok in (
        (">=", 3.0, True),
        ("<=", 0.0, True),
        (">=", 0.0, False),
        ("<=", 3.0, False),
        (">", 3.0, False),
        ("<", 0.0, False),
    ):
        compiled = _compile_one(
            ordinal_ctx,
            concept="severity_grade",
            window=_WINDOW,
            groups=[
                {
                    "id": "g1",
                    "label": "band a",
                    "rule": {"summary": "max", "op": op, "value": threshold},
                },
                {"id": "g2", "label": "band b", "rule": "otherwise"},
            ],
        )
        assert compiled.applied is ok, (op, threshold)
        if not ok:
            assert compiled.reason == "exposure_group_threshold_outside_domain"


def test_population_criterion_twin_agrees_with_exposure_grouping_boundaries() -> None:
    """Population compilation and exposure grouping agree on all boundary splits."""
    from easyicu.research_agent.planning.cohort_predicate_domain import (
        threshold_separates_range,
    )

    descriptor = _grade_descriptor(
        valid_range=[0.0, 3.0],
        is_ordinal=True,
        ordinal_levels=None,
    )
    ctx = _context(descriptor)

    def _compile_pop(role: str, op: str, value: float):
        spec = PopulationSpec.model_validate(
            {
                "criteria": [
                    {
                        "id": "c1",
                        "kind": "measurement",
                        "role": role,
                        "concept": "severity_grade",
                        "summary": "max",
                        "window": _WINDOW,
                        "op": op,
                        "value": value,
                        "quote": "synthetic severity criterion",
                        "source": "question",
                    }
                ]
            }
        )
        return compile_population(spec, ctx).criteria[0]

    # Separating boundary thresholds apply cleanly on both inclusion and exclusion.
    for op, value in ((">=", 3.0), ("<", 3.0), ("<=", 0.0), (">", 0.0)):
        assert threshold_separates_range(op, value, 0.0, 3.0)
        for role in ("include", "exclude"):
            result = _compile_pop(role, op, value)
            assert result.disposition == "applied_by_plan", (role, op, value)
            assert result.reason is None

    # Inclusion thresholds that match no declared value empty the cohort -> not_applied.
    for op, value in ((">", 3.0), (">=", 4.0), ("<", 0.0), ("<=", -1.0)):
        assert not threshold_separates_range(op, value, 0.0, 3.0)
        result = _compile_pop("include", op, value)
        assert result.disposition == "not_applied", (op, value)
        assert result.reason == "population_threshold_outside_domain"

    # Exclusion thresholds that match every declared value empty the cohort -> not_applied.
    for op, value in ((">=", 0.0), ("<=", 3.0)):
        assert not threshold_separates_range(op, value, 0.0, 3.0)
        result = _compile_pop("exclude", op, value)
        assert result.disposition == "not_applied", (op, value)
        assert result.reason == "population_threshold_outside_domain"
