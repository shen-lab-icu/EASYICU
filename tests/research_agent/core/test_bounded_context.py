"""Bounded context assembly and Planner segment metrics."""

from __future__ import annotations

import pytest

from easyicu.research_agent.agents.core import PlannerAgent
from easyicu.research_agent.concept_catalog import clinical_definitions
from easyicu.research_agent.resources import (
    BoundedContextAssembler,
    ContextBudgetExceeded,
    ContextSegment,
)
from easyicu.research_agent.schema import CohortDescriptor, ConceptDescriptor, ResearchContext


def test_planner_renders_opt_in_norepi_equiv_definition() -> None:
    try:
        spec = ConceptDescriptor(name="norepi_equiv", dtype="float64")
        group = CohortDescriptor(cohort_name="Synthetic", database="miiv", n_stays=1)
        query = "Use norepi_equiv_definition=norepi_equiv_interval_v1."
        task = ResearchContext(research_question=query, cohort=group, variables=[spec])
        (definition,) = clinical_definitions([spec.name], database="miiv")["items"]
        desc = definition["description"]
        messages = PlannerAgent.request_messages(task, planning_contract_context=desc)
        assert desc in messages[-1].content and "interval-peak" in desc
        assert "norepi_equiv_interval_v1" in desc
        assert "dopamine/150 (mimic-code v3.0.1 uses /100)" in desc
        assert "extra phenylephrine 229630/229632" in desc
    except Exception as error:
        pytest.fail(type(error).__name__, pytrace=False)


def test_optional_context_is_evicted_as_a_whole_never_mid_string() -> None:
    segments = (
        ContextSegment("required", "authority", required=True),
        ContextSegment("optional_low", "LOW-SENTINEL", priority=1, required=False),
        ContextSegment("optional_high", "HIGH-SENTINEL", priority=2, required=False),
    )

    assembled = BoundedContextAssembler.assemble(segments, max_bytes=27)

    assert assembled.content == "authorityHIGH-SENTINEL"
    assert "LOW-SENTINEL" not in assembled.content
    assert assembled.receipt.truncated_strings is False
    assert [item.included for item in assembled.receipt.segments] == [True, False, True]


def test_required_or_authority_context_fails_closed_on_overflow() -> None:
    segment = ContextSegment(
        "typed_authority",
        "x" * 20,
        required=True,
        authority_bound=True,
    )

    with pytest.raises(ContextBudgetExceeded, match="required context exceeds"):
        BoundedContextAssembler.assemble((segment,), max_bytes=19)


def test_authority_bound_segment_cannot_be_optional() -> None:
    with pytest.raises(ValueError, match="authority-bound"):
        ContextSegment(
            "bad_authority",
            "x",
            required=False,
            authority_bound=True,
        )


def test_planner_metrics_expose_exact_base_and_protocol_segments() -> None:
    context = ResearchContext(
        research_question="Describe the ICU cohort.",
        cohort=CohortDescriptor(
            cohort_name="fixture",
            database="miiv",
            n_patients=10,
            n_stays=10,
        ),
        variables=[],
    )

    baseline = PlannerAgent.request_metrics(context)
    with_protocol = PlannerAgent.request_metrics(
        context,
        know_how_context='{"cards":[]}',
    )

    assert set(baseline["segments"]) == {"planner_contract_and_typed_context"}
    assert set(with_protocol["segments"]) == {
        "planner_contract_and_typed_context",
        "reviewed_protocol_resources",
    }
    assert with_protocol["total_bytes"] > baseline["total_bytes"]
    assert with_protocol["truncated_strings"] is False


def test_planner_excludes_oversized_private_notes_from_outbound_context() -> None:
    context = ResearchContext(
        research_question="Describe the ICU cohort.",
        cohort=CohortDescriptor(
            cohort_name="fixture",
            database="miiv",
            n_patients=10,
            n_stays=10,
        ),
        variables=[],
        notes="x" * 90_000,
    )

    metrics = PlannerAgent.request_metrics(context)

    assert metrics["total_bytes"] < 90_000
    assert metrics["truncated_strings"] is False
