"""Progressive repair transport uses synthetic planning metadata only."""

import json

import pytest

from easyicu.research_agent.agents.progressive_foundation_repair import repair_foundation_display_labels
from easyicu.research_agent.agents.progressive_planner import ProgressivePlannerAgent
from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.research_agent.planning.progressive_artifacts import ProgressivePlannerCheckpointEmitter
from easyicu.research_agent.planning.progressive_contract import (
    ProgressiveFoundationMaterialization,
    ProgressivePlanCompileError,
    ProgressivePlanOutline,
    ProgressiveStepMaterialization,
)
from easyicu.research_agent.planning.progressive_resume import ProgressivePrefixState
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient
from easyicu.research_agent.providers.prompt_budget import (
    PROMPT_TRANSPORT_BUDGETS,
    PromptBudgetClient,
    PromptTransportBudgetError,
    estimate_prompt_tokens,
    prompt_payload_bytes,
)
from easyicu.research_agent.providers.protocol import LLMMessage
from easyicu.research_agent.schema import CohortDescriptor, ConceptDescriptor, ResearchContext
from easyicu.webserver import agent_pipeline_runs
from tests.support.descriptive_plans import descriptive_answer, descriptive_skeleton


class OutlineReceived(Exception):
    """Stop the offline provider after observing a request."""


def _context():
    return ResearchContext(
        research_question="Describe recorded measurements in the example source.",
        cohort=CohortDescriptor(cohort_name="example", database="example", n_stays=0),
        variables=[ConceptDescriptor(name="example_signal", dtype="float64", description="Recorded instrument reading")],
    )


def _budgeted(responses, limit):
    inner = ScriptedMockLLMClient(responses)
    budget = PROMPT_TRANSPORT_BUDGETS["planner_plan_generation"].with_limit_tokens(limit)
    return PromptBudgetClient(inner, budget=budget), inner


def _repair_labels(client, *, surplus=""):
    finding = ProgressivePlanCompileError(
        "progressive_required_reader_display_labels_missing", "Supply a reader-facing label.",
        path="display_labels",
    )
    finding.details.update(required_key="example_signal", previous_output=surplus)
    return repair_foundation_display_labels(
        client, finding=finding, materialization=ProgressiveFoundationMaterialization(
            outline_sha256="a" * 64,
            foundation={"cohort": {"name": "example", "selection_mode": "all_input_rows"}},
        ), context=_context(), analysis_type="descriptive_epidemiology", retained=(),
        prompt_metrics={}, remaining_revisions=1, progress_callback=None, resumed=False,
    )


def test_foundation_repair_omits_the_oversized_echo_and_validates_the_patch():
    label = "Recorded instrument reading"
    client, inner = _budgeted([json.dumps({"display_labels": {"example_signal": label}})], 400)

    repaired = _repair_labels(client, surplus="unused synthetic output " * 2_000)

    assert repaired.foundation.display_labels[0].value == label
    (messages, _) = inner.calls[0]
    assert "progressive_required_reader_display_labels_missing" in messages[0].content
    assert "example_signal" in messages[0].content
    assert "unused synthetic output" not in messages[0].content


def _outline_repair_case(reserve):
    contract = "Retain the sealed measurement window."
    client, capture = _budgeted([OutlineReceived()], None)
    capture.supports_strict_json_schema = True
    kwargs = {"planning_contract_context": contract, "stop_after_outline": True}
    with pytest.raises(OutlineReceived):
        ProgressivePlannerAgent(client).run_attempt(_context(), **kwargs)
    original, first_options = capture.calls[0]
    limit = estimate_prompt_tokens(
        prompt_payload_bytes(original) + first_options["structured_output"].payload_bytes + reserve
    )
    gap = json.dumps({
        "analysis_type": "descriptive_epidemiology", "cohort_objective": "Study the example source",
        "steps": [], "rationale": "The example signal cannot be grouped.",
        "capability_gap": "levels_from_thresholds_unavailable", "capability_gap_concept": "unknown_signal",
    })
    client, inner = _budgeted([gap, OutlineReceived()], limit)
    inner.supports_strict_json_schema = True
    return client, inner, kwargs, limit


def test_outline_repair_fits_with_original_contract_and_typed_feedback():
    client, inner, kwargs, limit = _outline_repair_case(reserve=650)

    with pytest.raises(OutlineReceived):
        ProgressivePlannerAgent(client).run_attempt(_context(), **kwargs)

    (first, first_options), (retry, retry_options) = inner.calls
    assert retry[:len(first)] == first
    assert any(kwargs["planning_contract_context"] in message.content for message in first)
    assert retry_options["structured_output"] == first_options["structured_output"]
    assert "progressive_capability_gap_claim_unverified" in retry[-1].content
    assert "capability_gap" in retry[-1].content
    assert "levels_from_thresholds_unavailable" in retry[-1].content
    assert estimate_prompt_tokens(
        prompt_payload_bytes(retry) + retry_options["structured_output"].payload_bytes
    ) <= limit


def test_outline_retry_stops_if_compact_feedback_cannot_fit():
    client, inner, kwargs, limit = _outline_repair_case(reserve=0)

    with pytest.raises(PromptTransportBudgetError) as caught:
        ProgressivePlannerAgent(client).run_attempt(_context(), **kwargs)

    assert len(inner.calls) == 1
    assert caught.value.reason_code == "planning_repair_prompt_over_budget"
    diagnostic = agent_pipeline_runs._receipt_typed_failure(
        caught.value, agent_pipeline_runs._pipeline_failure_code(caught.value),
    )
    assert diagnostic["metrics"]["attempt"] == 2
    assert diagnostic["metrics"]["actual_tokens"] > diagnostic["metrics"]["limit_tokens"] == limit
    attempts = agent_pipeline_runs._safe_pipeline_attempt_metadata(caught.value)
    assert [attempt["reason_code"] for attempt in attempts] == [
        "progressive_capability_gap_claim_unverified", "planning_repair_prompt_over_budget",
    ]
    assert attempts[-1]["raw_chars"] == 0


def test_oversized_compiler_repair_keeps_finding_and_omits_previous_step():
    outline = ProgressivePlanOutline.model_validate(descriptive_answer("example_signal"))
    skeleton = descriptive_skeleton(outline)
    authority = canonical_sha256(outline.model_dump(mode="json"))
    foundation = ProgressiveFoundationMaterialization(
        outline_sha256=authority, foundation={"cohort": skeleton.cohort, "display_labels": skeleton.display_labels},
    )
    previous = ProgressiveStepMaterialization(
        outline_step_sha256=canonical_sha256(outline.steps[0].model_dump(mode="json")),
        foundation=None, step=skeleton.steps[0],
    )
    contract = "Keep the measurement window bound to the instrument reading."

    def send_step(client, previous_suffix):
        planner = ProgressivePlannerAgent(client)
        planner._attempt.prompt_metrics.update(
            compile_revision_count=0, step_materialization_attempt_payload_bytes=[],
            step_materialization_attempt_schema_sha256=[],
        )
        return planner._materialize_remaining_steps(
            ProgressivePrefixState(), context=_context(), outline=outline, foundation_materialization=foundation,
            scientific_action_ids=(), action_rows=(), allowed_literature_citation_keys=(),
            allowed_know_how_decisions=None, reporting_method_source_keys=(), planning_contract_context=contract,
            progress_callback=None, checkpoint_emitter=ProgressivePlannerCheckpointEmitter(None, authority),
            resumed=False, acceptance_observation={"reason_code": "example_compile_finding", "path": "cohort"},
            previous_suffix=previous_suffix,
        )

    client, capture = _budgeted([OutlineReceived()], None)
    with pytest.raises(OutlineReceived):
        send_step(client, None)
    original, _ = capture.calls[0]
    limit = estimate_prompt_tokens(prompt_payload_bytes(original))
    client, inner = _budgeted([OutlineReceived()], limit)

    with pytest.raises(OutlineReceived):
        send_step(client, {previous.step.step_id: previous})

    messages, _ = inner.calls[0]
    assert "example_compile_finding" in messages[-1].content
    assert contract in messages[-1].content
    assert '"previous_materialization"' not in messages[-1].content
    assert estimate_prompt_tokens(prompt_payload_bytes(messages)) <= limit


def test_impossible_repair_reports_sizes_cause_and_question_edit(tmp_path):
    client, inner = _budgeted([], 30)
    with pytest.raises(PromptTransportBudgetError) as caught:
        _repair_labels(client)

    assert not inner.calls
    failure = caught.value
    assert failure.reason_code == "planning_repair_prompt_over_budget"
    assert isinstance(failure.__cause__, PromptTransportBudgetError)
    code = agent_pipeline_runs._pipeline_failure_code(failure)
    agent_pipeline_runs._record_pipeline_failure(
        wrapper_dir=tmp_path, study={"id": "synthetic-budget"}, provider={}, exc=failure, code=code,
        execution_retry_id=None,
    )
    receipt = json.loads((tmp_path / "diagnostics/research_pipeline_failure.json").read_text())
    typed = receipt["typed_failure"]
    assert typed["reason_code"] == failure.reason_code
    assert typed["cause_code"] == "prompt_transport_budget_exceeded"
    assert typed["exception_type"] == "PromptTransportBudgetError"
    assert typed["metrics"]["attempt"] == 1
    assert 0 < typed["metrics"]["message_chars"] <= typed["metrics"]["actual_bytes"]
    assert typed["metrics"]["actual_tokens"] > typed["metrics"]["limit_tokens"] == 30
    assert "example_signal" not in json.dumps(typed)
    gate = json.loads((tmp_path / "quality_gate.json").read_text())["gate"]
    assert gate["status"] == "blocked"
    assert gate["next_actions"][0]["params"]["change_question"] is True


def test_bare_transport_budget_error_has_its_own_classification():
    client, inner = _budgeted([], 30)
    with pytest.raises(PromptTransportBudgetError) as caught:
        client.complete([LLMMessage(role="user", content="測" * 100)])

    assert not inner.calls
    typed = agent_pipeline_runs._receipt_typed_failure(caught.value, "research_pipeline_execution_failed")
    assert typed["reason_code"] == "prompt_transport_budget_exceeded"
    assert typed["exception_type"] == "PromptTransportBudgetError"
    assert typed["metrics"]["actual_bytes"] == 300
    assert typed["metrics"]["message_chars"] == 100
