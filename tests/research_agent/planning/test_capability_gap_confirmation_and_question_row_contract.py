"""Synthetic failing-first tests for U26 planning contracts.

Covers:
1. Capability-gap confirmation stops without consuming a Planner retry attempt
   and never exhausts into StructuredResponseFailure / plan_contract_exhausted,
   on both the family-spec and outline routes; once user-confirmed, replanning
   proceeds cleanly.
2. Question-requirement row contract: ProgressiveCapabilityGap concept rule
   emits a typed reason code, real field path (not <other>), and exact fix;
   row-level `concept` (or any extra key) is rejected with `extra_forbidden`,
   names both the offending key and the exact allowed keys, and attempt 2
   succeeds.
3. Quote normalisation accepts whitespace/punctuation variants (dashes, spaces
   around punctuation, ideographic comma) and recovers exact offsets, while
   still rejecting paraphrased/altered quotes; quote-not-in-question repair
   feedback supplies the question's verbatim sentence spans.
4. Unknown keys on question_requirements rows and nested gaps remain rejected
   (`extra=forbid`), named in bounded feedback, and recorded in diagnostics.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from easyicu.research_agent.agents.family_spec_planner import (
    FAMILY_SPEC_STRATEGY,
    parse_family_plan_spec,
)
from easyicu.research_agent.agents.progressive_planner import (
    ProgressivePlannerAgent,
    candidate_analysis_types,
    select_progressive_variables,
)
from easyicu.research_agent.contracts.endpoint import EndpointSpec
from easyicu.research_agent.planning.family_spec import build_family_spec_request
from easyicu.research_agent.planning.family_spec.contract import (
    FamilySpecError,
    spec_from_mapping,
    validate_family_plan_spec,
)
from easyicu.research_agent.planning.progressive_compiler import (
    progressive_cohort_concept_ids,
)
from easyicu.research_agent.planning.progressive_contract import (
    ProgressiveCapabilityGap,
    ProgressivePlanCompileError,
)
from easyicu.research_agent.planning.question_quote import (
    QuestionQuoteMatcher,
    normalize_question_quote,
)
from easyicu.research_agent.planning.question_requirements import (
    QuestionRequirement,
    question_requirement_problems,
)
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient
from easyicu.research_agent.providers.structured_diagnostics import (
    safe_validation_issues,
)
from easyicu.research_agent.providers.structured_retry import (
    StructuredResponseFailure,
    call_llm_with_structured_retry,
    render_parse_failure,
)
from easyicu.research_agent.schema import (
    CohortDescriptor,
    ConceptDescriptor,
    ResearchContext,
    TimeWindow,
    UserPreferences,
    VariableRole,
)

_CITATIONS = (
    "strobe_2007",
    "record_2015",
    "suissa_immortal_time_2008",
    "anderson_landmark_1983",
    "sterne_missing_data_2009",
    "comparator_synth_2024_1",
)
_DIRECT = ("comparator_synth_2024_1",)

_SYNTHETIC_QUESTION = (
    "Among adult ward stays, evaluate 0–24 hours derived severity grade "
    "(first day), adjusted for baseline age and sex. "
    "Also estimate a causal mediation effect across hospital sites."
)


def _synthetic_context(*, confirmations: dict[str, Any] | None = None) -> ResearchContext:
    constraints: dict[str, Any] = {
        "materialization_window": {
            "anchor": "icu_admission",
            "hours": 24.0,
            "role": "outer_observation_window",
        },
    }
    if confirmations:
        constraints["confirmations"] = confirmations
    return ResearchContext(
        research_question=_SYNTHETIC_QUESTION,
        cohort=CohortDescriptor(
            cohort_name="synthetic_grade_cohort",
            database="synthetic",
            n_stays=0,
            id_columns=["stay_id"],
            outcome_columns=["event_flag"],
            requested_outcome_columns=["event_flag"],
            provenance={
                "database": "synthetic",
                "analysis_unit": "icu_stay",
                "stay_id_columns": ["stay_id"],
                "patient_id_columns": [],
                "patient_identity_available": False,
                "evidence_stage": "metadata_only_planning",
                "patient_rows_read": False,
            },
        ),
        variables=[
            ConceptDescriptor(name="stay_id", role=VariableRole.ID, dtype="int64"),
            ConceptDescriptor(
                name="age_yrs",
                description="patient age in years",
                role=VariableRole.DEMOGRAPHIC,
                dtype="float64",
                unit="years",
                source_concept="age_yrs",
            ),
            ConceptDescriptor(
                name="sex_bin",
                description="patient sex indicator",
                role=VariableRole.DEMOGRAPHIC,
                dtype="float64",
                source_concept="sex_bin",
                observed_domain={"n_unique": 2, "is_binary": True, "levels": [0, 1]},
            ),
            ConceptDescriptor(
                name="grade_flag",
                description="derived clinical grade present in first 24h",
                role=VariableRole.OTHER,
                dtype="int64",
                source_concept="grade_flag",
                analysis_window="icu_admission[0,24]h",
                observed_domain={"n_unique": 2, "is_binary": True, "levels": [0, 1]},
            ),
            ConceptDescriptor(
                name="event_flag",
                description="in-hospital event indicator",
                role=VariableRole.OUTCOME,
                dtype="bool",
                source_concept="event_flag",
                observed_domain={"n_unique": 2, "is_binary": True, "levels": [False, True]},
            ),
        ],
        time_windows=[
            TimeWindow(
                name="first_24h",
                anchor="icu_admission",
                start_hours=0.0,
                end_hours=24.0,
                rationale="Outer observation window.",
            ),
        ],
        target_outcome="event_flag",
        endpoint=EndpointSpec(
            name="event_flag",
            kind="binary",
            absence_semantics="no_absent_rows",
            levels=[False, True],
        ),
        primary_exposure="grade_flag",
        user_preferences=UserPreferences(
            data_constraints=json.dumps(constraints),
            covariate_selection="planner_selectable",
            inferred_analysis_family="descriptive_epidemiology",
        ),
    )


def _family_request(context: ResearchContext):
    analysis_types = candidate_analysis_types(context)
    variables = select_progressive_variables(context)
    return build_family_spec_request(
        context,
        analysis_types=analysis_types,
        variable_roster=variables,
        allowed_literature_citation_keys=_CITATIONS,
        direct_comparator_literature_keys=_DIRECT,
        comparison_literature_keys=_DIRECT,
        required_primary_cohort_selection_mode=None,
        planning_contract_context="",
        cohort_concept_ids=progressive_cohort_concept_ids(context, variables),
    )


def _descriptive_spec_payload(request, *, question_requirements: list[dict[str, Any]]) -> dict[str, Any]:
    labels = {
        "grade_flag": "Derived severity grade (first 24 h)",
        "event_flag": "In-hospital clinical event",
        "age_yrs": "Patient age at admission (years)",
        "sex_bin": "Recorded sex indicator",
        "grade_flag=0": "Grade absent",
        "grade_flag=1": "Grade present",
        "event_flag=False": "No in-hospital event",
        "event_flag=True": "In-hospital event occurred",
    }
    required_keys = list(dict.fromkeys([*request.required_reader_label_keys, *request.level_label_keys, "age_yrs", "sex_bin"]))
    return {
        "schema_version": "easyicu.family_plan_spec/1",
        "family_id": request.family_id,
        "request_sha256": request.request_sha256,
        "adjustment_set": [],
        "baseline_variables": ["age_yrs", "sex_bin"],
        "distribution_missing_policies": {
            "denominator_policy": "all_declared_rows",
            "missing_exposure_policy": "fail_closed",
            "missing_outcome_policy": "fail_closed",
        },
        "reader_display_labels": [
            {"key": key, "value": labels.get(key, f"Clinical label for {key}")}
            for key in required_keys
        ],
        "comparator_applications": [
            {
                "citation_key": key,
                "application": (
                    f"Compare cohort eligibility, exposure grading, and outcome frequency with {key}."
                ),
            }
            for key in request.direct_comparator_literature_keys
        ],
        "roster_decision_note": "Descriptive grade distribution with baseline age and sex summaries.",
        "question_requirements": question_requirements,
    }


def _unverifiable_gap_row() -> dict[str, Any]:
    return {
        "id": "r1",
        "kind": "analysis",
        "quote": "Also estimate a causal mediation effect across hospital sites.",
        "concepts": [],
        "coverage": "capability_gap",
        "gap": {
            "requirement": "design_element_unsupported",
            "concept": None,
            "element": "analysis",
            "detail": (
                "No offered analysis family implements multi-site causal mediation "
                "decomposition on this study."
            ),
        },
        "note": None,
        "deliverable_kinds": [],
        "clauses": [],
        "analysis_exposures": [],
    }


def _run_family(context: ResearchContext, responses: list[str]):
    llm = ScriptedMockLLMClient(responses)
    agent = ProgressivePlannerAgent(llm)
    result = agent.run_attempt(
        context,
        planner_strategy=FAMILY_SPEC_STRATEGY,
        allowed_literature_citation_keys=_CITATIONS,
        direct_comparator_literature_keys=_DIRECT,
        comparison_literature_keys=_DIRECT,
        required_primary_cohort_selection_mode=None,
        enforce_article_contract=True,
        article_contract_context=context,
        planning_contract_context="",
    )
    return llm, result


def test_capability_gap_confirmation_stops_without_consuming_an_attempt_on_family_route(tmp_path) -> None:
    """After-budget contract on the family route: attempt 1 schema error,
    attempt 2 unverifiable gap gets bounded reconsideration feedback, and
    attempt 3 keeping the unverifiable gap hands off cleanly to
    question_requirement_outcome without exhausting as StructuredResponseFailure.
    """
    from easyicu.research_agent.orchestration.progressive_planning import (
        question_requirement_outcome,
    )

    context = _synthetic_context()
    request = _family_request(context)

    attempt_1_bad_gap = _descriptive_spec_payload(
        request,
        question_requirements=[
            {
                **_unverifiable_gap_row(),
                "gap": {
                    "requirement": "estimand_unsupported",
                    "concept": "grade_flag",
                    "element": "analysis",
                    "detail": "Derived clinical grade mediation is unsupported.",
                },
            }
        ],
    )
    attempt_2_valid_gap = _descriptive_spec_payload(
        request,
        question_requirements=[_unverifiable_gap_row()],
    )

    llm = ScriptedMockLLMClient(
        [
            json.dumps(attempt_1_bad_gap),
            json.dumps(attempt_2_valid_gap),
            json.dumps(attempt_2_valid_gap),
        ]
    )
    agent = ProgressivePlannerAgent(llm)

    result = agent.run_attempt(
        context,
        planner_strategy=FAMILY_SPEC_STRATEGY,
        allowed_literature_citation_keys=_CITATIONS,
        direct_comparator_literature_keys=_DIRECT,
        comparison_literature_keys=_DIRECT,
        required_primary_cohort_selection_mode=None,
        enforce_article_contract=True,
        article_contract_context=context,
        planning_contract_context="",
    )

    assert len(llm.calls) == 3
    assert "progressive_capability_gap_confirmation_required" in llm.calls[2][0][-1].content
    assert "question_requirements[0].gap" in llm.calls[2][0][-1].content
    assert result.output.steps
    findings = question_requirement_outcome(
        context=context, plan=result.output, facts=result.facts, run_dir=tmp_path
    )
    stops = [item for item in findings if item.severity == "error"]
    assert [item.detail["reason"] for item in stops] == ["question_requirement_not_covered"]
    assert stops[0].detail["requirements"][0]["gap_verification"] == "unverifiable"


def test_capability_gap_confirmation_on_attempt_one_consumes_zero_retries_and_replan_succeeds_after_user_confirmation() -> None:
    """After-budget contract on family route: unconfirmed unverifiable gap gets
    bounded reconsideration across the 3-attempt budget without exhausting; once
    plan_capability_gap_confirmed=True is set, replanning proceeds in 1 call.
    """
    context = _synthetic_context()
    request = _family_request(context)
    valid_gap = json.dumps(
        _descriptive_spec_payload(request, question_requirements=[_unverifiable_gap_row()])
    )

    llm, unconfirmed = _run_family(context, [valid_gap] * 3)
    assert len(llm.calls) == 3
    for messages, _options in llm.calls[1:]:
        assert "progressive_capability_gap_confirmation_required" in messages[-1].content
    assert unconfirmed.output.steps

    # After user records plan_capability_gap_confirmed=True, replanning proceeds in 1 call.
    confirmed_context = _synthetic_context(confirmations={"plan_capability_gap_confirmed": True})
    confirmed_request = _family_request(confirmed_context)
    confirmed_payload = json.dumps(
        _descriptive_spec_payload(
            confirmed_request, question_requirements=[_unverifiable_gap_row()]
        )
    )
    replan_llm, result = _run_family(confirmed_context, [confirmed_payload])
    assert len(replan_llm.calls) == 1
    assert result.output.steps


def test_capability_gap_confirmation_consumes_no_attempt_on_outline_route() -> None:
    """After-budget contract on outline route: unverifiable gap receives bounded
    reconsideration across the retry budget, then stops with the U26
    confirmation stop and signed-card diagnostic on the final allowed attempt.
    """
    clause = "Estimate the indirect effect through ward transfer"
    context = _synthetic_context().model_copy(update={"research_question": f"{clause}."})
    gap_outline = {
        "schema_version": "easyicu.progressive_plan_outline/1",
        "analysis_type": "descriptive_epidemiology",
        "cohort_objective": "Evaluate adult ward stays with derived clinical grade.",
        "steps": [],
        "rationale": "The question requests causal mediation not offered by any family.",
        "capability_gap": "design_element_unsupported",
        "capability_gap_concept": None,
        "capability_gap_quote": clause,
    }
    llm = ScriptedMockLLMClient([json.dumps(gap_outline)] * 4)
    llm.supports_strict_json_schema = True
    agent = ProgressivePlannerAgent(llm)

    with pytest.raises(ProgressivePlanCompileError) as caught:
        agent.run_attempt(
            context,
            planner_strategy="progressive_v2",
            allowed_literature_citation_keys=_CITATIONS,
            direct_comparator_literature_keys=_DIRECT,
            comparison_literature_keys=_DIRECT,
            required_primary_cohort_selection_mode=None,
            stop_after_outline=True,
        )

    assert caught.value.reason_code == "progressive_capability_gap_confirmation_required"
    assert len(llm.calls) == 4
    for messages, _options in llm.calls[1:]:
        assert "progressive_capability_gap_confirmation_required" in messages[-1].content
    assert getattr(caught.value, "easyicu_planning_capability_gap", None) is not None
    assert getattr(caught.value, "easyicu_capability_gap_confirmation_required", False) is True


def test_gap_concept_rule_emits_typed_reason_real_path_and_fix_so_attempt_two_succeeds() -> None:
    """Attempt 1 sets concept on estimand_unsupported gap; diagnostics must report
    real field path question_requirements[0].gap (not <other>), real 4 keys
    (not [<other>, concept]), typed reason_code, and repair hint so attempt 2 succeeds.
    """

    context = _synthetic_context()
    request = _family_request(context)
    bad_gap = _descriptive_spec_payload(
        request,
        question_requirements=[
            {
                **_unverifiable_gap_row(),
                "gap": {
                    "requirement": "estimand_unsupported",
                    "concept": "grade_flag",
                    "element": "analysis",
                    "detail": "Derived severity mediation estimand cannot be estimated here.",
                },
            }
        ],
    )
    good_row = _descriptive_spec_payload(
        request,
        question_requirements=[
            {
                "id": "r1",
                "kind": "analysis",
                "quote": "evaluate 0–24 hours derived severity grade (first day)",
                "concepts": ["grade_flag"],
                "coverage": "plan",
                "gap": None,
                "note": None,
                "deliverable_kinds": [],
                "clauses": [],
                "analysis_exposures": [],
            }
        ],
    )

    with pytest.raises(ValidationError) as exc_info:
        parse_family_plan_spec(json.dumps(bad_gap), request)
    issues = safe_validation_issues(exc_info.value)
    assert issues[0]["location"] == ["question_requirements", 0, "gap"]
    assert issues[0]["reason_code"] == "capability_gap_concept_rule"
    assert issues[0]["input_shape"]["keys"] == ["concept", "detail", "element", "requirement"]
    rendered = render_parse_failure(exc_info.value)
    assert "estimand_unsupported" in rendered
    assert "concept=null" in rendered

    llm, result = _run_family(context, [json.dumps(bad_gap), json.dumps(good_row)])
    assert len(llm.calls) == 2
    assert result.output.steps


def test_row_level_concept_and_unknown_keys_are_rejected_named_and_recorded() -> None:
    """Extra/unknown keys on a question_requirements row (including singular
    `concept` and arbitrary unknown keys) stay rejected (`extra=forbid`),
    name BOTH the offending key name and the exact allowed keys in repair
    feedback, record `unknown_key` in safe diagnostics, and let attempt 2 succeed.
    """

    context = _synthetic_context()
    request = _family_request(context)
    valid_row = {
        "id": "r1",
        "kind": "analysis",
        "quote": "evaluate 0–24 hours derived severity grade (first day)",
        "concepts": ["grade_flag"],
        "coverage": "plan",
        "gap": None,
        "note": None,
        "deliverable_kinds": [],
        "clauses": [],
        "analysis_exposures": [],
    }
    bad_with_concept = _descriptive_spec_payload(
        request,
        question_requirements=[{**valid_row, "concept": "grade_flag"}],
    )
    bad_with_unknown = _descriptive_spec_payload(
        request,
        question_requirements=[{**valid_row, "invented_metric_tag": "opaque-value"}],
    )
    good = _descriptive_spec_payload(request, question_requirements=[valid_row])

    # Unknown key is still rejected by Pydantic extra=forbid and recorded in diagnostics.
    with pytest.raises(ValidationError) as unknown_err:
        QuestionRequirement.model_validate({**valid_row, "invented_metric_tag": "opaque-value"})
    issues = safe_validation_issues(unknown_err.value)
    assert issues[0]["issue_type"] == "extra_forbidden"
    assert issues[0]["unknown_key"] == "invented_metric_tag"
    assert "opaque-value" not in json.dumps(issues)

    # Family retry with row-level `concept`: feedback names allowed keys + offending key, attempt 2 succeeds.
    llm_concept, res_concept = _run_family(context, [json.dumps(bad_with_concept), json.dumps(good)])
    assert len(llm_concept.calls) == 2
    feedback_concept = llm_concept.calls[1][0][-1].content
    assert "Allowed keys:" in feedback_concept
    assert "concepts" in feedback_concept
    assert "Offending key: 'concept'" in feedback_concept
    assert res_concept.output.steps

    # Family retry with unknown key: feedback names allowed keys + offending key, attempt 2 succeeds.
    llm_unknown, res_unknown = _run_family(context, [json.dumps(bad_with_unknown), json.dumps(good)])
    assert len(llm_unknown.calls) == 2
    feedback_unknown = llm_unknown.calls[1][0][-1].content
    assert "Allowed keys:" in feedback_unknown
    assert "Offending key: 'invented_metric_tag'" in feedback_unknown
    assert res_unknown.output.steps


@pytest.mark.parametrize(
    ("question", "quote", "expected_span"),
    [
        (
            "Evaluate 0–24 hours derived severity grade (first day), adjusted for age/sex.",
            "0-24 hours derived severity grade ( first day ) , adjusted for age / sex",
            "0–24 hours derived severity grade (first day), adjusted for age/sex",
        ),
        (
            "Assess renal grade — stage 2 vs 0 — over 0−48 h.",
            "renal grade - stage 2 vs 0 - over 0-48 h",
            "renal grade — stage 2 vs 0 — over 0−48 h",
        ),
        (
            "比较年龄、性别与分级指标的关联。",
            "年龄, 性别与分级指标的关联.",
            "年龄、性别与分级指标的关联。",
        ),
    ],
)
def test_quote_normalisation_accepts_whitespace_and_punctuation_variants_with_exact_offsets(
    question: str, quote: str, expected_span: str
) -> None:
    matcher = QuestionQuoteMatcher(question)
    span = matcher.find(quote)
    assert span is not None
    assert span.text == expected_span
    assert question[span.start : span.end] == expected_span
    assert normalize_question_quote(span.text) == normalize_question_quote(quote)


def test_quote_normalisation_still_rejects_paraphrased_quotes_and_feedback_lists_sentence_spans() -> None:
    context = _synthetic_context()
    request = _family_request(context)
    paraphrased_row = {
        "id": "r1",
        "kind": "analysis",
        "quote": "causal mediation across multiple hospitals",
        "concepts": ["grade_flag"],
        "coverage": "plan",
        "gap": None,
        "note": None,
        "deliverable_kinds": [],
        "clauses": [],
        "analysis_exposures": [],
    }
    good_row = {
        **paraphrased_row,
        "quote": "Also estimate a causal mediation effect across hospital sites.",
    }
    spec = spec_from_mapping(
        _descriptive_spec_payload(request, question_requirements=[paraphrased_row])
    )
    with pytest.raises(FamilySpecError) as refused:
        validate_family_plan_spec(spec, request)
    assert refused.value.reason_code == "question_requirement_quote_not_in_question"
    # Feedback gives the question's verbatim sentence spans to copy.
    message = str(refused.value)
    assert "Among adult ward stays, evaluate 0–24 hours derived severity grade (first day), adjusted for baseline age and sex" in message
    assert "Also estimate a causal mediation effect across hospital sites" in message

    # Retry succeeds on attempt 2 using the offered span.
    llm, result = _run_family(
        context,
        [
            json.dumps(_descriptive_spec_payload(request, question_requirements=[paraphrased_row])),
            json.dumps(_descriptive_spec_payload(request, question_requirements=[good_row])),
        ],
    )
    assert len(llm.calls) == 2
    assert "Also estimate a causal mediation effect across hospital sites" in llm.calls[1][0][-1].content
    assert result.output.steps
