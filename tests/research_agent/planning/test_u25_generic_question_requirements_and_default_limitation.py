"""End-to-end planning tests for U25: generic question requirements & adopt-default limitation.

Verifies with synthetic questions and plans (no benchmark phrases or private tables):
1. Closed generic study-character kinds map to default report sections as
   ``covered_by_default_section`` and never block plan approval (even if the
   Planner declared ``coverage="capability_gap"`` on one).
2. Verifiable analysis/delivery requirements not covered still block approval
   with ``question_requirement_not_covered``.
3. Capability gaps keep their existing ``question_requirement_capability_gap``
   stop (even if default handling is adopted).
4. Unknown requirement kinds are rejected at validation and always block approval
   if constructed directly or loaded from a record (even with empty concepts or
   default handling adopted).
5. Adopting default handling records the limitation and clears eligible
   ``not_covered`` requirements to ``adopted_default_with_limitation`` so the
   plan becomes approvable, without weakening exposure-choice or gap stops.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import pytest
from pydantic import ValidationError

from easyicu.research_agent.agents.family_spec_planner import (
    question_requirement_gap_feedback,
)
from easyicu.research_agent.authority.plan_review import HumanReviewRequest
from easyicu.research_agent.contracts.endpoint import EndpointSpec
from easyicu.research_agent.orchestration.progressive_planning import (
    question_requirement_outcome,
)
from easyicu.research_agent.orchestration.workflow import (
    check_plan_requirements_for_repair,
    human_review_requests_for_plan,
    planning_repair_prompt,
    run_plan_with_repairs,
)
from easyicu.research_agent.planning import question_requirements as qr
from easyicu.research_agent.planning.cohort_contract import CohortDefinition
from easyicu.research_agent.planning.progressive_contract import (
    ProgressiveCapabilityGap,
)
from easyicu.research_agent.planning.question_requirements import (
    QUESTION_REQUIREMENTS_FILENAME,
    QUESTION_REQUIREMENTS_GUIDE,
    QUESTION_REQUIREMENTS_REVIEW_FILENAME,
    QUESTION_REQUIREMENT_APPROVAL_STOPS,
    QuestionRequirement,
    concept_relatives,
    judge_question_requirements,
    question_requirement_coverage,
    question_requirement_findings,
    question_requirement_host_facts,
    question_requirements_on_plan_under_review,
    question_requirements_schema,
    question_requirements_shape,
    write_question_requirements,
)
from easyicu.research_agent.schema import (
    AnalysisPlan,
    AnalysisStep,
    CohortDescriptor,
    ConceptDescriptor,
    ResearchContext,
    UserPreferences,
    VariableRole,
)

_DEFAULT_HANDLING_CONFIRMATION_KEY = "plan_question_requirement_default_adopted"
_DEFAULT_HANDLING_LIMITATION_REASON = (
    "question_requirement_adopted_default_with_limitation"
)
_DEFAULT_SECTION_REASON = "question_requirement_covered_by_default_section"
_UNKNOWN_KIND_REASON = "question_requirement_kind_unknown"

_SYNTHETIC_QUESTION = (
    "Using synthetic ICU registry data, provide a literature-grounded study design, "
    "data and population description, handling of missing values and repeated stays, "
    "and a reproducible analysis evaluating marker_alpha and outcome_beta, "
    "with a comparison of biomarker_z across derived subtypes."
)


def _synthetic_context(
    *,
    question: str = _SYNTHETIC_QUESTION,
    confirmations: dict[str, bool] | None = None,
) -> ResearchContext:
    constraints: dict[str, Any] = {}
    if confirmations:
        constraints["confirmations"] = dict(confirmations)
    return ResearchContext(
        research_question=question,
        cohort=CohortDescriptor(
            cohort_name="synthetic_u25_cohort",
            database="synthetic_db",
            n_stays=240,
            n_patients=220,
            id_columns=["stay_id", "patient_id"],
            outcome_columns=["outcome_beta"],
        ),
        variables=[
            ConceptDescriptor(
                name="marker_alpha",
                role=VariableRole.INTERVENTION,
                dtype="float64",
            ),
            ConceptDescriptor(
                name="outcome_beta",
                role=VariableRole.OUTCOME,
                dtype="int64",
            ),
            ConceptDescriptor(
                name="cov_age",
                role=VariableRole.DEMOGRAPHIC,
                dtype="float64",
            ),
            ConceptDescriptor(
                name="biomarker_z",
                role=VariableRole.LAB,
                dtype="float64",
            ),
            ConceptDescriptor(
                name="score_ref",
                role=VariableRole.LAB,
                dtype="float64",
            ),
        ],
        primary_exposure="marker_alpha",
        target_outcome="outcome_beta",
        endpoint=EndpointSpec(
            name="outcome_beta",
            kind="binary",
            absence_semantics="no_absent_rows",
            levels=[0, 1],
        ),
        user_preferences=UserPreferences(
            inferred_analysis_family="association_study",
            data_constraints=json.dumps(constraints) if constraints else None,
        ),
    )


def _synthetic_plan(
    *,
    question: str = _SYNTHETIC_QUESTION,
    primary_inputs: Sequence[str] = ("marker_alpha", "outcome_beta", "cov_age"),
) -> AnalysisPlan:
    return AnalysisPlan(
        research_question=question,
        analysis_type="association_study",
        cohort=CohortDefinition(name="primary", selection_mode="all_input_rows"),
        steps=[
            AnalysisStep(
                step_id="primary_model",
                intent="Estimate the primary association between marker_alpha and outcome_beta.",
                method="logistic_regression",
                scientific_action_id="association.logistic_model",
                planned_analysis_role="primary",
                inputs=list(primary_inputs),
                expected_outputs=["table:primary_model"],
            ),
        ],
    )


def _generic_requirements(*, mark_as_gap: bool = False) -> list[QuestionRequirement]:
    clauses = [
        ("r1", "design_rationale", "a literature-grounded study design"),
        ("r2", "data_description", "data and population description"),
        ("r3", "reproducibility", "a reproducible analysis"),
        ("r4", "data_handling_statement", "handling of missing values and repeated stays"),
        ("r5", "data_source_statement", "Using synthetic ICU registry data"),
    ]
    rows: list[QuestionRequirement] = []
    for rid, kind, quote in clauses:
        if mark_as_gap:
            rows.append(
                QuestionRequirement(
                    id=rid,
                    kind=kind,
                    quote=quote,
                    coverage="capability_gap",
                    gap=ProgressiveCapabilityGap(
                        requirement="design_element_unsupported",
                        element="analysis",
                        detail="No dedicated computation step owns this narrative statement.",
                    ),
                )
            )
        else:
            rows.append(
                QuestionRequirement(
                    id=rid,
                    kind=kind,
                    quote=quote,
                    coverage="plan",
                )
            )
    return rows


def test_extraction_contract_exposes_closed_generic_kinds_and_forbids_concepts() -> None:
    expected_generic = frozenset(
        {
            "design_rationale",
            "data_description",
            "reproducibility",
            "data_handling_statement",
            "data_source_statement",
        }
    )
    assert qr.DEFAULT_SECTION_REQUIREMENT_KINDS == expected_generic
    assert set(qr.DEFAULT_SECTION_BY_KIND) == expected_generic
    assert all(
        isinstance(section, str) and section.strip()
        for section in qr.DEFAULT_SECTION_BY_KIND.values()
    )

    schema = question_requirements_schema(["marker_alpha"])
    kind_enum = set(schema["items"]["properties"]["kind"]["enum"])
    assert expected_generic <= kind_enum

    shape = question_requirements_shape(["marker_alpha"])
    for kind in expected_generic:
        assert kind in shape
        assert kind in QUESTION_REQUIREMENTS_GUIDE

    # Generic kinds cannot smuggle clinical concepts past verification.
    for kind in sorted(expected_generic):
        with pytest.raises(ValidationError):
            QuestionRequirement.model_validate(
                {
                    "id": "r1",
                    "kind": kind,
                    "quote": "a generic narrative requirement",
                    "concepts": ["biomarker_z"],
                    "coverage": "plan",
                }
            )

    # Unknown requirement kind is rejected by the contract schema.
    with pytest.raises(ValidationError):
        QuestionRequirement.model_validate(
            {
                "id": "r1",
                "kind": "unrecognized_kind_xyz",
                "quote": "some unmodeled requirement clause",
                "coverage": "plan",
            }
        )


@pytest.mark.parametrize("mark_as_gap", [False, True])
def test_generic_kinds_are_approvable_and_mapped_to_default_sections(
    tmp_path: Path, mark_as_gap: bool
) -> None:
    context = _synthetic_context()
    plan = _synthetic_plan()
    requirements = _generic_requirements(mark_as_gap=mark_as_gap)

    if mark_as_gap:
        # Spec gap feedback must not reject Planner-declared gaps on generic kinds;
        # the host overrides them to covered_by_default_section at judgment time.
        spec = SimpleNamespace(question_requirements=requirements)
        request = SimpleNamespace(family="association_study")
        feedback = question_requirement_gap_feedback(
            spec,
            request=request,
            context=context,
            planning_contract_context="",
            offered_families=("association_study",),
        )
        assert feedback == ()

    findings = question_requirement_outcome(
        context=context,
        plan=plan,
        facts=SimpleNamespace(family_template=True, question_requirements=requirements),
        run_dir=tmp_path,
        planning_contract_context="",
    )
    assert not [f for f in findings if f.severity == "error"]
    planning_record = json.loads(
        (tmp_path / QUESTION_REQUIREMENTS_FILENAME).read_text(encoding="utf-8")
    )
    assert planning_record["coverage"]["complete"] is True
    assert len(planning_record["judged"]) == 5
    for row in planning_record["judged"]:
        assert row["disposition"] == "covered_by_default_section"
        assert row["reason_code"] == _DEFAULT_SECTION_REASON
        assert row["verified_by_host"] is True
        assert row["default_section"] == qr.DEFAULT_SECTION_BY_KIND[row["kind"]]

    # Round-trip through question_requirements.json -> plan under review -> approval request.
    review_findings = question_requirements_on_plan_under_review(
        findings, plan=plan, run_dir=tmp_path, question=context.research_question
    )
    assert not [f for f in review_findings if f.severity == "error"]

    requests = human_review_requests_for_plan(
        findings=review_findings,
        plan=plan,
        require_plan_review=True,
        question=context.research_question,
    )
    reasons = [req.payload.get("reason") for req in requests]
    assert reasons == ["operator_plan_approval_required"]

    review_record = json.loads(
        (tmp_path / QUESTION_REQUIREMENTS_REVIEW_FILENAME).read_text(encoding="utf-8")
    )
    assert all(
        row["disposition"] == "covered_by_default_section"
        and row.get("default_section") == qr.DEFAULT_SECTION_BY_KIND[row["kind"]]
        for row in review_record["judged"]
    )


def test_repair_loop_does_not_restore_default_section_and_keeps_blocking_disguised_drop(
    tmp_path: Path,
) -> None:
    not_covered = QUESTION_REQUIREMENT_APPROVAL_STOPS["not_covered"]
    verifiable_row = {
        "id": "r2",
        "kind": "analysis",
        "quote": "compare biomarker_z across derived subtypes",
        "disposition": "not_covered",
        "verified_by_host": True,
    }
    generic_row = {
        "id": "r1",
        "kind": "reproducibility",
        "quote": "a reproducible analysis",
        "disposition": "covered_by_default_section",
        "verified_by_host": True,
        "default_section": "Methods — Reproducibility and Statistical Software",
    }

    # Case A: Draft 2 fixes the verifiable row and omits the generic row ->
    # host must NOT restore the omitted generic row as not_covered.
    dir_a = tmp_path / "case_a"
    dir_a.mkdir()
    drafts_a = iter(
        [
            ([generic_row, verifiable_row], not_covered),
            (
                [{**verifiable_row, "disposition": "covered"}],
                "operator_plan_approval_required",
            ),
        ]
    )
    restored_a: list[Any] = []

    def run_a():
        planning_repair_prompt()
        rows, reason = next(drafts_a)
        (dir_a / QUESTION_REQUIREMENTS_REVIEW_FILENAME).write_text(
            json.dumps({"judged": rows}), encoding="utf-8"
        )
        req = HumanReviewRequest.create(
            kind="scientific_stop",
            summary=reason,
            authority_sha256="a" * 64,
            payload={"reason": reason},
        )
        restored_a.append(check_plan_requirements_for_repair(dir_a, (req,)))
        return reason

    run_plan_with_repairs(run_a, check_failure=lambda _e: {}, notify=lambda _n: None)
    assert restored_a[-1] == ()
    final_a = json.loads(
        (dir_a / QUESTION_REQUIREMENTS_REVIEW_FILENAME).read_text(encoding="utf-8")
    )
    assert all(row["disposition"] != "not_covered" for row in final_a["judged"])

    # Case B: Draft 2 tries to relabel a previously not_covered verifiable row as
    # covered_by_default_section -> host must detect the omission and restore it as not_covered.
    dir_b = tmp_path / "case_b"
    dir_b.mkdir()
    disguised_row = {
        **verifiable_row,
        "kind": "data_description",
        "disposition": "covered_by_default_section",
        "default_section": "Methods & Results — Data Source and Population Description",
    }
    drafts_b = iter(
        [
            ([verifiable_row], not_covered),
            ([disguised_row], "operator_plan_approval_required"),
        ]
    )
    restored_b: list[Any] = []

    def run_b():
        planning_repair_prompt()
        rows, reason = next(drafts_b)
        (dir_b / QUESTION_REQUIREMENTS_REVIEW_FILENAME).write_text(
            json.dumps({"judged": rows}), encoding="utf-8"
        )
        req = HumanReviewRequest.create(
            kind="scientific_stop",
            summary=reason,
            authority_sha256="b" * 64,
            payload={"reason": reason},
        )
        restored_b.append(check_plan_requirements_for_repair(dir_b, (req,)))
        return reason

    run_plan_with_repairs(run_b, check_failure=lambda _e: {}, notify=lambda _n: None)
    assert len(restored_b[-1]) == 1
    assert restored_b[-1][0]["quote"] == verifiable_row["quote"]
    final_b = json.loads(
        (dir_b / QUESTION_REQUIREMENTS_REVIEW_FILENAME).read_text(encoding="utf-8")
    )
    assert any(
        row["quote"] == verifiable_row["quote"]
        and row["disposition"] == "not_covered"
        and row.get("restored_by_host") is True
        for row in final_b["judged"]
    )


def test_verifiable_requirement_not_covered_still_blocks_approval(tmp_path: Path) -> None:
    context = _synthetic_context()
    plan = _synthetic_plan()
    verifiable = [
        QuestionRequirement(
            id="r1",
            kind="analysis",
            quote="compare biomarker_z across derived subtypes",
            concepts=["biomarker_z"],
            coverage="plan",
        ),
        QuestionRequirement(
            id="r2",
            kind="reproducibility",
            quote="a reproducible analysis",
            coverage="plan",
        ),
    ]
    findings = question_requirement_outcome(
        context=context,
        plan=plan,
        facts=SimpleNamespace(family_template=True, question_requirements=verifiable),
        run_dir=tmp_path,
        planning_contract_context="",
    )
    planning_record = json.loads(
        (tmp_path / QUESTION_REQUIREMENTS_FILENAME).read_text(encoding="utf-8")
    )
    by_id = {row["id"]: row for row in planning_record["judged"]}
    assert by_id["r1"]["disposition"] == "not_covered"
    assert by_id["r2"]["disposition"] == "covered_by_default_section"
    assert planning_record["coverage"]["complete"] is False

    review_findings = question_requirements_on_plan_under_review(
        findings, plan=plan, run_dir=tmp_path, question=context.research_question
    )
    requests = human_review_requests_for_plan(
        findings=review_findings,
        plan=plan,
        require_plan_review=True,
        question=context.research_question,
    )
    assert [req.payload.get("reason") for req in requests] == [
        QUESTION_REQUIREMENT_APPROVAL_STOPS["not_covered"]
    ]
    assert requests[0].payload.get("approval_allowed") is False


def test_capability_gap_keeps_typed_stop_even_when_default_handling_adopted(
    tmp_path: Path,
) -> None:
    context = _synthetic_context(
        confirmations={_DEFAULT_HANDLING_CONFIRMATION_KEY: True}
    )
    plan = _synthetic_plan()
    gap_req = QuestionRequirement(
        id="r1",
        kind="benchmark",
        quote="compare the model against score_ref",
        concepts=["score_ref"],
        coverage="plan",
    )
    generic_req = QuestionRequirement(
        id="r2",
        kind="data_source_statement",
        quote="Using synthetic ICU registry data",
        coverage="plan",
    )
    facts = question_requirement_host_facts(
        context=context, plan=plan, requirements=[gap_req, generic_req]
    )
    assert any(
        fact.get("facet") == _DEFAULT_HANDLING_CONFIRMATION_KEY for fact in facts
    )
    findings = question_requirement_outcome(
        context=context,
        plan=plan,
        facts=SimpleNamespace(
            family_template=True, question_requirements=[gap_req, generic_req]
        ),
        run_dir=tmp_path,
        planning_contract_context="",
    )
    planning_record = json.loads(
        (tmp_path / QUESTION_REQUIREMENTS_FILENAME).read_text(encoding="utf-8")
    )
    by_id = {row["id"]: row for row in planning_record["judged"]}
    assert by_id["r1"]["disposition"] == "capability_gap"
    assert by_id["r1"]["verified_by_host"] is True
    assert by_id["r2"]["disposition"] == "covered_by_default_section"

    review_findings = question_requirements_on_plan_under_review(
        findings, plan=plan, run_dir=tmp_path, question=context.research_question
    )
    requests = human_review_requests_for_plan(
        findings=review_findings,
        plan=plan,
        require_plan_review=True,
        question=context.research_question,
    )
    assert [req.payload.get("reason") for req in requests] == [
        QUESTION_REQUIREMENT_APPROVAL_STOPS["capability_gap"]
    ]
    assert requests[0].payload.get("approval_allowed") is False


@pytest.mark.parametrize("adopt_default", [False, True])
def test_unknown_requirement_kind_always_blocks_approval(
    tmp_path: Path, adopt_default: bool
) -> None:
    context = _synthetic_context()
    plan = _synthetic_plan()
    # Construct directly to test host judgment defense-in-depth with empty concepts.
    unknown_item = QuestionRequirement.model_construct(
        id="r1",
        kind="custom_unknown_kind",
        quote="perform an unrecognized study check",
        concepts=[],
        coverage="plan",
        gap=None,
        note=None,
        note_full=None,
        effect_measure=None,
        deliverable_kinds=[],
        clauses=[],
        analysis_exposures=[],
    )
    judge_kwargs: dict[str, Any] = {
        "plan": plan,
        "family_template": True,
        "relatives": concept_relatives(context),
        "check_gap": lambda _gap: ("unverifiable", "no check"),
    }
    if adopt_default:
        judge_kwargs["adopt_default_limitation"] = True
    (entry,) = judge_question_requirements([unknown_item], **judge_kwargs)
    assert entry.disposition == "not_covered"
    assert entry.reason_code == _UNKNOWN_KIND_REASON
    assert entry.verified_by_host is True

    coverage = question_requirement_coverage([entry], context=context, plan=plan)
    assert coverage.complete is False

    findings = question_requirement_findings([entry])
    error_findings = [f for f in findings if f.severity == "error"]
    assert len(error_findings) == 1
    assert (
        error_findings[0].detail["reason"]
        == QUESTION_REQUIREMENT_APPROVAL_STOPS["not_covered"]
    )
    assert error_findings[0].detail["approval_allowed"] is False

    # A planning record on disk carrying an unknown kind is refused as unreadable.
    bad_record = {
        "schema_version": "easyicu.question_requirements/1",
        "route": "family_template",
        "compiled_plan_sha256": "a" * 64,
        "question": context.research_question,
        "stated": [
            {
                "id": "r1",
                "kind": "custom_unknown_kind",
                "quote": "perform an unrecognized study check",
                "concepts": [],
                "coverage": "plan",
            }
        ],
        "named_concepts": [],
        "denoted_columns": {},
        "sealed": [],
        "question_effect_measures": [],
        "judged": [],
        "unstated": [],
        "coverage": {"context_sha256": "a" * 64},
    }
    (tmp_path / QUESTION_REQUIREMENTS_FILENAME).write_text(
        json.dumps(bad_record), encoding="utf-8"
    )
    replay = question_requirements_on_plan_under_review(
        [], plan=plan, run_dir=tmp_path, question=context.research_question
    )
    assert any(
        f.detail.get("reason") == "question_requirements_unreadable"
        and f.detail.get("approval_allowed") is False
        for f in replay
    )


def test_adopt_default_and_record_limitation_clears_not_coverable_item_end_to_end(
    tmp_path: Path,
) -> None:
    requirements = [
        QuestionRequirement(
            id="r1",
            kind="analysis",
            quote="compare biomarker_z across derived subtypes",
            concepts=["biomarker_z"],
            coverage="plan",
        ),
        QuestionRequirement(
            id="r2",
            kind="design_rationale",
            quote="a literature-grounded study design",
            coverage="plan",
        ),
    ]
    plan = _synthetic_plan()

    # Step 1: Without the researcher's typed decision, r1 blocks approval.
    ctx_before = _synthetic_context()
    before_dir = tmp_path / "before"
    before_dir.mkdir()
    outcome_before_findings = question_requirement_outcome(
        context=ctx_before,
        plan=plan,
        facts=SimpleNamespace(family_template=True, question_requirements=requirements),
        run_dir=before_dir,
        planning_contract_context="",
    )
    findings_before = question_requirements_on_plan_under_review(
        outcome_before_findings,
        plan=plan,
        run_dir=before_dir,
        question=ctx_before.research_question,
    )
    reqs_before = human_review_requests_for_plan(
        findings=findings_before,
        plan=plan,
        require_plan_review=True,
        question=ctx_before.research_question,
    )
    assert [req.payload.get("reason") for req in reqs_before] == [
        QUESTION_REQUIREMENT_APPROVAL_STOPS["not_covered"]
    ]

    # Step 2: After adopting default handling & recording the limitation, r1 clears
    # to adopted_default_with_limitation and the plan becomes approvable.
    ctx_after = _synthetic_context(
        confirmations={_DEFAULT_HANDLING_CONFIRMATION_KEY: True}
    )
    host_facts = question_requirement_host_facts(
        context=ctx_after, plan=plan, requirements=requirements
    )
    assert any(
        fact.get("facet") == _DEFAULT_HANDLING_CONFIRMATION_KEY for fact in host_facts
    )

    after_dir = tmp_path / "after"
    after_dir.mkdir()
    outcome_after_findings = question_requirement_outcome(
        context=ctx_after,
        plan=plan,
        facts=SimpleNamespace(family_template=True, question_requirements=requirements),
        run_dir=after_dir,
        planning_contract_context="",
    )
    planning_after = json.loads(
        (after_dir / QUESTION_REQUIREMENTS_FILENAME).read_text(encoding="utf-8")
    )
    by_id = {row["id"]: row for row in planning_after["judged"]}
    assert by_id["r1"]["disposition"] == "adopted_default_with_limitation"
    assert by_id["r1"]["reason_code"] == _DEFAULT_HANDLING_LIMITATION_REASON
    assert by_id["r1"]["verified_by_host"] is True
    assert by_id["r1"]["limitation"]
    assert by_id["r2"]["disposition"] == "covered_by_default_section"
    assert planning_after["coverage"]["complete"] is True

    warning_findings = [
        f
        for f in outcome_after_findings
        if f.severity == "warning"
        and f.detail.get("reason_code") == _DEFAULT_HANDLING_LIMITATION_REASON
    ]
    assert len(warning_findings) == 1
    assert warning_findings[0].detail.get("limitation_recorded") is True

    findings_after = question_requirements_on_plan_under_review(
        outcome_after_findings,
        plan=plan,
        run_dir=after_dir,
        question=ctx_after.research_question,
    )
    reqs_after = human_review_requests_for_plan(
        findings=findings_after,
        plan=plan,
        require_plan_review=True,
        question=ctx_after.research_question,
    )
    assert [req.payload.get("reason") for req in reqs_after] == [
        "operator_plan_approval_required"
    ]

    review_record = json.loads(
        (after_dir / QUESTION_REQUIREMENTS_REVIEW_FILENAME).read_text(encoding="utf-8")
    )
    r1_row = next(row for row in review_record["judged"] if row["id"] == "r1")
    assert r1_row["disposition"] == "adopted_default_with_limitation"
    assert r1_row["limitation"]

    # Step 3: Exposure-choice items are NOT cleared by adopt_default_limitation.
    exposure_req = QuestionRequirement(
        id="r1",
        kind="analysis",
        quote="evaluate marker_alpha and biomarker_z as exposures",
        concepts=["marker_alpha", "biomarker_z"],
        analysis_exposures=["marker_alpha", "biomarker_z"],
        coverage="needs_choice",
    )
    (exp_entry,) = judge_question_requirements(
        [exposure_req],
        plan=plan,
        family_template=True,
        relatives=concept_relatives(ctx_after),
        check_gap=lambda _gap: ("unverifiable", "no check"),
        sealed=("marker_alpha", "outcome_beta"),
        adopt_default_limitation=True,
    )
    assert exp_entry.disposition == "not_covered"
    assert exp_entry.exposure_choice is not None
