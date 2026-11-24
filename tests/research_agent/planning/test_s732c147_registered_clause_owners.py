"""Coverage for the host's registered audit and grouped descriptive products."""

import json

import pytest

from easyicu.research_agent.planning.question_requirements import (
    QuestionRequirement,
    judge_question_requirements,
)
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, MeasurementAuditSpec


def _judge(requirement, *steps):
    plan = AnalysisPlan(
        research_question=requirement.quote,
        steps=list(steps),
        display_labels={"return_event": "复诊"},
    )
    return judge_question_requirements(
        [requirement],
        plan=plan,
        question=plan.research_question,
        family_template=True,
        relatives=lambda name: frozenset({name}),
        check_gap=lambda _: pytest.fail("unexpected gap"),
    )[0]


def test_generic_missingness_audit_uses_the_registered_missingness_product():
    requirement = QuestionRequirement(
        id="r1",
        kind="measurement_audit",
        quote="重点审计缺失",
        concepts=["signal_q", "return_event"],
        coverage="plan",
    )
    audit = AnalysisStep(
        step_id="audit",
        intent="Report recorded signal missingness.",
        method="missing_data",
        inputs=["artifact:analysis_cohort", "signal_q"],
        expected_outputs=["table:signal_audit"],
        measurement_audit_spec={
            "products": [{"product_id": "signal_audit", "audit": "missingness_profile"}],
        },
    )

    judgment = _judge(requirement, audit)

    assert judgment.disposition == "covered"
    assert judgment.owner_step_ids == ("audit",)
    named = requirement.model_copy(update={"quote": "Audit missingness for return_event"})
    assert _judge(named, audit).disposition == "not_covered"
    unrelated = audit.model_copy(update={"measurement_audit_spec": None})
    assert _judge(requirement, unrelated).disposition == "not_covered"
    process_only = audit.model_copy(update={
        "measurement_audit_spec": MeasurementAuditSpec.model_validate({
            "products": [{"product_id": "signal_audit", "audit": "measurement_process"}],
        }),
    })
    assert _judge(requirement, process_only).disposition == "not_covered"


def test_subtype_comparison_binds_features_and_outcome_to_the_grouped_roster():
    features = "比较各亚型的临床特征"
    outcome = "与复诊情况"
    requirement = QuestionRequirement(
        id="r1",
        kind="analysis",
        quote=features + outcome,
        clauses=[features, outcome],
        concepts=["signal_q", "return_event"],
        coverage="plan",
    )
    rows = [
        {
            "name": name,
            "variable_kind": kind,
            "summary": summary,
            "test": "none_descriptive_smd_only",
            **({"levels": [0, 1]} if kind == "categorical" else {}),
        }
        for name, kind, summary in (
            ("signal_q", "continuous", "median_iqr"),
            ("return_event", "categorical", "count_percent"),
        )
    ]
    grouped = AnalysisStep(
        step_id="profiles",
        scientific_action_id="phenotyping.outcome_by_cluster",
        planned_analysis_role="secondary",
        method="descriptive_outcome_by_cluster",
        intent="Describe clinical features and return events by frozen subtype.",
        inputs=["artifact:analysis_cohort", "table:phenotype_assignments", "episode", "signal_q", "return_event"],
        expected_outputs=["table:outcome_by_cluster"],
        phenotype_comparison_spec={
            "identity_column": "episode",
            "variables": rows,
            "outcome_columns": ["return_event"],
        },
    )

    judgment = _judge(requirement, grouped)

    assert judgment.disposition == "covered"
    assert judgment.owner_step_ids == ("profiles",)
    assert [clause["disposition"] for clause in judgment.clauses] == ["covered", "covered"]
    generic_read = grouped.model_copy(update={"phenotype_comparison_spec": None})
    assert _judge(requirement, generic_read).disposition == "not_covered"
    ungrouped = grouped.model_copy(update={
        "inputs": [name for name in grouped.inputs if name != "table:phenotype_assignments"],
    })
    assert _judge(requirement, ungrouped).disposition == "not_covered"
    changed_outcome = requirement.model_copy(update={
        "quote": features + "与院内死亡情况",
        "clauses": [features, "与院内死亡情况"],
    })
    assert _judge(changed_outcome, grouped).disposition == "not_covered"
    audit = AnalysisStep(
        step_id="audit",
        intent="Audit missingness in the recorded inputs.",
        inputs=["artifact:analysis_cohort", "signal_q", "return_event"],
        expected_outputs=["table:signal_audit"],
        measurement_audit_spec={
            "products": [{"product_id": "signal_audit", "audit": "missingness_profile"}],
        },
    )
    independent_check = "and audit missingness"
    separate_check = requirement.model_copy(update={
        "quote": f"{features}, {independent_check}",
        "clauses": [features, independent_check],
    })
    assert _judge(separate_check, grouped, audit).owner_step_ids == ("profiles", "audit")


def test_restores_invalid_sentence_when_covered_quotes_account_for_every_clause(tmp_path):
    from types import SimpleNamespace

    from easyicu.research_agent.orchestration.progressive_planning import question_requirement_outcome
    from easyicu.research_agent.orchestration.workflow import (
        human_review_requests_for_plan,
        planning_repair_prompt,
        run_plan_with_repairs,
    )
    from easyicu.research_agent.planning.question_requirements import (
        INVALID_REQUIREMENT_CLAUSES,
        QUESTION_REQUIREMENTS_REVIEW_FILENAME,
    )
    from easyicu.research_agent.schema import CohortDescriptor, ResearchContext

    first = "Audit missingness for signal_q"
    second = "Audit measurement for signal_q"
    step = AnalysisStep(
        step_id="audit",
        intent="Audit recorded signal availability.",
        method="missing_data",
        inputs=["artifact:analysis_cohort", "signal_q"],
        expected_outputs=["table:signal_audit"],
        measurement_audit_spec={
            "products": [{"product_id": "signal_audit", "audit": "measurement_missingness"}],
        },
    )

    def review(folder, question):
        context = ResearchContext(
            research_question=question,
            cohort=CohortDescriptor(cohort_name="synthetic", database="synthetic", n_stays=0),
            variables=[],
        )

        def requirement(quote, *, id, kind, **fields):
            return QuestionRequirement(
                id=id, quote=quote, kind=kind, coverage="plan", concepts=["signal_q"], **fields
            )

        invalid = requirement(question, id="r1", kind="analysis", extraction_issue=INVALID_REQUIREMENT_CLAUSES)
        revised = [
            requirement(first, id="r2", kind="measurement_audit"),
            requirement(second, id="r3", kind="measurement_audit"),
        ]
        plan = AnalysisPlan(research_question=question, steps=[step])
        drafts = iter([[invalid], revised, revised])

        def draft():
            planning_repair_prompt()
            facts = SimpleNamespace(family_template=True, question_requirements=next(drafts))
            findings = question_requirement_outcome(context=context, plan=plan, run_dir=folder, facts=facts)
            return human_review_requests_for_plan(
                findings=findings,
                plan=plan,
                question=question,
                require_plan_review=True,
                evidence=SimpleNamespace(root=folder, records=lambda: ()),
            )

        folder.mkdir()
        requests, _ = run_plan_with_repairs(draft, check_failure=lambda _: {}, notify=lambda _: None)
        rows = json.loads((folder / QUESTION_REQUIREMENTS_REVIEW_FILENAME).read_text())["judged"]
        row, = (row for row in rows if row["quote"] == question)
        return row, requests

    row, requests = review(tmp_path / "complete", f"{first}, and {second}")
    assert row["disposition"] == "covered"
    assert row["restored_by_host"] is True
    assert row["owner_step_ids"] == ["audit"]
    assert not any(request.payload.get("approval_allowed") is False for request in requests)
    missing, _ = review(tmp_path / "missing", f"{first}, replicate calibration, and {second}")
    assert missing["disposition"] == "not_covered"
