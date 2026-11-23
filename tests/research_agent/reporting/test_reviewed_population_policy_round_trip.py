"""A registered approval retains the compiled population and its concept scope."""

import json

import pytest
from pydantic import ValidationError

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.authority.plan_lifecycle import (
    ApprovedExecutablePlan,
    NormalizedPlan,
    ProposedPlan,
    persist_approved_executable_plan,
)
from easyicu.research_agent.authority.plan_review import PlanReviewAuthority
from easyicu.research_agent.planning.cohort_contract import (
    cohort_concept_id_scope,
    concept_id_exists,
    sealed_cohort_concept_ids,
)
from easyicu.research_agent.planning.population_compile import compile_population
from easyicu.research_agent.planning.population_spec import PopulationSpec, population_missing_policy_keys
from easyicu.research_agent.reporting.manuscript_method_facts import registered_sentence_facts
from easyicu.research_agent.schema import (
    AnalysisPlan,
    CohortDescriptor,
    ConceptDescriptor,
    ResearchContext,
    UserPreferences,
)


@pytest.mark.parametrize(("choice", "policy"), [
    ("complete_case", "exclude"),
    ("treat_as_not_met", "retain"),
    ("stop", "stop"),
])
def test_reviewed_policy_round_trips_into_registered_manuscript_facts(tmp_path, choice, policy):
    question = "Describe stays after excluding those with an observed synthetic flag."
    column = "synthetic_eligibility_flag"
    spec = PopulationSpec.model_validate({"criteria": [{
        "id": "c1", "kind": "condition_present", "source": "question",
        "quote": "excluding those with an observed synthetic flag", "role": "exclude",
        "concepts_all_of": [column], "window": {"start_hours": 0, "end_hours": 24},
    }]})
    key = population_missing_policy_keys(spec.criteria[0], question)[choice]
    context = ResearchContext(
        research_question=question,
        cohort=CohortDescriptor(cohort_name="synthetic", database="miiv", n_stays=10),
        variables=[ConceptDescriptor(
            name=column, role="other", dtype="int64", analysis_window="icu_admission[0,24]h",
            observed_domain={"is_binary": True, "levels": [0, 1]},
        )],
        user_preferences=UserPreferences(data_constraints=json.dumps({"confirmations": {key: True}})),
    )

    compiled = compile_population(spec, context)
    resolved_spec = PopulationSpec(criteria=[compiled.criteria[0].criterion])
    round_trip = PopulationSpec.model_validate_json(resolved_spec.model_dump_json())
    cohort = compile_population(round_trip, context).cohort_definition()
    assert round_trip.criteria[0].missing_policy == policy
    assert cohort.exclusion[0].missing_policy == policy
    assert cohort == compiled.cohort_definition()

    concept_ids = sealed_cohort_concept_ids(context)
    with cohort_concept_id_scope(concept_ids):
        plan = AnalysisPlan(
            research_question=question, analysis_type="descriptive_epidemiology", steps=[],
            cohort=cohort.plan_dict(),
        )
    normalized = NormalizedPlan.create(
        proposed=ProposedPlan.create(plan=plan, source="synthetic", cohort_concept_ids=concept_ids),
        plan=plan, transformation_receipts=(),
    )
    approved = ApprovedExecutablePlan.create(
        normalized=normalized, plan_review_authority=PlanReviewAuthority.create(plan=plan),
        decision_set_sha256="a" * 64,
    )
    evidence = EvidenceStore(tmp_path)
    path = persist_approved_executable_plan(run_dir=tmp_path, evidence=evidence, approved=approved)
    restored = ApprovedExecutablePlan.model_validate_json(path.read_bytes()).analysis_plan()
    assert restored.cohort == cohort
    assert not concept_id_exists(column)

    try:
        facts = registered_sentence_facts(evidence, [])
    except ValidationError as exc:
        assert exc.errors(include_input=False)[0]["loc"] == ("cohort",)
        pytest.fail("the registered plan reader rejected the approved cohort", pytrace=False)
    assert facts.coordinates["design"].record.field == "plan_payload.analysis_type"
    assert not concept_id_exists(column)
