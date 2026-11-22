"""The reviewed and reported scope follows each typed outcome in the question."""

import json

import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.orchestration.scientific_plan_review_gate import (
    persist_or_validate_scientific_plan_review,
    scientific_plan_review_finding,
)
from easyicu.research_agent.orchestration.workflow import human_review_requests_for_plan
from easyicu.research_agent.planning.question_requirements import (
    QUESTION_REQUIREMENTS_REVIEW_FILENAME,
)
from easyicu.research_agent.planning.scientific_review import build_plan_scientific_review
from easyicu.research_agent.reporting.manuscript_method_facts import place_manuscript_method_facts
from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values
from easyicu.research_agent.reporting.plan_review_limitations import (
    audit_bound_plan_review_limitations,
    writer_plan_review_limitations,
)
from easyicu.research_agent.schema import (
    AnalysisPlan, AnalysisStep, CohortDescriptor, ConceptDescriptor, EndpointSpec,
    ResearchContext, UserPreferences, VariableRole,
)
from easyicu.webserver.pi_copilot.question_requirement_notes import project_question_requirement_notes

PRIMARY = 'signal_flag'
SECONDARY = 'recovery_span'
QUESTION = 'Is index band associated with signal flag and recovery span?'
OWNER = 'scientific_runtime_contract:' + 'a' * 64


def _case(*, confirmed=False, include_secondary=False, analysis_only=False):
    confirmations = {
        'plan_capability_gap_confirmed': confirmed,
        'plan_capability_analysis_only': analysis_only,
        'plan_robustness_analysis_only': True,
    }
    context = ResearchContext(
        research_question=QUESTION,
        cohort=CohortDescriptor(
            database='synthetic', cohort_name='synthetic', n_stays=100,
            requested_outcome_columns=[PRIMARY, SECONDARY],
            outcome_columns=[PRIMARY, SECONDARY],
        ),
        variables=[
            ConceptDescriptor(name='index_band', role=VariableRole.OTHER, dtype='int64'),
            ConceptDescriptor(name=PRIMARY, description='Recorded signal flag at follow-up',
                              role=VariableRole.OUTCOME, dtype='int64'),
            ConceptDescriptor(name=SECONDARY, role=VariableRole.OUTCOME, dtype='float64'),
        ],
        primary_exposure='index_band', target_outcome=PRIMARY,
        endpoint=EndpointSpec(name=PRIMARY, kind='binary', absence_semantics='no_absent_rows', levels=[0, 1]),
        user_preferences=UserPreferences(data_constraints=json.dumps({'confirmations': confirmations})),
    )
    primary = AnalysisStep(
        step_id='primary_model', planned_analysis_role='primary',
        intent='Fit the typed primary endpoint.', method='native_association',
        inputs=['index_band', PRIMARY],
        expected_outputs=['table:adjusted_association_estimates'],
        icu_rule_refs=[OWNER], runtime_outcome_contract={'owner_ref': OWNER, 'outcomes': [PRIMARY]},
    )
    trend = AnalysisStep(
        step_id='secondary_trend', planned_analysis_role='secondary',
        intent='Compare the requested endpoints across index bands.',
        method='ordinal_stratified_descriptive_analysis', scientific_action_id='association.ordinal_trend',
        inputs=['index_band', PRIMARY, SECONDARY, 'cohort:analysis_set', 'table:adjusted_association_estimates'],
        expected_outputs=['table:ordinal_trend'],
    )
    secondary = AnalysisStep(
        step_id='secondary_model', planned_analysis_role='secondary',
        intent='Fit the secondary outcome model.', method='native_association',
        inputs=['index_band', SECONDARY], expected_outputs=['table:secondary_estimates'],
        icu_rule_refs=[OWNER], runtime_outcome_contract={'owner_ref': OWNER, 'outcomes': [SECONDARY]},
    )
    candidate = {
        'analysis_type': 'association_study',
        'estimand': 'Association across index bands',
        'time_zero': 'At observation start',
        'observation_window': 'During recorded follow-up',
        'primary_method': 'Native association',
        'required_variables': ['index_band', PRIMARY],
        'assumptions': ['The observation start is known.'],
        'novelty_positioning': 'Compare with published designs.',
        'figure_role': 'Display estimates by band.',
        'supports': 'Observed associations.',
        'cannot_prove': 'Effects of intervention.',
        'decision_reason': 'The design fits the requested scope.',
        'reviewable_plan': ['Use the typed endpoint owner.'],
    }
    selection = {
        'execution_tier': 'first_result',
        'candidates': [
            {**candidate, 'design_id': 'selected_design', 'disposition': 'selected'},
            {**candidate, 'design_id': 'alternative_design', 'disposition': 'rejected',
             'estimand': 'Association between extreme index bands'},
        ],
    } if analysis_only else None
    return context, AnalysisPlan(
        research_question=QUESTION, analysis_type='association_study',
        steps=[primary, trend, *([secondary] if include_secondary else [])],
        design_selection=selection,
    )


def _bind_review(tmp_path, review):
    store = EvidenceStore(tmp_path, enforcement_mode='strict')
    persist_or_validate_scientific_plan_review(run_dir=tmp_path, evidence=store, current_review=review)
    return store


def test_unowned_secondary_outcome_is_blocked_and_has_the_capability_gap_actions(tmp_path):
    context, plan = _case()
    review = build_plan_scientific_review(context=context, plan=plan)
    assert review.facts['missing_model_outcomes'] == [SECONDARY]
    assert not review.approval_allowed
    assert any(f.code == 'QUESTION_REQUIREMENT_CAPABILITY_GAP' and f.requires_user_authorization
               for f in review.findings)
    store = _bind_review(tmp_path, review)
    requests = human_review_requests_for_plan(
        findings=[scientific_plan_review_finding(review)], plan=plan, evidence=store,
        require_plan_review=True, question=QUESTION,
    )
    assert any(request.payload['reason'] == 'question_requirement_capability_gap' for request in requests)
    assert all(request.payload['approval_allowed'] is False for request in requests)
    record = json.loads((tmp_path / QUESTION_REQUIREMENTS_REVIEW_FILENAME).read_text())
    assert any(row['concepts'] == [PRIMARY] and row['disposition'] == 'covered' for row in record['judged'])
    notes = project_question_requirement_notes({
        QUESTION_REQUIREMENTS_REVIEW_FILENAME: {**record, 'judged_on_plan_under_review': True},
    })
    gap = next(item for item in notes['items'] if item['disposition'] == 'capability_gap')
    assert gap['quote'] == 'recovery span'
    assert {option['option_id'] for option in notes['forward_decision']['decision_context']['options']} == {
        'confirm_capability_gap_continue', 'downgrade_to_analysis_results_only', 'change_research_question',
    }


def test_secondary_typed_owner_completes_the_question_and_its_result_must_be_reported(tmp_path):
    context, plan = _case(include_secondary=True)
    review = build_plan_scientific_review(context=context, plan=plan)
    assert review.facts['missing_model_outcomes'] == []
    secondary = next(row for row in review.facts['requested_outcome_requirements'] if row['concept'] == SECONDARY)
    assert secondary['owner_step_ids'] == ['secondary_model']
    from easyicu.research_agent.reporting.plan_review_limitations import audit_reported_review_outcomes

    store = _bind_review(tmp_path, review)
    for step, evidence_id in (('primary_model', 'signal_summary'), ('secondary_model', 'recovery_summary')):
        path = tmp_path / f'{evidence_id}.json'
        path.write_text(json.dumps({'status': 'ok'}))
        store.register_file(
            kind='statistic', source_path=path, description='Synthetic result receipt',
            evidence_id=evidence_id, producer='synthetic', produced_by_step=step,
        )

    def audit(scaffold):
        bound = store.bind_manuscript(scaffold)
        return audit_reported_review_outcomes(
            bound, root=tmp_path, review_records=store.records(), verified_result_records=store.records,
        )

    primary = '## Results\n\nSignal flag results {evidence:signal_summary}.\n'
    assert audit(primary).detail['outcomes'] == ['recovery span']
    assert audit(primary + '\nRecovery span results {evidence:signal_summary}.\n') is not None
    assert audit(primary + '\nRecovery span was not analysed {evidence:recovery_summary}.\n') is not None
    assert audit(primary + '\nRecovery span results {evidence:recovery_summary}.\n') is None


@pytest.mark.parametrize('analysis_only', [False, True])
def test_accepted_omission_remains_partial_and_is_bound_into_limitations(tmp_path, analysis_only):
    context, plan = _case(confirmed=not analysis_only, analysis_only=analysis_only)
    review = build_plan_scientific_review(context=context, plan=plan)
    assert review.facts['missing_model_outcomes'] == [SECONDARY]
    assert not any(f.code == 'REQUESTED_OUTCOME_COVERAGE_INCOMPLETE' for f in review.findings)
    assert review.approval_allowed
    store = _bind_review(tmp_path, review)
    requests = human_review_requests_for_plan(
        findings=[scientific_plan_review_finding(review)], plan=plan, evidence=store,
        require_plan_review=True, question=QUESTION,
    )
    assert [request.payload['reason'] for request in requests] == ['operator_plan_approval_required']
    record = json.loads((tmp_path / QUESTION_REQUIREMENTS_REVIEW_FILENAME).read_text())
    notes = project_question_requirement_notes({
        QUESTION_REQUIREMENTS_REVIEW_FILENAME: {**record, 'judged_on_plan_under_review': True},
    })
    assert not notes.get('forward_decision')
    facts, failure = writer_plan_review_limitations(store)
    assert failure is None
    partial = next(fact for fact in facts if 'recovery span' in fact.text)
    assert 'partially answers' in partial.text and 'was not analysed' in partial.text
    draft = '## Abstract\n\n## Limitations\n'
    missing = audit_bound_plan_review_limitations(draft, evidence=store, per_step_records=[])
    assert missing is not None and missing.severity == 'error'
    scaffold, _ = place_manuscript_method_facts(draft, facts)
    safe, removed = store.enforce_evidence_bound_scaffold(scaffold, per_step_records=[])
    assert not removed
    bound = store.bind_manuscript(safe, per_step_records=[])
    _, _, untraced = bind_numeric_values(bound, evidence=store, per_step_records=[])
    assert not untraced
    assert audit_bound_plan_review_limitations(bound, evidence=store, per_step_records=[]) is None
    qualified = bound.replace('## Abstract\n', '## Abstract\n\nRecovery span was not analysed.\n')
    assert audit_bound_plan_review_limitations(qualified, evidence=store, per_step_records=[]) is None
    for claim in ('We studied signal flag and recovery-span.', 'We studied both outcomes.'):
        conflicting = bound.replace('## Abstract\n', f'## Abstract\n\n{claim}\n')
        finding = audit_bound_plan_review_limitations(conflicting, evidence=store, per_step_records=[])
        assert finding is not None and finding.severity == 'error'


def test_other_unanswered_requirements_in_an_approved_review_are_also_bound(tmp_path):
    context, plan = _case(include_secondary=True)
    review = build_plan_scientific_review(context=context, plan=plan)
    review = review.model_copy(update={
        'facts': {**review.facts, 'unanswered_question_requirements': [
            {'id': 'r1', 'quote': 'compare the supplemental calibration curves', 'disposition': 'not_covered'},
            {'id': 'r2', 'quote': 'check the supplemental measurement archive', 'disposition': 'capability_gap'},
        ]},
    })
    assert review.approval_allowed
    store = _bind_review(tmp_path, review)
    facts, failure = writer_plan_review_limitations(store)
    assert failure is None
    partial = [fact for fact in facts if 'partially answers' in fact.text]
    assert len(partial) == 2
    scaffold, _ = place_manuscript_method_facts('## Limitations\n', facts)
    safe, removed = store.enforce_evidence_bound_scaffold(scaffold, per_step_records=[])
    assert not removed
    bound = store.bind_manuscript(safe, per_step_records=[])
    assert audit_bound_plan_review_limitations(bound, evidence=store, per_step_records=[]) is None
    without_one = bound.replace(store.bind_manuscript(partial[0].scaffold, per_step_records=[]), '')
    assert audit_bound_plan_review_limitations(without_one, evidence=store, per_step_records=[]) is not None
