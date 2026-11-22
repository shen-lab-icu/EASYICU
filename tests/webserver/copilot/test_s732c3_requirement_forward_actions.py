"""Synthetic mixed and arrangement-only requirement review regressions."""
from easyicu.research_agent.planning.question_requirements import QUESTION_REQUIREMENTS_REVIEW_FILENAME
from easyicu.webserver.pi_copilot.question_requirement_notes import project_question_requirement_notes


def _notes(rows, unstated=()):
    return project_question_requirement_notes({QUESTION_REQUIREMENTS_REVIEW_FILENAME: {
        'judged_on_plan_under_review': True, 'route': 'family_template',
        'judged': rows, 'unstated': list(unstated),
    }})


def _uncovered(item, **extra):
    return {'id': item, 'kind': 'analysis', 'quote': 'Synthetic requested analysis',
            'disposition': 'not_covered', 'verified_by_host': True, **extra}


def test_mixed_unmet_requirements_prioritize_capability_gap_without_default():
    notes = _notes([
        _uncovered('r1', exposure_choice={'primary_exposure': 'marker_a', 'additional_exposures': ['marker_b']}),
        _uncovered('r2', kind='cohort_accounting'),
        _uncovered('r3', kind='analysis'),
        {'id': 'r4', 'kind': 'analysis', 'quote': 'Synthetic multiple exposure model',
         'disposition': 'capability_gap', 'verified_by_host': True},
    ])
    forward = notes['forward_decision']
    assert forward['code'] == 'QUESTION_REQUIREMENT_CAPABILITY_GAP'
    options = {option['option_id'] for option in forward['decision_context']['options']}
    assert {'confirm_capability_gap_continue', 'downgrade_to_analysis_results_only', 'change_research_question'} <= options
    assert not any(option.startswith('adopt_default') for option in options)


def test_multiple_arrangements_have_revision_action_when_no_arrangement_offer_is_possible():
    choice = {'primary_exposure': 'marker_a', 'additional_exposures': ['marker_b']}
    notes = _notes([_uncovered('r1', exposure_choice=choice),
                    _uncovered('r2', exposure_choice=choice)])
    forward = notes['forward_decision']
    assert forward['code'] == 'QUESTION_REQUIREMENT_NOT_COVERED'
    assert any(option['kind'] == 'prefill' for option in forward['decision_context']['options'])
    assert not any(option['option_id'].startswith('adopt_default') for option in forward['decision_context']['options'])


def test_survival_review_exposes_gap_action_and_unsealed_owner_choices():
    from easyicu.webserver.pi_copilot.plan_decisions import blocker_forward_action_item

    notes = _notes([
        _uncovered('r1', quote='Synthetic duration requirement'),
        {'id': 'r2', 'kind': 'analysis', 'quote': 'Synthetic time-varying requirement',
         'disposition': 'capability_gap', 'verified_by_host': True},
    ])
    forward = notes['forward_decision']
    assert forward['code'] == 'QUESTION_REQUIREMENT_CAPABILITY_GAP'
    assert not any(option['option_id'].startswith('adopt_default')
                   for option in forward['decision_context']['options'])
    owner = blocker_forward_action_item(
        {'code': 'SURVIVAL_LANDMARK_OWNER_NOT_SEALED', 'severity': 'blocker',
         'remediation': 'Revise the synthetic survival design.'},
        plan={'steps': [{'method': 'synthetic'}]}, study={})
    assert owner and {option['option_id'] for option in owner['decision_context']['options']} == {
        'supply_survival_landmark_coordinates', 'use_alternative_outcome_design'}


def test_single_arrangement_with_unstated_concept_can_request_revision():
    choice = {'primary_exposure': 'marker_a', 'additional_exposures': ['marker_b']}
    notes = _notes([_uncovered('r1', exposure_choice=choice)],
                   unstated=[{'concepts': ['marker_c'], 'evidence': 'Synthetic concept'}])
    assert [option['option_id'] for option in notes['forward_decision']['decision_context']['options']] == ['regenerate_plan']


def test_unknown_kind_still_offers_a_nonwaiving_revision():
    notes = _notes([_uncovered('r1', kind='custom_synthetic', reason_code='question_requirement_kind_unknown')])
    assert [option['option_id'] for option in notes['forward_decision']['decision_context']['options']] == ['regenerate_plan']


def test_gap_without_identifier_never_offers_a_default_for_other_unmet_requirements():
    notes = _notes([_uncovered('r1'), {'kind': 'analysis', 'quote': 'Synthetic unsupported method',
                                      'disposition': 'capability_gap'}])
    assert [option['option_id'] for option in notes['forward_decision']['decision_context']['options']] == ['regenerate_plan']
