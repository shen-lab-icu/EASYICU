'use strict';

const assert = require('node:assert/strict');
const path = require('node:path');
const test = require('node:test');
require('./guided_pi_module_harness.cjs');

global.window = { EU_LANG: 'en' };
for (const file of process.argv.slice(2)) require(path.resolve(file));
const modules = window.EasyICU.guidedPi;

const recommendation = {
  code: 'PLAN_DELIVERABLES_DEFAULT',
  decision_context: {
    study_revision: 2, card_sha256: 'a'.repeat(64), confirmation_source: 'system',
    recommended_option_id: 'confirm_deliverables_default', confirm_action: 'confirm_deliverables_default',
    recommendation_reason: { en: 'The request states no manuscript intent.' },
    options: [{ kind: 'decision', option_id: 'confirm_deliverables_default', recommended: true,
      label_en: 'Use recommended deliverables' }],
  },
};
const delivers = {
  requested: [], check: ['manuscript_pdf', 'references'], confirmed: false,
  recommended_default: { basis: 'no_manuscript_intent', outputs: ['result_tables', 'figures', 'methods_results_summary'] },
};

function render(code, summary, extra = {}, readiness) {
  return modules.require('confirmation').create({
    tr: en => en, esc: window.EU_HTML.esc, iconHtml: () => '', resourceButton: () => '',
    workflow: () => ({ next_action_code: code, plan_review_summary: summary, ...extra }),
    session: () => ({ archived_child_jobs: [], binding: { run_id: 'synthetic-run', study_revision: 2 } }),
    busy: () => false, sessionIsStale: () => false, runReadiness: () => readiness,
  }).workflowConfirmationHtml();
}

function enabled(html, selector) {
  // The article instructions can contain an edit button inside a hidden form section.
  const visible = html.replace(/<div data-gpi-deliverables-article hidden>[\s\S]*?<\/div>/g, '');
  return (visible.match(/<button\b[^>]*>/g) || [])
    .filter(button => button.includes(selector) && !/\s(?:disabled|hidden)\b/.test(button));
}

test('the deliverables recommendation is a single enabled C149 control, without form completion', () => {
  const html = render('host_delivery_request_ambiguous', {
    deliverables: delivers, deliverables_recommendation: recommendation,
    pending_plan_checks: [{ ...recommendation, code: 'SYNTHETIC_SCIENCE_CHECK', question: 'Confirm the definition' }],
  });
  const [button] = enabled(html, 'data-gpi-recommended-choice');
  assert.equal(enabled(html, 'data-gpi-recommended-choice').length, 1);
  assert.match(button, /data-gpi-plan-decision-option="confirm_deliverables_default"/);
  assert.match(button, /data-gpi-plan-decision-card="a+"/);
  assert.match(button, /data-gpi-plan-decision-revision="2"/);
  assert.match(button, /data-gpi-system-confirmation/);
  assert.match(html, /The request states no manuscript intent/);
  assert.match(html, /Short methods and results summary/);
  assert.match(html, /data-gpi-plan-deliverables/);
  assert.doesNotMatch(html, /data-gpi-human-stop/);
  const confirmed = render('operator_plan_approval_required', {
    deliverables: { ...delivers, check: [], confirmed: true, source: 'system_default' },
  });
  assert.match(confirmed, /System-confirmed default/);
  assert.match(confirmed, /The research request states no manuscript intent/);
});

test('each idle plan confirmation state exposes an enabled forward control', () => {
  const available = { run_id: 'synthetic-run' };
  const legacyStop = { deliverables: { requested: [], check: ['manuscript_pdf'] }, delivery_clarification: {
    type: 'human_stop', field: 'plan_deliverables', pending_fields: ['manuscript_pdf'],
    location: 'plan_review_deliverables',
  } };
  const articleConflict = { deliverables: {
    requested: ['manuscript_pdf'], article_required: true, source: 'system_default',
  } };
  const typedScienceChoice = { ...available, authorization_questions: [recommendation] };
  const revisionOnly = { ...available, forward_actions: [{ code: 'REQUESTED_CONCEPT_NO_DATA', decision_context: {
    options: [{ kind: 'prefill', option_id: 'revise_source', draft_en: 'Use a suitable source.' }],
  } }] };
  const states = [
    ['plan_ready', null],
    ['provider_ready_to_generate_plan', null],
    ['study_primary_outcome_confirmation_required', null, { unconfirmed_outcome: 'Synthetic outcome' }],
    ['target_trial_statement_needed', null],
    ['target_trial_review', null, { target_trial_card: { state: 'blocked' } }],
    ['target_trial_review', null, { target_trial_card: { state: 'stopped' } }],
    ['target_trial_plan_ready', null],
    ['operator_plan_approval_required', available],
    ['operator_plan_approval_required', null, {}, null, 'data-gpi-preparation-status-refresh'],
    ['operator_plan_approval_required', available, {}, { connect: true, reason: 'Connect.' }, 'data-gpi-config'],
    ['operator_plan_approval_required', { ...available, deferred_input_scope: {} }],
    ['plan_execution_upgrade_required', available],
    ['plan_execution_upgrade_required', available, { execution_input_available: false }, null, 'data-gpi-confirm-edit'],
    ['plan_execution_upgrade_required', available, { preparation_read_no_data: true }, { reason: 'Refresh.' }],
    ['plan_configuration_superseded', available],
    ['plan_review_not_resumable', available],
    ['scientific_plan_review_policy_stale', available],
    ['failed_pipeline_requires_fresh_plan', available],
    ['planner_checkpoint_resume_available', available],
    ['agent_plan_configuration_required', available],
    ['agent_plan_configuration_loop_stopped', available],
    ['agent_plan_revision_nonconvergent', revisionOnly, {}, null, 'data-gpi-composer-prefill'],
    ['plan_scientific_changes_required', available, {}, null, 'data-gpi-confirm-edit'],
    ['plan_scientific_changes_required', typedScienceChoice, {}, null, 'data-gpi-recommended-choice'],
    ['plan_icd_source_unverified', available],
    ['population_criterion_decision_unconfirmed', available],
    ['population_inclusion_requires_extraction', available],
    ['population_inclusion_not_applied', available],
    ['question_requirement_not_covered', available],
    ['question_requirement_capability_gap', available],
    ['question_requirements_unreadable', available],
    ['first_result_delivery_requires_article', articleConflict, {}, null, 'data-gpi-deliverables-apply'],
    ['host_delivery_request_ambiguous', legacyStop, {}, null, 'data-gpi-deliverables-apply'],
    ['host_delivery_request_ambiguous', { deliverables: delivers, deliverables_recommendation: recommendation },
      {}, null, 'data-gpi-recommended-choice'],
  ];
  const forward = [
    'data-gpi-confirm-action', 'data-gpi-recommended-choice', 'data-gpi-deliverables-apply',
    'data-gpi-stop-action', 'data-gpi-plan-decision-option', 'data-gpi-composer-prefill',
    'data-gpi-confirm-edit', 'data-gpi-config', 'data-gpi-preparation-status-refresh',
  ];
  for (const [code, summary, extra, readiness, expected] of states) {
    const html = render(code, summary, extra, readiness);
    assert.ok(forward.some(selector => enabled(html, selector).length), `No enabled plan control for ${code}`);
    if (expected) assert.ok(enabled(html, expected).length, `Missing ${expected} for ${code}`);
    if (code === 'first_result_delivery_requires_article') {
      assert.equal(enabled(html, 'data-gpi-confirm-edit').length, 0, 'The runtime conflict has one in-card remedy');
    }
  }
});
