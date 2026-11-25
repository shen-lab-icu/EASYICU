'use strict';

const assert = require('node:assert/strict');
const path = require('node:path');
const test = require('node:test');
require('./guided_pi_module_harness.cjs');

global.window = { EU_LANG: 'zh' };
for (const file of process.argv.slice(2)) require(path.resolve(file));
const modules = window.EasyICU.guidedPi;
const tr = (en, zh) => zh;

function card(summary, code = 'plan_execution_upgrade_required') {
  return modules.require('confirmation').create({
    tr, esc: window.EU_HTML.esc, iconHtml: () => '', resourceButton: () => '',
    workflow: () => ({ next_action_code: code, plan_review_summary: summary }),
    session: () => ({ archived_child_jobs: [], binding: { run_id: 'synthetic-run', study_revision: 4 } }),
    busy: () => false, sessionIsStale: () => false,
  }).workflowConfirmationHtml();
}

const decision = {
  code: 'population_criterion_decision_unconfirmed',
  question: 'Choose a missing-value policy',
  decision_context: {
    confirmation_source: 'system', card_sha256: 'a'.repeat(64), recommended_option_id: 'complete_case', confirm_action: 'complete_case',
    recommendation_reason: { en: 'Retain criterion semantics.', zh: '保留条件的含义。' },
    options: [{ option_id: 'complete_case', kind: 'decision', recommended: true, label_en: 'Exclude missing values', label_zh: '排除缺失值' }],
  },
};
test('the missing-value recommendation renders once', () => {
  const populationCard = card({ authorization_questions: [decision] }, 'plan_scientific_changes_required');
  assert.equal(Array.from(populationCard.matchAll(/data-gpi-recommended-choice/g)).length, 1);
  assert.equal(Array.from(populationCard.matchAll(/确认：排除缺失值/g)).length, 1);
});

test('the subtype scope shows a covered part and open work', () => {
  const coverage = card({ question_requirements: {
    status: 'shown', judged_on_plan_under_review: true,
    items: [{ disposition: 'not_covered', kind: 'phenotyping', quote: '识别亚型并比较结局', open_item: {
      covered_part: { en: 'The plan includes subtype identification.', zh: '计划包含亚型识别。' },
      reason: { en: 'The full scope requires further verification.', zh: '完整范围仍需核验。' },
    } }],
  } });
  assert.match(coverage, /计划包含亚型识别/);
  assert.match(coverage, /待解决事项.*完整范围仍需核验/);
  assert.doesNotMatch(coverage, /这份计划没有回答/);
});

test('a recommended check is actionable and an advisory check leaves preparation available', () => {
  const checks = card({ pending_plan_checks: [
    { ...decision, code: 'QUESTION_PLAN_CHECK_R1', question_zh: '核对定义' },
    { code: 'QUESTION_PLAN_CHECK_R2', question: '核对估计角色', advisory: {
      field: 'estimate_roles', allowed_values: ['primary', 'sensitivity'], location: 'plan_revision_conversation',
    } },
  ] });
  assert.match(checks, /data-gpi-recommended-choice[^>]+QUESTION_PLAN_CHECK_R1/);
  assert.match(checks, /data-gpi-system-confirmation[^>]+QUESTION_PLAN_CHECK_R1/);
  assert.match(checks, /data-gpi-confirm-action>/);
});


test('a deliverable authority stop offers one concrete form submission path', () => {
  const summary = {
    deliverables: { check: ['manuscript_pdf', 'references'], requested: [] },
    delivery_clarification: {
      type: 'human_stop', field: 'plan_deliverables', pending_fields: ['manuscript_pdf', 'references'],
      allowed_values: ['yes', 'no'], location: 'plan_review_deliverables',
    },
  };
  const html = card(summary, 'host_delivery_request_ambiguous');
  assert.match(html, /data-gpi-human-stop="plan_deliverables"/);
  assert.match(html, /PDF[^<]*参考文献[^<]*是[^<]*否/);
  assert.match(html, /data-gpi-deliverables-apply>/);
  assert.doesNotMatch(html, /data-gpi-confirm-action/);

  const fields = ['manuscript_pdf', 'article_preview', 'references'].map(name => ({
    name, value: name === 'article_preview' ? 'no' : '',
    dataset: { gpiDeliverableOriginal: name === 'article_preview' ? 'no' : '' },
  }));
  const submit = { disabled: false };
  const form = {
    querySelectorAll: () => fields,
    querySelector: selector => selector === '[data-gpi-deliverables-apply]' ? submit : { hidden: true },
    hasAttribute: attribute => attribute === 'data-gpi-human-stop',
    closest: () => null,
  };
  const select = modules.require('planActions').deliverableSelection;
  assert.equal(select(form), null);
  assert.equal(submit.disabled, false);
  fields[0].value = 'yes';
  fields[2].value = 'yes';
  assert.deepEqual(select(form), {
    requested: ['manuscript_pdf', 'references'], excluded: [], deferred: [],
  });
});



test('an approval temporarily held for missing review authority offers refresh', () => {
  const html = card(null, 'operator_plan_approval_required');
  assert.match(html, /data-gpi-confirm-action disabled/);
  assert.match(html, /data-gpi-preparation-status-refresh[^>]*>刷新方案审阅/);
});
