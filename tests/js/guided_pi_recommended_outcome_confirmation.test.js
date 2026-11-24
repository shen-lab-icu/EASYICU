'use strict';

const assert = require('node:assert/strict');
const path = require('node:path');

require('./guided_pi_module_harness.cjs');
global.window = { EU_LANG: 'en' };
for (const file of process.argv.slice(2)) require(path.resolve(file));

const modules = window.EasyICU.guidedPi;
const esc = window.EU_HTML.esc;
const scope = 'study_primary_outcome_scope_required';
const confirm = 'confirm_recommended_outcome';
const recommendationReason = {
  en: 'Recommended because the selected data records in-hospital death.',
  zh: '所选数据记录了院内死亡，因此推荐此定义。',
};
let workflow = {
  next_action_code: scope,
  outcome_confirmation: {
    code: scope, outcome: 'Mortality status', recommended_concept: 'death',
    forward_action: confirm, recommendation_reason: recommendationReason,
    scope_options: [
      { concept: 'death', label_en: 'In-hospital death', label_zh: '院内死亡' },
      { concept: 'icu_death', label_en: 'ICU death', label_zh: 'ICU 死亡' },
    ],
  },
};
const ready = { next_action_code: 'provider_ready_to_generate_plan' };
const session = { session_id: 'synthetic-session', binding: { study_context_id: 'synthetic-study', study_revision: 3 } };
const calls = [];
let busy = false;
const host = {
  tr: (en, zh) => window.EU_LANG === 'zh' ? zh : en,
  esc, iconHtml: () => '', resourceButton: () => '',
  workflow: () => workflow, session: () => session, projectId: () => 'synthetic-project',
  busy: () => busy, sessionIsStale: () => false, setBusy: value => { busy = value; },
  render: () => {}, refreshSession: async () => { session.binding.study_revision += 1; },
  loadWorkflow: async () => { workflow = ready; },
  setError: error => { if (error) throw new Error(error); }, errorText: error => error.message,
  watchChildJob: () => {},
  api: () => ({
    confirmPiCopilotPrimaryOutcome: async (_sessionId, body) => {
      assert.equal(body.expected_revision, 3);
      calls.push(body.option_id);
    },
    loadStudyContext: async () => ({ question: 'Does marker Zeta predict mortality?', data_source: { path: 'synthetic-source' } }),
    startAgentRun: async () => { calls.push('plan'); return { job_id: 'synthetic-job' }; },
  }),
};

async function check() {
  const renderer = modules.require('confirmation').create(host);
  const html = renderer.workflowConfirmationHtml();
  const button = html.match(/<button class="btn primary sm"[^>]*data-gpi-plan-decision-option="([^"]+)"/);
  assert.ok(button, 'a primary outcome confirmation button is rendered');
  assert.ok(html.includes(recommendationReason.en), 'the source capability reason is visible');
  assert.ok(html.includes('data-gpi-plan-decision-option="icu_death"'), 'ICU death stays available');
  window.EU_LANG = 'zh';
  assert.ok(renderer.workflowConfirmationHtml().includes(recommendationReason.zh), 'the reason is localized');
  window.EU_LANG = 'en';

  await modules.require('planActions').create(host).confirmDecision({ decision_code: scope, option_id: button[1] });
  assert.deepEqual(calls, [`${confirm}:death`, 'plan'], 'one confirmation click starts planning once');

  workflow = {
    next_action_code: scope,
    outcome_confirmation: { code: scope, outcome: 'Mortality status', scope_options: [], forward_action: 'begin_local_selection' },
  };
  assert.match(renderer.workflowConfirmationHtml(), /class="btn primary sm"[^>]*data-gpi-data-source-action="begin_local_selection"/);
}

check().catch(error => {
  process.stderr.write(`${error.stack}\n`);
  process.exitCode = 1;
});
