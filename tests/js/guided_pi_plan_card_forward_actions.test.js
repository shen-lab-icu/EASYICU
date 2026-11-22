/* A stopped plan card always ends with a forward action; a card whose options only start a
   new study version does not claim that a decision is pending (S1940). */
'use strict';

const assert = require('node:assert/strict');
const path = require('node:path');

require('./guided_pi_module_harness.cjs');

global.window = { EU_LANG: 'en' };
for (const file of process.argv.slice(2)) require(path.resolve(file));

const modules = window.EasyICU.guidedPi;
const esc = window.EU_HTML.esc;

function buildCard(workflow, lang) {
  window.EU_LANG = lang;
  const tr = (en, zh) => (lang === 'zh' ? (zh || en) : en);
  const confirmation = modules.require('confirmation').create({
    tr, esc, iconHtml: () => '', resourceButton: () => '', sessionIsStale: () => false,
    workflow: () => workflow,
    session: () => ({ archived_child_jobs: [], binding: { run_id: 'run-s1940', study_revision: 2 } }),
    busy: () => false,
  });
  return confirmation.workflowConfirmationHtml();
}

const prefillOnly = {
  code: 'REQUESTED_CONCEPT_NO_DATA',
  question: 'A requested concept has no data in this source.',
  decision_context: {
    options: [{
      option_id: 'prepare_data_new_version',
      kind: 'prefill',
      label_en: 'Prepare the data, generate a new study version',
      label_zh: '补充数据，生成新的研究版本',
      effect_en: 'Put a prefilled request in the message box.',
      effect_zh: '在输入框填入请求。',
      draft_en: 'Prepare the data for the requested concept: ',
      draft_zh: '请补充所需概念的数据：',
    }],
  },
};

const workflow = {
  next_action_code: 'plan_scientific_changes_required',
  plan_review_summary: {
    run_id: 'run-s1940',
    authorization_questions: [prefillOnly],
    remediation_buckets: { runtime_capability: ['REQUESTED_CONCEPT_NO_DATA'] },
  },
};

for (const lang of ['en', 'zh']) {
  const html = buildCard(workflow, lang);
  assert.ok(html.includes('data-gpi-composer-prefill="'), `forward prefill button must render (${lang})`);
  assert.ok(
    !html.includes(lang === 'zh' ? '还需 1 项用户决定' : 'One user decision remains'),
    `a revision-only card must not claim a pending decision (${lang})`,
  );
  assert.ok(
    html.includes(lang === 'zh' ? '请选择处理方式' : 'Choose how to proceed'),
    `a revision-only card names the choice instead (${lang})`,
  );
}

// A card with a typed decision option keeps the original wording.
const decision = {
  code: 'ROBUSTNESS_AXES_TOO_NARROW',
  question: 'Keep analysis results only?',
  decision_context: {
    options: [{
      option_id: 'analysis_results_only', kind: 'decision',
      label_en: 'Analysis results only', label_zh: '只要分析结果',
      effect_en: 'Record the limitation.', effect_zh: '记录局限。',
    }],
  },
};
const decisionHtml = buildCard({
  next_action_code: 'plan_scientific_changes_required',
  plan_review_summary: { run_id: 'run-s1940', authorization_questions: [decision],
    remediation_buckets: { study_authority_change: ['ROBUSTNESS_AXES_TOO_NARROW'] } },
}, 'en');
assert.ok(decisionHtml.includes('data-gpi-plan-decision-option="analysis_results_only"'));

// A non-convergent revision still shows the review's forward actions.
const nonconvergent = {
  next_action_code: 'agent_plan_revision_nonconvergent',
  plan_review_summary: {
    run_id: 'run-s1940', authorization_questions: [],
    forward_actions: [prefillOnly],
    remediation_buckets: { agent_plan_revision: ['SOME_CODE'] },
  },
};
const nonconvergentHtml = buildCard(nonconvergent, 'en');
assert.ok(nonconvergentHtml.includes('data-gpi-composer-prefill="'), 'forward action must render on a non-convergent card');
assert.ok(nonconvergentHtml.includes('data-gpi-confirm-edit'), 'the conversation fallback stays available');

console.log('guided_pi_plan_card_forward_actions ok');
