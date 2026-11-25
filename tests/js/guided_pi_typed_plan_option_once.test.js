/* The main plan card and the timing fallback share the same generic option owner. */
'use strict';

const assert = require('node:assert/strict');
const path = require('node:path');

require('./guided_pi_module_harness.cjs');
global.window = { EU_LANG: 'en' };
for (const file of process.argv.slice(2)) require(path.resolve(file));

const optionId = 'seal_reviewed_representation';
const digest = 'a'.repeat(64);
const review = {
  run_id: 'synthetic-run',
  authorization_questions: [{
    code: 'SYNTHETIC_UNSEALED_METHOD',
    question: 'Confirm the reviewed representation?',
    decision_context: {
      study_revision: 4,
      card_sha256: digest,
      recommended_option_id: optionId,
      confirm_action: optionId,
      recommendation_reason: {
        en: 'The registered grid supports this analysis.',
        zh: '已登记的时间网格支持该分析。',
      },
      options: [{
        option_id: optionId, kind: 'decision', recommended: true,
        label_en: 'Use the fixed window', label_zh: '采用固定时间窗',
        effect_en: 'Group repeated values observed on the fixed grid.',
        effect_zh: '在固定时间网格上对重复观测值分组。',
      }],
    },
  }],
};

for (const lang of ['en', 'zh']) {
  window.EU_LANG = lang;
  const renderer = window.EasyICU.guidedPi.require('confirmation').create({
    tr: (en, zh) => lang === 'en' ? en : zh || en,
    esc: window.EU_HTML.esc,
    iconHtml: () => '', resourceButton: () => '', sessionIsStale: () => false, busy: () => false,
    workflow: () => ({ next_action_code: 'plan_scientific_changes_required', plan_review_summary: review }),
    session: () => ({ archived_child_jobs: [], binding: { run_id: review.run_id, study_revision: 4 } }),
  });
  const html = renderer.workflowConfirmationHtml();
  const buttons = [...html.matchAll(/<button[^>]*data-gpi-recommended-choice[^>]*>/g)];
  assert.equal(buttons.length, 1, 'The reviewed recommendation must appear once');
  assert.ok(buttons[0][0].includes(`data-gpi-plan-decision-card="${digest}"`));
  assert.ok(html.includes(review.authorization_questions[0].decision_context.options[0][`effect_${lang}`]));
}
