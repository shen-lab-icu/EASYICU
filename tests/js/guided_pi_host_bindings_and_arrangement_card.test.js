/* The plan card lists host-derived covariate bindings for review and offers the typed roster/covariate decisions (U28). */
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


const arrangement = {
  code: 'ROSTER_ARRANGEMENT_CHOICE',
  question: 'How should the two related columns be arranged?',
  decision_context: {
    decision_code: 'ROSTER_ARRANGEMENT_CHOICE', card_sha256: 'a'.repeat(64),
    options: [{
      option_id: 'analyse_both', kind: 'decision',
      label_en: 'Analyse both', label_zh: '两者都分析',
      effect_en: 'Keep both columns.', effect_zh: '保留两列。',
    }],
  },
};
const bindings = [
  { declared: 'syn_cov', materialized: 'syn_cov_col', source: 'host_derived', resolution_basis: 'concept_id', user_reviewed: false },
];

for (const code of ['question_requirement_not_covered', 'plan_scientific_changes_required']) {
  const html = buildCard({
    next_action_code: code,
    plan_review_summary: {
      run_id: 'run-u28', authorization_questions: [arrangement], host_derived_covariate_bindings: bindings,
    },
  }, 'en');
  assert.ok(html.includes('data-gpi-plan-decision-option="analyse_both"'), `arrangement button renders on ${code}`);
  assert.ok(html.includes('data-gpi-host-derived-bindings="true"'), `host bindings render on ${code}`);
  assert.ok(html.includes('data-gpi-binding-reviewed="false"'), 'an unreviewed binding is marked as such');
  assert.ok(html.includes('syn_cov_col'));
}
const none = buildCard({
  next_action_code: 'plan_scientific_changes_required',
  plan_review_summary: { run_id: 'run-u28', authorization_questions: [arrangement] },
}, 'zh');
assert.ok(!none.includes('data-gpi-host-derived-bindings'), 'no bindings, no section');

console.log('guided_pi_host_bindings_and_arrangement_card ok');
