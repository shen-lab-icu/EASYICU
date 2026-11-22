/* A bare mortality outcome gets a typed scope card with one button per supported definition (C19). */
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
    session: () => ({ archived_child_jobs: [], binding: { run_id: 'run-c19', study_revision: 3 } }),
    busy: () => false,
  });
  return confirmation.workflowConfirmationHtml();
}

const workflow = {
  next_action_code: 'study_primary_outcome_scope_required',
  unconfirmed_outcome: 'death',
  outcome_confirmation: {
    code: 'study_primary_outcome_scope_required', outcome: 'death',
    scope_options: [
      { concept: 'synthetic_death_a', label_en: 'In-hospital death', label_zh: '院内死亡' },
      { concept: 'synthetic_death_b', label_en: '28-day death', label_zh: '28 天死亡', horizon_days: 28, time_origin: 'ICU admission' },
    ],
  },
};
for (const lang of ['en', 'zh']) {
  const html = buildCard(workflow, lang);
  assert.ok(html.includes('data-gpi-plan-decision-code="study_primary_outcome_scope_required"'), `scope code on ${lang}`);
  assert.ok(html.includes('data-gpi-plan-decision-option="synthetic_death_a"'), 'first definition is a button');
  assert.ok(html.includes('data-gpi-plan-decision-option="synthetic_death_b"'), 'second definition is a button');
  assert.ok(!html.includes('data-gpi-confirm-action'), 'no bare confirm that cannot advance');
}
assert.ok(buildCard(workflow, 'en').includes('28-day horizon'));
assert.ok(buildCard(workflow, 'zh').includes('28 天时限'));
console.log('guided_pi_outcome_scope_card ok');
