'use strict';

const assert = require('node:assert/strict');
const path = require('node:path');

require('./guided_pi_module_harness.cjs');

global.window = {};
require(path.resolve(process.argv[2]));

const label = '两者都分别分析（first_signal 与 second_signal）';
const selection = {
  decision_code: 'ROSTER_ARRANGEMENT_CHOICE', option_id: 'analyse_both', card_sha256: 'test-card',
};
const calls = [];
const actions = window.EasyICU.guidedPi.require('planActions').create({
  tr: (_en, zh) => zh,
  session: () => ({ binding: { study_revision: 1, run_id: 'synthetic-candidate' } }),
  busy: () => false,
  sessionIsStale: () => false,
  workflow: () => ({ plan_review_summary: { authorization_questions: [{
    code: selection.decision_code,
    decision_context: {
      role: 'exposure', card_sha256: selection.card_sha256,
      options: [{ option_id: selection.option_id, kind: 'decision', label_zh: label }],
    },
  }] } }),
  sendText: (...args) => calls.push(args),
  api: () => ({}),
});

async function check() {
  await actions.confirmDecision(selection);
  assert.deepEqual(calls, [[label, [], 'confirm_exposure_arrangement', true, 'host_prompt']]);
}

check().catch(error => {
  process.stderr.write(`${error.stack}\n`);
  process.exitCode = 1;
});
