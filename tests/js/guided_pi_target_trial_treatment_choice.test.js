'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

test('the selected package treatment is confirmed in the conversation before compilation', async () => {
  const modules = {};
  const controls = new Map();
  const sandbox = {
    document: { querySelector: selector => controls.get(selector), addEventListener() {} },
    window: { EasyICU: { guidedPi: {
      declare: (name, value) => { modules[name] = value; },
      optional: name => modules[name],
      require: name => modules[name],
    } } },
  };
  const staticDir = path.resolve(__dirname, '../../src/easyicu/webserver/static/js');
  for (const file of ['target-trial', 'plan-actions', 'confirmation-data', 'confirmation']) {
    vm.runInNewContext(fs.readFileSync(path.join(staticDir, `screens-guided-pi-${file}.js`), 'utf8'), sandbox);
  }
  const tr = (en, zh) => zh;
  const esc = text => String(text).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('"', '&quot;');
  const workflow = {
    next_action_code: 'target_trial_statement_needed',
    target_trial_card: { state: 'clarification', proposal: {
      continue_in_conversation: true,
      expected_revision: 3,
      elements: [{ key: 'grace_period', value: '6 h', basis: 'trial_timing' }],
      treatment_choices: [{
        id: 'sample_class', label_en: 'Sample therapy', label_zh: '示例<治疗>', basis: 'prepared_export',
      }],
      missing: ['treatment', 'eligibility'],
    } },
  };
  const host = {
    tr, esc, iconHtml: () => '', resourceButton: () => '',
    sessionIsStale: () => false, busy: () => false, session: () => ({}), workflow: () => workflow,
  };
  const view = modules.confirmation.create(host);
  const html = view.workflowConfirmationHtml();
  const choice = html.match(/<select[^>]* (data-gpi-trial-treatment-choice="[^"]+")/);
  assert.ok(choice, 'A prepared-package treatment choice must be selectable');
  assert.match(html, /<option[^>]*value="sample_class"[^>]*>示例&lt;治疗>/);
  assert.match(html, /data-gpi-confirm-action>采用建议值并继续<\/button>/);
  assert.match(html, /建议值符合所支持的 ICU 计时范围/);
  assert.equal(modules.targetTrial.proposalRequest(workflow, { binding: {} }, 'synthetic'), null);

  const sent = [];
  const actions = modules.planActions.create({ ...host, sendText: (...args) => sent.push(args) });
  assert.equal(sent.length, 0);
  controls.set(`[${choice[1]}]`, { value: 'sample_class' });
  await actions.confirmWorkflow(view.workflowConfirmation());
  assert.match(sent[0][0], /示例<治疗>/, 'The visible confirmation must include the selected treatment');
  assert.match(sent[0][0], /6 h/);
  assert.equal(sent[0][1].length, 0);
  assert.equal(sent[0][3], true);
  assert.equal(sent[0][4], 'host_prompt');

  workflow.target_trial_card.proposal = { ...workflow.target_trial_card.proposal };
  await actions.confirmWorkflow(view.workflowConfirmation());
  assert.doesNotMatch(sent[1][0], /示例<治疗>/, 'A replaced proposal cannot inherit a prior selection');
});
