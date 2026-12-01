/* Plan review authorization cards render typed clickable options and route clicks cleanly (U12). */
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
    tr,
    esc,
    iconHtml: () => '',
    resourceButton: () => '',
    sessionIsStale: () => false,
    workflow: () => workflow,
    session: () => ({ archived_child_jobs: [], binding: { run_id: 'run-u12-card', study_revision: 3 } }),
    busy: () => false,
  });
  return confirmation.workflowConfirmationHtml();
}

const robustnessQuestion = {
  code: 'ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE',
  question: 'No sensitivity analysis that differs from the primary analysis is available on this data. Would you like to ask for the analysis results only, or add the variable the options need in a new study version?',
  evidence: 'Synthetic empty robustness variant menu.',
  remediation: 'Ask for the analysis results only, or add the variable the options need in a new study version.',
  decision_context: {
    options: [
      {
        option_id: 'analysis_results_only',
        kind: 'decision',
        label_en: 'Analysis results only',
        label_zh: '只要分析结果',
        effect_en: 'Record that no independent sensitivity variant is available on this data and generate an approvable analysis-only plan.',
        effect_zh: '记录当前数据缺少独立敏感性分析的局限，并生成可批准的仅分析计划。',
        requirement_en: 'The final report will explicitly state this robustness limitation.',
        requirement_zh: '最终报告将明确说明这项稳健性分析局限。',
      },
      {
        option_id: 'add_variables_new_version',
        kind: 'prefill',
        label_en: 'Add variables, generate a new study version',
        label_zh: '补充变量，生成新的研究版本',
        effect_en: 'Put a prefilled request in the message box to add variables or change extraction for a new study version.',
        effect_zh: '在输入框填入补充变量与提取变更的请求，核对后发送以创建新研究版本。',
        requirement_en: 'Nothing is sent automatically; review and edit the request first.',
        requirement_zh: '不会自动发送，请先核对并补充所需变量。',
        draft_en: 'Add the variables needed for an independent sensitivity analysis and generate a new study version: ',
        draft_zh: '请补充可运行独立敏感性分析所需的变量，并生成新的研究版本：',
      },
    ],
  },
};

const robustnessWorkflow = {
  next_action_code: 'plan_scientific_changes_required',
  plan_review_summary: {
    run_id: 'run-u12-card',
    authorization_questions: [robustnessQuestion],
    remediation_buckets: {
      agent_plan_revision: [],
      runtime_capability: [],
      study_authority_change: ['ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE'],
      external_evidence: [],
      independent_review: [],
    },
  },
};

// 1. Both EN and ZH cards render the two typed clickable buttons (not the dead-end fallback).
for (const lang of ['en', 'zh']) {
  const html = buildCard(robustnessWorkflow, lang);
  assert.ok(
    html.includes('data-gpi-plan-decision-code="ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE"'),
    `expected typed decision code button in ${lang}: ${html}`,
  );
  assert.ok(
    html.includes('data-gpi-plan-decision-option="analysis_results_only"'),
    `expected analysis_results_only option button in ${lang}`,
  );
  assert.ok(
    html.includes('data-gpi-plan-decision-prefill="add_variables_new_version"'),
    `expected add_variables_new_version prefill button in ${lang}`,
  );
  assert.ok(
    html.includes('data-gpi-composer-prefill="'),
    `expected composer prefill attribute in ${lang}`,
  );
  assert.ok(
    html.includes(lang === 'zh' ? '只要分析结果' : 'Analysis results only'),
    `expected localized analysis-only label in ${lang}`,
  );
  assert.ok(
    html.includes(lang === 'zh' ? '补充变量，生成新的研究版本' : 'Add variables, generate a new study version'),
    `expected localized add-variables label in ${lang}`,
  );
  assert.ok(
    !html.includes('data-gpi-confirm-edit'),
    `dead-end Answer this question button must be replaced by typed options in ${lang}`,
  );
}

// 2. ROBUSTNESS_AXES_TOO_NARROW and Group B forward-action findings also render typed buttons.
const narrowWorkflow = {
  next_action_code: 'plan_scientific_changes_required',
  plan_review_summary: {
    run_id: 'run-u12-narrow',
    authorization_questions: [{
      code: 'ROBUSTNESS_AXES_TOO_NARROW',
      question: 'Should a new study version add sensitivity axes or keep analysis results only?',
      decision_context: { options: robustnessQuestion.decision_context.options },
    }],
    remediation_buckets: { study_authority_change: ['ROBUSTNESS_AXES_TOO_NARROW'] },
  },
};
const narrowHtml = buildCard(narrowWorkflow, 'en');
assert.ok(narrowHtml.includes('data-gpi-plan-decision-code="ROBUSTNESS_AXES_TOO_NARROW"'));
assert.ok(narrowHtml.includes('data-gpi-plan-decision-option="analysis_results_only"'));
assert.ok(narrowHtml.includes('data-gpi-composer-prefill="'));

const groupBWorkflow = {
  next_action_code: 'plan_scientific_changes_required',
  plan_review_summary: {
    run_id: 'run-u12-groupb',
    authorization_questions: [{
      code: 'REQUESTED_DOSE_RESPONSE_NOT_ESTIMABLE',
      question: 'Dose response requires >=3 levels.',
      decision_context: {
        options: [
          {
            option_id: 'compare_two_levels',
            kind: 'prefill',
            label_en: 'Ask for the two-level comparison instead',
            label_zh: '改为比较两个暴露水平',
            effect_en: 'Prefills a request to compare the two levels.',
            effect_zh: '填入改为两水平比较的请求。',
            draft_en: 'Revise the question to compare the two exposure levels instead of a dose-response gradient.',
            draft_zh: '请将研究问题改为比较两个暴露水平，而非剂量反应梯度。',
          },
          {
            option_id: 'use_graded_exposure',
            kind: 'prefill',
            label_en: 'Use a graded or continuous exposure in a new study version',
            label_zh: '在新研究版本中改用分级或连续暴露',
            effect_en: 'Prefills a request to specify a graded or continuous exposure.',
            effect_zh: '填入指定分级或连续暴露的请求。',
            draft_en: 'Use a graded or continuous exposure for the dose-response analysis in a new study version: ',
            draft_zh: '请在新研究版本中改用以下分级或连续暴露来做剂量反应分析：',
          },
        ],
      },
    }],
    remediation_buckets: { study_authority_change: ['REQUESTED_DOSE_RESPONSE_NOT_ESTIMABLE'] },
  },
};
const groupBHtml = buildCard(groupBWorkflow, 'zh');
assert.ok(groupBHtml.includes('data-gpi-plan-decision-prefill="compare_two_levels"'));
assert.ok(groupBHtml.includes('data-gpi-plan-decision-prefill="use_graded_exposure"'));
assert.ok(!groupBHtml.includes('data-gpi-plan-decision-option='));
assert.ok(!groupBHtml.includes('data-gpi-confirm-edit'));

// 3. Click routing through screens-guided-pi-events.js:
//    Button 1 invokes confirmPlanDecision; Button 2 prefills composer and never calls confirmPlanDecision.
let clickHandler = null;
const inputEl = { value: '', focused: false, focus() { this.focused = true; } };
const hostEl = {
  addEventListener(type, fn) { if (type === 'click') clickHandler = fn; },
  querySelector(sel) { return sel === '[data-gpi-input]' ? inputEl : null; },
  querySelectorAll() { return []; },
};
const state = { host: hostEl, session: { session_id: 'synthetic-session' }, draft: '' };
const confirmedCalls = [];
const events = modules.require('events').create({
  state,
  projectId: () => 'synthetic-project',
  tr: (en, zh) => en,
  render() {},
  confirmPlanDecision(selection) { confirmedCalls.push(selection); },
  confirmCohortEligibility() {},
  confirmWorkflowAction() {},
  rejectWorkflowAction() {},
  editWorkflow() {},
  authorizeDataSource() {},
  sendText() {},
  COHORT_ELIGIBILITY: { actionFromEvent: () => null },
  DATA_CONSENT: { actionFromEvent: () => null },
  MESSAGE_ACTIONS: { handleClick: () => false, handleSubmit: () => false },
  STARTERS: { actionFromEvent: () => null },
  QUICK_ANSWERS: null,
  MULTI_DATABASE: null,
  ACCESS: null,
  HOST_JOBS: null,
  STUDY_WORKSPACE: null,
  RUN_OUTCOME: null,
  ASIDE: null,
  IDEA_SOURCE: null,
  CONNECT: null,
  PROVIDER_CONTROL: null,
  HELP: null,
  MESSAGE_QUEUE: null,
  EFFORT_MENU: null,
  RESOURCE_OWNER: null,
  RUN_FILES: null,
});
events.restoreComposer();
events.wire();
assert.ok(typeof clickHandler === 'function', 'events.wire registers click handler');

const decisionBtn = {
  dataset: {
    gpiPlanDecisionCode: 'ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE',
    gpiPlanDecisionOption: 'analysis_results_only',
  },
  closest(sel) {
    return sel === '[data-gpi-plan-decision-option]' ? this : null;
  },
};
clickHandler({ target: decisionBtn, preventDefault() {} });
assert.deepEqual(confirmedCalls, [{
  decision_code: 'ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE',
  option_id: 'analysis_results_only',
  card_sha256: '',
}]);

const prefillBtn = {
  dataset: {
    gpiComposerPrefill: 'Add the variables needed for an independent sensitivity analysis and generate a new study version: ',
    gpiPlanDecisionCode: 'ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE',
    gpiPlanDecisionPrefill: 'add_variables_new_version',
  },
  closest(sel) {
    return sel === '[data-gpi-composer-prefill]' ? this : null;
  },
};
clickHandler({ target: prefillBtn, preventDefault() {} });
assert.equal(confirmedCalls.length, 1, 'prefill button must not call confirmPlanDecision');
assert.equal(
  inputEl.value,
  'Add the variables needed for an independent sensitivity analysis and generate a new study version: ',
);
assert.equal(inputEl.focused, true);

console.log('guided_pi_plan_decision_options: EN/ZH typed buttons, Group B forward buttons, and click routing passed');
