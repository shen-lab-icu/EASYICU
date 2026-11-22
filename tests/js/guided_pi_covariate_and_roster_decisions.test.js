/* Covariate operationalization & roster arrangement typed plan-decision cards (U23). */
'use strict';

const assert = require('node:assert/strict');
const path = require('node:path');

require('./guided_pi_module_harness.cjs');

global.window = { EU_LANG: 'en' };
for (const file of process.argv.slice(2)) require(path.resolve(file));

const modules = window.EasyICU.guidedPi;
const esc = window.EU_HTML.esc;
const planDecisions = modules.require('planDecisions');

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
    session: () => ({ archived_child_jobs: [], binding: { run_id: 'run-u23-card', study_revision: 4 } }),
    busy: () => false,
  });
  return confirmation.workflowConfirmationHtml();
}

const cardDigest = 'a'.repeat(64);
const rosterQuestion = {
  code: 'ROSTER_ARRANGEMENT_CHOICE',
  question: 'How should legacy_organ_marker and updated_organ_score be arranged in the plan?',
  evidence: 'Synthetic two-column arrangement requirement.',
  remediation: 'Choose whether to analyse both, keep the first primary and the second secondary, or use one column only.',
  decision_context: {
    primary_column: 'legacy_organ_marker',
    additional_columns: ['updated_organ_score'],
    card_sha256: cardDigest,
    options: [
      {
        option_id: 'analyse_both',
        kind: 'decision',
        label_en: 'Analyse both (legacy_organ_marker and updated_organ_score)',
        label_zh: '两者都分别分析（legacy_organ_marker 与 updated_organ_score）',
        effect_en: 'Run parallel analyses for both columns.',
        effect_zh: '对两列分别进行平行分析。',
      },
      {
        option_id: 'primary_and_secondary',
        kind: 'decision',
        label_en: 'Keep legacy_organ_marker primary and updated_organ_score secondary',
        label_zh: '保留 legacy_organ_marker 为主要、updated_organ_score 为次要',
        effect_en: 'Keep the first as primary and analyse the second separately.',
        effect_zh: '保留前者为主分析，后者作为次要分析。',
      },
      {
        option_id: 'use_first_only',
        kind: 'decision',
        label_en: 'Use legacy_organ_marker only',
        label_zh: '仅分析 legacy_organ_marker',
        effect_en: 'Analyse only the first column.',
        effect_zh: '仅分析第一列。',
      },
      {
        option_id: 'use_second_only',
        kind: 'decision',
        label_en: 'Use updated_organ_score only',
        label_zh: '仅分析 updated_organ_score',
        effect_en: 'Analyse only the second column.',
        effect_zh: '仅分析第二列。',
      },
    ],
  },
};

const rosterWorkflow = {
  next_action_code: 'plan_scientific_changes_required',
  plan_review_summary: {
    run_id: 'run-u23-card',
    authorization_questions: [rosterQuestion],
    remediation_buckets: {
      agent_plan_revision: [],
      runtime_capability: [],
      study_authority_change: ['ROSTER_ARRANGEMENT_CHOICE'],
      external_evidence: [],
      independent_review: [],
    },
  },
};

// 1. Roster arrangement card renders typed buttons in EN and ZH (never dead-end edit fallback).
for (const lang of ['en', 'zh']) {
  const html = buildCard(rosterWorkflow, lang);
  assert.ok(html.includes('data-gpi-plan-decision-code="ROSTER_ARRANGEMENT_CHOICE"'));
  assert.ok(html.includes('data-gpi-plan-decision-option="analyse_both"'));
  assert.ok(html.includes('data-gpi-plan-decision-option="use_first_only"'));
  assert.ok(html.includes('data-gpi-plan-decision-option="use_second_only"'));
  assert.ok(html.includes(`data-gpi-plan-decision-card="${cardDigest}"`));
  assert.ok(!html.includes('data-gpi-confirm-edit'));
}

// 2. Host-derived covariate bindings render visibly for review and escape unsafe markup.
assert.equal(typeof planDecisions.hostDerivedBindingsHtml, 'function');
const reviewHtmlEn = planDecisions.hostDerivedBindingsHtml(
  {
    host_derived_covariate_bindings: [
      {
        declared: 'Syn-Cov-<script>',
        materialized: 'syn_cov_alpha',
        source: 'host_derived',
        resolution_basis: 'dictionary_alias',
        user_reviewed: false,
      },
    ],
  },
  { tr: (en) => en, esc },
);
assert.ok(reviewHtmlEn.includes('data-gpi-host-derived-bindings'));
assert.ok(reviewHtmlEn.includes('Syn-Cov-&lt;script&gt;'));
assert.ok(!reviewHtmlEn.includes('<script>'));
assert.ok(reviewHtmlEn.includes('syn_cov_alpha'));
assert.ok(/not yet reviewed|unreviewed/i.test(reviewHtmlEn));

assert.equal(
  planDecisions.hostDerivedBindingsHtml({ host_derived_covariate_bindings: [] }, { tr: (en) => en, esc }),
  '',
);

// 3. Covariate operationalization stop card renders candidate bind, drop, and prefill options.
assert.equal(typeof planDecisions.covariateOperationalizationStopHtml, 'function');
const opDigest = 'b'.repeat(64);
const opCardHtml = planDecisions.covariateOperationalizationStopHtml(
  {
    decision_card: {
      decision_code: 'COVARIATE_OPERATIONALIZATION_REQUIRED',
      target_covariate: 'syn_panel',
      missing_covariates: ['syn_panel'],
      candidate_columns: { syn_panel: ['syn_panel_first', 'syn_panel_max'] },
      resolution_status: { syn_panel: 'ambiguous' },
      card_sha256: opDigest,
      question: 'Choose how to bind exact covariate syn_panel.',
      options: [
        {
          option_id: 'bind_column__syn_panel__syn_panel_first',
          kind: 'decision',
          action: 'bind_column',
          label_en: 'Bind syn_panel to syn_panel_first',
          label_zh: '将 syn_panel 绑定到 syn_panel_first',
          effect_en: 'Use syn_panel_first.',
          effect_zh: '使用 syn_panel_first。',
        },
        {
          option_id: 'drop_covariate__syn_panel',
          kind: 'decision',
          action: 'drop_covariate',
          label_en: 'Drop syn_panel (record limitation)',
          label_zh: '移除 syn_panel（记录局限）',
          effect_en: 'Drop syn_panel and record limitation.',
          effect_zh: '移除 syn_panel 并记录局限。',
        },
        {
          option_id: 'regenerate_plan_revise_covariates',
          kind: 'prefill',
          action: 'regenerate',
          label_en: 'Revise covariates and regenerate',
          label_zh: '调整协变量并重新生成计划',
          effect_en: 'Prefill request.',
          effect_zh: '填入请求。',
          draft_en: 'Revise covariate syn_panel and regenerate the plan: ',
          draft_zh: '请调整协变量 syn_panel 并重新生成计划：',
        },
      ],
    },
  },
  { tr: (en) => en, esc, disabled: false },
);
assert.ok(opCardHtml.includes('data-gpi-covariate-operationalization-card'));
assert.ok(opCardHtml.includes('data-gpi-plan-decision-code="COVARIATE_OPERATIONALIZATION_REQUIRED"'));
assert.ok(opCardHtml.includes('data-gpi-plan-decision-option="bind_column__syn_panel__syn_panel_first"'));
assert.ok(opCardHtml.includes('data-gpi-plan-decision-option="drop_covariate__syn_panel"'));
assert.ok(opCardHtml.includes('data-gpi-plan-decision-prefill="regenerate_plan_revise_covariates"'));

// 4. arrangementQuestionFromSummary synthesizes typed buttons from exposure_arrangement when needed.
assert.equal(typeof planDecisions.arrangementQuestionFromSummary, 'function');
const synthesized = planDecisions.arrangementQuestionFromSummary(
  {
    exposure_arrangement: {
      primary: 'legacy_organ_marker',
      additional: ['updated_organ_score'],
    },
  },
  (en) => en,
);
assert.ok(synthesized && synthesized.code === 'ROSTER_ARRANGEMENT_CHOICE');
const synthHtml = planDecisions.optionsHtml(synthesized, { tr: (en) => en, esc, disabled: false });
assert.ok(synthHtml.includes('data-gpi-plan-decision-option="analyse_both"'));
assert.ok(synthHtml.includes('data-gpi-plan-decision-option="use_first_only"'));
assert.ok(synthHtml.includes('data-gpi-plan-decision-option="use_second_only"'));

// 5. Click routing through screens-guided-pi-events.js invokes confirmPlanDecision with exact payload.
let clickHandler = null;
const inputEl = { value: '', focused: false, focus() { this.focused = true; } };
const hostEl = {
  addEventListener(type, fn) { if (type === 'click') clickHandler = fn; },
  querySelector(sel) { return sel === '[data-gpi-input]' ? inputEl : null; },
  querySelectorAll() { return []; },
};
const state = { host: hostEl, draft: '' };
const confirmedCalls = [];
const events = modules.require('events').create({
  state,
  tr: (en) => en,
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
events.wire();
clickHandler({
  target: {
    dataset: {
      gpiPlanDecisionCode: 'ROSTER_ARRANGEMENT_CHOICE',
      gpiPlanDecisionOption: 'analyse_both',
      gpiPlanDecisionCard: cardDigest,
    },
    closest(sel) { return sel === '[data-gpi-plan-decision-option]' ? this : null; },
  },
  preventDefault() {},
});
assert.deepEqual(confirmedCalls, [{
  decision_code: 'ROSTER_ARRANGEMENT_CHOICE',
  option_id: 'analyse_both',
  card_sha256: cardDigest,
}]);

console.log('guided_pi_covariate_and_roster_decisions: passed');
