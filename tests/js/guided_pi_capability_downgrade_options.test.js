/* SCIENTIFIC_CAPABILITY_NOT_REPORTABLE renders bilingual typed downgrade and prefill buttons. */
'use strict';

const assert = require('node:assert/strict');
const path = require('node:path');

require('./guided_pi_module_harness.cjs');

global.window = { EU_LANG: 'en' };
for (const file of process.argv.slice(2)) require(path.resolve(file));

const modules = window.EasyICU.guidedPi;
const esc = window.EU_HTML.esc;

const capabilityQuestion = {
  code: 'SCIENTIFIC_CAPABILITY_NOT_REPORTABLE',
  question: 'The selected scientific capability has no reportable claim ceiling. Downgrade to analysis results only, or revise the plan?',
  decision_context: {
    options: [
      {
        option_id: 'downgrade_to_analysis_results_only',
        kind: 'decision',
        target_execution_tier: 'first_result',
        label_en: 'Downgrade to analysis results only',
        label_zh: '降级为只要分析结果',
        effect_en: 'Switch this run to analysis-only output without manuscript delivery.',
        effect_zh: '将本次运行降级为仅输出分析结果，不生成论文。',
        requirement_en: 'Counts toward analysis completion only; report states the downgrade.',
        requirement_zh: '仅计入分析完成，报告将说明此次降级。',
      },
      {
        option_id: 'regenerate_with_registered_capability',
        kind: 'prefill',
        label_en: 'Regenerate with a registered reportable capability',
        label_zh: '改用已注册的可报告分析能力并重新规划',
        effect_en: 'Put a prefilled request in the message box to revise the capability.',
        effect_zh: '在输入框填入改用已注册能力的请求。',
        draft_en: 'Revise the plan to use a registered reportable scientific capability: ',
        draft_zh: '请将计划修订为使用已注册的可报告分析能力：',
      },
    ],
  },
};

function renderCard(lang) {
  window.EU_LANG = lang;
  const tr = (en, zh) => (lang === 'zh' ? (zh || en) : en);
  const confirmation = modules.require('confirmation').create({
    tr,
    esc,
    iconHtml: () => '',
    resourceButton: () => '',
    sessionIsStale: () => false,
    workflow: () => ({
      next_action_code: 'plan_scientific_changes_required',
      plan_review_summary: {
        run_id: 'run-u27-cap',
        authorization_questions: [capabilityQuestion],
        remediation_buckets: {
          study_authority_change: ['SCIENTIFIC_CAPABILITY_NOT_REPORTABLE'],
        },
      },
    }),
    session: () => ({
      archived_child_jobs: [],
      binding: { run_id: 'run-u27-cap', study_revision: 3 },
    }),
    busy: () => false,
  });
  return confirmation.workflowConfirmationHtml();
}

const htmlEn = renderCard('en');
assert.ok(htmlEn.includes('data-gpi-plan-decision-code="SCIENTIFIC_CAPABILITY_NOT_REPORTABLE"'));
assert.ok(htmlEn.includes('data-gpi-plan-decision-option="downgrade_to_analysis_results_only"'));
assert.ok(htmlEn.includes('data-gpi-target-execution-tier="first_result"'));
assert.ok(htmlEn.includes('Downgrade to analysis results only'));
assert.ok(htmlEn.includes('data-gpi-composer-prefill="'));
assert.ok(htmlEn.includes('data-gpi-plan-decision-prefill="regenerate_with_registered_capability"'));

const htmlZh = renderCard('zh');
assert.ok(htmlZh.includes('降级为只要分析结果'));
assert.ok(htmlZh.includes('data-gpi-target-execution-tier="first_result"'));
assert.ok(htmlZh.includes('改用已注册的可报告分析能力并重新规划'));

console.log('guided_pi_capability_downgrade_options ok');
