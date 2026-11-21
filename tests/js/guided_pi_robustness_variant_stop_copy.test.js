/* A plan that cannot hold an independent sensitivity analysis stops in words, with a way forward (0.1.5). */
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const root = path.resolve(__dirname, '../..');
const source = fs.readFileSync(path.join(root, 'src/easyicu/webserver/static/js/screens-guided-pi-error-text.js'), 'utf8');
for (const lang of ['en', 'zh']) {
  let api;
  const context = { window: { EU_LANG: lang, EU_HTML: { esc: String }, EasyICU: { guidedPi: {
    declare: (_name, value) => { api = value; },
  } } } };
  vm.runInNewContext(source, context);
  const owner = api.create({ tr: (en, zh) => lang === 'zh' ? zh : en, staticPreview: () => false });
  const stop = code => owner.runFailureText('research_pipeline_progressive_compile_failed', { code });
  const none = stop('progressive_no_independent_robustness_variant');
  assert.ok(!none.includes('progressive_'), none);
  assert.ok(none.includes(lang === 'zh' ? '没有运行分析' : 'no analysis was run'), none);
  assert.ok(none.includes(lang === 'zh' ? '失败回执' : 'failure receipt'), none);
  assert.ok(none.includes(lang === 'zh' ? '只要分析结果' : 'analysis results only'), none);
  assert.doesNotMatch(none, /重新生成|[Gg]enerate the plan again/, 're-planning cannot supply a missing variable');
  for (const code of ['progressive_cohort_variant_concept_unknown', 'progressive_cohort_variant_predicate_invalid']) {
    const sentence = stop(code);
    assert.ok(!sentence.includes('progressive_'), sentence);
    assert.ok(sentence.includes(lang === 'zh' ? '没有运行分析' : 'no analysis was run'), sentence);
  }
}
console.log('guided_pi_robustness_variant_stop_copy: ok');
