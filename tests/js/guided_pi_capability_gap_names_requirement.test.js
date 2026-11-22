/* A capability-gap card names the requirement(s) it is about (C24). */
'use strict';

const assert = require('node:assert/strict');
const path = require('node:path');

require('./guided_pi_module_harness.cjs');

global.window = { EU_LANG: 'en' };
for (const file of process.argv.slice(2)) require(path.resolve(file));

const modules = window.EasyICU.guidedPi;
const esc = window.EU_HTML.esc;

function questionText(item, lang) {
  window.EU_LANG = lang;
  const tr = (en, zh) => (lang === 'zh' ? (zh || en) : en);
  const data = modules.require('confirmationData').create({ tr, esc, workflow: () => ({}) });
  return data.localizedAuthorizationQuestion(item);
}

const item = {
  code: 'CAPABILITY_GAP_CONFIRMATION_REQUIRED',
  requirements: [
    { id: 'r1', quote: 'synthetic requirement A' },
    { id: 'r2', label_en: 'Synthetic requirement B', label_zh: '合成要求 B' },
  ],
};
for (const lang of ['en', 'zh']) {
  const text = questionText(item, lang);
  assert.ok(text.includes('synthetic requirement A'), `quote shown on ${lang}`);
  assert.ok(text.includes(lang === 'zh' ? '合成要求 B' : 'Synthetic requirement B'), `label shown on ${lang}`);
}
assert.ok(!questionText({ code: 'CAPABILITY_GAP_CONFIRMATION_REQUIRED' }, 'en').includes('「'), 'no requirement, no list');
console.log('ok');

// A card question the host also sends in Chinese reads in the UI language (C24 follow-up).
{
  const item = { code: 'COHORT_TIME_ZERO_ORDERING_UNPROVEN', question: 'English question', question_zh: '中文问题' };
  assert.equal(questionText(item, 'en'), 'English question');
  assert.equal(questionText(item, 'zh'), '中文问题');
}

// A data-preparation retry stop reads as "prepare the data again" (C39).
{
  const data = modules.require('confirmationData');
  const tr = (en, zh) => zh;
  const copy = data.stopActionCopy({ kind: 'retry', params: { operation: 'prepare_data', stage: 'planning' } }, tr);
  assert.ok(copy.label.includes('重新准备数据'), copy.label);
  const generic = data.stopActionCopy({ kind: 'retry', params: {} }, tr);
  assert.ok(generic.label.includes('讨论如何重试'), generic.label);
}
