/* A requirement the chosen design cannot meet reads as a design gap, not as "not answered" (C28). */
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const files = process.argv.slice(2);
assert.equal(files.length, 1, 'Run through tools/run_js_contracts.py with the question-requirements owner');
const modules = {};
const sandbox = { window: { EasyICU: { guidedPi: { declare: (name, api) => { modules[name] = api; } } } } };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(files[0], 'utf8'), sandbox, { filename: files[0] });

const owner = modules.questionRequirements;
const esc = value => String(value);
const gap = { reason_code: 'design_clause_unsatisfiable_under_design', explanation: 'The design retains exposure between the cutoff and the landmark.' };
const items = [
  { id: 'r1', kind: 'analysis', quote: 'synthetic clause', disposition: 'not_covered', source: 'host_verified', design_gap: gap },
  { id: 'r2', kind: 'analysis', quote: 'another clause', disposition: 'not_covered', source: 'host_verified' },
];
for (const lang of ['en', 'zh']) {
  const tr = (en, zh) => (lang === 'zh' ? zh : en);
  const html = owner.notesHtml({ question_requirements: { status: 'shown', items, unstated: [] } }, { tr, esc });
  assert.ok(html.includes(lang === 'zh' ? '当前设计无法满足这一要求' : 'This design cannot meet the requirement'), html);
  if (lang === 'en') assert.ok(html.includes('retains exposure between the cutoff and the landmark'), html);
  assert.ok(html.includes(lang === 'zh' ? '这份计划没有回答：「another clause」' : 'Not answered by this plan: “another clause”'), html);
}
console.log('ok');
