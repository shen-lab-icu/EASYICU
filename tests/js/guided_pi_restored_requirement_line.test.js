/* A requirement the host restored from the previous draft says so on the plan card (0.1.5). */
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
for (const lang of ['en', 'zh']) {
  const tr = (en, zh) => (lang === 'zh' ? zh : en);
  const item = { id: 'r1', kind: 'analysis', quote: 'Summarize outcomes by shift', disposition: 'not_covered', source: 'host_verified' };
  const plain = owner.notesHtml({ question_requirements: { status: 'shown', items: [item], unstated: [] } }, { tr, esc });
  const restored = owner.notesHtml({ question_requirements: { status: 'shown', items: [{ ...item, restored_by_host: true }], unstated: [] } }, { tr, esc });
  assert.ok(!plain.includes(lang === 'zh' ? '按上一稿补回' : 'restored it from the previous draft'), plain);
  assert.ok(restored.includes(lang === 'zh' ? '按上一稿补回' : 'restored it from the previous draft'), restored);
}
console.log('guided_pi_restored_requirement_line: ok');
