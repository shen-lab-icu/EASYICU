'use strict';

const assert = require('node:assert/strict');
const path = require('node:path');

global.window = global;
let consent;
window.EasyICU = { guidedPi: { declare: (_, owner) => { consent = owner; }, optional: () => null } };
require(path.resolve(process.argv[2]));
const base = {
  database: 'miiv', label: 'MIMIC-IV', reference_release: '3.1', generated_date: '2026-08-05',
  generated_time: '10:00:00', stays: 120, module_count: 2, export_path_tail: 'export-a',
};
const choices = [
  { ...base, source_id: 'src_first', short_id: 'first' },
  { ...base, source_id: 'src_recent', short_id: 'recent', generated_time: '11:00:00' },
  { ...base, source_id: 'src_other', short_id: 'other', export_path_tail: 'export-b' },
  { ...base, source_id: 'src_alias', short_id: 'alias' },
  { ...base, source_id: 'src_legacy', short_id: 'legacy', generated_date: null, stays: null },
];
const session = { data_source_authorization: {
  status: 'pending', question_source_choices: choices,
  question_source_default: {
    recommended_option_id: 'src_recent', confirm_action: 'src_recent',
    recommendation_reason: 'most_recent_complete_export',
  },
} };
const ctx = { tr: en => en, esc: String, icon: () => '' };
const html = consent.render(session, ctx);
const rows = [...html.matchAll(/<li>([\s\S]*?)<\/li>/g)].map(match => match[1]);
assert.match(rows[0], /class="btn sm primary"[^>]+src_recent/);
assert.match(rows[0], /Recommended/);
assert.match(rows[0], /Most recent complete export/);
assert.match(rows[0], /Use recommended: MIMIC-IV v3\.1 \(2026-08-05 11:00:00 export\)/);
const visibleFacts = rows.map(row => row.match(/<span>([\s\S]*?)<\/span>/)[1]);
assert.equal(new Set(visibleFacts).size, choices.length);
const names = rows.map(row => row.match(/<button[^>]+aria-label="([^"]+)"/)?.[1]);
assert.ok(names.every(name => name?.includes('MIMIC-IV v3.1')));
assert.equal(new Set(names).size, choices.length);
assert.ok(names.some(name => name.includes('export-b')));
assert.ok(names.some(name => name.includes('legacy')));
assert.match(rows[1], /class="btn sm"[^>]*>Use this one/);
