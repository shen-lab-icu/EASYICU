/* The study card says when the study type was kept from an approved plan (0.1.5). */
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const files = process.argv.slice(2);
assert.equal(files.length, 1, 'Run through tools/run_js_contracts.py with the study-readings owner');
const modules = {};
const sandbox = { window: { EasyICU: { guidedPi: { declare: (name, api) => { modules[name] = api; } } } } };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(files[0], 'utf8'), sandbox, { filename: files[0] });

const esc = value => String(value);
const language = { zh: false };
const helpers = { esc, tr: (en, zh) => (language.zh ? zh : en) };
const pin = { family: 'descriptive_epidemiology', question_sha256: 'a'.repeat(64), run_id: 'run_1', source: 'approved_plan' };
const notes = (configuration, lang = false) => {
  language.zh = lang;
  return modules.studyReadings.notesHtml({ study_setup_receipt: { configuration } }, helpers);
};

const kept = notes({ study_family_pin: pin, analysis_design: { analysis_family: 'descriptive_epidemiology' } });
assert.ok(kept.includes('kept from the plan you approved for this question'));
assert.ok(notes({ study_family_pin: pin, analysis_design: { analysis_family: 'descriptive_epidemiology' } }, true).includes('沿用你为这个问题批准过的方案'));

// A design the researcher changed to another family is theirs: the pin says nothing.
assert.equal(notes({ study_family_pin: pin, analysis_design: { analysis_family: 'association_study' } }), '');
// No design recorded: nothing was kept.
assert.equal(notes({ study_family_pin: pin, analysis_design: {} }), '');
// The question's own words explain the family: the reading speaks, the pin does not repeat it.
const reading = { family: 'descriptive_epidemiology', source: 'question_wording', elements: [{ element: 'proportion', evidence: '比例' }] };
const read = notes({ study_family_reading: reading, study_family_pin: pin, analysis_design: { analysis_family: 'descriptive_epidemiology' } });
assert.ok(!read.includes('kept from the plan you approved'));
// A reading of another family stays beside the pin: both lines show.
const clash = notes({ study_family_reading: { ...reading, family: 'association_study', conflict: { design_family: 'descriptive_epidemiology' } },
  study_family_pin: pin, analysis_design: { analysis_family: 'descriptive_epidemiology' } });
assert.ok(clash.includes('kept from the plan you approved') && clash.includes('differ'));
// A pin with another source or an unknown family is not shown.
assert.equal(notes({ study_family_pin: { ...pin, source: 'x' }, analysis_design: { analysis_family: 'descriptive_epidemiology' } }), '');
assert.equal(notes({ study_family_pin: { ...pin, family: 'nope' }, analysis_design: { analysis_family: 'nope' } }), '');
console.log('guided_pi_study_family_pin_note: ok');
