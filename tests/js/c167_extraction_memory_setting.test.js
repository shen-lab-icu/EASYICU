'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

test('advanced extraction settings show the detected default and confirm above-limit values', async () => {
  const sent = [];
  let allow = false;
  const window = {
    EU_LANG: 'en',
    EU_FIRST_RUN_TEXT: key => key,
    SCREENS: {},
    EU_SETTINGS: { extraction_memory_budget_default: { budget_mb: 9216, source: 'detected_default', limit_mb: 12288 } },
    EU_DATABASE_NAMES: { keys: () => [], name: name => name },
    EU_API: { saveSettings: async patch => sent.push(JSON.parse(JSON.stringify(patch))) },
    confirm: () => allow,
  };
  const source = path.resolve(__dirname, '../../src/easyicu/webserver/static/js/screens-settings.js');
  vm.runInNewContext(fs.readFileSync(source, 'utf8'), {
    window, t: en => en, icon: () => '', location: {}, document: {},
  });
  const screen = window.SCREENS.settings;
  assert.ok(screen.render().includes('Detected default'));
  assert.ok(screen.render().includes('9 GiB'));

  const input = { value: '13000', valueAsNumber: 13000 };
  let submit;
  const form = { querySelector: () => input, addEventListener: (_name, handler) => { submit = handler; } };
  screen.afterRender({
    querySelector: () => null,
    querySelectorAll: selector => selector === '[data-settings-extraction-memory]' ? [form] : [],
  });
  await submit({ preventDefault() {} });
  assert.deepEqual(sent, []);
  allow = true;
  await submit({ preventDefault() {} });
  assert.deepEqual(sent, [{ extraction_memory_budget_mb: 13000, extraction_memory_budget_confirmed_mb: 13000 }]);
  input.value = '';
  await submit({ preventDefault() {} });
  assert.deepEqual(sent[1], { extraction_memory_budget_mb: null });
});
