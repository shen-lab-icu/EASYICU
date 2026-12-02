'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');
const JS = path.resolve(__dirname, '../../src/easyicu/webserver/static/js');

function settings() {
  const tabs = {};
  const window = { EU_FIRST_RUN_TEXT: key => key, EU_LANG: 'zh', SCREENS: {}, EU_SETTINGS: {}, EU_CAPABILITIES: { capabilities: {
    mcp_tools: { allowed_tools: [], blocked_tools: [] }, tool_audit: { event_count: 10 },
  } }, EU_DATABASE_NAMES: { keys: () => [], name: x => x } };
  const context = vm.createContext({ window, t: (_en, zh) => zh, icon: () => '', location: {}, document: {} });
  vm.runInContext(fs.readFileSync(path.join(JS, 'screens-settings.js'), 'utf8'), context);
  const screen = window.SCREENS.settings;
  screen.afterRender({ querySelector: () => null, querySelectorAll: selector => selector === '[data-settings-cap-tab]'
    ? ['overview', 'skills', 'connectors', 'mcp', 'prompts', 'audit'].map(id => ({
      getAttribute: () => id, addEventListener: (_name, handler) => { tabs[id] = handler; },
    })) : [] });
  return { window, screen, select: id => tabs[id]({ preventDefault() {} }) };
}

test('overview counts only live switches and real MCP tools', () => {
  const { screen } = settings();
  const html = screen.render();
  assert.match(html, />3\/5<\/b>/);
  assert.match(html, /0\/0/);
  assert.match(html, /10/);
  assert.doesNotMatch(html, /4\/7|2\/5/);
});

test('retired switches cannot return as shells; readonly lines lead to the owner', () => {
  const { select, screen } = settings();
  select('prompts');
  let html = screen.render();
  assert.doesNotMatch(html, /data-setting="prompt_contracts_enabled"/);
  assert.match(html, /data-settings-open="guided"/);
  select('audit');
  html = screen.render();
  assert.doesNotMatch(html, /data-setting="remote_compute_enabled"/);
  assert.match(html, /仅本地计算/);
  select('connectors');
  html = screen.render();
  assert.match(html, /PubMed.*OpenAlex/);
  assert.doesNotMatch(html, /Zotero 自动连接/);
});

test('publication status respects the master switch', () => {
  const { select, screen, window } = settings();
  window.EU_SETTINGS.science_skills_enabled = false;
  select('skills');
  const html = screen.render();
  assert.match(html, /0\/2/);
  assert.doesNotMatch(html, /settings-cap-status on/);
});

test('only the export field can inherit the export default', () => {
  const { screen } = settings();
  const defaults = { setup_export_default: '/synthetic/export', data_dir: null };
  assert.match(screen.setupField('data_dir', defaults), /value=""/);
  assert.match(screen.setupField('project_dir', defaults), /value=""/);
  assert.match(screen.setupField('export_dir', defaults), /value="\/synthetic\/export"/);
  assert.match(screen.setupField('export_dir', { ...defaults, export_dir: '/synthetic/other' }), /value="\/synthetic\/other"/);
});

test('MCP extension state changes carry the reviewed revision', async () => {
  const sent = [];
  let click;
  const window = { EU_LANG: 'zh', EU_HTML: { esc: String }, EU_EXTENSIONS: {
    activation_sha256: 'a'.repeat(64), skills: [], mcp_servers: [],
  }, EU_API: { setExtensionState: async body => { sent.push(body); } } };
  vm.runInNewContext(fs.readFileSync(path.join(JS, 'screens-settings-extensions.js'), 'utf8'), { window });
  const button = { getAttribute: name => ({ 'data-ext-toggle': 'mcp', 'data-ext-name': 'synthetic', 'data-ext-enabled': 'false' })[name], addEventListener: (_event, handler) => { click = handler; } };
  window.EU_SETTINGS_EXTENSIONS.bind({ querySelector: () => null, querySelectorAll: selector => selector === '[data-ext-toggle]' ? [button] : [] });
  await click();
  assert.deepEqual(JSON.parse(JSON.stringify(sent)), [{ kind: 'mcp', name: 'synthetic', enabled: true, expected_sha256: 'a'.repeat(64) }]);
  assert.match(window.EU_SETTINGS_EXTENSIONS.renderSkills(), /href="#skills"/);
  assert.doesNotMatch(window.EU_SETTINGS_EXTENSIONS.renderSkills(), /data-ext-install-skill|data-ext-skill-file/);
});

async function codexPathPicker(language, postJSON) {
  const window = { EU_LANG: language, EU_HTML: { esc: String },
    EU_API: { getJSON: async () => ({ path: null, source: 'default' }), postJSON } };
  vm.runInNewContext(fs.readFileSync(path.join(JS, 'screens-settings-pi-engine.js'), 'utf8'), { window });
  function rerender() {
    const elements = Object.fromEntries(['path', 'test', 'save', 'clear', 'source', 'result'].map(name => [name, {}]));
    Object.assign(elements.path, { value: '', disabled: true });
    const form = { elements };
    window.EU_SETTINGS_PI_ENGINE.bind({ querySelector: selector => selector === '[data-set-codex-path]' ? form : null });
    return { ...elements, runTest: () => form.onsubmit({ preventDefault() {} }), rerender };
  }
  return new Promise(resolve => setImmediate(resolve, rerender()));
}

test('Codex Save requires a successful Test of the current field and Clear drops the test', async () => {
  const requests = [];
  let { path, save, clear, result, runTest, rerender } = await codexPathPicker('en', async (route, body) => {
    requests.push([route, body.clear ? true : body.path]);
    return { code: 'ok', version: body.clear ? null : '1.2.3', output: 'synthetic command output' };
  });
  await save.onclick();
  path.value = '/sample/Codex Tools/codex';
  await runTest();
  ({ path, save, clear, result, runTest } = rerender());
  assert.deepEqual([path.value, save.disabled], ['/sample/Codex Tools/codex', false]);
  assert.match(result.textContent, /1\.2\.3/);
  path.value += '-other'; path.oninput();
  await save.onclick();
  assert.equal(requests.length, 1);
  await runTest();
  await save.onclick();
  assert.deepEqual(requests.pop(), ['/api/settings/codex-path', '/sample/Codex Tools/codex-other']);
  path.value = '/sample/codex'; await runTest();
  await clear.onclick();
  assert.deepEqual(requests.pop(), ['/api/settings/codex-path', true]);
  assert.deepEqual([path.value, result.textContent, save.disabled], ['', '', true]);
});

test('Codex Test gives a distinct localized explanation for every error code', async () => {
  for (const language of ['en', 'zh']) {
    let code;
    const { path, result, save, runTest } = await codexPathPicker(language, async () => { throw { detail: { code }, message: 'synthetic command output' }; });
    path.value = '/sample/codex';
    const messages = new Set();
    for (code of ['invalid_request', 'not_found', 'not_executable', 'no_version', 'timeout', 'test_required', 'path_unavailable']) {
      await runTest();
      assert.match(result.textContent, language === 'zh' ? /[\u3400-\u9fff]/ : /^[A-Z]/);
      assert.ok(save.disabled && !result.textContent.includes('synthetic command output'));
      messages.add(result.textContent);
    }
    assert.equal(messages.size, 7);
  }
});
