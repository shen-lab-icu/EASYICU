'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname,
  '../../src/easyicu/webserver/static/js/screens-guided-pi-host-jobs.js'), 'utf8');
const title = 'eICU Collaborative Research Database Demo';
const row = (version = '2.0.1') => ({ id: `eicu-${version}`, title, version, database: 'eicu_demo' });
const other = { id: 'mimic', title: 'MIMIC-IV Clinical Database Demo', version: '2.2', database: 'miiv' };

async function reader(rows) {
  let owner;
  const window = { EU_HTML: { esc: String }, EasyICU: { guidedPi: {
    declare: (_name, value) => { owner = value; },
    optional: () => null,
  } } };
  vm.runInNewContext(source, { window });
  let text = '';
  const controller = owner.create({
    tr: en => en, session: () => ({ session_id: 'synthetic' }), busy: () => false,
    dataConsent: { requiresConfirmation: () => true },
    api: () => ({ loadOfficialDemoSources: async () => ({ sources: rows }) }),
    messages: () => [{ role: 'user', text }], render() {},
  });
  controller.namedDemo();
  await new Promise(resolve => setImmediate(resolve));
  return question => {
    text = question;
    return controller.namedDemo()?.id ?? null;
  };
}

test('a unique complete title and version wins over the shared product gap match', async () => {
  const ask = await reader([row(), row('2.0.2'), other]);
  assert.equal(ask(`Use ${title} v2.0.2 for synthetic counts.`), 'eicu-2.0.2');
  assert.equal(ask('Use eICU demo for synthetic counts.'), null);
});

for (const suffix of ['v2.0.0', 'v2.0.10', 'v2.0.1-beta', 'v2.0.1+build', 'v2.0.1_legacy', '']) {
  test(`a near-miss complete title is not an exact source choice: ${suffix || 'missing version'}`, async () => {
    const ask = await reader([row(), other]);
    assert.equal(ask(`Use ${title} ${suffix} for synthetic counts.`), null);
  });
}

test('complete titles and input use the same Unicode and case normalization', async () => {
  const ask = await reader([row(), row('2.0.2'), other]);
  const question = `Use ${title.toUpperCase()} v2.0.1 for synthetic counts.`;
  const fullWidth = question.replace(/[!-~]/g, char => String.fromCharCode(char.charCodeAt(0) + 0xfee0));
  assert.equal(ask(fullWidth), 'eicu-2.0.1');
});

test('naming a second database blocks even one unique complete demo title', async () => {
  const ask = await reader([row(), other]);
  assert.equal(ask(`Compare ${title} v2.0.1 with ＭＩＭＩＣ－ＩＶ full data.`), null);
  assert.equal(ask(`Compare ${title} v2.0.1 and ${other.title} v2.2.`), null);
});

test('duplicate exact catalog hits remain ambiguous', async () => {
  const ask = await reader([row(), { ...row(), id: 'duplicate' }, other]);
  assert.equal(ask(`Use ${title} v2.0.1.`), null);
});

test('short demo names remain supported without matching inside another word', async () => {
  const ask = await reader([row(), other]);
  assert.equal(ask('Use eICU demo for synthetic counts.'), 'eicu-2.0.1');
  assert.equal(ask('Use unrelatedeicu demo for synthetic counts.'), null);
  assert.equal(ask('Use eICU Collaborative Research Database. Another project is a demo.'), null);
});

test('a short name cannot discard an explicitly requested version', async () => {
  const ask = await reader([row(), other]);
  assert.equal(ask('Use eICU demo v2.0.1 for synthetic counts.'), 'eicu-2.0.1');
  assert.equal(ask('Use eICU demo v2.0.0 for synthetic counts.'), null);
  assert.equal(ask('Use eICU demo v2.0.1-beta for synthetic counts.'), null);
});

test('confirming an official demo continues a configured study only', async () => {
  for (const selecting of [false, true]) {
    for (const [studyId, question, expected] of [
      ['study', '', 0], ['study', '   ', 0], ['other', 'Compare two synthetic groups', 0],
      ['study', 'Compare two synthetic groups', 1],
    ]) {
      const owners = {};
      const current = { session_id: 'conversation', binding: { study_context_id: 'study' } };
      const demo = { id: 'demo', path: 'synthetic-demo', database: 'eicu_demo' };
      let receipts = [{ id: 'notice', role: 'host_notice' }];
      let continued = 0;
      const selectionInProgress = () => selecting;
      const api = () => ({ authorizePiCopilotDataSource: async () => {
        current.data_source_authorization = { status: 'confirmed' };
        return { session: current };
      } });
      const window = { EU_HTML: { esc: String }, EasyICU: { guidedPi: {
        declare: (name, owner) => { owners[name] = owner; }, optional: () => null,
      } }, EU_SOURCES: { activeSource: () => demo }, EU_STUDY_CONTEXT: {
        active: () => ({ id: 'study' }), update() {}, persist: async () => ({ id: 'study' }),
      } };
      const context = vm.createContext({ window, document: { dispatchEvent() {} },
        CustomEvent: class {}, requestAnimationFrame() {} });
      vm.runInContext(source, context);
      vm.runInContext(fs.readFileSync(path.join(__dirname,
        '../../src/easyicu/webserver/static/js/screens-guided-pi-data-binding.js'), 'utf8'), context);
      const host = { api, tr: en => en, busy: () => false, session: () => current,
        projectId: () => 'project', render() {}, setError(error) { if (error) assert.fail(error); }, errorText: String,
        setSession() {}, rememberSession() {}, rebind: async () => {}, loadWorkflow: async () => {},
        dataConsent: { selectionInProgress }, workflowReceipts: () => receipts,
        setWorkflowReceipts: value => { receipts = value; },
        workflow: () => ({ study_setup_receipt: { study_context_id: studyId, configuration: { question } } }),
        continueAfterDataSourceConfirmation: async () => { continued++; return true; },
      };
      const binding = owners.dataBinding.create(host);
      const jobs = owners.hostJobs.create({ ...host, ...binding });
      await jobs.handleAction('use', 'notice');
      assert.equal(current.data_source_authorization?.status, 'confirmed');
      assert.equal(receipts.length, 0);
      assert.equal(continued, expected);
    }
  }
});

test('source card clicks preserve exact source coordinates and gate demo continuation', async () => {
  const demo = { database: 'eicu_demo', label: 'eICU Demo', reference_release: '2.0.1' };
  const full = { database: 'eicu', label: 'eICU-CRD', reference_release: '2.0' };
  const legacy = { database: 'miiv', label: 'MIMIC-IV Clinical Database Demo v2.2' };
  for (const [source, action, question, continued] of [
    [demo, 'use_study_required_data', '', false], [legacy, 'use_study_required_data', '\u3000', false],
    [demo, 'use_study_required_data', '比较合成数据', true], [full, 'use_study_required_data', '', true],
    [demo, 'use_registered_source', null, false], [full, 'use_registered_source', '', true],
    [full, 'begin_local_selection', '', false],
  ]) {
    const owners = {}, registered = action === 'use_registered_source';
    const window = { EasyICU: { guidedPi: { declare: (name, owner) => { owners[name] = owner; },
      optional: name => name === 'hosted' ? { active: () => true } : null } } };
    for (const owner of ['data-consent', 'data-binding', 'events']) {
      vm.runInNewContext(fs.readFileSync(path.join(__dirname,
        `../../src/easyicu/webserver/static/js/screens-guided-pi-${owner}.js`), 'utf8'), { window });
    }
    const projectSource = action === 'use_study_required_data';
    const pending = projectSource ? { reason: 'project_source_confirmation_required', source } : {};
    const session = { session_id: 'conversation', binding: { study_context_id: 'study' },
      data_source_authorization: { status: 'pending', ...pending } };
    const posted = [], calls = [], handlers = {};
    const offer = registered ? { state: 'ready', recommended: { ...source, source_id: 'exact-export' } } : null;
    const ctx = { tr: en => en, esc: String, icon: () => '', namedDatabase: { key: source.database, label: source.label, offer } };
    if (registered && source === demo) ctx.namedDemo = { id: 'demo', ...source, offer, prepared: true };
    const html = owners.dataConsent.render(session, ctx);
    assert.equal(html.includes('confirm the source and save your study question'), projectSource && source !== full);
    const button = html.match(new RegExp(`<button[^>]*data-gpi-data-source-action="${action}"[^>]*>`))[0];
    const dataset = Object.fromEntries([...button.matchAll(/\bdata-([\w-]+)="([^"]*)"/g)]
      .map(([, key, value]) => [key.replace(/-([a-z])/g, (_, letter) => letter.toUpperCase()), value]));
    const target = { dataset, closest: selector => button.includes(selector.slice(1, -1)) ? target : null };
    const binding = owners.dataBinding.create({ dataConsent: owners.dataConsent, session: () => session, busy: () => false,
      projectId: () => 'project', setError(error) { if (error) assert.fail(error); }, errorText: String,
      api: () => ({ authorizePiCopilotDataSource: async (id, body) => {
        posted.push([id, body]);
        return { session: { ...session, data_source_authorization: {
          status: action === 'begin_local_selection' ? 'selection_in_progress' : 'confirmed', source } } };
      } }), render() {}, rememberSession() {}, setSession(value) { Object.assign(session, value); }, loadWorkflow: async () => {},
      workflow: () => ({ study_setup_receipt: { study_context_id: 'study', configuration: { question } } }),
      continueAfterDataSourceConfirmation: () => calls.push('continue'),
    });
    let confirmation;
    owners.events.create({ state: { host: { addEventListener: (kind, handler) => { handlers[kind] = handler; } } },
      COHORT_ELIGIBILITY: { actionFromEvent: () => null },
      DATA_CONSENT: owners.dataConsent, authorizeDataSource: (...args) => { confirmation = binding.authorizeDataSource(...args); } }).wire();
    handlers.click({ target });
    await confirmation;
    assert.deepEqual(JSON.parse(JSON.stringify(posted)), [['conversation', { project_id: 'project', action,
      ...(!projectSource ? { database: source.database } : {}), ...(registered ? { source_id: 'exact-export' } : {}) }]]);
    assert.deepEqual(calls, continued ? ['continue'] : []);
  }
});
