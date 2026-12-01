'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const JS = path.resolve(__dirname, '../../src/easyicu/webserver/static/js');
const shell = fs.readFileSync(path.join(JS, 'screens-guided-pi.js'), 'utf8');
function section(start, end) {
  const begin = shell.indexOf(start);
  const finish = shell.indexOf(end, begin);
  assert.ok(begin >= 0 && finish > begin, `production section exists: ${start}`);
  return shell.slice(begin, finish);
}
function deferred() {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}
function row(id, extra = {}) { return { session_id: id, language: 'zh', messages: [], ...extra }; }
function plain(value) { return JSON.parse(JSON.stringify(value)); }
const flush = () => new Promise(resolve => setImmediate(resolve));

function harness(overrides = {}, address) {
  const state = {
    project: { id: 'project-a', title: 'Project A' }, host: {},
    session: row('session-a'), sessions: [row('session-a')], messages: [],
    workflow: {}, workflowReceipts: [], currentTurnResources: [],
    sessionSelectionRevision: 0, pendingLanguageReload: false,
    agentMode: 'research', researchProvider: 'test-provider', researchModel: '',
    busy: false, childJobId: '', creating: false, projectLoading: false,
    error: '', draft: '', taskDraft: '', ...overrides,
  };
  const calls = { create: [], load: [], list: [], rename: [], remove: [], remember: [], sync: [], opened: [], transcriptUpdates: [], closeSource: 0, closeChild: 0, previewClose: 0, renders: 0, removeReference: 0, removeSkill: 0, removeMethod: 0 };
  const api = {
    createPiCopilotSession: async body => { calls.create.push(plain(body)); return { session: row('created-a') }; },
    loadPiCopilotSession: async (id, project) => { calls.load.push({ id, project }); return { session: row(id) }; },
    loadPiCopilotSessions: async (limit, project) => { calls.list.push({ limit, project }); return { sessions: [] }; },
    renamePiCopilotSession: async (id, body) => { calls.rename.push({ id, ...plain(body) }); return { session: row(id, { title: body.title }) }; },
    deletePiCopilotSession: async (id, body) => { calls.remove.push({ id, ...plain(body) }); return { ok: true, deleted: true }; },
    removeGuidedDraft: async body => ({ ok: true, draft_id: body.draft_id, project_folder_trashed: Boolean(body.trash_confirmation) }),
  };
  const context = vm.createContext({
    state, URL, URLSearchParams, document: {}, window: { EU_LANG: 'zh', location: { search: '', href: address }, prompt: () => '  Renamed\nconversation  ' },
    projectId: () => state.project?.id || '', api: () => api,
    tr: (_en, zh) => zh, displayProjectTitle: (title, fallback) => title || fallback,
    connectionReady: () => true, CONNECT: { ask: () => true },
    closeSourceView() {}, closeSource() { calls.closeSource++; }, closeChildSource() { calls.closeChild++; },
    EFFORT_MENU: { preferred: () => 'medium' },
    loadWorkflow: async () => {}, transcriptMessages: session => session.messages || [],
    TRANSCRIPT: { markSupersededPlanAttempts: (messages, session) => calls.transcriptUpdates.push({ messages, session }) },
    hydrateProjectedJob() {}, errorText: error => error.message || String(error),
    render() { calls.renders++; }, navigationSessionTitle: session => session.title || session.session_id,
    sessionMatchesUiLanguage: session => session && session.language === context.window.EU_LANG,
    rememberedSession: () => '', uiLanguage: () => context.window.EU_LANG,
    rememberSession: id => calls.remember.push({ project: state.project.id, id }),
    setShell() {}, reconcileSettledSession() {}, watchJob() {},
    HOST_JOBS: { sync() {} }, PLAN_ACTIONS: { continueSystemOwnedPlanProgression: async () => {} },
    STUDY_WORKSPACE: {
      applyHubIntent() {}, takeHubAttachment: () => null,
      isEmptyConversation: session => session.empty === true,
      removeReference() { calls.removeReference++; },
      removeSkill() { calls.removeSkill++; }, removeMethod() { calls.removeMethod++; },
    },
  });
  vm.runInContext(fs.readFileSync(path.join(JS, 'screens-guided-pi-modules.js'), 'utf8'), context);
  const modules = context.window.EasyICU.guidedPi;
  if (address) vm.runInContext(fs.readFileSync(path.join(JS, 'screens-guided-pi-project.js'), 'utf8'), context);
  else modules.declare('project', {
    requestedSessionId: () => '',
    syncLocation: (project, id) => calls.sync.push({ project, id }),
  });
  modules.declare('preview', { close() { calls.previewClose++; } });
  modules.declare('replay', { hydrate: async (_api, session) => session });
  context.MODULES = modules;
  vm.runInContext(section('  async function openSession(', '  function assistantRow('), context);
  const productionOpen = context.openSession;
  context.openSession = async (...args) => { calls.opened.push(args[0]); return productionOpen(...args); };
  vm.runInContext(fs.readFileSync(path.join(JS, 'screens-guided-pi-session-navigation.js'), 'utf8'), context);
  const nav = modules.require('sessionNavigation').create({
    state, api: context.api, projectId: context.projectId,
    connectionReady: context.connectionReady, closeSourceView: context.closeSourceView, CONNECT: context.CONNECT,
    displayProjectTitle: context.displayProjectTitle, tr: context.tr, EFFORT_MENU: context.EFFORT_MENU,
    loadWorkflow: (...args) => context.loadWorkflow(...args), transcriptMessages: context.transcriptMessages,
    STUDY_WORKSPACE: context.STUDY_WORKSPACE, hydrateProjectedJob: context.hydrateProjectedJob,
    rememberSession: context.rememberSession, errorText: context.errorText, render: (...args) => context.render(...args),
    navigationSessionTitle: context.navigationSessionTitle, sessionMatchesUiLanguage: context.sessionMatchesUiLanguage,
    rememberedSession: context.rememberedSession, openSession: context.openSession, uiLanguage: context.uiLanguage,
    closeSource: context.closeSource, closeChildSource: context.closeChildSource, setShell: context.setShell,
  });
  function switchProject() {
    state.project = { id: 'project-b', title: 'Project B' };
    state.sessionSelectionRevision++;
    state.session = row('session-b');
    state.sessions = [row('session-b')];
    state.messages = [{ role: 'user', text: 'Project B question' }];
    state.error = 'Project B current status';
    state.creating = false;
  }
  return { state, calls, api, context, nav, modules, switchProject };
}

test('inline verification restores saved tasks on a project-only URL', async () => {
  const h = harness({ session: null, sessions: [] }, 'https://example.invalid/?pi_project=project-a#guided');
  const { context, modules, state } = h;
  Object.assign(context, { loadProjectSessions: h.nav.loadProjectSessions,
    isStaticPreview: () => false, restoreConfiguredResearchProvider() {},
    PROVIDER_CONTROL: { refreshStatus: async ({ onSettled }) => onSettled() } });
  context.window.EU_HTML = { esc: String };
  vm.runInContext(fs.readFileSync(path.join(JS, 'screens-guided-pi-first-run.js'), 'utf8'), context);
  let ready = false;
  h.api.saveSettings = async settings => settings;
  h.api.loadPiCopilotSessions = async () => ({ sessions: [row('saved-task')] });
  context.FIRST_RUN = modules.require('firstRun').create({ state, api: context.api, render() {},
    configured: () => true, ready: () => ready, verify: async () => (ready = true) });
  vm.runInContext(section('  async function loadStatus()', '  const SESSION_NAVIGATION'), context);
  await context.loadStatus();
  assert.equal(context.FIRST_RUN.required(), true);
  assert.equal(await context.FIRST_RUN.complete(), true);
  assert.deepEqual(state.sessions.map(task => task.session_id), ['saved-task']);
  assert.equal(state.session.session_id, 'saved-task');
});

function boundTask(provider, model, researchProvider) {
  const auth = { authentication_verified: true };
  const session = row('bound-task', { model_connection: { provider, model } });
  const { context, state, modules, api } = harness({ session, researchProvider, researchModel: 'default-model',
    codexAuth: auth, codexModels: [{ id: 'default-model' }, { id: model }],
    codexVerification: researchProvider === 'codex' ? { auth, model: 'default-model' } : null,
    runtime: { status: 'ready', configuration: { model: 'default-model',
      connection_verified: true, credential_present: true, api_transport: 'openai-completions' } } });
  const checks = [], posts = [], prepared = [];
  Object.assign(context.window, { EU_HTML: { esc: String }, EU_FIRST_RUN_TEXT: String });
  for (const owner of ['provider-control', 'first-run']) {
    vm.runInContext(fs.readFileSync(path.join(JS, `screens-guided-pi-${owner}.js`), 'utf8'), context);
  }
  vm.runInContext(section('  function runtimeReady()', '  function projectId()'), context);
  const controller = modules.require('providerControl').create(context);
  const firstRun = modules.require('firstRun');
  const gate = firstRun.create({ ...context, configured: context.connectionConfigured, ready: context.connectionReady,
    verify: controller.finishProviderSetup, connectionBody: () => {
      const form = firstRun.providerState(state, state.runtime.configuration);
      return [form.researchProvider, form.researchModel].join(':');
    } });
  Object.assign(api, { saveSettings: async settings => settings,
    verifyPiCopilotCodexModel: async model => { checks.push(model); return { ok: true }; },
    sendPiCopilotMessage: async id => { posts.push(id); return { job_id: 'synthetic' }; } });
  Object.assign(context, { FIRST_RUN: gate, sessionIsStale: () => false,
    IDEA_SOURCE: { async prepareForMessage() { prepared.push(true); } }, ensureActivity() {}, upsertActivityStep() {} });
  vm.runInContext(section('  async function sendText(', '  async function continueReplyExplanation('), context);
  return { gate, checks, posts, state, context, prepared, send: () => context.sendText('Synthetic question', [], '', false) };
}

for (const [label, provider, model, selection] of [
  ['an API proof cannot enable a ChatGPT task', 'codex', 'pinned-model', 'api'],
  ['a default ChatGPT proof cannot enable a differently pinned model', 'codex', 'pinned-model', 'codex'],
  ['a matching API proof enables the saved task', 'openai', 'default-model', 'codex'],
]) {
  test(label, async () => {
    const task = boundTask(provider, model, selection);
    if (provider === 'codex') {
      assert.equal(task.gate.required(), true);
      assert.match(task.gate.html(), /codex:pinned-model/);
      await task.send();
      assert.deepEqual([task.prepared.length, task.posts.length, task.checks.length], [0, 0, 0]);
      assert.equal(await task.gate.complete(), true);
      assert.deepEqual(task.checks, [model]);
    }
    assert.equal(task.gate.required(), false);
    await task.send();
    await task.send();
    assert.deepEqual(task.posts, ['bound-task']);
  });
}

test('a binding change during message preparation prevents the POST', async () => {
  const task = boundTask('openai', 'default-model', 'api');
  task.context.IDEA_SOURCE.prepareForMessage = async () => {
    task.state.session.model_connection = { provider: 'openai', model: 'different-model' };
  };
  await task.send();
  assert.deepEqual(task.posts, []);
  assert.equal(task.gate.required(), true);
});

test('a delayed create response cannot select its conversation in another project', async () => {
  const h = harness();
  const pending = deferred();
  h.api.createPiCopilotSession = body => { h.calls.create.push(plain(body)); return pending.promise; };
  const run = h.nav.createSession();
  assert.equal(h.calls.create[0].project_id, 'project-a');
  h.switchProject();
  pending.resolve({ session: row('late-a') });
  await run;
  assert.equal(h.state.session.session_id, 'session-b');
  assert.equal(h.state.messages[0].text, 'Project B question');
  assert.deepEqual(h.calls.remember, []);
  assert.deepEqual(h.calls.sync, []);
});

test('a delayed create error leaves the current project error intact', async () => {
  const h = harness();
  const pending = deferred();
  h.api.createPiCopilotSession = () => pending.promise;
  const run = h.nav.createSession();
  h.switchProject();
  pending.reject(new Error('Project A request failed'));
  await run;
  assert.equal(h.state.error, 'Project B current status');
});

test('a project switch while initialization is pending stops the old create', async () => {
  const h = harness({ projectInitialization: { required: true } });
  const pending = deferred();
  const initialized = [];
  h.api.initializePiCopilotProject = body => { initialized.push(plain(body)); return pending.promise; };
  const run = h.nav.createSession();
  h.switchProject();
  pending.resolve({ status: 'ready' });
  await run;
  assert.equal(initialized[0].project_id, 'project-a');
  assert.deepEqual(h.calls.create, []);
  assert.equal(h.state.session.session_id, 'session-b');
});

test('a project switch while initialized workflow loads stops the old create', async () => {
  const h = harness({ projectInitialization: { required: true } });
  const pending = deferred();
  let loading = 0;
  h.api.initializePiCopilotProject = async () => ({ status: 'ready' });
  h.context.loadWorkflow = () => { loading++; return pending.promise; };
  const run = h.nav.createSession();
  await flush();
  assert.equal(loading, 1);
  h.switchProject();
  pending.resolve();
  await run;
  assert.deepEqual(h.calls.create, [], 'an abandoned create must not create a conversation with the new project title');
  assert.equal(h.state.session.session_id, 'session-b');
});

test('a delayed hub attachment cannot finish selecting the old project session', async () => {
  const h = harness();
  const pending = deferred();
  const attached = [];
  h.context.STUDY_WORKSPACE.takeHubAttachment = () => ({ source: 'catalog', id: 'test-skill' });
  h.modules.declare('skillAttach', { ensure: (project, session, source, id) => {
    attached.push({ project, session: session.session_id, source, id });
    return pending.promise;
  } });
  const run = h.nav.createSession();
  await flush();
  assert.equal(attached.length, 1);
  h.switchProject();
  pending.resolve();
  await run;
  assert.equal(h.state.session.session_id, 'session-b');
  assert.equal(h.state.error, 'Project B current status');
  assert.deepEqual(h.calls.remember, []);
  assert.deepEqual(h.calls.sync, []);
});

test('an old create finishing cannot clear another project active create flag', async () => {
  const h = harness();
  const pending = deferred();
  h.api.createPiCopilotSession = () => pending.promise;
  const run = h.nav.createSession();
  h.switchProject();
  h.state.creating = true;
  pending.resolve({ session: row('late-a') });
  await run;
  assert.equal(h.state.creating, true);
  assert.equal(h.state.session.session_id, 'session-b');
});

test('a delayed project-session list cannot replace another project list or open a row', async () => {
  const h = harness();
  const pending = deferred();
  h.api.loadPiCopilotSessions = (limit, project) => { h.calls.list.push({ limit, project }); return pending.promise; };
  const run = h.nav.loadProjectSessions(false);
  h.switchProject();
  pending.resolve({ sessions: [row('late-a')] });
  await run;
  assert.equal(h.calls.list[0].project, 'project-a');
  assert.deepEqual(plain(h.state.sessions).map(session => session.session_id), ['session-b']);
  assert.deepEqual(h.calls.opened, []);
});

test('the production openSession ignores a delayed session response after project switch', async () => {
  const h = harness();
  const pending = deferred();
  h.api.loadPiCopilotSession = (id, project) => { h.calls.load.push({ id, project }); return pending.promise; };
  const run = h.context.openSession('session-a-2');
  h.switchProject();
  pending.resolve({ session: row('session-a-2') });
  await run;
  assert.deepEqual(h.calls.load[0], { id: 'session-a-2', project: 'project-a' });
  assert.equal(h.state.session.session_id, 'session-b');
  assert.deepEqual(h.calls.remember, []);
});

test('the production openSession ignores a delayed error after project switch', async () => {
  const h = harness();
  const pending = deferred();
  h.api.loadPiCopilotSession = () => pending.promise;
  const run = h.context.openSession('session-a-2');
  h.switchProject();
  pending.reject(new Error('Project A session failed'));
  await run;
  assert.equal(h.state.error, 'Project B current status');
  assert.deepEqual(h.calls.remember, []);
});

test('a session workflow finishing after project switch cannot progress the new project', async () => {
  const h = harness();
  const pending = deferred();
  const progressed = [];
  let loading = 0;
  h.context.loadWorkflow = () => { loading++; return pending.promise; };
  h.context.PLAN_ACTIONS.continueSystemOwnedPlanProgression = async () => progressed.push(h.state.project.id);
  const run = h.context.openSession('session-a-2');
  await flush();
  assert.equal(loading, 1);
  assert.equal(h.calls.transcriptUpdates.length, 1);
  assert.equal(h.calls.transcriptUpdates[0].session.session_id, 'session-a-2');
  h.switchProject();
  pending.resolve();
  await run;
  assert.deepEqual(progressed, []);
  assert.equal(h.state.session.session_id, 'session-b');
});

test('a language change waits for the active turn before replacing its session', async () => {
  const h = harness({ busy: true, jobId: 'active-message-job' });
  h.context.window.EU_LANG = 'en';
  h.nav.handleLanguageChange();
  assert.equal(h.state.pendingLanguageReload, true);
  assert.equal(h.state.session.session_id, 'session-a');
  assert.equal(h.state.busy, true);
  assert.equal(h.state.jobId, 'active-message-job');
  assert.equal(h.calls.closeSource, 0);
  assert.deepEqual(h.calls.list, []);
  // This is the same owner entry point invoked by watchJob after the server
  // turn settles; no server turn is fabricated or advanced by this test.
  h.state.busy = false;
  await h.nav.reloadSessionsForLanguage();
  assert.equal(h.state.pendingLanguageReload, false);
  assert.equal(h.state.jobId, '');
  assert.equal(h.calls.closeSource, 1);
  assert.deepEqual(h.calls.list, [{ limit: 100, project: 'project-a' }]);
});

for (const [from, to] of [['en', 'zh'], ['zh', 'en']]) {
  test(`switching UI language ${from}→${to} preserves the confirmed conversation and draft`, async () => {
    const source = { status: 'confirmed' };
    const skills = [{ source: 'builtin', id: 'cohort-characterization-table-one' }];
    const selected = row('session-a', { language: from, data_source_authorization: source, draft_attached_skills: skills });
    const h = harness({ session: selected, sessions: [selected], draft: 'Unsaved synthetic question' });
    h.context.window.EU_LANG = from;
    h.context.SESSION_NAVIGATION = h.nav;
    vm.runInContext(section('  function uiLanguage(', '  function displaySessionTitle('), h.context);
    vm.runInContext(section('  function handleLanguageChange(', '  function reconcileDurableWrapupActivity('), h.context);
    h.context.window.EU_LANG = to;
    h.context.handleLanguageChange();
    await flush();
    assert.ok(h.state.session === selected, 'the confirmed conversation remains selected');
    assert.equal(h.state.draft, 'Unsaved synthetic question');
    assert.equal(h.state.session.draft_attached_skills, skills);
    assert.equal(h.state.session.data_source_authorization, source);
    assert.equal(h.state.session.language, from);
    assert.equal(h.context.sessionMatchesUiLanguage(selected), true);
    assert.equal(h.context.sessionMatchesUiLanguage(row('session-other', { language: from })), false);
    assert.deepEqual(h.calls.list, []);
  });
}

test('a new conversation carries the Skill Hub question alongside its method during startup', async () => {
  const input = { value: '' };
  const startup = deferred();
  const h = harness({ startupPromise: startup.promise, host: { querySelector: () => input } });
  const question = 'Use this method to plan my synthetic study';
  const pending = new Map([
    ['easyicu.skillHub.method', JSON.stringify({ kind: 'method', id: 'survival' })],
    ['easyicu.skillHub.question', question],
  ]);
  h.context.window.sessionStorage = { getItem: key => pending.get(key), removeItem: key => pending.delete(key) };
  h.modules.declare('skillAttach', {
    attached: (session, source, id) => session.draft_attached_skills?.some(row => row.source === source && row.id === id),
    ensure: async (_project, session, source, id) => { session.draft_attached_skills = [{ source, id }]; },
  });
  for (const owner of ['study-workspace', 'events']) {
    vm.runInContext(fs.readFileSync(path.join(JS, `screens-guided-pi-${owner}.js`), 'utf8'), h.context);
  }
  const workspace = h.modules.require('studyWorkspace').create({ tr: h.context.tr, esc: String });
  Object.assign(h.context.STUDY_WORKSPACE, workspace);
  const events = h.modules.require('events').create({ state: h.state, projectId: h.context.projectId,
    STUDY_WORKSPACE: workspace });
  await h.nav.createSession();
  events.restoreComposer();
  assert.equal(pending.has('easyicu.skillHub.question'), false);
  h.state.session = { ...h.state.session };
  h.state.startupPromise = null;
  startup.resolve();
  await startup.promise;
  assert.deepEqual(plain(h.state.session.draft_attached_skills), [{ source: 'builtin', id: 'survival' }]);
  assert.equal(input.value, question);
  assert.equal(h.state.draft, question);
  assert.equal(pending.has('easyicu.skillHub.question'), false);
  input.value = 'Updated draft';
  events.restoreComposer();
  assert.equal(input.value, 'Updated draft');
});

async function startHubAttachment({ storage = new Map(), hostDraft = {}, launch = true, composerVisible = () => true } = {}) {
  const h = harness({ host: null });
  let panel;
  const input = { value: '', focus() {}, setSelectionRange() {}, matches: selector => selector === '[data-gpi-input]',
    closest: selector => selector === '.gpi-panel[inert]' && panel?.inert ? panel : null };
  const listeners = new Map(), save = deferred();
  const key = 'easyicu.skillHub.question', writes = [], skill = { source: 'builtin', id: 'synthetic', version: 'v1' };
  const saving = deferred();
  h.api.loadPiCopilotSession = async (id, project) => ({ session: row(id, id === 'created-a' && project === 'project-a'
    ? { draft_attached_skills: hostDraft.skills } : {}) });
  Object.assign(h.context.window, { t: h.context.tr, EU_HTML: { esc: String }, sessionStorage: {
    getItem: key => storage.get(key), setItem: (key, value) => storage.set(key, value), removeItem: key => storage.delete(key),
  }, EU_API: { loadPiSessionSkills: async () => ({ items: [skill] }),
    setPiDraftSkills: async (id, body) => {
      writes.push([id, plain(body)]);
      saving.resolve();
      const payload = await save.promise;
      hostDraft.skills = plain(payload.attached_skills);
      return payload;
    } } });
  Object.assign(h.context, { location: {}, FIRST_RUN: null, HOME: null, document: { addEventListener() {} },
    IDEA_SOURCE: null, loadStatus: async () => h.context.render(), openHostedConversation() {}, createSession: h.nav.createSession });
  h.context.HOST_JOBS.stopAll = () => {};
  for (const file of ['guided-pi-study-workspace', 'guided-pi-events', 'guided-pi-skill-attach', 'skills-workflows', 'guided-pi-message-queue']) {
    vm.runInContext(fs.readFileSync(path.join(JS, `screens-${file}.js`), 'utf8'), h.context);
  }
  const workspace = h.modules.require('studyWorkspace').create({ tr: h.context.tr, esc: String, iconHtml: () => '' });
  Object.assign(h.context.STUDY_WORKSPACE, workspace);
  Object.assign(h.context, { sessionIsStale: () => false, agentMode: () => h.state.agentMode,
    turnGrants: () => [], ensureActivity: () => ({}), upsertActivityStep() {}, requestAnimationFrame: fn => fn() });
  vm.runInContext(fs.readFileSync(path.join(JS, 'composer-keyboard.js'), 'utf8'), h.context);
  vm.runInContext(section('  async function sendText(', '  async function continueReplyExplanation('), h.context);
  vm.runInContext(section('  async function sendMessage(', '  async function confirmCohortEligibility('), h.context);
  vm.runInContext(section('  function editWorkflow(', '  function studySetupReviewPrompt('), h.context);
  h.context.MESSAGE_QUEUE = h.modules.require('messageQueue').create({ ...h.context, render: () => h.context.render() });
  const events = h.modules.require('events').create({ ...h.context, CONNECT: null, EFFORT_MENU: null,
    COHORT_ELIGIBILITY: { actionFromEvent: () => null }, MESSAGE_ACTIONS: { handleClick: () => false },
    STUDY_WORKSPACE: workspace, render: () => h.context.render() });
  h.context.wire = events.wire;
  h.context.dismissHeaderOverflow = events.dismissHeaderOverflow;
  h.context.render = () => {
    events.captureComposer();
    panel = composerVisible() ? { inert: false } : null;
    if (!composerVisible()) return;
    input.paintedSession = h.state.session?.session_id;
    input.value = h.state.draft.replace(/^\n/, ''); // HTML textarea parsing consumes one leading LF.
    input.chips = workspace.renderSkillReference(h.context.projectId(), h.state.session);
    events.restoreComposer();
  };
  vm.runInContext(section('  function mount(', '  // A hosted clinician'), h.context);
  vm.runInContext(section('  function bindProject(', '  function setProjectDiscoveryLoading('), h.context);
  if (launch) h.context.window.EU_SKILL_WORKFLOWS.start({ name: 'synthetic', title: 'Synthetic workflow' });
  const question = storage.get(key), startup = h.context.mount({ closest: () => null,
    querySelector: selector => selector === '.gpi-panel' ? panel
      : selector === '[data-gpi-input]' && h.state.session && composerVisible() ? input : null,
    addEventListener: (name, listener) => listeners.set(name, listener),
  });
  if (launch) {
    await saving.promise;
    assert.deepEqual(writes, [['created-a', { project_id: 'project-a', attached_skills: [skill] }]]);
  } else await startup;
  return { ...h, input, question, startup, save, skill, workspace, listeners, storage, hostDraft,
    type(text) { input.value = text; listeners.get('input')({ target: input }); } };
}

for (const control of ['Send', 'Enter', 'Add research requirements', 'Send awaiting progression']) {
  test(`the old conversation's ${control} cannot act on a pending Hub conversation`, async () => {
    const alreadyStarted = control === 'Send awaiting progression';
    const h = await startHubAttachment({ launch: !alreadyStarted });
    const sent = [], progression = deferred();
    h.api.sendPiCopilotMessage = async id => { sent.push(id); return { job_id: 'synthetic-job' }; };
    h.context.PLAN_ACTIONS.continueUserRequestedSystemProgression = () => alreadyStarted ? progression.promise : false;
    h.state.workflow.next_action_code = 'provider_ready_to_generate_plan';
    h.type('Synthetic question for the displayed conversation');

    let completion = h.startup;
    if (alreadyStarted) {
      h.context.window.EU_SKILL_WORKFLOWS.start({ name: 'synthetic', title: 'Synthetic workflow' });
      completion = h.nav.createSession();
    }
    assert.equal(h.input.paintedSession, 'session-a');
    if (control === 'Enter') {
      h.listeners.get('keydown')({ target: h.input, key: 'Enter', preventDefault() {} });
    } else {
      const button = control === 'Add research requirements' ? '[data-gpi-confirm-edit]' : '[data-gpi-send]';
      h.listeners.get('click')({ target: { closest: selector => selector === button ? {} : h.input.closest(selector) } });
    }
    await flush();
    assert.equal(h.state.session.session_id, 'created-a');
    progression.resolve(false);
    await flush();
    assert.deepEqual(sent, [], 'nothing from the old pane can reach the transport');
    assert.equal(h.state.draft, '', 'the old card cannot populate the new conversation');
    assert.ok(h.input.closest('.gpi-panel[inert]'), 'the old panel is inert while saving');
    h.save.resolve({ attached_skills: [h.skill] });
    await completion;
    assert.equal(h.input.paintedSession, 'created-a');
    assert.equal(h.input.closest('.gpi-panel[inert]'), null);
    assert.ok(h.input.value);
  });
}

test('typing in the still-painted conversation during a Hub attachment keeps both drafts scoped', async () => {
  const h = await startHubAttachment();
  assert.equal(h.input.paintedSession, 'session-a');
  h.type('Draft for the displayed conversation');
  h.save.resolve({ attached_skills: [h.skill] });
  await h.startup;
  await h.context.openSession('created-a');
  assert.equal(h.input.value, h.question);
  await h.context.openSession('session-a');
  assert.equal(h.input.value, 'Draft for the displayed conversation');
});
test('Hub startup completion preserves a sibling draft hidden by View all', async () => {
  let tasks;
  const h = await startHubAttachment({ composerVisible: () => !tasks?.shown() });
  vm.runInContext(fs.readFileSync(path.join(JS, 'screens-guided-pi-task-table.js'), 'utf8'), h.context);
  tasks = h.modules.require('taskTable').create({
    state: () => h.state, projectId: h.context.projectId, render: h.context.render, openSession: h.context.openSession,
  });
  await h.context.openSession('other-a');
  h.type('Draft for the sibling conversation');
  tasks.show();
  assert.equal(h.state.host.querySelector('[data-gpi-input]'), null);
  h.save.resolve({ attached_skills: [h.skill] });
  await h.startup;
  await tasks.openSession('other-a');
  assert.equal(h.input.value, 'Draft for the sibling conversation');
});

test('switching conversations during a Skill Hub attachment keeps its question in the new conversation', async () => {
  const h = await startHubAttachment();
  const { input, question, startup, save, skill, workspace } = h;
  await h.context.openSession('other-a');
  save.resolve({ attached_skills: [skill] });
  await startup;
  assert.equal(h.state.session.session_id, 'other-a');
  assert.equal(input.value, '');
  await h.context.openSession('created-a');
  assert.equal(input.value, question);
  assert.match(workspace.renderSkillReference('project-a', h.state.session), /data-gpi-attached-remove="builtin:synthetic"/);
});

for (const saveFirst of [true, false]) {
  test(`New conversation works ${saveFirst ? 'after' : 'before'} a superseded Skill Hub save settles`, async () => {
    const h = await startHubAttachment();
    const sibling = row('other-a', { has_history: true, messages: [{ role: 'user', text: 'Earlier synthetic question' }] });
    h.state.sessions = [sibling];
    h.api.loadPiCopilotSession = async () => ({ session: sibling });
    for (const name of ['task-table', 'session-view']) vm.runInContext(
      fs.readFileSync(path.join(JS, `screens-guided-pi-${name}.js`), 'utf8'), h.context);
    const tasks = h.modules.require('taskTable').create({ ...h.context, state: () => h.state, startEntry: h.nav.startEntry });
    const view = h.modules.require('sessionView').create({
      ...h.context, modules: h.modules, esc: String, iconHtml: () => '', displaySessionTitle: String,
      sessionTraceLabel: () => '', providerBindingSummary: () => '',
    });
    const rail = { innerHTML: '' };
    h.context.document.getElementById = id => id === 'gdConversationRail' ? rail : null;
    h.workspace.syncNavigation({ visible: true, projectId: h.context.projectId(), sessions: h.state.sessions,
      title: h.context.navigationSessionTitle, open: id => { rail.navigation = tasks.openSession(id); },
      create: () => { rail.navigation = tasks.startEntry(); } });
    const clickRail = (selector, button) => {
      rail.onclick({ target: { closest: candidate => candidate === selector ? button : null } });
      return rail.navigation;
    };
    await clickRail('[data-gpi-rail-session]', { dataset: { gpiRailSession: sibling.session_id } });
    assert.equal(h.state.session, sibling);
    const finishSave = () => { h.save.resolve({ attached_skills: [h.skill] }); return h.startup; };
    if (saveFirst) await finishSave();
    const next = deferred();
    h.api.createPiCopilotSession = () => next.promise;
    const creation = clickRail('[data-gpi-rail-new]', {});
    if (!saveFirst) await finishSave();
    assert.deepEqual(h.hostDraft.skills, [h.skill]);
    assert.equal(h.state.creating, true, 'the new create holds the lock while its API call is pending');
    next.resolve({ session: row('next-a') });
    await creation;
    assert.equal(h.state.session?.session_id, 'next-a');
    assert.doesNotMatch(view.activatePanel(), /data-gpi-(?:create|new-workspace)\s+disabled/);
  });
}

test('a restored Hub question with a leading newline stays in its conversation', async () => {
  const h = await startHubAttachment();
  await h.context.openSession('other-a');
  h.save.resolve({ attached_skills: [h.skill] });
  await h.startup;
  await h.context.openSession('created-a');
  assert.equal(h.input.value, h.question);
  h.type('\n' + h.question);
  h.context.render();
  await h.context.openSession('other-a');
  assert.equal(h.input.value, '', 'another conversation must open with an empty composer');
  assert.equal(h.state.draft, '');
  await h.context.openSession('created-a');
  assert.equal(h.input.value, '\n' + h.question);
  h.switchProject();
  await h.context.openSession('created-a');
  assert.equal(h.input.value, '');
});

test('returning before a Hub save completes restores the matching composer on save', async () => {
  const h = await startHubAttachment();
  await h.context.openSession('other-a');
  await h.context.openSession('created-a');
  assert.equal(h.input.value, '');
  assert.equal(h.state.session.draft_attached_skills, undefined);
  h.save.resolve({ attached_skills: [h.skill] });
  await h.startup;
  assert.equal(h.input.value, h.question, 'the question must appear without reopening again');
  assert.match(h.input.chips, /data-gpi-attached-remove="builtin:synthetic"/);
});

for (const kind of ['Hub', 'ordinary', 'empty']) {
  for (const transition of ['round trip', 'pending attachment', 'reload', 'project switch']) {
    test(`scoped composer matrix: ${kind} / ${transition}`, async () => {
      let h = await startHubAttachment();
      const ordinary = 'Synthetic ordinary composer text';
      const question = h.question;
      const ids = { Hub: 'created-a', ordinary: 'other-a', empty: 'session-a' };
      const open = name => h.context.openSession(ids[name]);
      const check = (name, pending = false, reloaded = false) => {
        const attached = name === 'Hub' && !pending;
        // Draft text is in memory for this page. Saved Skill chips still survive reload.
        assert.equal(h.input.value, reloaded ? '' : attached ? question : name === 'ordinary' ? ordinary : '');
        assert.equal(h.state.draft, h.input.value);
        assert.equal(h.input.chips.includes('data-gpi-attached-remove="builtin:synthetic"'), attached);
      };
      const finish = async () => { h.save.resolve({ attached_skills: [h.skill] }); await h.startup; };
      const pending = transition === 'pending attachment';
      const other = kind === 'ordinary' ? 'Hub' : 'ordinary';
      await open('ordinary');
      if (!pending) { await finish(); await open('Hub'); check('Hub'); await open('ordinary'); }
      if (transition === 'round trip') {
        h.listeners.get('click')({ target: { closest: selector => selector === '[data-gpi-composer-prefill]'
          ? { dataset: { gpiComposerPrefill: ordinary } } : null } });
      } else {
        h.type(ordinary);
      }
      if (pending) {
        await open(kind); check(kind, true);
        await finish(); check(kind);
      }
      if (transition === 'reload') h = await startHubAttachment({ storage: h.storage, hostDraft: h.hostDraft, launch: false });
      if (transition === 'project switch') {
        await h.context.bindProject({ id: 'project-b' });
        await open(kind);
        assert.equal(h.input.value, '');
        assert.equal(h.input.chips, '');
        await h.context.bindProject({ id: 'project-a' });
      }
      for (const name of [kind, other, kind]) { await open(name); check(name, false, transition === 'reload'); }
    });
  }
}

test('new conversation reuses the currently empty draft without creating or opening another', async () => {
  const h = harness();
  await h.nav.startEntry();
  assert.equal(h.state.session.session_id, 'session-a');
  assert.deepEqual(h.calls.create, []);
  assert.deepEqual(h.calls.opened, []);
});

test('successful conversation and project removal purge only their drafts', async () => {
  const h = await startHubAttachment({ launch: false });
  for (const id of ['session-a', 'other-a', 'third-a']) { await h.context.openSession(id); h.type(id); }
  await h.nav.removeSession(row('other-a'));
  await h.nav.removeSession(h.state.session);
  // The synthetic host can reopen a removed ID to expose any retained browser draft.
  for (const id of ['third-a', 'other-a']) { await h.context.openSession(id); assert.equal(h.input.value, ''); }
  await h.context.openSession('session-a');
  assert.equal(h.input.value, 'session-a');
  await h.context.openSession('other-a'); h.type('second draft');
  await h.context.bindProject({ id: 'project-b' }); await h.context.openSession('session-a'); h.type('sibling project');
  await h.context.bindProject({ id: 'project-a' }); await h.context.openSession('session-a');
  await h.api.removeGuidedDraft({ draft_id: 'project-a', trash_project_folder: true });
  assert.equal(h.state.draft, 'session-a', 'an unconfirmed trash operation leaves the draft intact');
  await h.api.removeGuidedDraft({ draft_id: 'project-a', trash_project_folder: true, trash_confirmation: 'project-a' });
  await h.context.bindProject(null);
  await h.context.bindProject({ id: 'project-a' });
  for (const id of ['session-a', 'other-a']) { await h.context.openSession(id); assert.equal(h.input.value, ''); }
  await h.context.bindProject({ id: 'project-b' }); await h.context.openSession('session-a');
  assert.equal(h.input.value, 'sibling project');
});

async function offscreenQueueResponse(response, edited = false) {
  const h = await startHubAttachment({ launch: false });
  const ack = deferred();
  h.api.sendPiCopilotMessage = (session, body) => {
    assert.deepEqual([session, body.project_id, body.message, body.queue_if_busy], ['session-a', 'project-a', 'queued text', true]);
    return ack.promise;
  };
  h.type('queued text'); h.state.busy = true;
  const send = h.context.MESSAGE_QUEUE.send('queued text');
  if (edited) { h.type('newer text'); h.type('queued text'); }
  await h.context.bindProject({ id: 'project-b' }); await h.context.openSession('session-a'); h.type('sibling draft');
  ack.resolve(response);
  await send;
  assert.equal(h.input.value, 'sibling draft');
  await h.context.bindProject({ id: 'project-a' }); await h.context.openSession('session-a');
  return h.input.value;
}

test('queue acknowledgement clears the submitted pair and preserves later edits', async () => {
  const queued = { status: 'queued', queue_item_id: 'item-a', queue: { items: [{ id: 'item-a', status: 'queued' }] } };
  assert.equal(await offscreenQueueResponse(queued), '');
  assert.equal(await offscreenQueueResponse(queued, true), 'queued text');
  assert.equal(await offscreenQueueResponse({ status: 'submitted', job_id: 'job-a' }), '');
  assert.equal(await offscreenQueueResponse(null), 'queued text');
});

test('a partial queue acknowledgement preserves the submitted draft across a project switch', async () => {
  for (const response of [
    { status: 'queued', queue: {} },
    { status: 'queued', queue: { items: [] } },
    { status: 'queued', queue_item_id: ' ', queue: { items: [] } },
    { status: 'queued', queue_item_id: 'item-a' },
    { status: 'submitted', job_id: 42 },
  ]) {
    assert.equal(await offscreenQueueResponse(response), 'queued text');
  }
});

test('new conversation reuses an existing empty draft of the current project', async () => {
  const h = harness({ messages: [{ role: 'user', text: 'Existing discussion' }], sessions: [row('session-a'), row('empty-a', { empty: true })] });
  await h.nav.startEntry();
  assert.equal(h.state.session.session_id, 'empty-a');
  assert.deepEqual(h.calls.create, []);
  assert.deepEqual(h.calls.opened, ['empty-a']);
  assert.deepEqual(h.calls.load, [{ id: 'empty-a', project: 'project-a' }]);
});

test('rename sends a normalized title with the selected project identity', async () => {
  const h = harness();
  await h.nav.renameSession(h.state.session);
  assert.deepEqual(h.calls.rename, [{ id: 'session-a', project_id: 'project-a', title: 'Renamed conversation' }]);
  assert.equal(h.state.session.title, 'Renamed conversation');
  assert.equal(h.state.sessions[0].title, 'Renamed conversation');
});

test('a late rename response cannot clear another project status', async () => {
  const h = harness();
  const pending = deferred();
  h.api.renamePiCopilotSession = () => pending.promise;
  const run = h.nav.renameSession(h.state.session);
  h.switchProject();
  pending.resolve({ session: row('session-a', { title: 'Renamed conversation' }) });
  await run;
  assert.equal(h.state.error, 'Project B current status');
  assert.equal(h.state.session.session_id, 'session-b');
});

test('remove sends the selected project identity and opens the next matching conversation', async () => {
  const h = harness({ sessions: [row('session-a'), row('session-a-next')] });
  await h.nav.removeSession(h.state.session);
  assert.deepEqual(h.calls.remove, [{ id: 'session-a', project_id: 'project-a', confirm: true }]);
  assert.equal(h.state.session.session_id, 'session-a-next');
  assert.deepEqual(h.calls.opened, ['session-a-next']);
});

test('a delayed selected-conversation delete cannot clear the new project conversation', async () => {
  const h = harness();
  const pending = deferred();
  h.api.deletePiCopilotSession = () => pending.promise;
  const run = h.nav.removeSession(h.state.session);
  h.switchProject();
  pending.resolve({});
  await run;
  assert.equal(h.state.session.session_id, 'session-b');
  assert.equal(h.state.messages[0].text, 'Project B question');
  assert.equal(h.state.error, 'Project B current status');
  assert.deepEqual(h.calls.remember, []);
  assert.deepEqual(h.calls.sync, []);
});

test('deleting an old selected conversation cannot clear a newer selection in the same project', async () => {
  const h = harness({ sessions: [row('session-a'), row('session-a-next')] });
  const pending = deferred();
  h.api.deletePiCopilotSession = () => pending.promise;
  const run = h.nav.removeSession(h.state.session);
  await h.context.openSession('session-a-next');
  const rememberedBefore = h.calls.remember.length;
  const syncedBefore = h.calls.sync.length;
  pending.resolve({});
  await run;
  assert.equal(h.state.session.session_id, 'session-a-next');
  assert.equal(h.calls.remember.length, rememberedBefore, 'do not clear then restore the new selected conversation');
  assert.equal(h.calls.sync.length, syncedBefore, 'do not replace the new conversation URL');
});

test('stale default offers a recovery only for the current project after failed create', async () => {
  const h = harness({ session: null });
  let callback;
  h.modules.declare('skillAttach', {
    noteDefaultFailure: async (project, error) => project === 'project-a' && error.code === 'skill_attachment_stale',
    bindDefaultRecovery: (_host, _project, onResult) => { callback = onResult; },
    clearDefaultFailure() {},
  });
  h.api.createPiCopilotSession = async () => { throw Object.assign(new Error('stale'), { code: 'skill_attachment_stale' }); };
  await h.nav.createSession();
  assert.equal(h.state.session, null);
  assert.match(h.state.error, /项目默认技能已更改或不可用/);
  assert.equal(typeof callback, 'function');
  callback('project-a', true, '');
  assert.match(h.state.error, /已移除本项目默认技能/);
});

test('late stale-default lookup cannot attach recovery to a different project', async () => {
  const h = harness({ session: null });
  const pending = deferred();
  let bound = false;
  let isCurrent;
  h.modules.declare('skillAttach', {
    noteDefaultFailure: (_project, _error, predicate) => { isCurrent = predicate; return pending.promise; },
    bindDefaultRecovery: () => { bound = true; },
  });
  h.api.createPiCopilotSession = async () => { throw Object.assign(new Error('stale'), { code: 'skill_attachment_stale' }); };
  const run = h.nav.createSession();
  await flush();
  h.switchProject();
  assert.equal(isCurrent(), false);
  pending.resolve(true);
  await run;
  assert.equal(bound, false);
  assert.equal(h.state.error, 'Project B current status');
});

test('a stale hub attachment after session creation is not mistaken for a stale project default', async () => {
  const h = harness({ session: null });
  let checked = false;
  h.modules.declare('skillAttach', { noteDefaultFailure: async () => { checked = true; return true; }, clearDefaultFailure() {} });
  h.context.STUDY_WORKSPACE.applyHubIntent = () => { throw Object.assign(new Error('attachment stale'), { code: 'skill_attachment_stale' }); };
  await h.nav.createSession();
  assert.equal(h.state.session.session_id, 'created-a');
  assert.equal(h.state.error, 'attachment stale');
  assert.equal(checked, false);
});
