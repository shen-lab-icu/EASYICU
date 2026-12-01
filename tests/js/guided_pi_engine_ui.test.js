'use strict';
/* engine=pi Copilot UI contracts (screens-guided-pi-engine.js and
   screens-settings-pi-engine.js). The engine-run endpoints are mocked here
   from fixture receipts and results; production code holds no mock. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
require(path.resolve('tests/js/guided_pi_module_harness.cjs'));

const listeners = {};
global.document = {
  addEventListener(type, handler) { listeners[type] = handler; },
  querySelectorAll: () => [],
  querySelector: () => null,
};
global.window = { EU_LANG: 'en' };
let Checkpoint;
global.customElements = { define(_name, ctor) { Checkpoint = ctor; } };
global.HTMLElement = class {};

// ---- Fixture server: the frozen UI endpoints from pi_engine/INTERFACES.md ----
const RESULTS = {
  schema_version: 'easyicu.pi_engine.results/1',
  question: 'Does early vasopressin lower 28-day mortality?', database: 'miiv_demo',
  cohort_flow: [{ step: 'ICU stays', n: 140 }, { step: 'Adults with septic shock', n: 60, excluded: 80, reason: 'no shock' }],
  definitions: [{ role: 'exposure', key: 'vasopressin_early', variant: 'within_6h' }, { role: 'outcome', key: 'death_28d', note: 'from admission' }],
  estimates: [
    { id: 'e1', label: 'Early vasopressin vs none', measure: 'HR', estimate: 0.8234, ci_low: 0.711, ci_high: 0.951, p_value: 0.0004, n: 60, events: 20, method: 'Cox PH' },
    { id: 'e2', label: 'Subgroup <script>x</script>', measure: 'HR', method: 'Cox PH', supported: false, unsupported_reason: 'n<10' },
  ],
  tables: [{ id: 't1', title: 'Baseline', columns: ['Variable', 'Value'], rows: [['Age, median', 64]] }],
  limitations: ['Demo data only'],
};
const server = {
  configs: {
    legacyProject: { engine: 'legacy', disabled_tool_groups: [], disabled_tools: [], disabled_skills: [], raw_tables_mode: false, min_cell: 10, round_to: 10 },
    piProject: { engine: 'pi', disabled_tool_groups: ['literature'], disabled_tools: [], disabled_skills: ['idea-mining'], raw_tables_mode: false, min_cell: 10, round_to: 10 },
  },
  skills: ['cohort-design', 'idea-mining', 'survival'],
  runs: { piProject: [
    { run_id: 'run-1', started: '2026-11-25T08:00:00Z', ended: '2026-11-25T08:20:00Z', status: 'done', engine: 'pi' },
    { run_id: 'run-2', started: '2026-11-25T09:00:00Z', ended: null, status: 'running', engine: 'pi' },
  ] },
  receipts: {
    'run-2': {
      run_id: 'run-2', job_id: 'job-42', model: 'stub-model', started: '2026-11-25T09:00:00Z', ended: null, status: 'running',
      engine_config: {}, deliverables: [], validator_findings: [],
      tools_called: [
        { tool: 'pe_data_cohort', ts: '2026-11-25T09:00:05Z', guard_status: 'passed' },
        { tool: 'pe_methods_cox', ts: '2026-11-25T09:01:00Z', guard_status: 'redacted' },
        { tool: 'pe_sandbox_run_python', ts: '2026-11-25T09:02:00Z', guard_status: 'blocked' },
      ],
    },
  },
  files: {
    'run-2/results/result_tables.json': JSON.stringify(RESULTS),
    'run-2/manuscript/manuscript.md': '# Early vasopressin\n\nWe studied **60** stays.',
  },
};
const calls = [];
window.fetch = async (url, options = {}) => {
  const method = options.method || 'GET';
  calls.push({ method, url, body: options.body });
  const parsed = new URL(url, 'http://local');
  const project = parsed.searchParams.get('project_id');
  const json = value => ({ ok: true, status: 200, json: async () => JSON.parse(JSON.stringify(value)), text: async () => JSON.stringify(value) });
  if (parsed.pathname === '/api/copilot/pi/engine-config' && method === 'GET') return json({ ...server.configs[project], available_skills: server.skills });
  if (parsed.pathname === '/api/copilot/pi/engine-config' && method === 'PUT') {
    const body = JSON.parse(options.body);
    server.configs[project] = body;
    return json({ ok: true, config: body });
  }
  if (parsed.pathname === '/api/copilot/pi/engine-runs') return json(server.runs[project] || []);
  if (parsed.pathname.endsWith('/review')) return method === 'POST' ? server.decision : json(server.review);
  let match = parsed.pathname.match(/^\/api\/copilot\/pi\/engine-runs\/([^/]+)\/receipt$/);
  if (match) return json(server.receipts[decodeURIComponent(match[1])]);
  match = parsed.pathname.match(/^\/api\/copilot\/pi\/engine-runs\/([^/]+)\/files\/(.+)$/);
  if (match) {
    const key = decodeURIComponent(match[1]) + '/' + match[2].split('/').map(decodeURIComponent).join('/');
    if (!(key in server.files)) return { ok: false, status: 404 };
    return { ok: true, status: 200, json: async () => JSON.parse(server.files[key]), text: async () => server.files[key] };
  }
  return { ok: false, status: 404 };
};
const cancelled = [];
window.EU_API = { cancelJob: async (jobId, reason) => { cancelled.push([jobId, reason]); return { ok: true }; } };

const ownerMaps = [], NativeMap = global.Map;
global.Map = class extends NativeMap {
  constructor(...args) { super(...args); ownerMaps.push(this); }
};
try { for (const file of process.argv.slice(2)) require(path.resolve(file)); }
finally { global.Map = NativeMap; }
const engine = window.EasyICU.guidedPi.require('piEngine');
const settings = window.EU_SETTINGS_PI_ENGINE;
const flush = async () => { for (let i = 0; i < 10; i += 1) await new Promise(resolve => setImmediate(resolve)); };

(async () => {
  // 1. engine=legacy: nothing renders and no engine-run endpoint is read.
  engine.render({ projectId: 'legacyProject' });
  await engine.load('legacyProject');
  assert.equal(engine.render({ projectId: 'legacyProject' }), '', 'legacy conversations hold no engine markup');
  assert.ok(!calls.some(call => call.url.includes('/engine-runs')), 'legacy never reads engine runs');
  const sessionView = fs.readFileSync(path.resolve('src/easyicu/webserver/static/js/screens-guided-pi-session-view.js'), 'utf8');
  assert.match(sessionView, /MODULES\.optional\('piEngine'\)\?\.render\(\{\s+projectId: projectId\(\), jobId: state\.busy \? state\.jobId : '',\s+\}\) \|\| ''/,
    'the conversation adds only the owner output, which is empty for legacy');

  // 2. engine=pi, running run: progress from the fixture receipt.
  engine.render({ projectId: 'piProject' });
  await engine.load('piProject');
  await flush();
  let html = engine.render({ projectId: 'piProject' });
  assert.match(html, /data-gpi-engine/);
  assert.match(html, /Research run · Running/);
  assert.match(html, /stub-model/);
  assert.match(html, /3 tool calls · 1 passed · 1 redacted · 1 blocked/);
  assert.match(html, /<code>pe_methods_cox<\/code><span class="gpi-engine-chip is-redacted">redacted<\/span>/);
  assert.match(html, /<code>pe_sandbox_run_python<\/code><span class="gpi-engine-chip is-blocked">blocked<\/span>/);
  assert.match(html, /data-gpi-engine-cancel="job-42"/);
  assert.ok(!html.includes('gpi-engine-files'), 'deliverables wait until the run ends');

  // 3. Cancel posts to the existing jobs API with the receipt's job id.
  const button = { disabled: false, dataset: { gpiEngineCancel: 'job-42', gpiEngineRun: 'run-2' } };
  assert.equal(listeners.click({ target: { closest: selector => selector === '[data-gpi-engine-cancel]' ? button : null } }), true);
  await flush();
  assert.deepEqual(cancelled, [['job-42', 'user_requested']]);
  assert.match(engine.render({ projectId: 'piProject' }), /data-gpi-engine-cancel="job-42" data-gpi-engine-run="run-2" disabled>Stopping…/);

  // 4. The run ends: deliverables render from the fixture receipt and results.
  server.runs.piProject[1] = { ...server.runs.piProject[1], status: 'done', ended: '2026-11-25T09:30:00Z' };
  server.receipts['run-2'] = { ...server.receipts['run-2'], status: 'done', ended: '2026-11-25T09:30:00Z',
    deliverables: [
      { path: 'results/result_tables.json', sha256: 'a', bytes: 2048 },
      { path: 'manuscript/manuscript.md', sha256: 'b', bytes: 900 },
      { path: 'manuscript/manuscript.pdf', sha256: 'c', bytes: 40960 },
      { path: 'figures/km_curve.png', sha256: 'd', bytes: 30000 },
      { path: 'tables/analysis.parquet', sha256: 'e', bytes: 1 },
      { path: 'code/analysis.py', sha256: 'f', bytes: 1 },
      { path: 'results/../tables/analysis.parquet', sha256: 'g', bytes: 1 },
    ],
    validator_findings: [{ severity: 'warning', code: 'flow_mismatch', message: 'Flow <b>n</b> differs', fix_hint: 'Recount step 2', location: 'results/result_tables.json#cohort_flow' }] };
  await engine.refresh('piProject');
  listeners.toggle({ target: { open: true, dataset: { gpiEngineOpen: 'deliverables:run-2' } } });
  await flush();
  html = engine.render({ projectId: 'piProject' });
  assert.match(html, /Research run · Complete/);
  assert.ok(!html.includes('data-gpi-engine-cancel'), 'an ended run offers no Cancel');
  assert.match(html, /href="\/api\/copilot\/pi\/engine-runs\/run-2\/files\/manuscript\/manuscript\.pdf"/);
  assert.match(html, /<p class="gpi-md-heading">Early vasopressin<\/p><p>We studied <strong>60<\/strong> stays\.<\/p>/, 'manuscript markdown is previewed through the markdown owner');
  assert.match(html, /<caption>Cohort flow<\/caption>/);
  assert.match(html, /<td>Adults with septic shock<\/td><td>60<\/td><td>80<\/td><td>no shock<\/td>/);
  assert.match(html, /<td>exposure<\/td><td>vasopressin_early<\/td><td>within_6h<\/td>/);
  assert.match(html, /<td>0\.82 \(0\.71–0\.95\)<\/td><td>&lt;0\.001<\/td><td>60<\/td><td>20<\/td><td>Cox PH<\/td>/);
  assert.match(html, /Not supported: n&lt;10/);
  assert.match(html, /<caption>Baseline<\/caption>/);
  assert.match(html, /<img src="\/api\/copilot\/pi\/engine-runs\/run-2\/files\/figures\/km_curve\.png"/);
  assert.match(html, /Validator findings \(advisory\)/);
  assert.match(html, /Fix: Recount step 2/);
  assert.ok(!html.includes('<script>') && !html.includes('<b>n</b>'), 'run text is escaped');
  for (const hidden of ['tables/', 'code/', 'analysis.parquet', 'analysis.py']) {
    assert.ok(!html.includes(hidden), `the UI never lists ${hidden}`);
  }
  assert.ok(!calls.some(call => /\/files\/(tables|code)\//.test(call.url) || call.url.includes('..')), 'tables/ and code/ are never fetched');
  assert.equal(engine.readable('tables/x.parquet'), false);
  assert.equal(engine.readable('code/a.py'), false);
  assert.equal(engine.readable('results/../code/a.py'), false);
  assert.equal(engine.readable('figures/a.png'), true);
  await assert.rejects(engine.transport.loadFile('run-2', 'tables/analysis.parquet'));

  // A follow-up can pause before the browser ever observes it as running.
  const originalRuns = server.runs.piProject.slice();
  const originalQuery = document.querySelector;
  const originalSetTimeout = global.setTimeout;
  const originalClearTimeout = global.clearTimeout;
  let poll;
  try {
    document.querySelector = () => ({});
    global.setTimeout = callback => { poll = () => { poll = null; callback(); }; return 1; };
    global.clearTimeout = () => { poll = null; };
    const context = { projectId: 'piProject', jobId: 'run-next' };
    engine.render(context);
    await engine.state.loading;
    assert.equal(typeof poll, 'function', 'poll while the active job has no receipt yet');
    server.runs.piProject.push(
      { run_id: 'run-next', started: '2026-11-25T10:00:00Z', status: 'paused' },
      { run_id: 'run-other', started: '2026-11-25T11:00:00Z', status: 'paused' },
    );
    server.receipts['run-next'] = { status: 'paused' };
    poll();
    await engine.state.loading;
    html = engine.render(context);
    assert.match(html, /data-run="run-next" data-project="piProject"/);
    assert.doesNotMatch(html, /data-run="run-other"/);
    assert.equal(poll, null, 'leave the review mounted until a decision');
    let view;
    const repaint = async (next = context) => {
      engine.render(next);
      if (view) {
        view.review.isConnected = false;
        view.review.disconnectedCallback?.();
        view = undefined;
      }
      await engine.state.loading;
      const slot = /<pi-engine-checkpoint data-run="([^"]+)" data-project="([^"]+)"/.exec(engine.render(next));
      if (!slot) return;
      const status = {}, input = { value: '', focus() {} }, confirm = { disabled: false }, change = { disabled: false };
      const form = { hidden: true, querySelector: () => input };
      const controls = { p: status, form, '[data-confirm]': confirm, '[data-change]': change };
      const review = Object.assign(new Checkpoint(), { isConnected: true,
        dataset: { run: slot[1], project: slot[2] }, querySelector: key => controls[key] });
      await review.connectedCallback();
      view = { review, status, form, input, confirm, change };
    };
    server.review = null;
    await repaint();
    const { review, status, form, input, confirm, change } = view;
    assert.match(status.textContent, /could not be loaded/);
    server.review = { kind: 'cohort', digest: 'a'.repeat(64), definition: ['population@1'],
      eligibility: {}, flow: { columns: ['n_remaining'], rows: [['<10']] }, unexpected: 'hidden-canary' };
    await review.connectedCallback();
    assert.match(review.innerHTML, /&lt;10/);
    assert.doesNotMatch(review.innerHTML, /hidden-canary|aaaaaa/);
    change.onclick();
    confirm.onclick();
    const submit = { preventDefault() {} };
    input.value = '{';
    form.onsubmit(submit);
    assert.match(status.textContent, /Enter a population object/);
    assert.ok(!calls.some(call => call.method === 'POST'), 'no automatic or malformed decision is sent');
    const draft = '{"adults":true}';
    input.value = draft;
    input.oninput?.();
    await repaint();
    const editor = [view.form.hidden, view.input.value];
    if (!view.form.hidden) view.change.onclick();
    let settleConfirm;
    server.decision = new Promise(resolve => { settleConfirm = resolve; });
    view.confirm.onclick();
    await repaint();
    const disabled = [view.confirm.disabled, view.change.disabled];
    view.confirm.onclick();
    const decisions = () => calls.filter(call => call.method === 'POST').map(call => JSON.parse(call.body));
    assert.deepEqual({ editor, disabled, decisions: decisions() },
      { editor: [false, draft], disabled: [true, true], decisions: [{ action: 'confirm', digest: 'a'.repeat(64) }] },
      'same-card repaint preserves the draft and sends one decision for the digest');

    const idle = { ...context, jobId: '' };
    await repaint(idle);
    assert.equal(view, undefined, 'the idle conversation unmounts the checkpoint');
    await repaint();
    const locked = [view.confirm.disabled, view.change.disabled];
    view.confirm.onclick();
    assert.deepEqual({ locked, draft: view.input.value, decisions: decisions() },
      { locked: [true, true], draft, decisions: [{ action: 'confirm', digest: 'a'.repeat(64) }] },
      'returning to the same checkpoint keeps its draft and sends no duplicate POST');

    server.decision = new Promise(() => {});
    server.configs.otherProject = server.configs.piProject;
    server.runs.otherProject = server.runs.piProject;
    server.receipts['run-other'] = { status: 'paused' };
    server.review.digest = 'b'.repeat(64);
    const scopes = [context, { ...context, jobId: 'run-other' }, { projectId: 'otherProject', jobId: 'run-other' }];
    for (const [index, next] of scopes.entries()) {
      await repaint(next);
      assert.deepEqual([view.form.hidden, view.input.value, view.confirm.disabled, view.change.disabled, decisions().length],
        [true, '', false, false, index + 1], 'a different digest, job or project starts with a fresh editor and buttons');
      view.change.onclick();
      view.input.value = draft;
      view.input.oninput?.();
      view.form.onsubmit(submit);
    }
    server.review.digest = 'a'.repeat(64);
    await repaint();
    server.review.digest = 'b'.repeat(64);
    await repaint(scopes.at(-1));
    settleConfirm({ ok: true, json: async () => ({ error_code: 'pi_review_refused' }) });
    await flush();
    assert.ok(view.confirm.disabled && view.change.disabled, 'settling the first decision keeps the current decision locked');

    server.review.digest = 'a'.repeat(64);
    await repaint();
    assert.deepEqual([view.confirm.disabled, view.change.disabled, view.input.value], [false, false, draft],
      'returning after refusal enables both buttons and restores the same draft');
    const store = ownerMaps.find(map => map.has(JSON.stringify([context.projectId, context.jobId, server.review.digest])));
    view.change.onclick();
    await repaint(idle);
    await repaint();
    assert.deepEqual([view.form.hidden, view.input.value], [false, draft], 'returning restores the open Change editor and its draft');
    view.change.onclick();
    server.decision = Promise.resolve({ ok: true, json: async () => ({ error_code: null }) });
    const beforeRetry = decisions().length;
    view.confirm.onclick();
    assert.equal(decisions().length, beforeRetry + 1, 'a refused Confirm can be retried');
    await flush();
    await repaint();
    assert.ok(!view.confirm.disabled && !view.change.disabled, 'an accepted response also releases its lock');

    const retained = prefix => [...store.keys()].filter(key => key.startsWith(prefix));
    for (let index = 0; index < 150; index += 1) {
      const accepted = index < 128;
      const projectId = accepted ? context.projectId : `retry-${Math.min(index, 148)}`;
      const jobId = `retention-${index}`, run = { run_id: jobId, status: 'paused' };
      server.configs[projectId] = server.configs.piProject;
      server.runs[projectId] = [run];
      server.receipts[jobId] = { status: 'paused' };
      server.review.digest = index.toString(16).padStart(64, '0');
      await repaint({ projectId, jobId });
      view.change.onclick();
      view.input.value = draft;
      view.input.oninput?.();
      view.change.onclick();
      server.decision = new Promise(resolve => { settleConfirm = resolve; });
      view.confirm.onclick();
      assert.ok(view.confirm.disabled && view.change.disabled);
      await repaint(idle);
      assert.equal(view, undefined);
      if (accepted) run.status = 'done';
      settleConfirm({ ok: true, json: async () => ({ error_code: accepted ? null : 'pi_review_refused' }) });
      await flush();
      if (index === 127) assert.equal(retained('["piProject","retention-').length, 0, '128 accepted checkpoints leave zero entries');
    }
    assert.equal(retained('["retry-').length, 20, 'retain up to 20 inactive drafts');
    assert.equal(retained('["retry-128",').length, 0, 'evict the oldest inactive draft');
    assert.equal(retained('["retry-148","retention-148",').length, 0, 'drop a superseded draft');
    console.log('128 accepted checkpoints left 0 entries; 20 inactive drafts remain after eviction and supersession');

    const releases = [];
    const beforePressure = decisions().length;
    server.runs.piProject = [{ run_id: context.jobId, status: 'paused' }];
    for (let index = 0; index < 20; index += 1) {
      const projectId = `pressure-${index}`;
      server.configs[projectId] = server.configs.piProject;
      server.runs[projectId] = server.runs.piProject;
      await repaint({ ...context, projectId });
      view.change.onclick();
      view.input.value = draft;
      view.input.oninput();
      server.decision = new Promise(resolve => { releases.push(resolve); });
      view.form.onsubmit(submit);
      assert.ok(view.change.disabled, 'each edit is locked while its response is pending');
    }
    const edits = decisions().slice(beforePressure);
    assert.equal(edits.length, 20, 'all delayed edits were submitted');
    assert.ok(edits.every(decision => decision.action === 'edit'));

    await repaint();
    view.change.onclick();
    const mountedDraft = '{"adults":false}';
    view.input.value = mountedDraft;
    view.input.oninput();
    for (const release of releases) {
      release({ ok: true, json: async () => ({ error_code: 'pi_review_refused' }) });
      await flush();
    }
    assert.equal(retained('["pressure-').length, 20, 'the detached refused edits fill the inactive cap');
    assert.deepEqual([view.form.hidden, view.input.value], [false, mountedDraft], 'late refusals leave the mounted editor open');
    await repaint();
    assert.deepEqual([view.form.hidden, view.input.value], [false, mountedDraft], 'repainting under cap pressure preserves the mounted draft');
    assert.equal(retained('["pressure-').length, 19, 'detaching the active editor evicts the oldest inactive draft');
    assert.equal(retained('["pressure-0",').length, 0, 'the oldest refusal is evicted');
    console.log('mounted draft survived repaint after 20 late refusals and the inactive cap held at detach');
  } finally {
    document.querySelector = originalQuery;
    global.setTimeout = originalSetTimeout;
    global.clearTimeout = originalClearTimeout;
    server.runs.piProject = originalRuns;
    engine.render({ projectId: 'piProject' });
    await engine.load('piProject');
  }

  // 5. Settings toggles round-trip through GET/PUT engine-config.
  assert.equal(engine.currentProject(), 'piProject');
  await settings.load();
  assert.deepEqual(settings.state.skills, ['cohort-design', 'idea-mining', 'survival']);
  let card = settings.cardHtml();
  assert.match(card, /data-set-pi-engine-toggle="group" value="literature" >/, 'a disabled group is unchecked');
  assert.match(card, /data-set-pi-engine-toggle="group" value="sandbox" checked>/);
  assert.match(card, /data-set-pi-engine-toggle="skill" value="idea-mining" >/);
  settings.toggle('group', 'sandbox', false);
  settings.toggle('group', 'literature', true);
  settings.toggle('skill', 'survival', false);
  settings.toggle('skill', 'idea-mining', true);
  settings.toggle('raw_tables_mode', 'raw_tables_mode', true);
  await settings.save();
  const put = calls.filter(call => call.method === 'PUT').pop();
  assert.equal(put.url, '/api/copilot/pi/engine-config?project_id=piProject');
  assert.deepEqual(JSON.parse(put.body), {
    engine: 'pi', disabled_tool_groups: ['sandbox'], disabled_tools: [], disabled_skills: ['survival'],
    raw_tables_mode: true, min_cell: 10, round_to: 10,
  }, 'the PUT body is exactly an EngineConfig');
  settings.state.saved = null; settings.state.draft = null;
  await settings.load();
  card = settings.cardHtml();
  assert.match(card, /value="sandbox" >/);
  assert.match(card, /value="literature" checked>/);
  assert.match(card, /value="survival" >/);
  assert.match(card, /value="raw_tables_mode" checked>/);

  // 6. Switching the project to legacy hides the conversation view at once.
  settings.toggle('engine', 'legacy', true);
  await settings.save();
  assert.equal(JSON.parse(calls.filter(call => call.method === 'PUT').pop().body).engine, 'legacy');
  assert.equal(engine.render({ projectId: 'piProject' }), '');
  console.log('pi engine UI contracts passed');
})().catch(error => { console.error(error); process.exitCode = 1; });
