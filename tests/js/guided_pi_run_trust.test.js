'use strict';

// Request records read as plain words and never as "nothing sent" when they
// are missing; a run's records are read again on every open; the problem report
// downloads through the host and says when it failed.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const JS = path.resolve(__dirname, '../../src/easyicu/webserver/static/js');
const settle = async () => { for (let i = 0; i < 6; i += 1) await new Promise(resolve => setImmediate(resolve)); };
const VIEW = {
  schema_version: 'easyicu.egress-view/1', status: 'available', reason_code: 'request_metadata_available',
  payload_status: 'withheld',
  requests: [
    { stage: 'pipeline', sequence: 1, purpose: 'planner', provider: 'openrouter', data_classes: ['text', 'schema'], byte_size: 42, state: 'completed', failed: false },
    { stage: 'execution_retry', sequence: 2, purpose: 'coder', provider: 'unknown', data_classes: [], byte_size: 20480, state: 'failed', failed: true },
    { sequence: 3, purpose: 'something_new', provider: 'ollama', data_classes: ['aggregate', 'mystery'], byte_size: null, state: 'in_progress', failed: false },
  ],
};

function harness(overrides = {}) {
  const calls = [];
  const listeners = {};
  const declared = {};
  const nodes = [];
  const window = {
    EU_LANG: 'zh',
    EasyICU: { guidedPi: { declare: (name, api) => { declared[name] = api; } } },
    EU_API: {
      loadRunEgress: async ref => { calls.push(['run', ref]); if (overrides.runFailure) throw overrides.runFailure; return overrides.view || VIEW; },
      loadConversationEgress: async id => { calls.push(['conversation', id]); return { ...VIEW, requests: [] }; },
      downloadProblemBundle: async ref => { calls.push(['bundle', ref]); if (overrides.bundleFailure) throw overrides.bundleFailure; },
      downloadStudyReplay: async ref => { calls.push(['replay', ref]); if (overrides.replayFailure) throw overrides.replayFailure; },
    },
  };
  const document = {
    addEventListener(name, handler) { listeners[name] = handler; },
    querySelectorAll: selector => selector === '[data-gpi-trust-run]' ? nodes : [],
  };
  const context = vm.createContext({ window, document });
  for (const file of ['html-escape.js', 'screens-guided-pi-run-trust.js']) {
    vm.runInContext(fs.readFileSync(path.join(JS, file), 'utf8'), context, { filename: file });
  }
  const section = ref => {
    const body = { innerHTML: '' };
    const node = { dataset: { gpiTrustRun: ref }, open: true, matches: selector => selector === '[data-gpi-trust-run]', querySelector: () => body, body };
    nodes.push(node);
    return node;
  };
  return { trust: declared.runTrust, calls, listeners, section };
}

test('records are plain words: purpose, provider, contents, size and state, never the text', () => {
  const { trust } = harness();
  const html = trust.recordsHtml(VIEW);
  assert.match(html, /这里不显示发出的原文/);
  assert.match(html, /<td>1<\/td><td>制定计划<\/td><td>OpenRouter<\/td><td>文字、数据结构<\/td><td class="gpi-trust-size">42 B<\/td><td>已完成<\/td>/);
  assert.match(html, /<tr class="is-failed"><td>2<\/td><td>编写分析代码 · 重试<\/td><td>未记录<\/td><td>未记录<\/td><td class="gpi-trust-size">20 KB<\/td><td>失败<\/td>/);
  // Unknown codes stay unnamed rather than guessed; the size is not invented.
  assert.match(html, /<td>3<\/td><td>未记录<\/td><td>Ollama（本机）<\/td><td>汇总统计<\/td><td class="gpi-trust-size">—<\/td><td>已发起<\/td>/);
});

test('a missing or unverifiable record never reads as nothing sent', () => {
  const { trust } = harness();
  assert.match(trust.recordsHtml({ status: 'not_recorded', requests: [] }), /没有发送记录。较早的版本不记录这些信息，所以这不代表没有发送过。/);
  assert.match(trust.recordsHtml({ status: 'unavailable', requests: [] }), /发送记录无法核对。/);
  assert.match(trust.recordsHtml({ status: 'available', requests: [] }), /还没有向模型发送过请求。/);
});

test('a run’s records are read again on every open, one read at a time, and stay for the next render', async () => {
  const { trust, calls, listeners, section } = harness();
  assert.match(trust.sectionHtml('rr_1', false), /<details class="gpi-run-trust" data-gpi-trust-run="rr_1"><summary>发送给模型的记录<\/summary><div data-gpi-trust-body><\/div><\/details>/);
  const node = section('rr_1');
  listeners.toggle({ target: node });
  listeners.toggle({ target: node });
  await settle();
  assert.deepEqual(calls, [['run', 'rr_1']]);
  // A running job keeps sending; reopening must not show a stale record set.
  listeners.toggle({ target: node });
  await settle();
  assert.deepEqual(calls, [['run', 'rr_1'], ['run', 'rr_1']]);
  assert.match(node.body.innerHTML, /制定计划/);
  assert.match(trust.sectionHtml('rr_1', true), /<details class="gpi-run-trust" data-gpi-trust-run="rr_1" open>.*制定计划/s);
});

test('a lapsed run list asks for a refresh and is read again next time', async () => {
  const { trust, calls, listeners, section } = harness({ runFailure: Object.assign(new Error('x'), { code: 'run_ref_unknown' }) });
  const node = section('rr_2');
  listeners.toggle({ target: node });
  await settle();
  assert.match(node.body.innerHTML, /运行列表已过期，请刷新状态后再试。/);
  listeners.toggle({ target: node });
  await settle();
  assert.equal(calls.filter(row => row[0] === 'run').length, 2);
  assert.doesNotMatch(trust.sectionHtml('rr_2', true), /过期/);
});

test('the problem report downloads by run_ref and says when it failed', async () => {
  const ok = harness();
  assert.match(ok.trust.problemButtonHtml('rr_1'), /<button type="button" class="btn sm" data-gpi-problem-bundle="rr_1">下载问题报告<\/button>/);
  assert.match(ok.trust.problemButtonHtml('rr_1', ''), /<button type="button" data-gpi-problem-bundle="rr_1">/);
  assert.equal(ok.trust.problemButtonHtml(''), '');
  const button = { dataset: { gpiProblemBundle: 'rr_1' }, disabled: false, textContent: '下载问题报告' };
  ok.listeners.click({ target: { closest: () => button }, preventDefault() {} });
  await settle();
  assert.deepEqual(ok.calls, [['bundle', 'rr_1']]);
  assert.equal(button.textContent, '下载问题报告');

  const failing = harness({ bundleFailure: new Error('x') });
  const other = { dataset: { gpiProblemBundle: 'rr_1' }, disabled: false, textContent: '下载问题报告' };
  failing.listeners.click({ target: { closest: () => other }, preventDefault() {} });
  await settle();
  assert.equal(other.textContent, '下载失败，点此重试');
  assert.equal(other.disabled, false);
});

test('a replay downloads by run_ref; a refusal is said in plain words beside the actions', async () => {
  const refusal = Object.assign(new Error('x'), { code: 'replay_small_cell_forbidden' });
  const { trust, calls, listeners } = harness({ replayFailure: refusal });
  assert.match(trust.replayButtonHtml('rr_1'), /<button type="button" data-gpi-study-replay="rr_1">下载研究回放<\/button>/);
  const inserted = [];
  const actions = { insertAdjacentHTML: (where, html) => inserted.push([where, html]), parentElement: { querySelector: () => null } };
  const button = { dataset: { gpiStudyReplay: 'rr_1' }, disabled: false, parentElement: actions };
  listeners.click({ target: { closest: selector => selector === '[data-gpi-study-replay]' ? button : null }, preventDefault() {} });
  await settle();
  assert.deepEqual(calls, [['replay', 'rr_1']]);
  assert.equal(inserted[0][0], 'afterend');
  assert.match(inserted[0][1], /role="alert" data-gpi-study-replay-refusal>有分组少于 20 人，按数据使用协议不能分享这份回放。<\/p>/);
  assert.equal(button.disabled, false);
  // Every exporter code reads as a sentence; an unknown one still says no replay was made.
  assert.equal(trust.replayRefusal('replay_figure_uncleared'), '有图没有通过外传检查，不能生成回放。');
  assert.equal(trust.replayRefusal('replay_digest_mismatch'), '运行记录不完整或已改动，不能生成回放。');
  assert.equal(trust.replayRefusal('something_else'), '无法生成回放。');
});

test('pi run chips render only when live state is true/valid and disappear when false or unknown', () => {
  const sha = 'a'.repeat(64);
  const full = { local_compute: true, network_off_during_analysis: true, read_only_data: true, spec_sha256: sha };
  const extractChips = html => [...html.matchAll(/data-gpi-trust-chip="([^"]+)"/g)].map(m => m[1]);
  const zh = harness();
  const fullZh = zh.trust.piChipsHtml(full);
  assert.deepEqual(extractChips(fullZh), ['local_compute', 'network_off_during_analysis', 'read_only_data', 'spec_sha256']);
  assert.match(fullZh, /在本机运行.*分析期间断网.*数据只读挂载.*方案 sha256 aaaaaaaaaaaa/);
  // Every individual chip disappears when false or null/unknown (forcing any chip on fails this check).
  for (const key of ['local_compute', 'network_off_during_analysis', 'read_only_data', 'spec_sha256']) {
    for (const bad of [false, null, undefined, key === 'spec_sha256' ? 'not-a-sha' : 'true']) {
      const rendered = zh.trust.piChipsHtml({ ...full, [key]: bad });
      assert.ok(!extractChips(rendered).includes(key), `${key}=${String(bad)} must not render`);
    }
  }
  assert.equal(zh.trust.piChipsHtml({ local_compute: false, network_off_during_analysis: null, read_only_data: undefined, spec_sha256: null }), '');
  assert.equal(zh.trust.piChipsHtml(null), '');
});

test('pi run usage matches synthetic meter record and omits missing fields in en and zh', () => {
  const zh = harness();
  assert.match(zh.trust.piUsageHtml({ calls: 14, tokens: 162256, cost_usd: 2.31 }), /模型用量.*14 次调用 · 162,256 tokens · 约 \$2\.31/);
  assert.match(zh.trust.piUsageHtml({ calls: 1, tokens: 500, cost_usd: null }), /1 次调用 · 500 tokens/);
  assert.doesNotMatch(zh.trust.piUsageHtml({ calls: 1, tokens: 500, cost_usd: null }), /\$/);
  assert.match(zh.trust.piUsageHtml({ calls: 0, tokens: 0, cost_usd: 0 }), /0 次调用 · 0 tokens · 约 \$0\.00/);
  assert.equal(zh.trust.piUsageHtml(null), '');
  assert.equal(zh.trust.piUsageHtml({ calls: null, tokens: null, cost_usd: null }), '');
});

test('Held back marker renders for unregistered values and integrates into piEngine run card (en + zh)', async () => {
  const sha = 'b'.repeat(64);
  for (const [lang, expected] of [
    ['en', { chip: 'Runs on your computer', net: 'Network off during analysis', ro: 'Read-only data', spec: 'Spec sha256 bbbbbbbbbbbb', use: '14 calls · 162,256 tokens · about $2.31', held: 'Held back · no registered result' }],
    ['zh', { chip: '在本机运行', net: '分析期间断网', ro: '数据只读挂载', spec: '方案 sha256 bbbbbbbbbbbb', use: '14 次调用 · 162,256 tokens · 约 $2.31', held: '已保留 · 无登记结果' }],
  ]) {
    const declared = {};
    const listeners = {};
    const win = {
      EU_LANG: lang,
      EasyICU: { guidedPi: { declare: (n, a) => { declared[n] = a; }, optional: n => declared[n] || null } },
      fetch: async url => {
        const p = new URL(url, 'http://local').pathname;
        const ok = v => ({ ok: true, status: 200, json: async () => v, text: async () => typeof v === 'string' ? v : JSON.stringify(v) });
        if (p === '/api/copilot/pi/engine-config') return ok({ engine: 'pi', disabled_tool_groups: [], disabled_tools: [], disabled_skills: [], raw_tables_mode: false, min_cell: 10, round_to: 10 });
        if (p === '/api/copilot/pi/engine-runs') return ok([{ run_id: 'r1', started: '2026-11-30T10:00:00Z', ended: '2026-11-30T10:05:00Z', status: 'done', engine: 'pi' }]);
        if (p === '/api/copilot/pi/engine-runs/r1/receipt') return ok({
          run_id: 'r1', job_id: 'r1', status: 'done', started: '2026-11-30T10:00:00Z', ended: '2026-11-30T10:05:00Z',
          tools_called: [], validator_findings: [{ severity: 'error', code: 'number_unbound', message: 'unbound' }],
          deliverables: [{ path: 'results/result_tables.json', sha256: 'a', bytes: 100 }, { path: 'manuscript/manuscript.md', sha256: 'b', bytes: 80 }],
          trust: { chips: { local_compute: true, network_off_during_analysis: true, read_only_data: true, spec_sha256: sha }, usage: { calls: 14, tokens: 162256, cost_usd: 2.31 }, held_back_count: 1 },
        });
        if (p.endsWith('result_tables.json')) return ok({
          estimates: [
            { id: 'e0', label: 'Zero effect', measure: 'RD', estimate: 0, method: 'GLM', supported: true },
            { id: 'e1', label: 'Unregistered', measure: 'HR', estimate: 1.4, method: 'Cox', registered: false },
            { id: 'e2', label: 'Missing value', measure: 'HR', estimate: null, method: 'Cox', supported: true },
          ],
        });
        if (p.endsWith('manuscript.md')) return ok('Observed effect: [evidence missing: e1].');
        return { ok: false, status: 404 };
      },
    };
    const doc = { addEventListener: (k, fn) => { listeners[k] = fn; }, querySelectorAll: () => [], querySelector: () => null };
    const ctx = vm.createContext({ window: win, document: doc, URL, Date, setTimeout, clearTimeout });
    for (const f of ['html-escape.js', 'screens-guided-pi-run-trust.js', 'screens-guided-pi-engine.js']) {
      vm.runInContext(fs.readFileSync(path.join(JS, f), 'utf8'), ctx, { filename: f });
    }
    declared.piEngine.render({ projectId: 'p1' });
    await declared.piEngine.load('p1');
    listeners.toggle({ target: { open: true, dataset: { gpiEngineOpen: 'deliverables:r1' } } });
    await settle();
    const html = declared.piEngine.render({ projectId: 'p1' });
    for (const text of Object.values(expected)) assert.ok(html.includes(text), `${lang} missing: ${text}`);
    assert.ok(html.includes('<td>Zero effect</td><td>RD</td><td>0.00</td>'), 'zero estimate must not be held back');
    assert.ok(!html.includes('[evidence missing: e1]'), 'placeholder replaced with Held back marker');
    assert.equal(declared.runTrust.isEstimateHeldBack({ id: 'e0', estimate: 0, supported: true }), false);
    assert.equal(declared.runTrust.isEstimateHeldBack({ id: 'e1', estimate: 1.4, registered: false }), true);
    assert.equal(declared.runTrust.isEstimateHeldBack({ id: 'e2', estimate: 1.4, evidence_status: 'missing' }), true);
  }
});
