'use strict';

// The attention feed marks rows by its strongest item, counts open items in the
// tab title, acknowledges a conversation only while it is open and visible,
// and hands each new item once to a desktop bridge when one exists.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const JS = path.resolve(__dirname, '../../src/easyicu/webserver/static/js');
const settle = async () => { for (let i = 0; i < 8; i += 1) await new Promise(resolve => setImmediate(resolve)); };
test('one Attention request per tick and query, including after a fast response', async () => {
  const window = {}, requests = [], expirations = [];
  const feed = { items: [] };
  let now = 0;
  const document = { readyState: 'loading', querySelector: () => null, addEventListener() {} };
  vm.runInNewContext(fs.readFileSync(path.join(JS, 'api.js'), 'utf8'), {
    window, document, URLSearchParams, setTimeout: expire => expirations.push(expire),
    performance: { now: () => now },
    fetch: async path => { requests.push(path); return { ok: true, json: async () => feed }; },
  });
  const { loadAttention } = window.EU_API, params = { client_id: 'synthetic', after: 0 };
  const results = await Promise.all(Array.from({ length: 4 }, () => loadAttention(params)));
  results.forEach(result => assert.equal(result, feed));
  await loadAttention(params);
  await loadAttention(params);
  assert.equal(requests.length, 1);
  await loadAttention({ ...params, after: 1 });
  assert.equal(requests.length, 2);
  expirations.forEach(expire => expire());
  await loadAttention(params);
  assert.equal(requests.length, 3);
  now = 250;
  await loadAttention(params);
  assert.equal(requests.length, 4, 'the reuse window ends even before timer cleanup runs');
});

test('a failed Attention read reaches every waiter and the next read retries', async () => {
  const window = {};
  const feed = { items: [] };
  let reads = 0;
  const document = { readyState: 'loading', querySelector: () => null, addEventListener() {} };
  vm.runInNewContext(fs.readFileSync(path.join(JS, 'api.js'), 'utf8'), {
    window, document, URLSearchParams, performance, setTimeout: () => {},
    fetch: async () => {
      if (++reads === 1) return { ok: false, status: 503, json: async () => ({}) };
      return { ok: true, json: async () => feed };
    },
  });
  const { loadAttention } = window.EU_API, params = { client_id: 'synthetic' };
  const results = await Promise.allSettled([loadAttention(params), loadAttention(params)]);
  assert.equal(reads, 1);
  results.forEach(result => assert.equal(result.status, 'rejected'));
  assert.equal(results[0].reason.status, 503);
  assert.equal(results[1].reason, results[0].reason);
  assert.equal(await loadAttention(params), feed);
  assert.equal(reads, 2);
});

const ITEMS = [
  { project_id: 'p1', conversation_id: 'c1', run_id: 'r1', kind: 'completed', reason_code: 'run_completed', sequence: 41, timestamp: '2026-10-26T12:00:00Z' },
  { project_id: 'p1', conversation_id: 'c1', run_id: 'r2', kind: 'needs_review', reason_code: 'human_plan_review_required', sequence: 42, timestamp: '2026-10-26T12:01:00Z' },
  { project_id: 'p2', conversation_id: 'c7', run_id: 'r3', kind: 'failed', reason_code: 'run_failed', sequence: 43, timestamp: '2026-10-26T12:02:00Z' },
];

// A project rail row as screens-guided-projects.js renders it.
function railRow(projectId, markHtml = '') {
  const row = { dataset: { projectId }, mark: markHtml, inserted: [] };
  row.querySelector = selector => {
    if (selector === '.gpi-attention-mark') return row.mark ? { remove: () => { row.mark = ''; } } : null;
    if (selector === '.ss-time') return { insertAdjacentHTML: (where, html) => { row.inserted.push([where, html]); row.mark = html; } };
    return null;
  };
  return row;
}

function harness({ visible = true, bridge = null, rail = [], transport = null } = {}) {
  const calls = [];
  const declared = {};
  const store = new Map();
  const window = {
    EU_LANG: 'zh',
    crypto: { randomUUID: () => '0b1c2d3e-0000-4000-8000-000000000000' },
    localStorage: { getItem: key => store.get(key) ?? null, setItem: (key, value) => store.set(key, String(value)) },
    EasyICU: { guidedPi: {
      declare: (name, api) => { declared[name] = api; },
      optional: name => name === 'project' ? {
        syncLocation: (...args) => calls.push(['location', ...args]),
        openListedProject: id => { calls.push(['project', id]); return true; },
      } : null,
    } },
    EU_API: {
      loadAttention: async params => { calls.push(['feed', { ...params }]); return { items: params.after ? [] : ITEMS, next_after: 43, has_more: false, unacknowledged_count: 3 }; },
      acknowledgeAttention: async body => { calls.push(['ack', { ...body, sequences: [...body.sequences] }]); return { acknowledged: [...body.sequences] }; },
    },
    easyicuAttentionBridge: bridge,
  };
  const document = {
    title: 'EasyICU', visibilityState: visible ? 'visible' : 'hidden', readyState: 'loading', querySelector: () => null, addEventListener() {},
    querySelectorAll: selector => selector === '.gd-sess[data-project-id]' ? rail : [],
  };
  const intervals = [];
  const context = vm.createContext({ window, document, URLSearchParams, performance, ...transport, setInterval: fn => { intervals.push(fn); return 1; } });
  if (transport) vm.runInContext(fs.readFileSync(path.join(JS, 'api.js'), 'utf8'), context);
  for (const file of ['html-escape.js', 'screens-guided-pi-attention.js']) {
    vm.runInContext(fs.readFileSync(path.join(JS, file), 'utf8'), context, { filename: file });
  }
  let selected = '';
  const changes = [];
  const attention = declared.attention;
  const bind = sessionId => {
    selected = sessionId;
    attention.bind({ projectId: () => 'p1', selectedId: () => selected, openSession: async id => calls.push(['open', id]), onChange: () => changes.push(document.title) });
  };
  return { attention, calls, document, store, bind, select: id => { selected = id; }, changes, intervals, api: window.EU_API };
}

test('a same-cursor poll after acknowledgement keeps the badge clear', async () => {
  let unread = 1, reads = 0;
  const expirations = [];
  const { attention, api, bind, select, document } = harness({ transport: {
    setTimeout: expire => expirations.push(expire),
    fetch: async (url, options) => {
      if (options.method === 'POST') {
        unread = 0;
        return { ok: true, json: async () => ({ acknowledged: [41] }) };
      }
      reads++;
      const initial = new URL(url, 'https://synthetic.test').searchParams.get('after') === '0';
      return { ok: true, json: async () => ({ items: initial ? [ITEMS[0]] : [], next_after: 41, unacknowledged_count: unread }) };
    },
  } });
  bind('');
  await settle();
  await attention.poll();
  assert.equal(document.title, '(1) EasyICU');
  const other = { client_id: 'another-client', after: 41 };
  const cached = api.loadAttention(other);
  select('c1');
  await attention.seen();
  await attention.poll();
  assert.equal(document.title, 'EasyICU');
  assert.equal(api.loadAttention(other), cached);
  expirations[1]();
  await attention.poll();
  assert.equal(reads, 4, 'the old expiry preserves the replacement read');
});

test('rows carry their strongest mark and the tab title counts open items', async () => {
  const { attention, calls, document, bind } = harness();
  bind('');
  await settle();
  assert.deepEqual(JSON.parse(JSON.stringify(calls[0])), ['feed', { client_id: 'web-0b1c2d3e-0000-4000-8000-000000000000', after: 0, limit: 100 }]);
  assert.match(attention.conversationMarkHtml('p1', 'c1'), /class="gpi-attention-mark is-needs_review"[^>]*aria-label="需要你确认"/);
  assert.match(attention.projectMarkHtml('p2'), /is-failed[^>]*title="运行失败"/);
  assert.equal(attention.conversationMarkHtml('p1', 'c9'), '');
  assert.equal(document.title, '(3) EasyICU');
  assert.equal(calls.some(row => row[0] === 'ack'), false, 'reading the feed never acknowledges');
});

test('the open, visible conversation is acknowledged; a hidden window acknowledges nothing', async () => {
  const shown = harness();
  shown.bind('c1');
  await settle();
  assert.deepEqual(JSON.parse(JSON.stringify(shown.calls.filter(row => row[0] === 'ack'))),
    [['ack', { client_id: 'web-0b1c2d3e-0000-4000-8000-000000000000', sequences: [41, 42] }]]);
  assert.equal(shown.attention.conversationMarkHtml('p1', 'c1'), '');
  assert.notEqual(shown.attention.projectMarkHtml('p2'), '');
  assert.equal(shown.document.title, '(1) EasyICU');

  const hidden = harness({ visible: false });
  hidden.bind('c1');
  await settle();
  assert.equal(hidden.calls.some(row => row[0] === 'ack'), false);
});

test('a desktop bridge receives each new item once, then the count', async () => {
  const published = [];
  const badges = [];
  const bridge = {
    publish: async payload => { published.push(payload.item.sequence); return { delivered: true }; },
    badge: async payload => { badges.push(payload.unacknowledged_count); },
    onOpen: () => () => {},
  };
  const { attention, bind, store } = harness({ bridge });
  bind('');
  await settle();
  assert.deepEqual(published, [41, 42, 43]);
  assert.deepEqual(badges, [3]);
  assert.equal(store.get('easyicu.attention.published'), '43');
  await attention.poll();
  assert.deepEqual(published, [41, 42, 43]);
});

test('the project rail keeps its marks current between renders', async () => {
  const stale = railRow('p1', '<i class="gpi-attention-mark is-completed"></i>');
  const other = railRow('p2');
  const quiet = railRow('p3');
  const { bind } = harness({ rail: [stale, other, quiet] });
  bind('');
  await settle();
  assert.match(stale.mark, /is-needs_review/);
  assert.deepEqual(other.inserted.map(row => row[0]), ['beforebegin']);
  assert.match(other.mark, /is-failed/);
  assert.equal(quiet.mark, '');
});

test('opening an item in another project goes through the project owner', async () => {
  const { attention, calls, bind } = harness();
  bind('');
  await settle();
  await attention.open({ project_id: 'p2', conversation_id: 'c7' });
  assert.deepEqual(calls.filter(row => row[0] === 'location' || row[0] === 'project').map(row => [...row]),
    [['location', 'p2', 'c7'], ['project', 'p2']]);
});
