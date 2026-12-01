'use strict';
const assert = require('node:assert/strict');
const { test } = require('node:test');
const { readFileSync } = require('node:fs');
const vm = require('node:vm');

test('one Attention request per tick and query, including after a fast response', async () => {
  const window = {}, requests = [], expirations = [];
  const document = { readyState: 'loading', querySelector: () => null, addEventListener() {} };
  vm.runInNewContext(readFileSync('src/easyicu/webserver/static/js/api.js', 'utf8'), {
    window, document, URLSearchParams, setTimeout: expire => expirations.push(expire),
    fetch: async path => { requests.push(path); return { ok: true, json: async () => ({ items: [] }) }; },
  });
  const { loadAttention } = window.EU_API, params = { client_id: 'synthetic', after: 0 };
  await Promise.all([loadAttention(params), loadAttention(params)]);
  await loadAttention(params);
  await loadAttention(params);
  assert.equal(requests.length, 1);
  await loadAttention({ ...params, after: 1 });
  assert.equal(requests.length, 2);
  expirations.forEach(expire => expire());
  await loadAttention(params);
  assert.equal(requests.length, 3);
});
