'use strict';
const assert = require('node:assert/strict');
const test = require('node:test');
require('./guided_pi_module_harness.cjs');

test('pending archives each offer review beside the current run and use their own digest', async () => {
  const route = '/api/copilot/pi/engine-runs/archived-run/review?project_id=project';
  const reviewRequired = 'pi_state_upgrade_review_required';
  const digest = 'a'.repeat(64);
  const requests = [];
  let consent = false, reviewed = false, newerRun = false, additionalArchives = [];
  global.window = {
    EU_LANG: 'en',
    EU_HTML: { esc: value => String(value) },
    confirm() { return consent; },
    async fetch(url, options) {
      let payload;
      if (url.includes('/engine-config?')) payload = { engine: 'pi' };
      else if (url.includes('/engine-runs?')) payload = [
        ...(newerRun ? [{ run_id: 'current-run', status: 'done', started: '2026-02-01' }] : []),
        { run_id: 'archived-run', status: 'done', upgrade_state: reviewed ? undefined : reviewRequired },
        ...additionalArchives,
      ];
      else if (url.includes('/receipt?')) payload = { tools_called: [], deliverables: [] };
      else {
        assert.equal(url, route);
        requests.push(options);
        reviewed = options.method === 'POST';
        payload = reviewed ? { error_code: null } : { error_code: reviewRequired, digest };
      }
      return { ok: true, json: async () => payload };
    },
  };
  require('../../src/easyicu/webserver/static/js/screens-guided-pi-engine.js');
  const engine = window.EasyICU.guidedPi.require('piEngine');
  const idleProject = { projectId: 'project' };
  engine.render(idleProject);
  await engine.load('project');
  assert.match(engine.render(idleProject), /data-gpi-upgrade-review="archived-run">Review archived run/);
  newerRun = true;
  await engine.load('project');
  assert.match(engine.render(idleProject), /data-gpi-upgrade-review="archived-run">Review archived run/);
  window.EU_LANG = 'zh';
  assert.match(engine.render(idleProject), /审阅归档运行/);
  const button = { dataset: { gpiUpgradeReview: 'archived-run' } };
  const click = { target: { closest: selector => selector === '[data-gpi-upgrade-review]' ? button : null } };
  assert.equal(engine.handleClick(click), true);
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(requests.map(options => options.method), [undefined]);
  consent = true;
  engine.handleClick(click);
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(JSON.parse(requests[2].body), { action: 'confirm', digest });
  assert.doesNotMatch(engine.render(idleProject), /data-gpi-upgrade-review/);
  additionalArchives = ['first-archive', 'second-archive'].map(run_id => (
    { run_id, status: 'done', upgrade_state: reviewRequired }
  ));
  await engine.load('project');
  const projectRuns = engine.render(idleProject);
  assert.match(projectRuns, /data-gpi-upgrade-review="first-archive"/);
  assert.match(projectRuns, /data-gpi-upgrade-review="second-archive"/);
});
