'use strict';

// Run against a local FastAPI instance with a disposable EASYICU_HOME.
const assert = require('node:assert/strict');
const path = require('node:path');
const { chromium } = require('playwright');

const [base, screenshots] = process.argv.slice(2);
const key = 'synthetic-first-run-key';
const question = 'How many synthetic stays have a measurement?';
const source = { ok: true, path: '/synthetic/export', database: 'eicu' };
const model = 'synthetic-model';
const api = suffix => base + '/api/' + suffix;

async function exercise(browser, lang) {
  const context = await browser.newContext({ viewport: { width: 1280, height: 900 } });
  await context.addInitScript(language => localStorage.setItem('easyicu_lang', language), lang);
  await context.route('**/*', route => route.request().url().startsWith(base + '/') ? route.fallback() : route.abort());
  let connected = false, registered = false, requests = 0, scans = 0, demoJobs = 0;
  let rejectVerify = true;
  const publicResponses = [];
  const runtime = () => ({
    status: connected ? 'ready' : 'setup_required', shell_ready: connected,
    configuration: connected ? {
      credential_present: true, connection_verified: true, provider: 'deepseek',
      api_transport: 'openai-completions', base_url: 'https://api.deepseek.com/v1', model,
    } : {},
  });
  await context.route(api('copilot/pi/status'), route => route.fulfill({ json: { runtime: runtime() } }));
  await context.route(api('copilot/pi/research-provider/codex/status'), route => route.fulfill({
    json: { auth: { authentication_verified: false } },
  }));
  await context.route(api('copilot/pi/provider-config/models'), route => {
    assert.equal(route.request().postDataJSON().api_key, key);
    return route.fulfill({ json: { models: [model], recommended: model } });
  });
  await context.route(api('copilot/pi/provider-config'), route => {
    assert.equal(route.request().postDataJSON().api_key, key);
    if (rejectVerify) {
      rejectVerify = false;
      return route.fulfill({ status: 400, json: { detail: { error: 'pi_provider_auth_failed' } } });
    }
    connected = true;
    return route.fulfill({ json: { runtime: runtime() } });
  });
  await context.route(api('guided/drafts'), route => {
    requests++;
    assert.ok(JSON.stringify(route.request().postDataJSON()).includes(question.slice(0, 40)));
    return route.fulfill({ status: 409, json: { detail: 'synthetic project creation stop' } });
  });
  await context.route(api('workspaces/registry'), route => route.fulfill({
    json: { sources: registered ? [source] : [], active_path: registered ? source.path : null },
  }));
  await context.route(api('data/scan'), route => {
    scans++;
    const next = route.request().postDataJSON().path;
    if (next === '/wrong-db') return route.fulfill({ json: { ok: false, db_key: 'unknown' } });
    return route.fulfill({ json: { ok: true, path: next, db_key: 'eicu', source: next === '/raw' ? 'raw' : 'module' } });
  });
  await context.route(api('workspaces/register'), route => {
    assert.equal(route.request().postDataJSON().path, source.path);
    registered = true;
    return route.fulfill({ json: { ok: true, sources: [source] } });
  });
  await context.route(api('demo-sources'), route => route.fulfill({
    json: { sources: [{ id: 'eicu_demo_v2_0_1', status: { data_dir_confirmed: true } }] },
  }));
  await context.route(api('jobs/demo-source-prepare'), route => {
    assert.equal(route.request().postDataJSON().source_id, 'eicu_demo_v2_0_1');
    demoJobs++;
    return route.fulfill({ json: { job_id: 'synthetic-job' } });
  });
  await context.route(api('jobs/synthetic-job'), route => {
    registered = true;
    return route.fulfill({ json: { status: 'done', result: { registered_source: { ok: true } } } });
  });

  const page = await context.newPage();
  page.on('response', response => {
    if (response.url().includes('/api/copilot/pi/provider-config')) publicResponses.push(response.text());
  });
  const steps = n => page.locator(`[data-first-run-step="${n}"]`);
  const button = action => page.locator(`[data-first-run="${action}"]`);
  const first = page.locator('[data-gpi-first-question]');
  const setup = page.locator('#gpi-connect-title');
  const shot = n => screenshots && steps(n).screenshot({ path: path.join(screenshots, `wizard-${lang}-step${n}.png`) });
  await page.request.post(api('settings'), { data: { first_run_completed: false } });
  await page.goto(base + '/#guided');
  await steps(1).waitFor();
  assert.match(await steps(1).innerText(), lang === 'zh' ? /连接模型/ : /Connect a model/);
  await shot(1);
  await button('skip-model').click();
  for (const n of [2, 3, 4]) {
    await steps(n).waitFor();
    await button('skip').click();
  }
  await steps(5).waitFor();
  await button('next').click();
  await first.waitFor();
  await page.reload();
  await first.waitFor();
  assert.equal(await page.locator('[data-first-run-step]').count(), 0);
  await first.fill(question);
  await first.press('Enter');
  await setup.waitFor();
  assert.match(await setup.innerText(), /^1 \/ 3/);
  assert.equal(await first.inputValue(), question);
  assert.equal(requests, 0);

  await page.locator('[data-gpi-research-provider="api"]').click();
  const input = page.locator('input[name="api_key"]');
  const submit = page.locator('[data-gpi-provider-form] [type="submit"]');
  assert.equal(await input.getAttribute('type'), 'password');
  await input.fill(key);
  await page.locator('[data-gpi-provider-rediscover]').click();
  await page.locator('select[name="model"]').waitFor();
  await submit.click();
  await page.locator('.gpi-connect-dialog .gpi-error').waitFor();
  assert.equal(requests, 0);
  await submit.click();
  const created = page.waitForResponse(response => response.url() === api('guided/drafts'));
  await page.locator('[data-gpi-connect-continue]').click();
  await setup.waitFor({ state: 'hidden' });
  await created;
  assert.equal(requests, 1);
  assert.ok((await Promise.all(publicResponses)).every(body => !body.includes(key)));
  assert.ok(!(await page.locator('body').innerText()).includes(key));

  await page.goto(base + '/#settings');
  await page.locator('[data-setup-reset]').click();
  await steps(1).waitFor();
  await button('model').click();
  await steps(2).waitFor();
  await shot(2);
  await button('skip').click();
  await steps(3).waitFor();
  const folder = page.locator('[data-setup-key="data_dir"]');
  const defaultData = await folder.inputValue();
  await folder.fill('');
  await button('folder').click();
  await steps(3).getByRole('alert').waitFor();
  assert.equal(scans, 0);
  await folder.fill('/wrong-db');
  await button('folder').click();
  await steps(3).getByRole('alert').waitFor();
  assert.equal(registered, false);
  await folder.fill('/raw');
  await button('folder').click();
  await button('extract').waitFor();
  assert.equal(registered, false);
  if (lang === 'en') {
    await folder.fill(source.path);
    await button('folder').click();
  } else {
    await folder.fill(defaultData);
    await steps(3).locator('summary').click();
    await page.locator('[data-official-demo="eicu_demo_v2_0_1"]').click();
  }
  await steps(3).getByText(/validated and registered|已验证并登记/).waitFor();
  assert.equal(demoJobs, lang === 'zh' ? 1 : 0);
  await shot(3);
  await button('skip').click();
  await steps(4).waitFor();
  await button('skip').click();
  await steps(5).waitFor();
  assert.equal(await steps(5).locator('[data-gpi-starter-example]').count(), 8);
  await steps(5).locator('[data-gpi-starter-example="example-eicu-demo"]').click();
  await button('next').click();
  await first.waitFor();
  assert.equal((await (await page.request.get(api('settings'))).json()).first_run_completed, true);
  assert.match(await first.inputValue(), /eICU demo/);
  await page.goto(base + '/#settings');
  const status = page.locator('[data-settings-model-status]');
  await status.filter({ hasText: model }).waitFor();
  assert.match(await status.innerText(), lang === 'zh' ? /已连接/ : /Connected/);
  await page.locator('[data-settings-model-change]').click();
  await setup.waitFor();
  await page.locator('[data-gpi-connect-dismiss]').first().click();
  await page.reload();
  await first.waitFor();
  assert.equal(await page.locator('[data-first-run-step]').count(), 0);
  if (lang === 'en') {
    registered = false;
    await page.goto(base + '/#settings');
    await page.locator('[data-setup-reset]').click();
    await button('model').click();
    await button('skip').click();
    await steps(3).waitFor();
    await folder.fill('/raw');
    await button('folder').click();
    await button('extract').click();
    await page.waitForURL('**/#extraction');
    registered = true; // The extraction owner's completed export is now registered.
    await page.goto(base + '/#guided');
    await steps(3).waitFor();
    assert.equal(await folder.inputValue(), '/raw');
    await button('skip').click();
    await button('skip').click();
    await button('next').click();
    await first.waitFor();
    assert.equal((await (await page.request.get(api('settings'))).json()).first_run_completed, true);
  }
  await context.close();
  console.log(`PASS ${lang} wizard, deferred send, data validation, settings, reload, masking`);
}

(async () => {
  assert.match(base, /^http:\/\/127\.0\.0\.1:\d+$/);
  const browser = await chromium.launch({ args: ['--disable-dev-shm-usage'] });
  try {
    await exercise(browser, 'en');
    await exercise(browser, 'zh');
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
