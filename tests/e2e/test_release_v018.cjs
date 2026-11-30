'use strict';

const assert = require('node:assert/strict');
const path = require('node:path');
const [driver, assertion, locale, base, artifacts, mock, model, authUrl, deviceUrl, code] = process.argv.slice(2);
const { chromium } = require(driver);
const tr = (en, zh) => locale === 'en' ? en : zh;
const tracePath = '/assets/demo/sofa2-run-trace.json?v=20261026-fig1';
const loginPath = '/api/copilot/pi/research-provider/codex/login';
const cardTitle = tr('Highest first-day lactate', '首日最高乳酸');
const question = tr(
  'In HiRID, what are the median and quartiles of the highest lactate on the first ICU day?',
  '在 HiRID 中，入 ICU 第一天最高乳酸的中位数和四分位数是多少？'
);
const GOTO_TIMEOUT_MS = 30000;
const READY_TIMEOUT_MS = 30000;
const steps = {};

const visible = (locator, timeout) => locator.waitFor(timeout ? { state: 'visible', timeout } : { state: 'visible' });

async function screenshot(page, step) {
  await page.screenshot({ path: path.join(artifacts, `${assertion}-${locale}-${step}.png`), animations: 'disabled' });
}

const firstCard = page => page.getByRole('button', { name: new RegExp(cardTitle) });

async function openConnect(page) {
  const surface = page.locator('[data-gpi-connection-page], [data-gpi-connect-dialog]');
  if (!await surface.isVisible()) {
    const direct = page.locator('[data-gpi-connect-open]').first();
    if (await direct.isVisible()) await direct.click();
    else {
      const composer = page.locator('[data-gpi-first-question], [data-gpi-input]').first();
      await composer.fill(question);
      await page.getByRole('button', { name: tr('Send', '发送'), exact: true }).first().click();
    }
  }
  await visible(surface);
  return surface;
}

async function codex(page) {
  const surface = await openConnect(page);
  await surface.getByRole('radio', { name: 'ChatGPT / Codex', exact: false }).click();
  await screenshot(page, 'connect');
  return surface.getByRole('button', { name: tr('Continue with ChatGPT', '使用 ChatGPT 继续'), exact: true });
}

async function login(page, button) {
  const [response] = await Promise.all([
    page.waitForResponse(response => response.url() === base + loginPath && response.request().method() === 'POST'),
    button.click(),
  ]);
  return response.status();
}

async function copyable(page, url) {
  const value = page.getByRole('textbox', { name: tr('Sign-in address', '登录地址'), exact: true });
  await visible(value);
  await value.selectText();
  const selection = await value.evaluate(el => el.value.slice(el.selectionStart, el.selectionEnd));
  assert.equal(selection, url);
}

steps.A1 = async page => {
  await visible(firstCard(page));
  await visible(page.getByText(tr('Try one of these questions', '试试这些问题'), { exact: true }));
  assert.ok(await page.locator('[data-gpi-starter-example]:visible').count() > 1);
  await screenshot(page, 'fresh-cards');
};

steps.A2 = async page => {
  await visible(firstCard(page));
  await screenshot(page, 'before-click');
  await firstCard(page).click();
  const dialog = page.getByRole('dialog', { name: tr('Connect a model to continue', '连接模型后继续') });
  await visible(dialog);
  await screenshot(page, 'connect-after-click');
  const composer = page.locator('[data-gpi-first-question], [data-gpi-input]').first();
  assert.equal(await composer.inputValue(), question);
  await dialog.locator('[data-gpi-connect-dismiss]').first().click();
  assert.equal(await composer.inputValue(), question);
  await screenshot(page, 'draft-kept');
};

steps.A3 = async page => {
  const continueButton = await codex(page);
  assert.equal(await login(page, continueButton), 200);
  const failures = [];
  try { await copyable(page, authUrl); } catch (error) { failures.push(error.message); }
  await screenshot(page, 'chatgpt-login');
  const device = page.getByRole('button', { name: tr('Device-code fallback', '改用设备码'), exact: true });
  if (await device.isVisible() && !await page.getByText(code, { exact: true }).isVisible()) {
    assert.equal(await login(page, device), 200);
  }
  await visible(page.getByText(code, { exact: true }));
  await screenshot(page, 'device-code');
  try { await copyable(page, deviceUrl); } catch (error) { failures.push(error.message); }
  const form = page.locator('[data-gpi-provider-form]');
  await page.getByRole('radio', { name: tr('API connection', 'API 连接'), exact: true }).click();
  await form.locator('[data-gpi-provider-preset]').selectOption('ollama');
  await form.locator('[name=base_url]').fill(mock);
  await form.locator('[name=api_key]').fill('synthetic-provider-key');
  const remember = form.locator('input[name=remember_key]:enabled');
  if (await remember.count()) await remember.uncheck();
  await form.getByRole('button', { name: tr('Connect and list models', '连接并读取模型'), exact: true }).click();
  await form.locator('select[name=model]').selectOption(model);
  await screenshot(page, 'mock-model-discovered');
  const [saved] = await Promise.all([
    page.waitForResponse(response => response.url() === base + '/api/copilot/pi/provider-config'
      && ['POST', 'PUT'].includes(response.request().method())),
    form.getByRole('button', { name: tr('Verify and save', '验证并保存'), exact: true }).click(),
  ]);
  assert.equal(saved.status(), 200);
  await screenshot(page, 'mock-model-saved');
  assert.deepEqual(failures, [], 'Both sign-in URLs must be visible and copyable');
};

steps.A4 = async page => {
  const button = await codex(page);
  assert.equal(await login(page, button), 400);
  const error = page.locator('.gpi-error').filter({ visible: true }).first();
  await visible(error);
  const message = await error.innerText();
  assert.match(message, tr(/path in Settings if available.*API key.*DeepSeek preselected/, /设置.*Codex 路径.*若有此选项.*API key.*默认选择 DeepSeek/));
  assert.match(message, /npm i -g @openai\/codex/);
  assert.doesNotMatch(message, /reinstall|gitHub|重新安装|自带/i);
  if (locale === 'en') assert.doesNotMatch(message, /[\u3400-\u9fff]/);
  assert.doesNotMatch(message, /codex_auth_executable_missing|Traceback|stack trace/i);
  await screenshot(page, 'actionable-error');
  await page.getByRole('radio', { name: tr('API connection', 'API 连接'), exact: true }).click();
  assert.equal(await page.locator('[data-gpi-provider-preset]').inputValue(), 'deepseek');
};

steps.A5 = async (page, errors) => {
  await page.goto(base + '/#settings', { timeout: GOTO_TIMEOUT_MS, waitUntil: 'domcontentloaded' });
  await visible(page.getByRole('heading', { name: tr('Storage locations', '存储位置'), exact: true }), READY_TIMEOUT_MS);
  await screenshot(page, 'settings');
  await page.goto(base + '/#extraction', { timeout: GOTO_TIMEOUT_MS, waitUntil: 'domcontentloaded' });
  await visible(page.locator('.eudata-main'), READY_TIMEOUT_MS);
  await screenshot(page, 'data');
  await page.goto(base + '/#help', { timeout: GOTO_TIMEOUT_MS, waitUntil: 'domcontentloaded' });
  const demo = page.getByRole('button', { name: tr('View the workflow demo', '查看流程演示'), exact: true });
  await visible(demo, READY_TIMEOUT_MS);
  await screenshot(page, 'help');
  const [trace] = await Promise.all([
    page.waitForResponse(response => response.url() === base + tracePath),
    demo.click(),
  ]);
  await visible(page.getByText(tr('MIMIC-IV · read-only', 'MIMIC-IV · 只读'), { exact: true }));
  await page.locator('[data-gpi-walk="pause"]').click();
  assert.equal(await page.locator('[data-gpi-input]').count(), 0);
  await screenshot(page, 'workflow-demo');
  console.log(`F8 trace response: ${trace.status()} GET ${tracePath}`);
  assert.deepEqual(errors, []);
};

async function main() {
  const browser = await chromium.launch({ args: ['--disable-dev-shm-usage'] });
  try {
    const context = await browser.newContext({
      locale: tr('en-US', 'zh-CN'), viewport: { width: 1440, height: 1000 },
      serviceWorkers: 'block',
    });
    const errors = [];
    await context.addInitScript(lang => localStorage.setItem('easyicu_lang', lang), locale);
    await context.route('**/*', async route => {
      const url = new URL(route.request().url());
      if (url.href === authUrl || url.href === deviceUrl) return route.fulfill({ body: 'Synthetic authorization' });
      if (url.origin !== base) return route.abort();
      if (url.pathname + url.search === tracePath) {
        // Request status alone and let the UI use its built-in fallback.
        const probe = await route.fetch({ method: 'HEAD', maxRedirects: 0 });
        const status = probe.status();
        await probe.dispose();
        return route.fulfill({ status: status === 200 ? 204 : status });
      }
      if (url.pathname.startsWith('/assets/demo/')) return route.abort();
      return route.continue();
    });
    const page = await context.newPage();
    page.setDefaultTimeout(12000);
    page.setDefaultNavigationTimeout(GOTO_TIMEOUT_MS);
    page.on('pageerror', error => errors.push(error.message));
    page.on('response', response => {
      if (response.status() < 400) return;
      if (response.status() === 403 && response.url() === base + tracePath
        && response.request().method() === 'GET') return;
      errors.push(`${response.status()} ${response.request().method()} ${new URL(response.url()).pathname}`);
    });
    page.on('console', message => {
      if (message.type() !== 'error') return;
      const known = message.location().url === base + tracePath &&
        message.text() === 'Failed to load resource: the server responded with a status of 403 (Forbidden)';
      if (!known) errors.push(message.text());
    });
    try {
      if (assertion !== 'A5') {
        await page.goto(base + '/#guided', { timeout: GOTO_TIMEOUT_MS, waitUntil: 'domcontentloaded' });
        await visible(page.locator('[data-gpi-connection-page], [data-gpi-first-question], [data-gpi-input]').first(), READY_TIMEOUT_MS);
        await screenshot(page, 'entry');
      }
      await steps[assertion](page, errors);
    } catch (error) {
      await screenshot(page, 'failure');
      throw error;
    }
  } finally {
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
