'use strict';

// Only an update_available answer fills the rails' update slots; a failed or
// quiet answer leaves them empty. The item is a popover menu, never a card
// over the page. Later snoozes the version and empties the slots; a browser
// that will not open leaves the address in the menu instead of a popup.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const JS = path.resolve(__dirname, '../../src/easyicu/webserver/static/js');
const UPDATE = { offer_token: 'shown-offer', status: 'update_available', latest_version: '0.2.0', release_url: 'https://github.com/shen-lab-icu/EASYICU/releases/tag/v0.2.0' };

function element(html) {
  const listeners = {};
  const node = {
    innerHTML: html || '', open: false,
    addEventListener(name, handler) { listeners[name] = handler; },
    querySelector(selector) {
      if (selector === '.eu-update') return this.innerHTML.includes('class="eu-update"') ? (this.details ||= element()) : null;
      return null;
    },
    press(action) { return listeners.click({ target: { closest: () => ({ dataset: { updateAction: action } }) } }); },
  };
  return node;
}

function harness(load, opened = true) {
  const calls = [];
  const slots = [element(), element()];
  const window = {
    EU_LANG: 'zh',
    EU_API: {
      loadUpdateCheck: async () => { calls.push('load'); return load(); },
      snoozeUpdate: async version => { calls.push(`snooze:${version}`); return { status: 'snoozed' }; },
      openUpdatePage: async token => { assert.equal(token, UPDATE.offer_token); calls.push('open'); return { opened }; },
    },
    addEventListener() {},
  };
  const panels = [];
  const document = {
    body: {},
    querySelectorAll(selector) {
      if (selector === '[data-update-slot]') return slots;
      if (selector === '.eu-update-panel') return panels;
      return [];
    },
  };
  const context = vm.createContext({ window, document, setTimeout });
  for (const file of ['html-escape.js', 'help-update-notice.js']) {
    vm.runInContext(fs.readFileSync(path.join(JS, file), 'utf8'), context, { filename: file });
  }
  return { notice: window.EU_UPDATE_NOTICE, calls, slots, panels };
}

const settle = () => new Promise(resolve => setTimeout(resolve, 0));

for (const [name, load] of [
  ['offline', async () => ({ status: 'unavailable', current_version: '0.1.0' })],
  ['current', async () => ({ status: 'current', latest_version: '0.1.0' })],
  ['snoozed', async () => ({ status: 'snoozed', latest_version: '0.2.0' })],
  ['not desktop', async () => ({ status: 'not_desktop' })],
  ['a failed request', async () => { throw new Error('HTTP 500'); }],
]) {
  test(`${name} leaves the rails' update slots empty`, async () => {
    const { notice, slots } = harness(load);
    await notice.check();
    assert.deepEqual(slots.map(slot => slot.innerHTML), ['', '']);
  });
}

test('an update fills every slot with a rail item whose popover menu names the version', async () => {
  const { notice, slots } = harness(async () => UPDATE);
  await notice.check();
  for (const slot of slots) {
    assert.match(slot.innerHTML, /^<details class="eu-update" data-popover-menu><summary title="EasyICU 0\.2\.0 可以更新了"/);
    assert.match(slot.innerHTML, /<span>更新<\/span>/);
    assert.match(slot.innerHTML, /<strong>EasyICU 0\.2\.0 可以更新了<\/strong>/);
    assert.match(slot.innerHTML, /data-update-action="later">稍后提醒/);
    assert.match(slot.innerHTML, /data-update-action="download">下载/);
    assert.doesNotMatch(slot.innerHTML, /github\.com/, 'the address appears only when the browser did not open');
  }
  const before = slots[0].innerHTML;
  notice.fill(document_of(slots));
  assert.equal(slots[0].innerHTML, before, 'a filled slot is not rebuilt');
});

function document_of(slots) { return { querySelectorAll: () => slots }; }

test('remind me later empties the slots and snoozes that version', async () => {
  const { notice, slots, calls } = harness(async () => UPDATE);
  await notice.check();
  slots[0].details.press('later');
  await settle();
  assert.deepEqual(slots.map(slot => slot.innerHTML), ['', '']);
  assert.deepEqual(calls, ['load', 'snooze:0.2.0']);
});

test('download opens the release page through the host and then empties the slots', async () => {
  const { notice, slots, calls } = harness(async () => UPDATE);
  await notice.check();
  slots[1].details.press('download');
  await settle();
  assert.deepEqual(calls, ['load', 'open']);
  assert.deepEqual(slots.map(slot => slot.innerHTML), ['', '']);
});

test('a browser that will not open leaves the address in the menu', async () => {
  const { notice, slots, panels } = harness(async () => UPDATE, false);
  await notice.check();
  panels.push({ innerHTML: '' });
  slots[0].details.press('download');
  await settle();
  assert.match(slots[0].innerHTML, /class="eu-update"/);
  assert.match(panels[0].innerHTML, /没能打开浏览器[^<]*<span>https:\/\/github\.com\/shen-lab-icu\/EASYICU\/releases\/tag\/v0\.2\.0<\/span>/);
});

// The launch dialog (S3075): once per launch, centred, never over another open
// dialog; Remind me later snoozes the version, Download opens the release page.
function dialogHarness(load, { opened = true, modalOpen = () => false, lang = 'zh', slots = [], tauri } = {}) {
  const calls = [];
  const appended = [];
  const window = {
    __TAURI__: tauri,
    EU_LANG: lang,
    EU_API: {
      loadUpdateCheck: async (refresh) => { calls.push(refresh ? 'refresh' : 'load'); return load(refresh); },
      snoozeUpdate: async version => { calls.push(`snooze:${version}`); return { status: 'snoozed' }; },
      openUpdatePage: async (token, install) => { assert.equal(token, UPDATE.offer_token); if (install) return { version: UPDATE.latest_version }; calls.push('open'); return { opened }; },
    },
    addEventListener() {},
  };
  const document = {
    body: {
      appendChild(node) { node.parentNode = this; appended.push(node); },
      removeChild(node) { appended.splice(appended.indexOf(node), 1); node.parentNode = null; },
    },
    createElement() {
      const listeners = {};
      const progress = { removeAttribute(key) { delete this[key]; } };
      const percent = {};
      const elements = {
        ".eu-update-install": { querySelector: (selector) => selector === "progress" ? progress : percent },
        ".eu-update-error": {},
        '[data-update-dialog="install"]': {},
        '[data-update-dialog="later"]': {},
        '[data-update-dialog="download"]': {},
      };
      return {
        attrs: {}, innerHTML: '', className: '', parentNode: null,
        setAttribute(name, value) { this.attrs[name] = value; },
        addEventListener(name, handler) { listeners[name] = handler; },
        elements,
        progress,
        percent,
        querySelector(selector) { return elements[selector] || null; },
        escape() { return listeners.keydown({ key: "Escape" }); },
        press(action) { return listeners.click({ target: { closest: () => ({ dataset: { updateDialog: action } }) } }); },
      };
    },
    querySelector(selector) {
      if (selector === '.eu-update-dialog') return appended[0] || null;
      if (selector.startsWith('dialog[open]')) return modalOpen() ? {} : null;
      return null;
    },
    querySelectorAll() { return slots; },
  };
  const timers = [];
  const context = vm.createContext({ window, document, setTimeout: (fn) => { timers.push(fn); return timers.length; } });
  for (const file of ['html-escape.js', 'help-update-notice.js']) {
    vm.runInContext(fs.readFileSync(path.join(JS, file), 'utf8'), context, { filename: file });
  }
  return { notice: window.EU_UPDATE_NOTICE, calls, appended, timers, window };
}

const WITH_NOTES = { ...UPDATE, summary: ['桌面版登录会直接打开系统浏览器', 'Codex is included'] };

test('an available update opens one centred dialog with what is new and two actions', async () => {
  const { notice, appended } = dialogHarness(async () => WITH_NOTES);
  await notice.check();
  assert.equal(appended.length, 1);
  const dialog = appended[0];
  assert.equal(dialog.className, 'eu-update-dialog');
  assert.equal(dialog.attrs['aria-modal'], 'true');
  assert.match(dialog.innerHTML, /<h2 id="eu-update-dialog-title">EasyICU 0\.2\.0 可以更新了<\/h2>/);
  assert.match(dialog.innerHTML, /<li>桌面版登录会直接打开系统浏览器<\/li><li>Codex is included<\/li>/);
  assert.match(dialog.innerHTML, /data-update-dialog="later">稍后提醒/);
  assert.match(dialog.innerHTML, /data-update-dialog="download">下载更新/);
  await notice.check();
  assert.equal(appended.length, 1, 'announced once per launch');
});

for (const [name, load] of [
  ['current', async () => ({ status: 'current', latest_version: '0.1.0' })],
  ['snoozed', async () => ({ status: 'snoozed', latest_version: '0.2.0' })],
  ['offline', async () => ({ status: 'unavailable' })],
]) {
  test(`${name} opens no dialog`, async () => {
    const { notice, appended } = dialogHarness(load);
    await notice.check();
    assert.equal(appended.length, 0);
  });
}

test('remind me later closes the dialog and snoozes that version', async () => {
  const { notice, appended, calls } = dialogHarness(async () => WITH_NOTES);
  await notice.check();
  const dialog = appended[0];
  await dialog.press('later');
  assert.equal(appended.length, 0);
  assert.deepEqual(calls, ['load', 'snooze:0.2.0']);
});

test('download opens the release page and closes; a browser that will not open shows the address', async () => {
  const ok = dialogHarness(async () => WITH_NOTES);
  await ok.notice.check();
  ok.appended[0].press('download');
  ok.appended[0].press('download');
  await settle(); await settle();
  assert.deepEqual(ok.calls, ['load', 'open']);
  assert.equal(ok.appended.length, 0);
  const blocked = dialogHarness(async () => WITH_NOTES, { opened: false });
  await blocked.notice.check();
  const dialog = blocked.appended[0];
  dialog.press('download');
  await settle(); await settle();
  assert.equal(blocked.appended.length, 1);
  assert.match(dialog.innerHTML, /没能打开浏览器[^<]*<span>https:\/\/github\.com\/shen-lab-icu\/EASYICU\/releases\/tag\/v0\.2\.0<\/span>/);
});

test('the dialog waits while another dialog is open, then appears', async () => {
  let modal = true;
  const { notice, appended, timers } = dialogHarness(async () => WITH_NOTES, { modalOpen: () => modal });
  await notice.check();
  assert.equal(appended.length, 0, 'never stacked on the sign-in or first-run dialog');
  assert.equal(timers.length, 1);
  modal = false;
  timers.shift()();
  assert.equal(appended.length, 1);
});

test("only the desktop IPC bridge offers Update now, and checking never installs", async () => {
  let calls = 0;
  for (const tauri of [undefined, { core: {} }, {
    core: { invoke: () => { calls += 1; } },
    event: { listen: () => { calls += 1; } },
  }]) {
    const { notice, appended } = dialogHarness(async () => UPDATE, { tauri });
    await notice.check();
    assert.equal(appended.length, 1);
    assert.equal(/data-update-dialog="install"/.test(appended[0].innerHTML), Boolean(tauri?.event));
    const primary = tauri?.event ? "install" : "download";
    assert.match(appended[0].innerHTML, new RegExp(`class="btn sm primary" data-update-dialog="${primary}"`));
    assert.equal(calls, 0);
  }
});

test("click installs with progress and restores an inline error and download fallback on failure", async () => {
  let report;
  let rejectInstall;
  const commands = [];
  let stopped = false;
  const tauri = {
    core: { invoke: (command, args) => {
      commands.push([command, args.version]);
      return new Promise((_, reject) => { rejectInstall = reject; });
    } },
    event: { listen: async (name, callback) => {
      assert.equal(name, "easyicu-update-progress");
      report = callback;
      return () => { stopped = true; };
    } },
  };
  const { notice, appended } = dialogHarness(async () => UPDATE, { tauri });
  await notice.check();
  const dialog = appended[0];
  const status = dialog.elements[".eu-update-install"];
  const error = dialog.elements[".eu-update-error"];
  const button = dialog.elements['[data-update-dialog="install"]'];
  const later = dialog.elements['[data-update-dialog="later"]'];
  const download = dialog.elements['[data-update-dialog="download"]'];
  await dialog.press("install");
  await new Promise(setImmediate);
  assert.deepEqual(commands, [["install_update", UPDATE.latest_version]]);
  assert.equal(button.disabled, true);
  assert.equal(later.hidden, true);
  assert.equal(download.hidden, true);
  dialog.escape();
  assert.equal(appended.length, 1);
  await dialog.press("install");
  await new Promise(setImmediate);
  assert.equal(commands.length, 1);
  report({ payload: [1, null] });
  assert.equal(dialog.progress.value, undefined);
  report({ payload: [3, 4] });
  assert.equal(dialog.progress.value, 75);
  assert.equal(dialog.percent.textContent, "75%");
  assert.equal(status.hidden, false);

  rejectInstall("download-or-signature-failed");
  await new Promise(setImmediate);
  assert.match(error.textContent, /更新没有完成，当前版本未改动/);
  assert.equal(error.hidden, false);
  assert.equal(download.hidden, false);
  assert.equal(button.disabled, false);
  assert.equal(stopped, true);
  await dialog.press("download");
  await new Promise(setImmediate);
  assert.equal(appended.length, 0);
});

function manualButton(notice) {
  let click;
  const button = {
    disabled: false,
    addEventListener(event, listener) {
      assert.equal(event, 'click');
      click = listener;
    },
  };
  const status = { textContent: '' };
  const selectors = { '[data-update-check]': button, '[data-update-status]': status };
  notice.bind({ querySelector: selector => selectors[selector] });
  return { button, status, press: () => click() };
}

test('manual update button shows pending and current states', async () => {
  let complete;
  const { notice, calls, appended } = dialogHarness(() => new Promise(resolve => { complete = resolve; }));
  assert.match(notice.buttonHtml(), /检查更新/);
  const { button, status, press } = manualButton(notice);

  const pending = press();
  assert.equal(button.disabled, true);
  assert.equal(button.textContent, '正在检查…');
  await press();
  assert.deepEqual(calls, ['refresh']);

  complete({ status: 'current', current_version: '0.1.9' });
  await pending;
  assert.equal(button.disabled, false);
  assert.equal(button.textContent, '检查更新');
  assert.equal(status.textContent, '已是最新版本 0.1.9');
  assert.equal(appended.length, 0);
});

test('manual update button reopens the launch dialog and populates the rail', async () => {
  const slot = element();
  const { notice, appended, window } = dialogHarness(async () => UPDATE, { slots: [slot] });
  await notice.check();
  assert.equal(appended.length, 1);
  await appended[0].press('later');
  assert.equal(appended.length, 0);

  const { button, status, press } = manualButton(notice);
  await press();
  assert.equal(button.disabled, false);
  assert.equal(status.textContent, '');
  assert.equal(appended.length, 1);
  assert.equal(appended[0].className, 'eu-update-dialog');
  assert.match(slot.innerHTML, /eu-update-panel/);
  appended[0].escape();
  assert.match(status.textContent, /0\.2\.0 可以更新了/);
  window.EU_API.openUpdatePage = async () => { throw { status: 409 }; };
  await press();
  appended[0].press('download');
  await settle();
  assert.match(appended[0].innerHTML, /更新信息已变化，请重新检查.*data-update-dialog="check"/);
});

test('manual update button recovers from unavailable, incomplete, or rejected responses', async () => {
  const responses = [async () => ({ status: 'unavailable' }), async () => null,
    async () => ({ status: 'current' }), async () => { throw new Error('offline'); }];
  for (const load of responses) {
    const { notice, appended } = dialogHarness(load, { lang: 'en' });
    assert.match(notice.buttonHtml(), /Check for updates/);
    const { button, status, press } = manualButton(notice);
    await press();
    assert.equal(button.disabled, false);
    assert.equal(button.textContent, 'Check for updates');
    assert.equal(status.textContent, "Couldn't check for updates. Check your connection and try again.");
    assert.equal(appended.length, 0);
  }
});

test('a late launch response cannot replace the manual update in the dialog or rail', async () => {
  let finishLaunch;
  const slot = element();
  const tauri = { core: { invoke: assert.fail }, event: { listen: assert.fail } };
  const { notice, calls, appended } = dialogHarness(refresh => {
    if (refresh) return { ...UPDATE, latest_version: '0.3.0' };
    if (finishLaunch) return UPDATE;
    return new Promise(resolve => { finishLaunch = resolve; });
  }, { slots: [slot], tauri });

  const launch = notice.check();
  await manualButton(notice).press();
  const [manualDialog] = appended;
  finishLaunch(UPDATE);
  await launch;
  assert.equal(appended.length, 1);
  assert.equal(appended[0], manualDialog);
  assert.match(manualDialog.innerHTML, /EasyICU 0\.3\.0 可以更新了/);
  assert.match(manualDialog.innerHTML, /data-update-dialog="install"/);
  assert.match(slot.innerHTML, /EasyICU 0\.3\.0 可以更新了/);
  await notice.check();
  assert.deepEqual(calls, ['load', 'refresh']);
});

test('a deferred launch dialog does not appear while a manual check is pending', async () => {
  let modal = true;
  let finishManual;
  const { notice, appended, timers } = dialogHarness(refresh => refresh
    ? new Promise(resolve => { finishManual = resolve; })
    : UPDATE, { modalOpen: () => modal });
  await notice.check();
  modal = false;
  const manual = manualButton(notice).press();
  timers.shift()();
  assert.equal(appended.length, 0);
  finishManual({ status: 'current', current_version: '0.1.9' });
  await manual;
});

test('a language rerender preserves a pending check and its translated result', async () => {
  let complete;
  const { notice, calls, window } = dialogHarness(() => new Promise(resolve => { complete = resolve; }));
  const pending = manualButton(notice).press();
  window.EU_LANG = 'en';
  const { button, status, press } = manualButton(notice);
  assert.equal(button.disabled, true);
  assert.equal(button.textContent, 'Checking…');
  assert.equal(status.textContent, '');
  const duplicate = press();
  assert.deepEqual(calls, ['refresh']);
  await duplicate;
  complete({ status: 'current', current_version: '0.1.9' });
  await pending;
  assert.equal(button.disabled, false);
  assert.equal(status.textContent, 'You have the latest version (0.1.9)');

  window.EU_LANG = 'zh';
  assert.equal(manualButton(notice).status.textContent, '已是最新版本 0.1.9');
});

for (const [lang, messages] of [
  ['en', ['Update checks are disabled.', 'Update checks are available in the desktop app.',
    "Couldn't check for updates. Check your connection and try again.", 'EasyICU 0.2.0 is available']],
  ['zh', ['已关闭更新检查。', '请在桌面应用中检查更新。', '暂时无法检查更新，请检查网络后重试', 'EasyICU 0.2.0 可以更新了']],
]) {
  test(`Help reports every manual outcome while another dialog is open (${lang})`, async () => {
    const answers = [{ status: 'disabled' }, { status: 'not_desktop' }, { status: 'unavailable' }, UPDATE];
    const { notice, appended, calls } = dialogHarness(async () => answers.shift(), { lang, modalOpen: () => true });
    const { press, status } = manualButton(notice);
    for (const message of messages) {
      await press();
      assert.equal(status.textContent, message);
    }
    assert.equal(appended.length, 0);
    assert.deepEqual(calls, Array(4).fill('refresh'));
  });
}
