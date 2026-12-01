/* Owner: the desktop app's "new version available" notice.
   webserver/update_check.py owns the check, the release link and the
   per-version snooze. Launch checks surface only updates; manual checks also
   report their status in Help.
   The navigation rails own the place: each renders an empty
   `[data-update-slot]`, and this file fills every slot with an "Update" rail
   item whose popover menu holds the version, a note, Remind me later and
   Download. Once per launch, when no other dialog is open, a centred dialog
   also announces the update (what's new, Download update, Remind me later =
   snooze one day); the rail item stays as the reminder. */
(function () {
  'use strict';
  const { esc } = window.EU_HTML;

  function tr(en, zh) { return window.EU_LANG === 'zh' ? zh : en; }
  function api() { return window.EU_API || {}; }
  function icon(name, size) { return typeof window.icon === 'function' ? window.icon(name, size, 1.6) : ''; }

  const SLOT = '[data-update-slot]';
  let shown = null;
  let unopened = false;
  let opening = false;
  let observer = null;
  let announced = false;
  let manualStarted = false;
  const MODAL = 'dialog[open], [aria-modal="true"]:not(.eu-update-dialog), .modal.open, .modal.show';

  function panelHtml() {
    const version = String(shown.latest_version || '');
    return `<strong>${esc(tr(`EasyICU ${version} is available`, `EasyICU ${version} 可以更新了`))}</strong>`
      + `<p>${esc(tr('Download the installer and install it over this version; projects and settings are kept.', '下载安装包覆盖安装即可，项目和设置会保留。'))}</p>`
      + (unopened ? `<p class="eu-update-link">${esc(tr('The browser did not open. Copy this address:', '没能打开浏览器，请复制这个地址：'))} <span>${esc(String(shown.release_url || ''))}</span></p>` : '')
      + `<footer><button type="button" class="btn sm" data-update-action="later">${esc(tr('Remind me later', '稍后提醒'))}</button>`
      + `<button type="button" class="btn sm primary" data-update-action="download">${esc(tr('Download', '下载'))}</button></footer>`;
  }

  function itemHtml() {
    const title = tr(`EasyICU ${shown.latest_version} is available`, `EasyICU ${shown.latest_version} 可以更新了`);
    return `<details class="eu-update" data-popover-menu><summary title="${esc(title)}" aria-label="${esc(title)}">${icon('download', 18)}<span>${esc(tr('Update', '更新'))}</span><i class="eu-update-dot" aria-hidden="true"></i></summary>`
      + `<div class="eu-update-panel" role="group" aria-label="${esc(title)}">${panelHtml()}</div></details>`;
  }

  // The panel is fixed to the window beside its item, so a rail that clips
  // its overflow (a collapsed project rail) cannot cut it off.
  function place(details) {
    const panel = details.querySelector('.eu-update-panel');
    const summary = details.querySelector('summary');
    if (!panel || !summary || typeof summary.getBoundingClientRect !== 'function') return;
    const rect = summary.getBoundingClientRect();
    const width = Math.min(300, window.innerWidth - 16);
    panel.style.left = `${Math.max(8, Math.min(rect.right + 8, window.innerWidth - width - 8))}px`;
    panel.style.bottom = `${Math.max(8, window.innerHeight - rect.bottom)}px`;
  }

  function fill(root) {
    if (!shown || !root || typeof root.querySelectorAll !== 'function') return;
    root.querySelectorAll(SLOT).forEach(slot => {
      if (slot.querySelector('.eu-update')) return;
      slot.innerHTML = itemHtml();
      const details = slot.querySelector('.eu-update');
      details.addEventListener('toggle', () => { if (details.open) place(details); });
      details.addEventListener('click', event => {
        const action = event.target.closest && event.target.closest('[data-update-action]');
        if (action) void act(action.dataset.updateAction, details);
      });
    });
  }

  function clear() {
    shown = null;
    unopened = false;
    if (observer) observer.disconnect();
    observer = null;
    document.querySelectorAll(SLOT).forEach(slot => { slot.innerHTML = ''; });
  }

  async function act(action, details, root) {
    if (!shown) return;
    if (action === 'later') {
      const version = shown.latest_version;
      clear();
      try { await api().snoozeUpdate(version); } catch (_) { /* hidden for this launch either way */ }
      return;
    }
    if (action === 'download' && !opening) {
      const offer = shown;
      opening = true;
      let opened = false;
      try { opened = (await api().openUpdatePage(offer.offer_token)).opened === true; }
      catch (error) { if (error?.status === 409 && shown?.offer_token === offer.offer_token) return closeDialog(true); }
      finally { opening = false; }
      if (shown?.offer_token !== offer.offer_token) return;
      if (opened) { if (root) closeDialog(); else clear(); return; }
      unopened = true;
      if (root) { root.innerHTML = dialogHtml(); return; }
      document.querySelectorAll('.eu-update-panel').forEach(panel => { panel.innerHTML = panelHtml(); });
      if (details && details.open) place(details);
    }
  }

  const installing = new WeakSet();

  function desktopUpdater() {
    const tauri = window.__TAURI__;
    if (typeof tauri?.core?.invoke === "function" && typeof tauri?.event?.listen === "function") {
      return tauri;
    }
    return null;
  }

  function desktopUpdateStatus() {
    const label = esc(tr("Downloading update", "正在下载更新"));
    return `<div class="eu-update-install" hidden>
      <progress max="100" aria-label="${label}"></progress>
      <span class="eu-update-percent" aria-hidden="true"></span>
    </div><p class="eu-update-error" role="alert" hidden></p>`;
  }

  async function installDesktopUpdate(root) {
    const tauri = desktopUpdater();
    if (!tauri || installing.has(root) || !shown) return;
    const button = root.querySelector('[data-update-dialog="install"]');
    const later = root.querySelector('[data-update-dialog="later"]');
    const download = root.querySelector('[data-update-dialog="download"]');
    const status = root.querySelector(".eu-update-install");
    const progress = status.querySelector("progress");
    const percent = status.querySelector(".eu-update-percent");
    const error = root.querySelector(".eu-update-error");

    installing.add(root);
    button.disabled = true;
    later.hidden = download.hidden = error.hidden = true;
    status.hidden = false;
    progress.removeAttribute("value");
    percent.textContent = "";
    let unlisten;
    try {
      const args = await api().openUpdatePage(shown.offer_token, true);
      unlisten = await tauri.event.listen("easyicu-update-progress", ({ payload }) => {
        const [downloaded, total] = payload;
        if (total > 0) {
          const value = Math.min(100, Math.floor(100 * downloaded / total));
          progress.value = value;
          percent.textContent = `${value}%`;
        }
      });
      await tauri.core.invoke("install_update", args);
    } catch (failure) {
      status.hidden = true;
      error.textContent = tr(
        "The update did not finish; this version is unchanged. Try again later or open the download page.",
        "更新没有完成，当前版本未改动。可以稍后重试，或打开下载页手动安装。"
      );
      error.hidden = later.hidden = download.hidden = false;
      button.disabled = false;
      installing.delete(root);
      if (failure?.status === 409 && root.parentNode) closeDialog(true);
    } finally {
      if (unlisten) {
        try { await unlisten(); } catch (_) { /* The webview can exit during cleanup. */ }
      }
    }
  }

  function dialogHtml() {
    if (manualResult?.message) return `<div class="eu-update-dialog-card"><p id="eu-update-dialog-title" role="alert">${esc(manualResult.message)}</p><button type="button" class="btn sm primary" data-update-dialog="check">${esc(tr('Check again', '重新检查'))}</button></div>`;
    const desktop = desktopUpdater();
    const version = String(shown.latest_version || '');
    const lines = Array.isArray(shown.summary) ? shown.summary.slice(0, 3) : [];
    return `<div class="eu-update-dialog-card"><h2 id="eu-update-dialog-title">${esc(tr(`EasyICU ${version} is available`, `EasyICU ${version} 可以更新了`))}</h2>`
      + (lines.length ? `<ul>${lines.map(line => `<li>${esc(String(line))}</li>`).join('')}</ul>` : '')
      + `<p>${esc(tr('Download the installer and install it over this version; projects and settings are kept.', '下载安装包覆盖安装即可，项目和设置会保留。'))}</p>`
      + (unopened ? `<p class="eu-update-link">${esc(tr('The browser did not open. Copy this address:', '没能打开浏览器，请复制这个地址：'))} <span>${esc(String(shown.release_url || ''))}</span></p>` : '')
      + `${desktop ? desktopUpdateStatus() : ""}<footer><button type="button" class="btn sm" data-update-dialog="later">${esc(tr('Remind me later', '稍后提醒'))}</button>`
      + `<button type="button" class="btn sm${desktop ? "" : " primary"}" data-update-dialog="download"${desktop ? " hidden" : ""}>${esc(tr('Download update', '下载更新'))}</button>${desktop ? `<button type="button" class="btn sm primary" data-update-dialog="install">${esc(tr("Update now", "立即更新"))}</button>` : ""}</footer></div>`;
  }

  function closeDialog(offerChanged = false) {
    const open = document.querySelector && document.querySelector('.eu-update-dialog');
    if (open && open.parentNode) open.parentNode.removeChild(open);
    if (offerChanged) {
      manualResult = { message: tr('Update offer changed, check again.', '更新信息已变化，请重新检查') };
      announce(150, true);
    }
    renderManualState();
  }

  async function dialogAct(action, root) {
    if (action === 'check') { closeDialog(); return checkManually(); }
    if (action === "install") return installDesktopUpdate(root);
    if (!shown) { closeDialog(); return; }
    if (action === 'later') {
      const version = shown.latest_version;
      closeDialog();
      try { await api().snoozeUpdate(version); } catch (_) { /* closed for this launch either way */ }
      return;
    }
    return act(action, null, root);
  }

  // Never stack on another dialog (sign-in, a first-run guide): wait until none is open.
  function announce(tries, manual = false) {
    if ((!manual && (announced || manualStarted)) || !shown || typeof document.createElement !== 'function' || !document.body) return;
    if (document.querySelector?.('.eu-update-dialog')) return;
    if (document.querySelector && document.querySelector(MODAL)) {
      if (tries > 0) setTimeout(() => announce(tries - 1, manual), 2000);
      return;
    }
    announced = true;
    const root = document.createElement('div');
    root.className = 'eu-update-dialog';
    root.setAttribute('role', 'dialog');
    root.setAttribute('aria-modal', 'true');
    root.setAttribute('aria-labelledby', 'eu-update-dialog-title');
    root.innerHTML = dialogHtml();
    root.addEventListener('click', event => {
      if (installing.has(root)) return;
      if (event.target === root) { closeDialog(); return; }
      const action = event.target.closest && event.target.closest('[data-update-dialog]');
      if (action) void dialogAct(action.dataset.updateDialog, root);
    });
    root.addEventListener('keydown', event => { if (event.key === 'Escape' && !installing.has(root)) closeDialog(); });
    document.body.appendChild(root);
    const primary = root.querySelector?.('[data-update-dialog].primary');
    if (primary && typeof primary.focus === 'function') primary.focus();
  }

  async function check() {
    if (manualStarted || typeof api().loadUpdateCheck !== 'function') return;
    let payload;
    try { payload = await api().loadUpdateCheck(); } catch (_) { return; }
    if (manualStarted || payload?.status !== 'update_available' || !payload.latest_version) return;
    showUpdate(payload);
  }

  function showUpdate(payload, manual = false) {
    if (shown && (shown.offer_token !== payload.offer_token || shown.latest_version !== payload.latest_version)) {
      closeDialog();
      clear();
    }
    shown = payload;
    fill(document);
    announce(150, manual);
    // Screens rebuild their rails on every route change; refill new slots.
    if (!observer && typeof window.MutationObserver === 'function') {
      observer = new window.MutationObserver(() => fill(document));
      observer.observe(document.body, { childList: true, subtree: true });
    }
  }

  const checkLabel = () => tr('Check for updates', '检查更新');
  let helpRoot = null;
  let checking = false;
  let manualResult = null;

  function buttonHtml() {
    return `<div class="row gap-8 eu-update-check">
      <button type="button" class="btn sm eu-update-check-button" data-update-check>${esc(checkLabel())}</button>
      <span data-update-status role="status"></span>
    </div>`;
  }

  function bind(root) {
    helpRoot = root;
    root.querySelector?.('[data-update-check]')?.addEventListener('click', checkManually);
    renderManualState();
  }

  function renderManualState() {
    const button = helpRoot?.querySelector?.('[data-update-check]');
    const status = helpRoot?.querySelector?.('[data-update-status]');
    if (!button || !status) return;
    button.disabled = checking;
    button.textContent = checking ? tr('Checking…', '正在检查…') : checkLabel();
    if (manualResult?.status === 'current') {
      const { version } = manualResult;
      status.textContent = tr(`You have the latest version (${version})`, `已是最新版本 ${version}`);
    } else if (manualResult?.status === 'disabled') {
      status.textContent = tr('Update checks are disabled.', '已关闭更新检查。');
    } else if (manualResult?.status === 'not_desktop') {
      status.textContent = tr('Update checks are available in the desktop app.', '请在桌面应用中检查更新。');
    } else if (manualResult?.status === 'update_available' && !document.querySelector?.('.eu-update-dialog')) {
      const { version } = manualResult;
      status.textContent = tr(`EasyICU ${version} is available`, `EasyICU ${version} 可以更新了`);
    } else if (manualResult?.status === 'unavailable') {
      status.textContent = tr("Couldn't check for updates. Check your connection and try again.",
        '暂时无法检查更新，请检查网络后重试');
    } else {
      status.textContent = manualResult?.message || '';
    }
  }

  async function checkManually() {
    if (checking) return;
    manualStarted = true;
    checking = true;
    manualResult = null;
    renderManualState();
    let payload;
    try { payload = await api().loadUpdateCheck(true); } catch (_) {}
    checking = false;
    if (payload?.status === 'update_available' && payload.latest_version) {
      showUpdate(payload, true);
      manualResult = { status: 'update_available', version: payload.latest_version };
    } else if (payload?.status === 'current' && typeof payload.current_version === 'string' && payload.current_version) {
      closeDialog();
      clear();
      manualResult = { status: 'current', version: payload.current_version };
    } else {
      if (!shown?.offer_token || payload?.retained_offer_token !== shown.offer_token) {
        closeDialog();
        clear();
      }
      manualResult = { status: ['disabled', 'not_desktop'].includes(payload?.status) ? payload.status : 'unavailable' };
    }
    renderManualState();
  }

  window.EU_UPDATE_NOTICE = { check, fill, announce, buttonHtml, bind };
  if (typeof window.addEventListener === 'function') {
    window.addEventListener('load', () => { setTimeout(() => { void check(); }, 2500); });
  }
})();
