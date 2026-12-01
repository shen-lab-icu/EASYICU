/* First-run model connection and shared local data controls. */
(function () {
  'use strict';
  const modules = window.EasyICU.guidedPi;
  const { esc } = window.EU_HTML;
  const t = window.EU_FIRST_RUN_TEXT;

  const DEMOS = [
    ['mimic_iv_demo_v2_2', 'MIMIC-IV demo'], ['eicu_demo_v2_0_1', 'eICU demo'],
  ];

  async function prepareDemo(api, id, progress, folder) {
    if (!DEMOS.some(([source]) => source === id)) throw new Error('first_run_demo_unavailable');
    const load = async () => (await api.loadOfficialDemoSources())?.sources?.find(source => source?.id === id)?.status;
    let status = await load();
    if (!status) throw new Error('first_run_demo_unavailable');
    const current = window.EU_SETTINGS?.data_dir;
    if ((folder && folder !== current) || (status.data_dir_confirmed === false && !status.archive_ready && !status.raw_ready && !status.export_ready)) {
      const destination = folder || status.destination;
      if (!destination || !window.confirm(t('destination') + '\n' + destination)) return false;
      await api.saveSettings({ data_dir: folder || current, data_dir_confirmed: true });
      status = await load();
    }
    if (status?.data_dir_confirmed && status.destination && current && status.destination !== window.EU_SETTINGS?.data_dir
      && !window.confirm(t('resume') + '\n' + status.destination)) return false;
    const job = await api.startOfficialDemoSourcePrepare(id);
    if (!job?.job_id) throw new Error('first_run_no_demo_job');
    let snapshot, lastPhase;
    do {
      await new Promise(resolve => window.setTimeout(resolve, 1200));
      snapshot = await api.loadJobSnapshot(job.job_id);
      const phase = snapshot?.events?.at(-1)?.phase;
      const label = ['download', 'register'].includes(phase) ? phase : 'prepare';
      if (label !== lastPhase) { lastPhase = label; progress(label); }
    } while (['queued', 'running'].includes(snapshot?.status));
    if (snapshot?.status !== 'done' || snapshot.result?.registered_source?.ok !== true) {
      throw new Error('first_run_demo_failed');
    }
    return true;
  }

  let dataBusy = false, dataNotice = '';
  const demoChoices = (attribute, disabled) => `<details ${disabled ? 'open' : ''}><summary class="btn" title="${esc(t('demo'))}">${window.t('Download demo data', '下载演示数据')}</summary>
    ${DEMOS.map(([id, label]) => `<button type="button" class="btn" ${attribute}="${id}" ${disabled ? 'disabled' : ''}>${label}</button>`).join('')}</details>`;

  function bindDemoData(root, repaint, folder, currentRoot = () => root) {
    (folder ? root : root.querySelector('[data-official-demo-widget]'))?.addEventListener('click', async event => {
      const choice = event.target.closest('[data-official-demo-widget] [data-official-demo]');
      if (!choice || choice.disabled || dataBusy) return;
      dataBusy = true;
      const show = label => {
        dataNotice = label;
        const status = currentRoot()?.querySelector('[data-official-demo-widget] [role="status"]');
        if (status) status.textContent = label ? t(label) : '';
      };
      const syncButtons = () => currentRoot()?.querySelectorAll('[data-official-demo-widget] [data-official-demo]')
        .forEach(button => { button.disabled = dataBusy; });
      syncButtons();
      show('working');
      try {
        const api = window.EU_API;
        if (!await prepareDemo(api, choice.dataset.officialDemo, show, folder?.())) { show(''); return; }
        await api.hydrateWorkspaceRegistry();
        show('dataReady');
      } catch (_) { show('dataError'); }
      finally { dataBusy = false; syncButtons(); repaint(); }
    });
  }

  const settingsUi = () => window.SCREENS.settings;
  function providerState(state, config) {
    const draft = !state.apiDraft && !config.credential_present && window.EU_SETTINGS?.inference_location === 'local'
      ? { preset: 'ollama' } : state.apiDraft;
    if (state.session) {
      const target = modules.require('providerControl').connectionTarget(state);
      if (target.provider === 'codex' && target.model) {
        const row = state.codexModels.find(model => model.id === target.model) || { id: target.model };
        return { ...state, researchProvider: 'codex', researchModel: target.model, codexModels: [row] };
      }
      if (target.provider === 'openai') return { ...state, researchProvider: 'api', apiDraft: { ...draft, model: target.model } };
    }
    return draft === state.apiDraft ? state : { ...state, apiDraft: draft };
  }
  const button = (action, label, disabled = false, style = '') =>
    `<button type="button" class="btn ${style}" data-first-run="${action}" ${disabled ? 'disabled' : ''}>${t(label)}</button>`;
  const demoDataHtml = () => `<div data-official-demo-widget>${demoChoices('data-official-demo', dataBusy)}<p role="status">${dataNotice ? esc(t(dataNotice)) : ''}</p></div>`;
  const dataHtml = (sourcePath = '', includeDemo = true) => `<div data-setup-data class="gpi-first-run-content">
    <label class="gpi-model-field">${t('sourceFolder')}<input class="input mono" data-setup-source aria-label="${t('sourceFolder')}" value="${esc(sourcePath)}" autocomplete="off"></label>
    <button type="button" class="btn sm" data-setup-browse="source">${window.t('Browse folders', '浏览文件夹')}</button>
    ${button('detect', 'detect')}<div data-setup-candidates aria-live="polite"></div>
    ${button('folder', 'validate')}<p data-setup-data-status role="status"></p>
    <button type="button" class="btn" data-first-run="extract" hidden>${t('extract')}</button>${includeDemo ? demoDataHtml() : ''}</div>`;

  function bindData(root, repaint, onRegistered, currentRoot) {
    const input = () => root.querySelector('[data-setup-source]');
    bindDemoData(root, repaint, () => root.querySelector('[data-setup-key="data_dir"]')?.value.trim(), currentRoot);
    root.addEventListener('click', async event => {
      const widget = event.target.closest('[data-setup-data]'), field = input();
      const trigger = event.target.closest('[data-first-run], [data-setup-candidate]');
      if (!widget || !trigger || !field || dataBusy) return;
      const api = window.EU_API, action = trigger.dataset.firstRun;
      const status = widget.querySelector('[data-setup-data-status]');
      const extract = widget.querySelector('[data-first-run="extract"]');
      const path = (trigger.dataset.setupCandidate ?? field.value).trim();
      if (action === 'extract') {
        if (extract.dataset.path === path && window.EU_EXTRACTION_NATIVE_OWNER?.beginSourceBinding(path)) window.location.hash = '#extraction';
        return;
      }
      dataBusy = trigger.disabled = true;
      status.setAttribute('role', 'status');
      try {
        if (action === 'detect') {
          const list = widget.querySelector('[data-setup-candidates]');
          const { candidates } = await api.scanSetupFolders();
          list.innerHTML = candidates.map(({ path, db }) => `<button type="button" class="btn" data-setup-candidate="${esc(path)}">${esc(db)} · ${esc(path)}</button>`).join('') || t('noFolders');
          return;
        }
        extract.hidden = true;
        if (!path) throw new Error('first_run_blank_folder');
        const found = await api.scanPath(path);
        if (!found?.ok || typeof found.path !== 'string' || !found.path.trim() || !found.db_key || found.db_key === 'unknown') throw new Error('first_run_invalid_folder');
        if (found.source === 'module' && (await api.registerWorkspaceSource(found.path))?.ok !== true) throw new Error('first_run_source_not_registered');
        field.value = found.path;
        field.dispatchEvent(new Event('input', { bubbles: true }));
        extract.dataset.path = found.path;
        extract.hidden = found.source === 'module';
        status.textContent = t(extract.hidden ? 'dataReady' : 'raw');
        if (extract.hidden) onRegistered?.();
      } catch (_) {
        status.setAttribute('role', 'alert');
        status.textContent = t('dataError');
      } finally { dataBusy = trigger.disabled = false; }
    });
  }

  function create({ state, api, render, configured, ready, verify, connectionBody }) {
    let pending = false, busy = false, notice = '', resumeSession;
    function open(restoreSession) {
      resumeSession = restoreSession;
      if (modules.optional('hosted')?.active() || state.connectPrompt) return;
      pending = !ready();
      notice = '';
    }
    function required() {
      if (modules.optional('hosted')?.active()) return Boolean(state.session) && !ready();
      return busy || (pending && !state.session) || state.showSetup || !ready();
    }
    function html() {
      if (state.connectPrompt) return '';
      const locked = busy || state.setupSaving || state.codexBusy || state.modelDiscovering;
      return `<section class="gpi-provider-shell gpi-home-provider" data-gpi-home-provider aria-labelledby="gpi-first-run-title">
        <header class="gpi-connect-head"><div><h2 id="gpi-first-run-title" tabindex="-1">${t('model')}</h2><p>${t('modelHint')}</p></div></header>
        ${connectionBody()}
        ${notice ? `<p class="gpi-error inline" role="alert">${t(notice)}</p>` : ''}
        ${configured() ? `<div class="gpi-setup-actions">${button('model', state.setupSaving ? 'verifying' : 'verify', locked, 'primary')}</div>` : ''}
      </section>`;
    }
    async function complete() {
      if (!required() || !configured() || busy || state.setupSaving || state.codexBusy || state.modelDiscovering) return false;
      pending = busy = true; notice = '';
      try {
        if (!await verify(true)) return false;
        render();
        const saved = await api().saveSettings({ first_run_completed: true });
        if (saved?.first_run_completed !== true) throw new Error('first_run_completion_not_saved');
        window.applySettingsState?.(saved, { syncStorage: true });
        if (!ready()) return false;
        await resumeSession?.();
        if (!ready()) return false;
        pending = false;
        state.showSetup = false;
        return true;
      } catch (_) { notice = 'saveError'; return false; }
      finally { busy = false; render(); }
    }
    function bind(host) {
      host.addEventListener('click', event => {
        if (event.target.closest('[data-gpi-home-provider] [data-first-run="model"]')) void complete();
      });
    }
    return { open, required, html, complete, bind };
  }

  modules.declare('firstRun', { create, providerState, bindData, dataHtml, bindDemoData, demoDataHtml });
})();
