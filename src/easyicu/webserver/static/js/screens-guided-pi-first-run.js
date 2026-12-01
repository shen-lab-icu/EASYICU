/* Guided first-run setup. Model and source authority stay with their existing owners. */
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
  const demoChoices = (attribute, disabled) => `<details ${disabled ? 'open' : ''}><summary class="btn">${t('demo')}</summary>
    ${DEMOS.map(([id, label]) => `<button type="button" class="btn" ${attribute}="${id}" ${disabled ? 'disabled' : ''}>${label}</button>`).join('')}</details>`;

  function bindDemoData(root, repaint, folder) {
    (folder ? root : root.querySelector('[data-official-demo-widget]'))?.addEventListener('click', async event => {
      const choice = event.target.closest('[data-official-demo-widget] [data-official-demo]');
      if (!choice || choice.disabled || dataBusy) return;
      dataBusy = true;
      const show = label => {
        dataNotice = label;
        const status = root.querySelector('[data-official-demo-widget] [role="status"]');
        if (status) status.textContent = label ? t(label) : '';
      };
      const buttons = choice.closest('[data-official-demo-widget]').querySelectorAll('[data-official-demo]');
      buttons.forEach(button => { button.disabled = true; });
      show('working');
      try {
        const api = window.EU_API;
        if (!await prepareDemo(api, choice.dataset.officialDemo, show, folder?.())) { show(''); return; }
        await api.hydrateWorkspaceRegistry();
        show('dataReady');
      } catch (_) { show('dataError'); }
      finally { dataBusy = false; repaint(); }
    });
  }

  const settingsUi = () => window.SCREENS.settings;
  const providerState = (state, config) =>
    !state.apiDraft && !config.credential_present && window.EU_SETTINGS?.inference_location === 'local'
      ? { ...state, apiDraft: { preset: 'ollama' } } : state;
  const fields = [[], ['project_dir'], ['data_dir'], ['language', 'export_dir', 'inference_location', 'discover_legacy_exports']];
  const button = (action, label, disabled = false, style = '') =>
    `<button type="button" class="btn ${style}" data-first-run="${action}" ${disabled ? 'disabled' : ''}>${t(label)}</button>`;
  const demoDataHtml = () => `<div data-official-demo-widget>${demoChoices('data-official-demo', dataBusy)}<p role="status">${dataNotice ? esc(t(dataNotice)) : ''}</p></div>`;
  const dataHtml = (sourcePath = '') => `<div data-setup-data class="gpi-first-run-content">
    <label class="gpi-model-field">${t('sourceFolder')}<input class="input mono" data-setup-source aria-label="${t('sourceFolder')}" value="${esc(sourcePath)}" autocomplete="off"></label>
    <button type="button" class="btn sm" data-setup-browse="source">${window.t('Browse folders', '浏览文件夹')}</button>
    ${button('detect', 'detect')}<div data-setup-candidates aria-live="polite"></div>
    ${button('folder', 'validate')}<p data-setup-data-status role="status"></p>
    <button type="button" class="btn" data-first-run="extract" hidden>${t('extract')}</button>${demoDataHtml()}</div>`;

  function bindData(root, repaint) {
    const input = () => root.querySelector('[data-setup-source]');
    bindDemoData(root, repaint, () => root.querySelector('[data-setup-key="data_dir"]')?.value.trim());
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
      } catch (_) {
        status.setAttribute('role', 'alert');
        status.textContent = t('dataError');
      } finally { dataBusy = trigger.disabled = false; }
    });
  }

  function create({ state, api, render, configured, ready, verify, connectionBody, projectId, isStaticPreview, ask }) {
    let step = 0, busy = false, notice = '', draft = {}, sourcePath = '';
    const values = () => ({ ...window.EU_SETTINGS, ...draft });
    async function open(host) {
      if (isStaticPreview() || modules.optional('hosted')?.active() || state.connectPrompt) return;
      const settings = window.EU_SETTINGS || await api().hydrateSettings().catch(() => null);
      if (state.host === host && settings?.first_run_completed === false && !step) step = 1;
    }
    function summary() {
      const settings = values();
      const model = state.researchProvider === 'codex' ? state.researchModel : state.runtime?.configuration?.model;
      return `<div>${[t('modelSection'), t('project_dir'), t('data_dir'), t('language'), t('export_dir'), t('inference')].map((label, i) =>
        `<p><strong>${label}</strong> · ${esc([ready() ? model : t('disconnected'), settings.project_dir, settings.data_dir,
          settings.language === 'zh' ? '中文' : 'English', settings.export_dir || t('skip'), t(settings.inference_location === 'local' ? 'local' : 'online')][i] || '')}</p>`).join('')}
        ${settings.discover_legacy_exports ? t('discover') : ''}</div>`;
    }
    function html() {
      if (!step || state.connectPrompt) return '';
      const locked = busy || state.setupSaving || state.codexBusy || state.modelDiscovering;
      const body = step === 1 ? connectionBody() : step === 5 ? summary()
        : fields[step - 1].map(key => settingsUi().setupField(key, values())).join('') + (step === 3 ? dataHtml(sourcePath) : '');
      return `<div class="gpi-connect-backdrop" data-gpi-connection-page><section class="gpi-provider-shell gpi-connect-dialog" data-gpi-connect-dialog data-first-run-step="${step}" role="dialog" aria-modal="true" aria-labelledby="gpi-first-run-title" tabindex="-1">
        <header class="gpi-connect-head"><div><h2 id="gpi-first-run-title">${step} / 5 · ${t(['model', 'workspace', 'data', 'defaults', 'review'][step - 1])}</h2>
          ${step === 1 ? `<p>${t('modelHint')}</p>` : ''}</div><button class="gpi-connection-language" type="button" data-lang-toggle aria-label="${window.t('Switch language', '切换语言')}">${window.EU_LANG === 'zh' ? 'EN' : '中'}</button></header>
        ${step === 1 ? body : `<div class="gpi-provider-section gpi-first-run-content" style="overflow-wrap:anywhere">${body}${notice ? `<p role="alert">${t(notice)}</p>` : ''}</div>`}
        ${state.firstQuestionDraft ? `<label class="gpi-model-field">${t('draft')}<textarea data-first-run-question rows="2" maxlength="12000">${esc(state.firstQuestionDraft)}</textarea></label>` : ''}
        <div class="gpi-setup-actions">
          ${step > 1 ? button('back', 'back', locked) : ''}
          ${step < 5 ? button(step === 1 ? 'skip-model' : 'skip', 'skip', locked) : ''}
          ${step === 1 ? (configured() ? button('model', state.setupSaving ? 'verifying' : 'verify', locked, 'primary') : '')
            : button('next', step === 5 ? 'save' : 'next', locked, 'primary')}
        </div>
        ${modules.require('starters').homeGallery(window.t)}
      </section></div>`;
    }
    async function act(action, dialog) {
      if (!step || busy || dataBusy || state.setupSaving || state.codexBusy || state.modelDiscovering || !dialog) return;
      notice = '';
      if (action === 'back') step--;
      else if (action.startsWith('skip')) {
        for (const key of fields[step - 1]) delete draft[key];
        step++;
      } else if (action === 'model') {
        if (!await verify(true)) return;
        step++;
      } else if (step < 5) {
        for (const input of dialog.querySelectorAll('[data-setup-key]')) draft[input.dataset.setupKey] = settingsUi().setupValue(input);
        step++;
      } else {
        busy = true; render();
        try {
          if (draft.data_dir === window.EU_SETTINGS?.data_dir) delete draft.data_dir;
          const saved = await api().saveSettings({ ...draft, ...(draft.data_dir ? { data_dir_confirmed: true } : {}), first_run_completed: true });
          if (saved?.first_run_completed !== true) throw new Error('first_run_completion_not_saved');
          window.applySettingsState?.(saved, { syncStorage: true });
          step = 0; draft = {}; sourcePath = '';
          void api().hydrateWorkspaceRegistry().then(() => render()).catch(() => {});
        } catch (_) { notice = 'saveError'; }
        finally { busy = false; }
      }
      render();
    }
    function bind(host) {
      settingsUi().bindSetupFolders(host);
      bindData(host, render);
      host.addEventListener('click', event => {
        const trigger = event.target.closest('[data-first-run]');
        if (trigger && !trigger.closest('[data-setup-data]')) {
          void act(trigger.dataset.firstRun, trigger.closest('[data-first-run-step]'));
          return;
        }
        const card = event.target.closest('[data-gpi-starter-example]');
        if (busy || !card || (projectId() && !card.closest('[data-first-run-step]'))) return;
        state.firstQuestionDraft = card.dataset.gpiStarterCompose;
        const input = host.querySelector('[data-gpi-first-question]');
        if (input) input.value = state.firstQuestionDraft;
        if (!ready() && !step) { ask(); return; }
        if (!ready()) step = 1;
        render();
        host.querySelector('[data-gpi-connect-dialog], [data-gpi-first-question]')?.focus();
      });
      host.addEventListener('input', event => {
        if (event.target.matches('[data-gpi-first-question], [data-first-run-question]')) state.firstQuestionDraft = event.target.value;
        if (event.target.matches('[data-setup-source]')) sourcePath = event.target.value;
        if (event.target.dataset.setupKey) draft[event.target.dataset.setupKey] = settingsUi().setupValue(event.target);
      });
    }
    return { open, html, bind };
  }

  modules.declare('firstRun', { create, providerState, bindData, dataHtml, bindDemoData, demoDataHtml });
})();
