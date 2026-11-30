/* Guided first-run setup. Model and source authority stay with their existing owners. */
(function () {
  'use strict';
  const modules = window.EasyICU.guidedPi;
  const { esc } = window.EU_HTML;
  const t = window.EU_FIRST_RUN_TEXT;

  function create({ state, api, render, configured, ready, verify, connectionBody, projectId, isStaticPreview, ask }) {
    let step = 0, skipped = false, busy = false, valid = false, notice = '', path = '', raw = '', waitingForExport = false;
    const registered = registry => (registry?.sources || []).some(source => source?.ok === true);
    const button = (action, label, disabled = false, style = '') =>
      `<button type="button" class="btn ${style}" data-first-run="${esc(action)}" ${disabled ? 'disabled' : ''}>${esc(label)}</button>`;

    async function open(host) {
      if (isStaticPreview() || modules.optional('hosted')?.active()) return;
      const registry = await api().hydrateWorkspaceRegistry().catch(() => null);
      if (state.host !== host || busy || window.EU_SETTINGS?.first_run_completed === true) return;
      skipped = false;
      valid = registered(registry);
      step = ready() ? (valid ? 0 : 2) : 1;
      notice = ''; raw = '';
      if (!step && waitingForExport) {
        step = 2;
        waitingForExport = false;
        void act('done-data');
      }
    }

    async function complete() {
      if (ready() && (await api().saveSetting('first_run_completed', true))?.first_run_completed !== true) {
        throw new Error('first_run_completion_not_saved');
      }
      notice = 'dataReady'; step = 3;
    }

    async function dataAction(action) {
      if (action === 'done-data') {
        if (!valid) throw new Error('first_run_source_not_registered');
        return complete();
      }
      if (action === 'folder') {
        if (!path.trim()) throw new Error('first_run_blank_folder');
        const found = await api().scanPath(path.trim());
        if (!found?.ok || typeof found.path !== 'string' || !found.path.trim()
          || !['miiv', 'mimic_demo', 'eicu', 'eicu_demo'].includes(found.db_key)) {
          throw new Error('first_run_invalid_folder');
        }
        if (found.source !== 'module') {
          raw = found.path; notice = 'raw'; return;
        }
        await api().registerWorkspaceSource(found.path);
      } else {
        const sources = (await api().loadOfficialDemoSources())?.sources;
        const demo = sources?.find(source => source.id === action);
        if (!demo) throw new Error('first_run_demo_unavailable');
        if (demo.status?.data_dir_confirmed === false && !demo.status?.archive_ready && !demo.status?.raw_ready && !demo.status?.export_ready) {
          if (!demo.status.destination || !window.confirm(t('destination') + '\n' + demo.status.destination)) return;
          await api().saveSettings({ data_dir: window.EU_SETTINGS?.data_dir, data_dir_confirmed: true });
        }
        const job = await api().startOfficialDemoSourcePrepare(demo.id);
        if (!job?.job_id) throw new Error('first_run_no_demo_job');
        let snapshot;
        do {
          await new Promise(resolve => window.setTimeout(resolve, 1200));
          snapshot = await api().loadJobSnapshot(job.job_id);
          const phase = snapshot?.events?.at(-1)?.phase;
          if (snapshot?.status === 'running' && phase) {
            const progress = ['download', 'register'].includes(phase) ? phase : 'prepare';
            if (notice !== progress) { notice = progress; render(); }
          }
        } while (snapshot?.status === 'running');
        if (snapshot?.status !== 'done' || snapshot.result?.registered_source?.ok !== true) {
          throw new Error('first_run_demo_failed');
        }
      }
      valid = registered(await api().hydrateWorkspaceRegistry());
      if (!valid) throw new Error('first_run_source_not_registered');
      await complete();
    }

    function html() {
      if (!step || skipped || state.connectPrompt) return '';
      const body = step === 1 ? connectionBody() : `<div class="gpi-provider-section gpi-first-run-content">
        ${step === 2 ? `<strong>${t('demo')}</strong>
          <div>${button('mimic_iv_demo_v2_2', 'MIMIC-IV Demo', busy)} ${button('eicu_demo_v2_0_1', 'eICU Demo', busy)}</div>
          <label class="gpi-model-field">${t('folder')}<input data-first-run-path value="${esc(path)}" ${busy ? 'disabled' : ''}></label>
          ${button('folder', t('validate'), busy)} ${raw ? button('extract', t('extract'), busy) : ''}
          ${valid ? button('done-data', t('verify'), busy, 'primary') : ''}`
        : ''}
        ${notice || busy ? `<p role="${notice === 'dataError' ? 'alert' : 'status'}">${t(notice || 'working')}</p>` : ''}
        </div>`;
      return `<div class="gpi-connect-backdrop" data-gpi-connection-page><section class="gpi-provider-shell gpi-connect-dialog" data-gpi-connect-dialog data-first-run-step="${step}" role="dialog" aria-modal="true" aria-labelledby="gpi-first-run-title" tabindex="-1">
        <header class="gpi-connect-head"><div><h2 id="gpi-first-run-title">${step} / 3 · ${t(['model', 'data', 'examples'][step - 1])}</h2>
          ${step === 2 ? '' : `<p>${t(step === 1 ? 'modelHint' : 'exampleHint')}</p>`}</div></header>
        ${body}
        ${state.firstQuestionDraft ? `<label class="gpi-model-field">${t('draft')}<textarea data-first-run-question rows="2" maxlength="12000">${esc(state.firstQuestionDraft)}</textarea></label>` : ''}
        <div class="gpi-setup-actions">
        ${step === 1 && configured() ? button('model', t(state.setupSaving ? 'verifying' : 'verify'), state.setupSaving || state.codexBusy, 'primary') : ''}
        ${step === 1 ? button('skip-model', t('skipModel'), state.setupSaving || state.codexBusy) : ''}
        ${button('skip', t(step === 3 ? 'finish' : 'skip'), busy || state.setupSaving || state.codexBusy)}</div>
        ${modules.require('starters').homeGallery(window.t)}
      </section></div>`;
    }

    async function act(action) {
      if (!step || busy || skipped || state.setupSaving || state.codexBusy) return;
      if (action === 'skip') { skipped = true; render(); return; }
      if (step === 3) return;
      if (step === 1) {
        if (action === 'skip-model') { step = 2; render(); return; }
        if (action !== 'model' || !await verify(true)) return;
        step = 2;
        if (!valid) { render(); return; }
        action = 'done-data';
      }
      if (action === 'extract') {
        if (raw && window.EU_EXTRACTION_NATIVE_OWNER?.beginSourceBinding(raw)) {
          waitingForExport = true;
          window.location.hash = '#extraction';
        }
        return;
      }
      busy = true; notice = ''; raw = ''; render();
      try { await dataAction(action); }
      catch (_) { notice = 'dataError'; }
      finally { busy = false; render(); }
    }

    function handleClick(event) {
      const trigger = event.target.closest('[data-first-run]');
      if (!trigger) return false;
      path = trigger.closest('[data-first-run-step]')?.querySelector('[data-first-run-path]')?.value ?? path;
      void act(trigger.dataset.firstRun);
      return true;
    }

    function bind(host) {
      host.addEventListener('click', event => {
        if (handleClick(event)) return;
        const card = event.target.closest('[data-gpi-starter-example]');
        if (!card || (projectId() && !card.closest('[data-first-run-step]'))) return;
        state.firstQuestionDraft = card.dataset.gpiStarterCompose;
        const input = host.querySelector('[data-gpi-first-question]');
        if (input) input.value = state.firstQuestionDraft;
        if (!ready() && (skipped || !step)) { ask(); return; }
        if (!ready()) step = 1;
        render();
        host.querySelector('[data-gpi-connect-dialog], [data-gpi-first-question]')?.focus();
      });
      host.addEventListener('input', event => {
        if (event.target.matches('[data-gpi-first-question], [data-first-run-question]')) state.firstQuestionDraft = event.target.value;
      });
    }

    return { open, html, bind };
  }

  modules.declare('firstRun', { create });
})();
