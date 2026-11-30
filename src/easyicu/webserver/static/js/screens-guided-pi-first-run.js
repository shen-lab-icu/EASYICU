/* Guided first-run setup. Model and source authority stay with their existing owners. */
(function () {
  'use strict';
  const modules = window.EasyICU.guidedPi;
  const { esc } = window.EU_HTML;
  const t = window.EU_FIRST_RUN_TEXT;

  function create({ state, api, render, configured, ready, verify, connectionBody, projectId, createSession, isStaticPreview }) {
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

    async function fillQuestion(text) {
      if (!projectId()) state.firstQuestionDraft = text;
      else {
        if (!state.session) await createSession();
        state.draft = text;
      }
      render();
      state.host?.querySelector('[data-gpi-first-question], [data-gpi-input]')?.focus();
    }

    async function complete() {
      if ((await api().saveSetting('first_run_completed', true))?.first_run_completed !== true) {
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
      if (!step || skipped || state.connectPrompt || state.showSetup) return '';
      const examples = modules.require('starters').exampleQuestions(window.t);
      const body = step === 1 ? connectionBody() : `<div class="gpi-provider-section gpi-first-run-content">
        ${step === 2 ? `<strong>${t('demo')}</strong>
          <div>${button('mimic_iv_demo_v2_2', 'MIMIC-IV Demo', busy)} ${button('eicu_demo_v2_0_1', 'eICU Demo', busy)}</div>
          <label class="gpi-model-field">${t('folder')}<input data-first-run-path value="${esc(path)}" ${busy ? 'disabled' : ''}></label>
          ${button('folder', t('validate'), busy)} ${raw ? button('extract', t('extract'), busy) : ''}
          ${valid ? button('done-data', t('verify'), busy, 'primary') : ''}`
        : examples.filter(row => ['MIMIC-IV', 'eICU'].includes(row.database)).slice(0, 4)
          .map(row => button(row.id, row.database + ' · ' + row.title)).join('')}
        ${notice || busy ? `<p role="${notice === 'dataError' ? 'alert' : 'status'}">${t(notice || 'working')}</p>` : ''}
        </div>`;
      return `<div class="gpi-connect-backdrop"><section class="gpi-provider-shell gpi-connect-dialog" data-gpi-connect-dialog data-first-run-step="${step}" role="dialog" aria-modal="true" aria-labelledby="gpi-first-run-title" tabindex="-1">
        <header class="gpi-connect-head"><div><h2 id="gpi-first-run-title">${step} / 3 · ${t(['model', 'data', 'examples'][step - 1])}</h2>
          ${step === 2 ? '' : `<p>${t(step === 1 ? 'modelHint' : 'exampleHint')}</p>`}</div></header>
        ${body}<div class="gpi-setup-actions">
        ${step === 1 && configured() ? button('model', t(state.setupSaving ? 'verifying' : 'verify'), state.setupSaving || state.codexBusy, 'primary') : ''}
        ${button('skip', t(step === 3 ? 'finish' : 'skip'), state.setupSaving || state.codexBusy)}</div>
      </section></div>`;
    }

    async function act(action) {
      if (action === 'skip') { skipped = true; render(); return; }
      if (!step || busy || skipped) return;
      if (step === 3) {
        const example = modules.require('starters').exampleQuestion(action, window.t);
        if (example) { skipped = true; await fillQuestion(example.prompt); }
        return;
      }
      if (step === 1) {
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
      host.addEventListener('click', handleClick);
      host.addEventListener('input', event => {
        if (event.target.matches('[data-gpi-first-question]')) state.firstQuestionDraft = event.target.value;
      });
    }

    return { open, html, bind };
  }

  modules.declare('firstRun', { create });
})();
