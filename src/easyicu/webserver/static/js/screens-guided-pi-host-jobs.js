/* Owner: Guided Pi host-job follow-through (official demo preparation). */
/* When the model submits a host job that finishes outside the conversation
   turn -- today the official demo download/prepare/register pipeline -- the
   transcript only records "submitted". This owner watches that job, tells the
   researcher when the data are ready, and offers the one confirmation that
   lets the conversation continue: bind the registered export to the study
   and confirm it as this session's data source. It never sends model text
   and never grants analysis; source confirmation stays a host decision.
   When the opening question itself names one official demo ("eICU demo"),
   the data-source card offers that demo directly: one click prepares (or
   re-registers) it, then binds and confirms it -- the researcher's click is
   the source decision, so the model never has to ask which database. */
(function () {
  'use strict';

  const { esc } = window.EU_HTML;
  const NOTICE_ROLE = 'host_notice';
  const DEMO_PREP_TOOL = 'easyicu_prepare_demo_source';
  const DEMO_PREP_CODE = 'easyicu_demo_source_preparation_submitted';
  const DEMO_PREP_JOB_KIND = 'demo-source-prepare';
  const POLL_MS = 3000;
  const DEMO_WORD = '(?:demo|演示|示例)';

  function normalizedDemoTitle(demo) {
    return String(demo && demo.title || '').normalize('NFKC').trim().toLowerCase();
  }

  function demoProduct(demo) {
    return normalizedDemoTitle(demo).split(/\s+/)[0] || '';
  }

  function escapedPattern(text) {
    return text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&').replace(/\s+/g, '\\s+');
  }

  function demoTitlePattern(demo, withVersion) {
    const title = normalizedDemoTitle(demo);
    if (!title || !new RegExp(DEMO_WORD).test(title)) return null;
    const version = String(demo.version || '').normalize('NFKC').trim().toLowerCase();
    const suffix = withVersion && version ? `\\s+v?${escapedPattern(version)}` : '';
    return new RegExp(`(?:^|[^a-z0-9])${escapedPattern(title)}${suffix}(?![a-z0-9]|[._+-][a-z0-9])`);
  }

  // Short names remain useful, but cannot override an explicit full title
  // or its version. Keep the gap local to one clause and whole product names.
  function demoNamePattern(demo) {
    const name = demoProduct(demo).replace(/[^a-z0-9]+/g, '[\\s-]*');
    if (!name) return null;
    const product = `(?:^|[^a-z0-9])${name}(?=$|[^a-z0-9])`;
    const version = String(demo.version || '').normalize('NFKC').trim().toLowerCase();
    const versionOrAbsent = version
      ? `(?:\\s+v?${escapedPattern(version)}(?![a-z0-9]|[._+-][a-z0-9])|(?!\\s+v?\\d))`
      : '(?!\\s+v?\\d)';
    return new RegExp(`(?:${product}[^。.!！?？;；\\n]{0,16}${DEMO_WORD}|${DEMO_WORD}[^。.!！?？;；\\n]{0,8}${product})${versionOrAbsent}`);
  }

  function create(host) {
    const tr = host.tr;
    const api = host.api;
    const DATA_CONSENT = host.dataConsent;
    const watched = new Map();
    const autoUse = new Set();
    const catalog = { rows: null, loading: false };
    let offerPending = false;
    let directoryRequired = null;

    function sessionId() {
      return String(host.session() && host.session().session_id || '');
    }
    function noticeId(id) { return `demo-source-ready-${id || sessionId()}`; }
    function notices() {
      return host.workflowReceipts().filter(row => row && row.role === NOTICE_ROLE);
    }
    function upsertNotice(row) {
      host.setWorkflowReceipts(host.workflowReceipts().filter(item => item.id !== row.id).concat([row]));
    }
    function removeNotice(id) {
      host.setWorkflowReceipts(host.workflowReceipts().filter(item => item.id !== id));
    }
    function activeSource() {
      const source = window.EU_SOURCES && typeof window.EU_SOURCES.activeSource === 'function'
        ? window.EU_SOURCES.activeSource() : null;
      return source && source.ok !== false && source.path ? source : null;
    }
    async function reloadSources() {
      try {
        if (window.EU_SOURCES && typeof window.EU_SOURCES.reload === 'function') await window.EU_SOURCES.reload();
      } catch (_) { /* the notice falls back to the cached registry */ }
    }
    function requiresConfirmation() {
      return Boolean(host.session() && DATA_CONSENT && DATA_CONSENT.requiresConfirmation(host.session()));
    }
    function hostedServer() {
      const hosted = window.EasyICU.guidedPi.optional('hosted');
      return Boolean(hosted && hosted.active());
    }

    async function announceReady(jobId) {
      const expectedSession = sessionId();
      await reloadSources();
      if (!expectedSession || sessionId() !== expectedSession) return false;
      const source = activeSource();
      if (!source || !requiresConfirmation()) return false;
      const summary = source.summary && typeof source.summary === 'object' ? source.summary : {};
      upsertNotice({
        id: noticeId(expectedSession), role: NOTICE_ROLE, notice: 'demo_source_ready',
        session_id: expectedSession, job_id: String(jobId || ''),
        source_id: String(source.id || ''), source_label: String(source.label || ''),
        database: String(source.database || ''),
        stays: Number(summary.stays) || 0, modules: Number(summary.modules) || 0,
        pending: false, timelineAt: Date.now(),
      });
      host.render();
      return true;
    }

    function stop(jobId) {
      const timer = watched.get(jobId);
      if (timer) clearInterval(timer);
      watched.delete(jobId);
    }
    function stopAll() {
      watched.forEach(timer => clearInterval(timer));
      watched.clear();
    }

    /* Poll the job snapshot instead of holding a second EventSource: the
       conversation may already stream its own turn, and the prepare job only
       needs its terminal state. */
    function watchDemoSourceJob(jobId) {
      const id = String(jobId || '').trim();
      if (!id || watched.has(id) || typeof api().loadJobSnapshot !== 'function') return;
      const expectedSession = sessionId();
      let ticking = false;
      const tick = async () => {
        if (ticking) return;
        if (sessionId() !== expectedSession) { stop(id); return; }
        ticking = true;
        let snapshot = null;
        try {
          snapshot = await api().loadJobSnapshot(id);
        } catch (_) {
          // An unknown job (server restarted) is resolved from the session's
          // archived jobs and the registry on the next sync instead.
          stop(id); ticking = false; return;
        }
        ticking = false;
        if (sessionId() !== expectedSession) { stop(id); return; }
        const status = String(snapshot && snapshot.status || '');
        if (status === 'done') {
          stop(id);
          const announced = await announceReady(id);
          // A demo the researcher chose from the question card is used as
          // soon as it is registered; the card click was the source decision.
          const row = autoUse.delete(id) && announced ? notices().find(item => item.id === noticeId(expectedSession)) : null;
          offerPending = false;
          if (row) await useDemoSource(row);
          Promise.resolve(host.loadWorkflow()).then(() => host.render()).catch(() => null);
          return;
        }
        if (status === 'failed' || status === 'cancelled') {
          stop(id);
          autoUse.delete(id);
          offerPending = false;
          host.setError(tr('Official demo preparation did not complete: ', '官方 Demo 数据准备未完成：')
            + String(snapshot && snapshot.error || status));
          host.render();
        }
      };
      watched.set(id, setInterval(() => { void tick(); }, POLL_MS));
      void tick();
    }

    function noteToolResult(event) {
      if (!event || event.is_error || String(event.code || '') !== DEMO_PREP_CODE || !event.job_id) return false;
      watchDemoSourceJob(String(event.job_id));
      return true;
    }

    function latestTranscriptPrepJob() {
      const rows = host.messages();
      for (let index = rows.length - 1; index >= 0; index -= 1) {
        const row = rows[index];
        if (!row || row.role !== 'activity' || !Array.isArray(row.steps)) continue;
        const step = row.steps.slice().reverse().find(item => item && item.kind === 'tool'
          && String(item.toolName || '') === DEMO_PREP_TOOL && item.status !== 'error' && item.jobId);
        if (step) return String(step.jobId);
      }
      return '';
    }

    /* Re-derive the follow-through from persisted session state, so a reload
       or a server restart does not lose the "data are ready" step. */
    function sync() {
      const session = host.session();
      if (!session) { stopAll(); return; }
      const id = noticeId(sessionId());
      if (!requiresConfirmation()) {
        if (host.workflowReceipts().some(row => row.id === id)) { removeNotice(id); host.render(); }
        return;
      }
      const jobs = Array.isArray(session.archived_child_jobs) ? session.archived_child_jobs : [];
      const prep = jobs.slice().reverse().find(job => job && job.kind === DEMO_PREP_JOB_KIND);
      if (prep && prep.status === 'done') {
        if (!host.workflowReceipts().some(row => row.id === id)) void announceReady(prep.job_id);
        return;
      }
      if (prep && (prep.status === 'running' || prep.status === 'queued')) {
        watchDemoSourceJob(prep.job_id);
        return;
      }
      const transcriptJob = latestTranscriptPrepJob();
      if (transcriptJob) watchDemoSourceJob(transcriptJob);
    }

    function sourceSnapshot(source) {
      return {
        source_id: String(source.id || ''),
        path: String(source.path || ''),
        label: String(source.label || ''),
        database: String(source.database || ''),
        ...(Number.isInteger(source.summary?.stays) && source.summary.stays >= 0 ? { stays: source.summary.stays } : {}),
      };
    }

    async function useDemoSource(row) {
      const session = host.session();
      if (!row || !session || host.busy() || row.pending) return;
      const source = activeSource();
      const store = window.EU_STUDY_CONTEXT;
      if (!source || !store || typeof store.update !== 'function' || typeof store.persist !== 'function') {
        host.setError(tr('The prepared demo export is not registered any more. Choose the folder instead.', '已准备的 Demo 导出不再处于注册状态，请改为选择文件夹。'));
        host.render();
        return;
      }
      const expectedSession = sessionId();
      // The source belongs to this conversation's study. The researcher can
      // open another conversation while this waits, so every wait is
      // followed by a check, and the source is written only while the
      // store's active context is that study (update and persist run with
      // no wait between them).
      const contextId = String(session.binding && session.binding.study_context_id || '');
      if (!contextId || typeof store.active !== 'function') {
        host.setError(tr('This conversation is not linked to a study, so the demo source was not saved. Reopen the conversation and try again.', '这个对话没有关联到研究，Demo 数据源未保存。请重新打开对话后再试。'));
        host.render();
        return;
      }
      const current = () => sessionId() === expectedSession
        && String(host.session() && host.session().binding && host.session().binding.study_context_id || '') === contextId;
      const activeIsStudy = () => {
        const active = store.active();
        return Boolean(active && active.id === contextId);
      };
      const stale = () => { row.pending = false; };
      row.pending = true;
      host.setError('');
      host.render();
      try {
        if (typeof store.hydrate === 'function') await store.hydrate({ force: true });
        if (!current()) return stale();
        if (!activeIsStudy() && typeof store.activate === 'function') {
          await store.activate(contextId);
          if (!current()) return stale();
        }
        if (!activeIsStudy()) return stale();
        if (typeof store.refreshActiveFromServer === 'function') {
          await store.refreshActiveFromServer();
          if (!current() || !activeIsStudy()) return stale();
        }
        store.update({ data_source: sourceSnapshot(source) }, { persist: false, reason: 'demo-source-binding' });
        const saved = await store.persist();
        if (!current()) return stale();
        if (DATA_CONSENT.selectionInProgress(host.session())) {
          await host.confirmDataSourceBinding({
            id: 'source-binding-' + Date.now(), receipt_kind: 'data_source_binding',
            database: source.database, source_label: source.label,
            study_context_id: String(saved && saved.id || ''),
            study_revision: Number(saved && saved.revision || 0),
          }, { officialDemo: true });
        } else {
          await host.rebind();
          if (!current()) return stale();
          await host.authorizeDataSource('use_study_required_data', { officialDemo: true });
        }
        if (!current()) return stale();
        removeNotice(row.id);
        host.render();
      } catch (error) {
        row.pending = false;
        host.setError(host.errorText(error));
        host.render();
      }
    }

    async function loadCatalog() {
      const caller = api().loadOfficialDemoSources;
      if (catalog.rows || catalog.loading || typeof caller !== 'function') return;
      catalog.loading = true;
      try {
        const payload = await caller();
        catalog.rows = Array.isArray(payload && payload.sources) ? payload.sources : [];
      } catch (_) {
        catalog.rows = [];
      } finally {
        catalog.loading = false;
      }
      host.render();
    }

    /* The one official demo the opening question names, while this
       conversation still needs a data source; otherwise null. */
    function namedDemo() {
      if (!host.session() || !requiresConfirmation()) return null;
      if (!catalog.rows) { void loadCatalog(); return null; }
      const first = host.messages().find(row => row && row.role === 'user' && String(row.text || '').trim());
      const text = first ? String(first.text).normalize('NFKC').toLowerCase() : '';
      const titleHits = text ? catalog.rows.filter(demo => demoTitlePattern(demo, false)?.test(text)) : [];
      const hits = titleHits.length
        ? titleHits.filter(demo => demoTitlePattern(demo, true)?.test(text))
        : (text ? catalog.rows.filter(demo => demoNamePattern(demo)?.test(text)) : []);
      if (hits.length !== 1) return null;
      const demo = hits[0];
      // A second database makes the source choice ambiguous even if only
      // one is followed by "Demo". Let the researcher choose explicitly.
      if (catalog.rows.some(row => demoProduct(row) !== demoProduct(demo) && demoProduct(row)
        && new RegExp(`(?:^|[^a-z0-9])${demoProduct(row).replace(/[^a-z0-9]+/g, '[\\s-]*')}(?=$|[^a-z0-9])`).test(text))) return null;
      const status = demo.status && typeof demo.status === 'object' ? demo.status : {};
      const database = String(demo.database || '');
      // Legacy demos sharing a full loader key cannot identify a demo export
      // through that database's normal offer: it might recommend the full data.
      // Only the host's official-demo offer for this exact release names it.
      const offer = hostedServer() ? (database.endsWith('_demo') ? registeredOffer(database)
        : legacyDemoOffer(registeredOffer(database), String(demo.id || ''))) : null;
      return {
        id: String(demo.id || ''), label: String(demo.reader_label || [demo.title, demo.version ? `v${demo.version}` : ''].filter(Boolean).join(' ')),
        database, offer,
        stays: demo.scope?.icu_stays,
        prepared: offer ? Boolean(offer.recommended || offer.choices.length) : status.export_ready === true,
        pending: offerPending, busy: Boolean(host.busy()),
        directoryRequired: Boolean(directoryRequired && directoryRequired.session === sessionId()
          && directoryRequired.project === String(host.projectId ? host.projectId() : '')
          && directoryRequired.id === String(demo.id || '')),
        directoryDestination: directoryRequired ? directoryRequired.destination : '',
      };
    }

    /* A legacy demo's own exports from its full database's offer: the host's
       official_demo entry for this release, never that database's exports. */
    function legacyDemoOffer(full, id) {
      const demo = full && full.official_demo && full.official_demo.id === id ? full.official_demo : null;
      const own = demo && demo.registered_offer ? demo.registered_offer : null;
      if (!own) return { state: full && full.state === 'loading' ? 'loading' : 'ready', recommended: null, choices: [] };
      return { state: 'ready', recommended: own.recommended || null,
        choices: Array.isArray(own.choices) ? own.choices.slice() : [] };
    }

    /* The validated export of that database EasyICU already holds, as the
       host's path-free offer: the one it recommends, or the tied ones it
       cannot choose between. Read once per session, project and database and
       refreshed while the card stays open, so an export registered or
       retired meanwhile is not offered stale. A failed read offers none and
       the card falls back to folder selection. */
    const OFFER_REFRESH_MS = 60000;
    const registeredOffers = new Map();
    function registeredOffer(key) {
      const caller = api().loadPiCopilotRegisteredSourceOffer;
      const project = String(host.projectId ? host.projectId() : '').trim();
      if (typeof caller !== 'function' || !project) return { state: 'none', recommended: null, choices: [] };
      const cacheKey = [sessionId(), project, key].join('\u0000');
      let entry = registeredOffers.get(cacheKey);
      if (!entry) {
        entry = { state: 'loading', recommended: null, choices: [], loadedAt: 0, inflight: false };
        registeredOffers.set(cacheKey, entry);
      }
      if (!entry.inflight && Date.now() - entry.loadedAt > OFFER_REFRESH_MS) {
        entry.inflight = true;
        const before = JSON.stringify([entry.state, entry.recommended, entry.choices, entry.official_demo]);
        caller(sessionId(), project, key).then(payload => {
          entry.state = 'ready';
          entry.recommended = payload && payload.recommended ? payload.recommended : null;
          entry.choices = Array.isArray(payload && payload.choices) ? payload.choices : [];
          entry.official_demo = payload && payload.official_demo ? payload.official_demo : null;
        }, () => {
          entry.state = 'none'; entry.recommended = null; entry.choices = [];
          entry.official_demo = null;
        }).finally(() => {
          entry.inflight = false;
          entry.loadedAt = Date.now();
          if (JSON.stringify([entry.state, entry.recommended, entry.choices, entry.official_demo]) !== before) host.render();
        });
      }
      return { state: entry.state, recommended: entry.recommended, choices: entry.choices.slice(), official_demo: entry.official_demo || null };
    }

    /* The one full database the opening question names (not a demo), while
       this conversation still needs a data source; otherwise null. The card
       then offers the export EasyICU already holds, or opens source
       selection for that database, instead of asking which one. Naming it
       still binds nothing: the researcher's click is the source decision. */
    function namedDatabase() {
      if (!host.session() || !requiresConfirmation() || namedDemo()) return null;
      const first = host.messages().find(row => row && row.role === 'user' && String(row.text || '').trim());
      const text = first ? String(first.text).normalize('NFKC') : '';
      if (!text || new RegExp(DEMO_WORD, 'i').test(text)) return null;
      const next = window.EasyICU.guidedPi.optional('nextActions');
      const key = next && typeof next.databaseChoiceKey === 'function' ? next.databaseChoiceKey(text) : '';
      // A full database only; a demo is offered through its own named-demo path.
      const names = window.EU_DATABASE_NAMES;
      const label = key && !names.isDemo(key) && names.key(key) === key ? names.name(key) : '';
      if (!label) return null;
      const pending = DATA_CONSENT.authorization
        ? DATA_CONSENT.authorization(host.session()).status === 'pending' : true;
      return { key, label, offer: pending ? registeredOffer(key) : null,
        demoPending: offerPending, demoBusy: Boolean(host.busy()),
        demoDirectoryRequired: directoryRequired && directoryRequired.session === sessionId()
          && directoryRequired.project === String(host.projectId ? host.projectId() : '')
          ? directoryRequired.id : '',
        demoDirectoryDestination: directoryRequired ? directoryRequired.destination : '' };
    }

    async function useNamedDemo(sourceId) {
      if (hostedServer()) {
        host.setError(host.errorText({ code: 'unavailable_when_hosted', status: 403 }));
        host.render();
        return false;
      }
      const database = namedDatabase();
      const offer = namedDemo() || (database && database.offer && database.offer.state === 'ready' ? database.offer.official_demo : null);
      const caller = api().startOfficialDemoSourcePrepare;
      if (!offer || offer.id !== sourceId || offerPending || typeof caller !== 'function') return false;
      if (host.busy()) {
        host.setError(tr('Wait for the current response or research task to finish, then choose the demo again.', '请等待当前回复或研究任务结束后，再选择 Demo 数据。'));
        host.render();
        return false;
      }
      const expectedSession = sessionId();
      const expectedProject = String(host.projectId ? host.projectId() : '');
      const current = () => sessionId() === expectedSession
        && String(host.projectId ? host.projectId() : '') === expectedProject
        && requiresConfirmation();
      offerPending = true;
      host.setError('');
      host.render();
      try {
        const payload = await caller(sourceId);
        const jobId = String(payload && payload.job_id || '');
        if (!jobId) throw new Error(tr('The official demo preparation did not start.', '官方 Demo 数据准备未能启动。'));
        // A delayed start response from another conversation must not attach
        // its auto-use decision to the conversation currently on screen.
        if (!current()) { offerPending = false; host.render(); return false; }
        directoryRequired = null;
        autoUse.add(jobId);
        watchDemoSourceJob(jobId);
        return true;
      } catch (error) {
        offerPending = false;
        if (!current()) { host.render(); return false; }
        if (error && error.code === 'data_directory_confirmation_required') {
          // The card asks for the location in place; no detour, no error line.
          const destination = String(error.detail && error.detail.destination || '');
          directoryRequired = { session: expectedSession, project: expectedProject, id: sourceId, destination };
        } else host.setError(host.errorText(error));
        host.render();
        return false;
      }
    }

    /* The researcher confirms the shown download location from the card,
       then the same preparation starts again. */
    async function confirmDemoDirectory(sourceId) {
      const save = api().saveSettings;
      if (!directoryRequired || directoryRequired.id !== sourceId || typeof save !== 'function') return false;
      offerPending = true;
      host.render();
      try {
        await save({ data_dir_confirmed: true });
      } catch (error) {
        offerPending = false;
        host.setError(host.errorText(error));
        host.render();
        return false;
      }
      offerPending = false;
      directoryRequired = null;
      return useNamedDemo(sourceId);
    }

    async function handleAction(action, id) {
      const row = notices().find(item => item.id === id);
      if (!row) return false;
      if (action === 'use') { await useDemoSource(row); return true; }
      if (action === 'other') {
        removeNotice(row.id);
        await host.authorizeDataSource('begin_local_selection');
        return true;
      }
      if (action === 'dismiss') { removeNotice(row.id); host.render(); return true; }
      return false;
    }

    function renderNotice(row) {
      if (!row || row.role !== NOTICE_ROLE || row.session_id !== sessionId()) return '';
      const disabled = row.pending || host.busy() ? 'disabled' : '';
      const facts = [
        row.source_label,
        row.stays ? tr(`${row.stays.toLocaleString()} ICU stays`, `${row.stays.toLocaleString()} 例 ICU 住院`) : '',
        row.modules ? tr(`${row.modules} modules`, `${row.modules} 个模块`) : '',
      ].filter(Boolean).join(' · ');
      return `<article class="gpi-message assistant gpi-workflow-receipt gpi-host-notice" role="status" data-gpi-host-notice="${esc(row.id)}">
        <div class="gpi-message-body">
          <div class="gpi-workflow-receipt-head">${host.iconHtml('check', 15)}<div><strong>${esc(tr('Official demo data are prepared and registered', '官方 Demo 数据已准备并注册'))}</strong><span>${esc(tr('This is EasyICU state, not a model reply.', '这是 EasyICU 本地状态，不是模型回复。'))}</span></div></div>
          <p>${esc(facts)}</p>
          <p>${esc(tr(
            'Confirm it as this conversation’s data source and EasyICU proposes the research plan next. Confirming a source does not approve analysis.',
            '确认为本次会话的数据源后，EasyICU 会接着拟定研究计划；确认数据源不等于批准分析。',
          ))}</p>
          ${host.busy() && !row.pending ? `<p role="status">${esc(tr('Wait for the current response or research task to finish before confirming.', '请等待当前回复或研究任务结束后再确认。'))}</p>` : ''}
          <div class="gpi-host-notice-actions">
            <button class="btn primary sm" type="button" data-gpi-host-notice-action="use" ${disabled}>${esc(row.pending ? tr('Confirming…', '正在确认…') : tr('Use it for this conversation', '用于本次会话'))}</button>
            <button class="btn sm" type="button" data-gpi-host-notice-action="other" ${disabled}>${esc(tr('Choose another folder', '选择其他文件夹'))}</button>
          </div>
        </div>
      </article>`;
    }

    return Object.freeze({ confirmDemoDirectory, handleAction, namedDatabase, namedDemo, noteToolResult, renderNotice, stopAll, sync, useNamedDemo, watchDemoSourceJob });
  }

  window.EasyICU.guidedPi.declare('hostJobs', { create });
})();
