/* Guided Copilot data-source binding and extraction handoff owner.

   Owner: the three actions that connect a conversation to real data --
   confirming the user's data-source choice, persisting that binding, and
   handing the resulting receipt to the Data Extraction screen. Split out of
   screens-guided-pi.js, which was hundreds of lines past its size ratchet.

   The host state these actions reach crosses the seam as an explicit
   contract: they read the bound session and the busy flag, and write only the
   session, the error banner, and the workflow-receipt list. */
(function () {
  'use strict';

  function create(host) {
    const api = host.api;
    const render = host.render;
    const projectId = host.projectId;
    const loadWorkflow = host.loadWorkflow;
    const DATA_CONSENT = host.dataConsent;
    const errorText = host.errorText;
    const rememberSession = host.rememberSession;
    const continueAfterDataSourceConfirmation = host.continueAfterDataSourceConfirmation;

    function continueConfirmedSource(options) {
      // The demo can be selected from a plain chat. Resume only a study
      // already configured with a question, before the continuation can
      // carry the opening chat into the study setup.
      if (options?.officialDemo) {
        const receipt = host.workflow?.()?.study_setup_receipt;
        const studyId = host.session()?.binding?.study_context_id;
        const question = receipt?.configuration?.question;
        if (!studyId || receipt?.study_context_id !== studyId || typeof question !== 'string' || !question.trim()) return false;
      }
      return continueAfterDataSourceConfirmation();
    }

    // A data-source click made while a turn is still running waits for that
    // turn instead of racing its session write, then runs once it ends.
    let waiting = null;
    let authorizationRequest = 0;

    function waitingAction() {
      const session = host.session();
      return waiting && session && waiting.sessionId === session.session_id
        && waiting.projectId === projectId() ? waiting : null;
    }

    function resumeWaiting() {
      if (!waiting || host.busy()) return;
      const next = waitingAction();
      waiting = null;
      if (!next || DATA_CONSENT.authorization(host.session()).status === 'confirmed') return;
      setTimeout(() => { void authorizeDataSource(next.action, next.options); }, 0);
    }

    async function authorizeDataSource(action, options) {
      if (!host.session() || !api().authorizePiCopilotDataSource) return;
      if (host.busy()) {
        waiting = { action, options, sessionId: host.session().session_id, projectId: projectId() };
        render();
        return;
      }
      const database = String(options && options.database || '').trim();
      const sourceId = String(options && options.sourceId || '').trim();
      const expectedSessionId = host.session().session_id;
      const expectedProjectId = projectId();
      const expectedStudyContextId = String(host.session().binding?.study_context_id || '');
      const request = ++authorizationRequest;
      const isCurrent = () => request === authorizationRequest
        && host.session() && host.session().session_id === expectedSessionId
        && projectId() === expectedProjectId;
      host.setError('');
      try {
        const payload = await api().authorizePiCopilotDataSource(
          expectedSessionId,
          {
            project_id: expectedProjectId, action,
            ...(database ? { database } : {}), ...(sourceId ? { source_id: sourceId } : {}),
          },
        );
        if (!isCurrent()) return;
        host.setSession(payload.session || host.session());
        rememberSession(host.session().session_id);
        // A registered export is bound on the host, which moves the study's
        // revision: the page's StudyContext copy must follow before anything
        // persists it again.
        if (action === 'begin_local_selection' || action === 'begin_full_data_selection'
          || action === 'use_registered_source') {
          const contextId = String(
            payload.resource && payload.resource.study_context_id
            || host.session() && host.session().binding && host.session().binding.study_context_id
            || ''
          );
          const store = window.EU_STUDY_CONTEXT;
          // A project may have been created after the page-level StudyContext
          // cache finished hydrating. Refresh the owner list before activating
          // the session-bound context so a brand-new project cannot look missing.
          if (store && typeof store.hydrate === 'function') await store.hydrate({ force: true });
          // Activating also moves the host's active study, so a conversation
          // left while this waited does not activate its study over the one
          // now open.
          if (!isCurrent()) return;
          const active = store && typeof store.active === 'function' ? store.active() : null;
          if (contextId && (!active || active.id !== contextId) && store && typeof store.activate === 'function') {
            await store.activate(contextId);
          } else if (action === 'use_registered_source' && contextId && active && active.id === contextId
            && typeof store.refreshActiveFromServer === 'function') {
            await store.refreshActiveFromServer();
          }
        }
        if (!isCurrent()) return;
        const preview = window.EasyICU.guidedPi.optional('preview');
        if (payload.resource && preview && preview.open) {
          preview.open(payload.resource, expectedProjectId);
        } else if (action === 'cancel_local_selection' && payload.ok === true
          && payload.session?.data_source_authorization?.status === 'pending'
          && expectedStudyContextId && preview && typeof preview.close === 'function') {
          // Only the Host can say that selection ended. The preview owner then
          // checks that this is still this study's source-binding surface.
          preview.close({ onlySourceBinding: {
            projectId: expectedProjectId, studyContextId: expectedStudyContextId,
          } });
        }
        render();
        if (payload.session && !payload.resource
          && payload.session.data_source_authorization?.status === 'confirmed') {
          await loadWorkflow();
          if (!isCurrent()) return;
          render();
          await continueConfirmedSource(options);
        }
      } catch (error) {
        if (!isCurrent()) return;
        host.setError(errorText(error));
        render();
      }
    }

    function notifyExtractionHandoff(receipt) {
      if (!receipt || typeof receipt !== 'object') return false;
      const id = String(receipt.id || ('extraction-' + Date.now()));
      const projected = {
        id,
        role: 'workflow_receipt',
        database: String(receipt.database || '').slice(0, 80),
        source_label: String(receipt.source_label || '').slice(0, 160),
        output_dir: String(receipt.output_dir || '').slice(0, 2048),
        data_file_count: Number(receipt.data_file_count || 0),
        support_file_count: Number(receipt.support_file_count || 0),
        total_rows: receipt.total_rows == null ? null : Number(receipt.total_rows),
        cohort_summary: String(receipt.cohort_summary || '').slice(0, 240),
        modules: Array.isArray(receipt.modules) ? receipt.modules.slice(0, 30).map(value => String(value).slice(0, 80)) : [],
        export_format: String(receipt.export_format || '').slice(0, 40),
        receipt_kind: receipt.receipt_kind === 'extraction_result' ? 'extraction_result' : 'extraction_setup',
        study_context_id: String(receipt.study_context_id || '').slice(0, 160),
        study_revision: Number(receipt.study_revision || 0),
      };
      host.setWorkflowReceipts(
        host.workflowReceipts().filter(row => row.id !== id).concat([projected]).slice(-3)
      );
      if (
        host.session()
        && DATA_CONSENT
        && DATA_CONSENT.selectionInProgress(host.session())
        && api().authorizePiCopilotDataSource
      ) {
        const expectedSessionId = host.session().session_id;
        const expectedProjectId = projectId();
        const isCurrent = () => host.session() && host.session().session_id === expectedSessionId
          && projectId() === expectedProjectId;
        api().authorizePiCopilotDataSource(
          expectedSessionId,
          { project_id: expectedProjectId, action: 'confirm_selected_source' },
        ).then(payload => {
          if (!isCurrent()) return;
          host.setSession(payload.session || host.session());
          rememberSession(host.session().session_id);
          loadWorkflow().then(render);
        }).catch(error => {
          if (!isCurrent()) return;
          host.setError(errorText(error));
          render();
        });
      }
      render();
      requestAnimationFrame(() => {
        const log = host.root() && host.root().querySelector('[data-gpi-log]');
        if (log) log.scrollTop = log.scrollHeight;
      });
      return true;
    }

    async function confirmDataSourceBinding(receipt, options) {
      if (
        !receipt
        || receipt.receipt_kind !== 'data_source_binding'
        || !host.session()
        || !DATA_CONSENT
        || !DATA_CONSENT.selectionInProgress(host.session())
        || !api().authorizePiCopilotDataSource
      ) return false;
      const expectedSessionId = host.session().session_id;
      const expectedProjectId = projectId();
      const isCurrent = () => host.session() && host.session().session_id === expectedSessionId
        && projectId() === expectedProjectId;
      const payload = await api().authorizePiCopilotDataSource(
        expectedSessionId,
        { project_id: expectedProjectId, action: 'confirm_selected_source' },
      );
      if (!isCurrent()) return false;
      host.setSession(payload.session || host.session());
      rememberSession(host.session().session_id);
      document.dispatchEvent(new CustomEvent('easyicu:guided-projects-refresh'));
      const preview = window.EasyICU.guidedPi.optional('preview');
      if (payload.resource && preview && preview.open) {
        preview.open(payload.resource, expectedProjectId);
      } else if (preview && preview.close) {
        preview.close();
      }
      await loadWorkflow();
      if (!isCurrent()) return true;
      render();
      if (payload.resource) return true;
      if (await continueConfirmedSource(options)) return true;
      requestAnimationFrame(() => {
        const composer = host.root() && host.root().querySelector('[data-gpi-input]');
        if (composer) composer.focus();
      });
      return true;
    }

    /* The opening question the researcher typed in this conversation goes
       into the study setup when the source confirmation finds the setup
       without one (a first-turn save that did not land), so the conversation
       continues instead of asking them to send it again. Only their own
       typed first message counts (host.researchQuestion), never a starter
       card's or a model option's text; the text is saved as written and
       nothing is inferred from it.
       It belongs to the conversation and study context it started in. The
       researcher can open another one while it waits, so after every wait
       it checks that both are still current, and it writes only while the
       store's active context is that study: update and persist then run
       with no wait between them. Otherwise it stops without writing. */
    async function carryQuestionIntoSetup() {
      const workflow = typeof host.workflow === 'function' ? host.workflow() : null;
      const missing = Array.isArray(workflow && workflow.missing_setup_fields) ? workflow.missing_setup_fields : [];
      if (!missing.includes('question')) return false;
      const question = typeof host.researchQuestion === 'function' ? String(host.researchQuestion() || '').trim() : '';
      const store = window.EU_STUDY_CONTEXT;
      const session = host.session();
      if (!question || !session || !store || typeof store.update !== 'function' || typeof store.persist !== 'function'
        || typeof store.active !== 'function') return false;
      const expectedSessionId = session.session_id;
      const contextId = String(session.binding && session.binding.study_context_id || '');
      if (!contextId) return false;
      const current = () => {
        const now = host.session();
        return Boolean(now && now.session_id === expectedSessionId
          && String(now.binding && now.binding.study_context_id || '') === contextId);
      };
      const activeIsStudy = () => {
        const active = store.active();
        return Boolean(active && active.id === contextId);
      };
      try {
        if (typeof store.hydrate === 'function') await store.hydrate({ force: true });
        if (!current()) return false;
        if (!activeIsStudy() && typeof store.activate === 'function') {
          await store.activate(contextId);
          if (!current()) return false;
        }
        if (!activeIsStudy()) return false;
        if (typeof store.refreshActiveFromServer === 'function') {
          await store.refreshActiveFromServer();
          if (!current() || !activeIsStudy()) return false;
        }
        store.update({ question }, { persist: false, reason: 'conversation-question-carry', continueExisting: true });
        await store.persist();
        if (!current()) return false;
        if (typeof host.rebind === 'function') await host.rebind();
        await loadWorkflow();
        return true;
      } catch (error) {
        host.setError(errorText(error));
        render();
        return false;
      }
    }

    /* The researcher closed the folder panel (the preview's
       easyicu:guided-preview-closed). A selection that bound nothing ends, so
       the conversation shows the source gate a new one would. The host keeps
       a selection whose data task is still running; the card then stays and
       offers it again, so a refusal here needs no banner. */
    async function leaveAbandonedSelection(detail) {
      const resource = detail && detail.resource;
      if (!resource || resource.entry_mode !== 'source_binding' || !host.session()
        || (detail.projectId && detail.projectId !== projectId())
        || !DATA_CONSENT || !DATA_CONSENT.selectionInProgress(host.session())
        || !api().authorizePiCopilotDataSource) return false;
      const expectedSessionId = host.session().session_id;
      const expectedProjectId = projectId();
      try {
        const payload = await api().authorizePiCopilotDataSource(
          expectedSessionId,
          { project_id: expectedProjectId, action: 'cancel_local_selection' },
        );
        if (!host.session() || host.session().session_id !== expectedSessionId
          || projectId() !== expectedProjectId) return false;
        host.setSession(payload.session || host.session());
        rememberSession(host.session().session_id);
        render();
        return true;
      } catch (error) {
        return false;
      }
    }

    if (typeof document !== 'undefined' && document.addEventListener) {
      document.addEventListener('easyicu:guided-preview-closed', event => {
        if (host.root()) leaveAbandonedSelection(event.detail);
      });
    }

    return { authorizeDataSource, waitingAction, resumeWaiting, notifyExtractionHandoff, confirmDataSourceBinding, carryQuestionIntoSetup, leaveAbandonedSelection };
  }

  window.EasyICU.guidedPi.declare('dataBinding', { create });
})();
