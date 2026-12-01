/* Owner: Guided Pi project binding widget. */
/* Copilot project preparation owner.
   Resolves the persisted project/study binding before the conversation owner
   loads sessions. Scientific workflow state remains server-owned. */
(function () {
  'use strict';

  const PROJECT_QUERY_KEY = 'pi_project';
  const SESSION_QUERY_KEY = 'pi_session';

  function queryValue(key, single = false) {
    try {
      const values = new URL(window.location.href).searchParams.getAll(key);
      if (single && (values.length > 1 || values[0] === '')) return null;
      return values[0] || '';
    } catch (error) {
      return '';
    }
  }

  function requestedProjectId() {
    return queryValue(PROJECT_QUERY_KEY, true);
  }

  function requestedSessionId(projectId) {
    const requestedProject = requestedProjectId();
    const currentProject = String(projectId || '').trim();
    if (!requestedProject || requestedProject !== currentProject) return '';
    return queryValue(SESSION_QUERY_KEY);
  }

  function syncLocation(projectId, sessionId) {
    if (!window.location || !window.history || !window.history.replaceState) return;
    try {
      const next = new URL(window.location.href);
      const project = String(projectId || '').trim();
      const session = String(sessionId || '').trim();
      if (project) next.searchParams.set(PROJECT_QUERY_KEY, project);
      else next.searchParams.delete(PROJECT_QUERY_KEY);
      if (project && session) next.searchParams.set(SESSION_QUERY_KEY, session);
      else next.searchParams.delete(SESSION_QUERY_KEY);
      window.history.replaceState(null, '', `${next.pathname}${next.search}${next.hash}`);
    } catch (error) {}
  }

  // Opens a project the rail lists, exactly as picking its row does (search,
  // attention). False when the rail does not list it.
  function openListedProject(projectId) {
    const id = String(projectId || '').trim();
    if (!id || typeof document === 'undefined') return false;
    const row = Array.from(document.querySelectorAll('.gd-sess[data-project-id]'))
      .find(node => node.dataset.projectId === id);
    if (!row) return false;
    row.click();
    return true;
  }

  async function prepare(options) {
    const {
      state, api, projectId, connectionReady, loadWorkflow,
      loadProjectSessions, render,
    } = options;
    const expectedProjectId = projectId();
    if (!expectedProjectId) return;
    const bindingReceipt = state.project && state.project.binding_receipt;
    try {
      const initialized = await api().initializePiCopilotProject({
        project_id: expectedProjectId,
        title: (state.project && state.project.title) || expectedProjectId,
        confirm_initialization: false,
        binding_receipt: bindingReceipt || undefined,
      });
      if (expectedProjectId !== projectId()) return;
      state.projectIssue = '';
      state.projectInitialization = initialized || { status: 'ready' };
      if (bindingReceipt && initialized && initialized.binding_receipt) {
        state.project = { ...state.project, binding_receipt: null };
      }
      const workflowReady = loadWorkflow().then(render);
      if (connectionReady()) {
        await loadProjectSessions(false);
      } else {
        await workflowReady;
      }
    } catch (error) {
      if (expectedProjectId !== projectId()) return;
      if (error && error.code === 'pi_project_initialization_required') {
        state.projectIssue = '';
        state.projectInitialization = {
          required: true,
          missingRequired: (error.details && error.details.missing_required) || [],
        };
        state.error = '';
        render();
        return;
      }
      if (error && error.code === 'pi_project_study_context_missing') {
        state.projectIssue = error.code;
        state.error = '';
        render();
        return;
      }
      if (window.EU_GUIDED_STARTUP?.isActive()) window.EU_GUIDED_STARTUP.fail('guided_startup_request_failed', error);
      throw error;
    }
  }

  window.EasyICU.guidedPi.declare('project', {
    prepare, requestedProjectId, requestedSessionId, syncLocation, openListedProject,
  });
})();
