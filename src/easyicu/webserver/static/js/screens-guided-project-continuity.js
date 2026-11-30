/* Owner: Guided project continuity widget. */
/* Guided project continuity owner.
   Persists only one opaque local project id so a browser refresh can reopen
   the user's current project through the normal server-owned project list. */
(function () {
  'use strict';

  const STORAGE_KEY = 'easyicu_guided_active_project:v1';
  const PROJECT_ID = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,159}$/;

  function clean(value) {
    const id = typeof value === 'string' ? value.trim() : '';
    return PROJECT_ID.test(id) ? id : '';
  }

  function remember(projectId) {
    const id = clean(projectId);
    if (!id) return false;
    try {
      localStorage.setItem(STORAGE_KEY, id);
      return true;
    } catch (error) {
      return false;
    }
  }

  function remembered() {
    try {
      const stored = localStorage.getItem(STORAGE_KEY);
      const id = clean(stored);
      if (stored != null && !id) localStorage.removeItem(STORAGE_KEY);
      return id;
    } catch (error) {
      return '';
    }
  }

  function forget(projectId) {
    const expected = clean(projectId);
    try {
      const current = remembered();
      if (!expected || current === expected) localStorage.removeItem(STORAGE_KEY);
    } catch (error) {}
  }

  function directory(value) {
    const path = typeof value === 'string' ? value.trim() : '';
    const windows = /^(?:[A-Za-z]:[\\/]|\\\\)/.test(path);
    const normalized = windows ? path.replace(/\\/g, '/') : path;
    if ((!windows && !path.startsWith('/')) || /(?:^|\/)\.\.?(?:\/|$)|[\u0000-\u001f]/.test(normalized)) return '';
    return normalized.replace(/\/+$/, '') || '/';
  }

  // Validate the browser pointer using the same draft response the rail uses.
  const api = window.EU_API;
  if (api?.loadGuidedDrafts) {
    const load = api.loadGuidedDrafts;
    api.loadGuidedDrafts = async function (options) {
      const data = await load(options);
      if (!remembered() || !Array.isArray(data?.drafts)) return data;
      const hosted = window.EU_CAPABILITIES?.deployment?.hosted === true;
      if (!hosted && !window.EU_SETTINGS) await api.hydrateSettings?.().catch(() => null);
      const id = remembered();
      if (!id) return data;
      const settings = window.EU_SETTINGS;
      const workspace = directory(hosted ? data.default_parent_dir : settings?.first_run_completed === true && settings.project_dir);
      const project = directory(data.drafts.find(row => row?.id === id)?.project_dir);
      if (!workspace || project === workspace || !project.startsWith(`${workspace.replace(/\/$/, '')}/`)) forget(id);
      return data;
    };
  }
  if (api?.openGuidedProject) {
    const open = api.openGuidedProject;
    api.openGuidedProject = async function (options) {
      const result = await open(options);
      const id = clean(options?.draft_id);
      if (id && result?.blocked && ['guided_project_folder_not_found', 'invalid_guided_project_dir'].includes(result.error)) forget(id);
      return result;
    };
  }

  window.EU_GUIDED_PROJECT_CONTINUITY = { remember, remembered, forget };
})();
