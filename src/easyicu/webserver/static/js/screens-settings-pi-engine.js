/* Owner: Settings route card for the research engine of the current Copilot
   project: engine `pi` | `legacy`, the pi tool groups and skills, and raw
   tables mode. The host's engine-config endpoint owns the value; a saved
   change takes effect for the project's next run. Transport and the tool
   group list come from the Copilot engine owner (screens-guided-pi-engine.js). */
(function () {
  'use strict';
  const { esc } = window.EU_HTML;

  function tr(en, zh) { return window.EU_LANG === 'zh' ? zh : en; }
  function owner() { return window.EasyICU && window.EasyICU.guidedPi ? window.EasyICU.guidedPi.optional('piEngine') : null; }

  const state = { project: '', saved: null, draft: null, skills: [], loading: false, saving: false, error: '', notice: '' };
  let box = null;
  const list = value => Array.isArray(value) ? value.map(String) : [];

  async function load() {
    const engine = owner();
    const project = engine ? engine.currentProject() : '';
    if (!engine || !project || state.loading) { state.project = project; paint(); return; }
    state.loading = true; state.project = project; state.error = '';
    try {
      const payload = await engine.transport.loadConfig(project);
      state.saved = engine.onlyConfig(payload);
      state.draft = { ...state.saved };
      // The skill names the host offers; disabled ones stay listed so they can be re-enabled.
      state.skills = [...new Set(list(payload && payload.available_skills).concat(list(state.saved.disabled_skills)))].sort();
    } catch (_) {
      state.error = tr('The engine setting could not be read.', '未能读取引擎设置。');
    } finally { state.loading = false; paint(); }
  }

  function toggle(kind, name, enabled) {
    if (!state.draft) return;
    state.notice = '';
    if (kind === 'engine') { state.draft = { ...state.draft, engine: name === 'pi' ? 'pi' : 'legacy' }; return; }
    if (kind === 'raw_tables_mode') { state.draft = { ...state.draft, raw_tables_mode: Boolean(enabled) }; return; }
    const key = kind === 'group' ? 'disabled_tool_groups' : kind === 'skill' ? 'disabled_skills' : '';
    if (!key) return;
    const current = new Set(list(state.draft[key]));
    if (enabled) current.delete(name); else current.add(name);
    state.draft = { ...state.draft, [key]: [...current].sort() };
  }

  async function save() {
    const engine = owner();
    if (!engine || !state.draft || state.saving) return;
    state.saving = true; state.error = ''; state.notice = ''; paint();
    try {
      const payload = await engine.transport.saveConfig(state.project, state.draft);
      if (!payload || payload.ok === false) throw new Error('engine_config_not_saved');
      state.saved = engine.onlyConfig(payload.config || state.draft);
      state.draft = { ...state.saved };
      engine.setConfig(state.project, state.saved);
      state.notice = tr('Saved. It applies from the next run.', '已保存，下一次运行起生效。');
    } catch (_) {
      state.error = tr('The engine setting could not be saved.', '未能保存引擎设置。');
    } finally { state.saving = false; paint(); }
  }

  function checkbox(kind, name, enabled, label) {
    return `<label class="set-pi-engine-check"><input type="checkbox" data-set-pi-engine-toggle="${esc(kind)}" value="${esc(name)}" ${enabled ? 'checked' : ''}><span>${esc(label || name)}</span></label>`;
  }
  function cardHtml() {
    if (!state.project) return `<p class="set-pi-engine-note">${tr('Open a project in the Copilot first; the engine is set per project.', '请先在 Copilot 中打开一个项目；引擎按项目设置。')}</p>`;
    if (!state.draft) return `<p class="set-pi-engine-note" role="${state.error ? 'alert' : 'status'}">${esc(state.error || tr('Reading the engine setting…', '正在读取引擎设置…'))}</p>`;
    const draft = state.draft;
    const engine = owner();
    const groups = new Set(list(draft.disabled_tool_groups));
    const skills = new Set(list(draft.disabled_skills));
    const changed = JSON.stringify(draft) !== JSON.stringify(state.saved);
    return `
      <fieldset class="set-pi-engine-engine"><legend>${tr('Research engine', '研究引擎')}</legend>
        ${['pi', 'legacy'].map(name => `<label><input type="radio" name="set-pi-engine" data-set-pi-engine-toggle="engine" value="${name}" ${draft.engine === name ? 'checked' : ''}>${name}</label>`).join('')}
      </fieldset>
      <fieldset ${draft.engine === 'pi' ? '' : 'disabled'}><legend>${tr('Tool groups', '工具组')}</legend>
        <div class="set-pi-engine-grid">${(engine ? engine.TOOL_GROUPS : []).map(name => checkbox('group', name, !groups.has(name))).join('')}</div>
      </fieldset>
      <fieldset ${draft.engine === 'pi' ? '' : 'disabled'}><legend>${tr('Skills', '技能')}</legend>
        ${state.skills.length ? `<div class="set-pi-engine-grid">${state.skills.map(name => checkbox('skill', name, !skills.has(name))).join('')}</div>` : `<p class="set-pi-engine-note">${tr('The host lists no skills.', '主机未列出技能。')}</p>`}
        ${checkbox('raw_tables_mode', 'raw_tables_mode', Boolean(draft.raw_tables_mode), tr('Raw tables mode (concept tools off; source tables read-only in the sandbox)', '原始表模式（概念工具关闭；沙箱只读访问原始表）'))}
      </fieldset>
      <div class="set-personal-foot">
        ${state.error ? `<span class="set-personal-error" role="alert">${esc(state.error)}</span>` : state.notice ? `<span role="status">${esc(state.notice)}</span>` : ''}
        <button type="button" class="btn sm primary" data-set-pi-engine-save ${changed && !state.saving ? '' : 'disabled'}>${tr('Save', '保存')}</button>
      </div>`;
  }
  function section() {
    return `
      <div class="sec-stack" id="set-pi-engine"><div class="lbl">${tr('Research engine', '研究引擎')}</div><h2>${tr('Engine and tools for the current project', '当前项目的引擎与工具')}</h2></div>
      <div class="card pad set-pi-engine" data-set-pi-engine>${cardHtml()}</div>
`;
  }
  function paint() { if (box && box.isConnected !== false) box.innerHTML = cardHtml(); }

  function bind(root) {
    box = root.querySelector('[data-set-pi-engine]');
    if (!box) return;
    void load();
    box.addEventListener('change', event => {
      const input = event.target.closest('[data-set-pi-engine-toggle]');
      if (!input) return;
      toggle(input.dataset.setPiEngineToggle, input.value, input.checked);
      paint();
    });
    box.addEventListener('click', event => { if (event.target.closest('[data-set-pi-engine-save]')) void save(); });
  }

  window.EU_SETTINGS_PI_ENGINE = { section, bind, load, toggle, save, cardHtml, state };
})();
