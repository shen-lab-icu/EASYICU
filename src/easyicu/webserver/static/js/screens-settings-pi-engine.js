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
      <form class="card pad set-pi-engine settings-storage" data-set-codex-path>
        <label for="set-codex-path">${tr('Codex program path', 'Codex 程序路径')}</label>
        <input id="set-codex-path" name="path" type="text" autocomplete="off" spellcheck="false" disabled>
        <p class="set-pi-engine-note">${tr('Source in effect', '当前使用的来源')} · <output name="source">${tr('Reading…', '正在读取…')}</output></p>
        <output name="result" class="set-pi-engine-note"></output>
        <div class="settings-ext-form-actions">
          <button type="button" name="clear" class="btn sm" disabled>${tr('Clear', '清除')}</button>
          <button type="submit" name="test" class="btn sm" disabled>${tr('Test', '测试')}</button>
          <button type="button" name="save" class="btn sm primary" disabled>${tr('Save', '保存')}</button>
        </div>
      </form>
`;
  }
  function paint() { if (box && box.isConnected !== false) box.innerHTML = cardHtml(); }

  let rebindCodexPath;
  function bindCodexPath(form) {
    if (rebindCodexPath) return rebindCodexPath(form);
    let { path, test, save, clear, source, result } = form.elements;
    const endpoint = '/api/settings/codex-path';
    const messages = () => ({
      invalid_request: tr('Enter a valid path.', '请输入有效路径。'),
      not_found: tr('Codex was not found.', '未找到 Codex。'),
      not_executable: tr('This file is not executable.', '此文件不可执行。'),
      no_version: tr('No Codex version detected.', '未检测到 Codex 版本。'),
      timeout: tr('The version test timed out.', '版本测试超时。'),
      test_required: tr('Test this path before saving.', '请先测试此路径，再保存。'),
      path_unavailable: tr('The Codex path is unavailable.', '该 Codex 路径不可用。'),
    });
    let tested = null, saved = '';
    function update(busy = false) {
      path.disabled = busy;
      test.disabled = busy || !path.value.trim();
      save.disabled = busy || tested !== path.value;
      clear.disabled = busy || !(path.value || saved);
    }
    async function read() {
      try {
        const current = await window.EU_API.getJSON(endpoint);
        path.value = saved = typeof current.path === 'string' ? current.path : '';
        source.textContent = {
          environment: tr('Environment variable (EASYICU_CODEX_EXECUTABLE)', '环境变量（EASYICU_CODEX_EXECUTABLE）'),
          setting: tr('This setting', '此设置'), default: tr('Default', '默认'),
          unavailable: tr('Unavailable', '不可用'),
        }[current.source] || tr('Unavailable', '无法读取');
      } catch (_) { source.textContent = tr('Unavailable', '无法读取'); }
    }
    async function submit(testing, clearing = false) {
      if (path.disabled || (clearing ? clear.disabled : testing ? !path.value.trim() : tested !== path.value)) return;
      const value = path.value;
      tested = null;
      update(true);
      try {
        const reply = await window.EU_API.postJSON(endpoint + (testing ? '/validate' : ''), clearing ? { clear: true } : { path: value });
        if (reply?.code !== 'ok' || (!clearing && (typeof reply.version !== 'string' || !/^\d+\.\d+\.\d+$/.test(reply.version)))) throw new Error();
        if (clearing) path.value = saved = '';
        result.textContent = clearing ? '' : tr('Detected version', '检测到的版本') + ' · ' + reply.version;
        if (testing) tested = value; else await read();
      } catch (error) {
        const code = error?.detail?.code, labels = messages();
        result.textContent = Object.hasOwn(labels, code) ? labels[code] : labels.path_unavailable;
      } finally { update(); }
    }
    path.oninput = () => { tested = null; result.textContent = ''; update(); };
    clear.onclick = () => submit(false, true);
    form.onsubmit = event => { event.preventDefault(); return submit(true); };
    save.onclick = () => submit(false);
    rebindCodexPath = next => {
      const previous = form.elements;
      next.onsubmit = form.onsubmit;
      form = next;
      ({ path, test, save, clear, source, result } = form.elements);
      Object.assign(path, { value: previous.path.value, oninput: previous.path.oninput });
      clear.onclick = previous.clear.onclick;
      save.onclick = previous.save.onclick;
      source.textContent = previous.source.textContent;
      result.textContent = previous.result.textContent;
      update(previous.path.disabled);
    };
    void read().finally(update);
  }

  function bind(root) {
    const picker = root.querySelector('[data-set-codex-path]');
    if (picker) bindCodexPath(picker);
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
