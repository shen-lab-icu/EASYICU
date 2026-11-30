/* Owner: the saved Guided Copilot model binding and its connection catalogue. */
(function () {
  'use strict';

  const { esc } = window.EU_HTML;
  function tr(en, zh) { return window.EU_LANG === 'zh' ? zh : en; }
  function api() { return window.EU_API || {}; }
  function clean(value, limit) { return String(value || '').trim().slice(0, limit || 256); }
  // The connection decides which models exist; newer versions are listed
  // first. A name without a version keeps its place after them.
  function versionOf(model) {
    const match = /(?:^|[^0-9.])(\d+(?:\.\d+)*)/.exec(model);
    return match ? match[1].split('.').map(Number) : null;
  }
  function newestFirst(models) {
    const compare = (a, b) => {
      for (let i = 0; i < Math.max(a.length, b.length); i += 1) {
        const diff = (b[i] || 0) - (a[i] || 0);
        if (diff) return diff;
      }
      return 0;
    };
    return models.map((model, index) => ({ model, index, version: versionOf(model) }))
      .sort((a, b) => (a.version && b.version ? compare(a.version, b.version) || a.index - b.index
        : a.version ? -1 : b.version ? 1 : a.index - b.index))
      .map(row => row.model);
  }

  const state = { key: '', models: [], current: '', loading: false, switching: false, error: '', errorAction: '', request: 0 };
  let context = null;

  // Only the public, saved connection selects an owner. A printed label and
  // the legacy conversation/research pair cannot establish that identity.
  function connectionKind(connection) {
    if (!connection || !clean(connection.model)) return '';
    if (connection.provider === 'codex' && connection.authentication_mode === 'chatgpt_account'
      && connection.credential_source === 'codex_user_auth') return 'account';
    if (connection.provider === 'openai' && connection.authentication_mode === 'api_key'
      && connection.credential_source === 'pi_verified') return 'api';
    return '';
  }
  function bindingKey(session, project) {
    const binding = (session && session.model_connection) || {};
    return JSON.stringify([project, session && session.project_id, session && session.session_id,
      binding.schema_version, binding.provider, binding.authentication_mode, binding.credential_source, binding.model,
      session && session.model && session.model.id]);
  }
  function bind(options) {
    context = options;
    ++state.request;
    state.key = ''; state.models = []; state.loading = false; state.switching = false; state.error = '';
  }
  function currentKey() { return context ? bindingKey(context.session(), context.projectId()) : ''; }
  function controlKey(control) {
    const popover = control.querySelector('[data-gpi-model-popover]');
    return popover && popover.dataset ? popover.dataset.gpiModelKey : '';
  }
  function live(control, key, request) {
    return Boolean(context && !context.locked() && control.isConnected !== false
      && key === currentKey() && controlKey(control) === key && request === state.request);
  }

  function rowsHtml() {
    const missing = !state.loading && !state.error && state.current && !state.models.includes(state.current);
    const status = state.switching ? tr('Switching model…', '正在切换模型…')
      : state.loading ? tr('Reading models…', '正在读取模型…') : state.error || (missing
      ? tr(`The saved model (${state.current}) is not listed by this connection. Choose an available model or check the connection.`, `当前模型（${state.current}）未出现在此连接的列表中。请选择可用模型，或检查连接。`) : '');
    const spinner = state.loading || state.switching ? '<span class="gpi-running-spinner" aria-hidden="true"></span> ' : '';
    const message = status ? `<p class="gpi-model-note${state.error ? ' is-error' : ''}" role="status">${spinner}${esc(status)}</p>${state.error ? (state.errorAction === 'new' ? `<button type="button" data-gpi-new>${tr('New conversation', '新建对话')}</button>` : `<button type="button" data-gpi-refresh-status>${tr('Refresh conversation', '刷新对话')}</button>`) : ''}` : '';
    if (!state.models.length) return message || `<p class="gpi-model-note">${esc(tr('No models available.', '暂无可用模型。'))}</p>`;
    return message + state.models.map(model => `<button type="button" data-gpi-pick-model="${esc(model)}" role="menuitemradio" aria-checked="${model === state.current}" ${state.switching ? 'disabled' : ''}><span>${esc(model)}</span><span aria-hidden="true">${model === state.current ? '✓' : ''}</span></button>`).join('');
  }
  function paint(control) {
    const popover = control.querySelector('[data-gpi-model-popover]');
    if (!popover) return;
    popover.querySelectorAll('.gpi-model-rows').forEach(node => node.remove());
    const list = document.createElement('div');
    list.className = 'gpi-model-rows'; list.role = 'menu'; list.innerHTML = rowsHtml();
    list.ariaBusy = String(state.loading || state.switching);
    const settings = popover.querySelector('.gpi-model-settings');
    if (settings) popover.insertBefore(list, settings); else popover.appendChild(list);
  }

  async function load(control) {
    if (state.switching) return;
    const key = currentKey();
    if (!context || controlKey(control) !== key || control.isConnected === false) return;
    const session = context.session();
    const project = context.projectId();
    const kind = connectionKind(session && session.model_connection);
    const request = ++state.request;
    state.key = key; state.models = []; state.current = clean(session && session.model_connection && session.model_connection.model);
    state.loading = false; state.error = ''; state.errorAction = '';
    if (context.locked()) {
      state.error = tr('Wait for the current task or refresh this conversation before viewing models.', '请等待当前任务结束，或刷新对话后查看模型。');
      paint(control); return;
    }
    if (session && session.model_connection && session.model && session.model.id
      && session.model.id !== session.model_connection.model) {
      state.error = tr('This older conversation pinned different conversation and analysis models, so its model cannot change here. A new conversation uses the current connection.', '这条旧对话的对话模型和分析模型不一致，不能在这里切换。新建对话会使用当前连接的模型。');
      state.errorAction = 'new';
      paint(control); return;
    }
    if (!kind || !session.session_id || !project || session.project_id !== project) { paint(control); return; }
    state.loading = true; paint(control);
    try {
      if (kind === 'api') {
        const read = api().loadPiCopilotSession;
        if (typeof read !== 'function') throw new Error(tr('The saved model connection is unavailable.', '无法读取已保存的模型连接。'));
        const acknowledged = await read(session.session_id, project);
        if (!live(control, key, request)) return;
        if (!acknowledged || bindingKey(acknowledged.session, project) !== key) {
          throw Object.assign(new Error(), { code: 'pi_session_connection_changed' });
        }
      }
      const caller = api().loadPiCopilotConversationModels;
      if (typeof caller !== 'function') throw new Error(tr('Model listing is unavailable.', '模型列表不可用。'));
      const payload = await caller(session.session_id, project);
      if (!live(control, key, request)) return;
      if (kind === 'account' && (!payload || bindingKey({ ...session, model_connection: payload.model_connection }, project) !== key)) {
        throw Object.assign(new Error(), { code: 'pi_session_connection_changed' });
      }
      const rows = Array.isArray(payload && payload.models) ? payload.models : [];
      const models = [...new Set(rows.map(row => clean(typeof row === 'string' ? row : row && row.id)).filter(Boolean))];
      state.models = kind === 'account' ? models : newestFirst(models);
    } catch (error) {
      if (!live(control, key, request)) return;
      state.error = friendlyError(error);
    } finally {
      if (live(control, key, request)) { state.loading = false; paint(control); }
      else if (request === state.request) { state.loading = false; state.models = []; }
    }
  }
  function friendlyError(error) {
    if (error?.code === 'pi_session_model_unavailable'
      && ['account_registry_load_failed', 'account_model_lookup_failed', 'account_model_start_failed', 'account_model_switch_failed'].includes(error.details?.reason_code)) {
      return tr('EasyICU could not load the selected account model. Choose another model or update EasyICU.', 'EasyICU 无法加载所选账户模型。请选择其他模型，或更新 EasyICU。');
    }
    const messages = {
      pi_session_busy: ['Wait for the current reply to finish.', '请等待当前回复结束。'],
      pi_session_model_unavailable: ['This model is not available on the saved connection.', '已保存的连接中没有此模型。'],
      codex_auth_login_required: ['Sign in again to use the saved account models.', '请重新登录以使用此账户的模型。'],
      pi_session_project_mismatch: ['This conversation belongs to another project.', '本对话属于另一个项目。'],
      pi_session_connection_changed: ['The saved connection changed. Reopen this conversation.', '已保存的连接已变化，请重新打开对话。'],
      pi_session_connection_unpinned: ['This conversation predates model switching. Start a new conversation to use another model.', '这条对话创建于旧版本，不能切换模型。新建对话即可选择其他模型。'],
    };
    const messagePair = messages[error && error.code];
    if (messagePair) return tr(...messagePair);
    const status = Number(error && error.status);
    const message = clean(error && error.message, 200);
    const rawHttp = !message || /^(not found|internal server error|bad request|forbidden|unauthorized|service unavailable)$/i.test(message);
    if (Number.isFinite(status) && status > 0 && rawHttp) {
      return status === 404
        ? tr(`Model listing is not available on this server (HTTP ${status}). Restart EasyICU after updating.`, `当前服务未提供模型列表（HTTP ${status}），更新后请重启 EasyICU。`)
        : tr(`Could not read the model list (HTTP ${status}).`, `读取模型列表失败（HTTP ${status}）。`);
    }
    return clean(message || tr('Could not read the model list.', '读取模型列表失败。'), 240);
  }
  async function select(control, model) {
    const key = currentKey();
    if (state.loading || state.switching || state.key !== key || !state.models.includes(model)
      || !live(control, key, state.request)) return;
    const session = context.session(), project = context.projectId();
    const request = ++state.request;
    const previous = state.current;
    const optimistic = connectionKind(session.model_connection) === 'account';
    let confirmed = false;
    const label = control.querySelector('.gpi-model-binding > span');
    const show = value => {
      state.current = value;
      if (label) label.textContent = label.title = [session.model_connection.provider, value].join(' · ');
    };
    if (optimistic) show(model);
    state.switching = true; state.error = ''; paint(control);
    try {
      if (typeof api().setPiCopilotConversationModel !== 'function') throw new Error(tr('Model switching is unavailable.', '模型切换不可用。'));
      const payload = await api().setPiCopilotConversationModel(session.session_id, { project_id: project, model });
      if (!live(control, key, request)) return;
      const updated = payload && payload.session;
      if (!updated || updated.session_id !== session.session_id || updated.project_id !== project
        || updated.model_connection?.provider !== session.model_connection.provider
        || updated.model_connection?.authentication_mode !== session.model_connection.authentication_mode
        || updated.model_connection?.credential_source !== session.model_connection.credential_source
        || updated.model_connection?.model !== model || updated.model?.id !== model) {
        throw new Error(tr('The model change could not be confirmed. Reopen this conversation.', '无法确认模型切换，请重新打开对话。'));
      }
      context.applySession(updated);
      confirmed = true;
      show(model);
      state.key = currentKey();
      control.querySelector('[data-gpi-model-popover]').dataset.gpiModelKey = state.key;
      control.open = false;
    } catch (error) {
      if (live(control, key, request)) state.error = friendlyError(error);
    } finally {
      if (request === state.request) {
        if (optimistic && !confirmed && controlKey(control) === key) show(previous);
        state.switching = false;
        if (control.isConnected !== false && controlKey(control) === currentKey()) paint(control);
      }
    }
  }
  function onClick(event) {
    const choice = event.target.closest ? event.target.closest('[data-gpi-pick-model]') : null;
    if (!choice) return;
    const control = choice.closest('.gpi-model-control');
    if (control) { event.preventDefault(); void select(control, choice.dataset.gpiPickModel); }
  }
  function onToggle(event) {
    const control = event.target.closest ? event.target.closest('.gpi-model-control') : null;
    if (control && control.open) void load(control);
  }
  function mount() {
    if (typeof document !== 'undefined' && typeof document.addEventListener === 'function') { document.addEventListener('toggle', onToggle, true); document.addEventListener('click', onClick); }
  }
  mount();
  window.EasyICU.guidedPi.declare('modelMenu', { bind, bindingKey, load, newestFirst, rowsHtml, select, state });
})();
