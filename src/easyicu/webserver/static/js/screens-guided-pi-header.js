/* Owner: Guided Pi conversation header widget. */
/* Guided Copilot conversation header owner. Keeps the primary session controls
   visible and groups infrequent actions without changing their permissions.
   A hosted instance (screens-guided-pi-hosted.js) leaves out the expert menu
   and the connection settings its administrator owns. */
(function () {
  'use strict';

  /* A new conversation inherits its project's name, so the kicker and the
     title were printing the same string twice, eight pixels apart. The session
     title also carries a mode suffix ("New local study · 研究"), so an exact
     match is not enough -- name the project above the title only when the
     title does not already contain it. */
  function kickerText(options) {
    const project = String(options.projectTitle || '').trim();
    return project || 'EasyICU';
  }

  function renderModelControl(options) {
    const { tr, esc, icon } = options;
    // The host owns model selection within this conversation’s saved connection.
    // Carry its identity independently of the translated, truncated label.
    return `<details class="gpi-model-control" data-popover-menu><summary class="gpi-model-binding" title="${esc(tr('Choose conversation model', '选择对话模型'))}" aria-label="${esc(tr('Model connection', '模型连接'))}"><span title="${esc(options.connectionDetail || options.connectionLabel)}">${esc(options.connectionLabel)}</span>${icon('chevdown', 12)}</summary><div class="gpi-model-popover" role="group" aria-label="${esc(tr('Model connection', '模型连接'))}" data-gpi-model-popover data-gpi-model-key="${esc(options.modelBindingKey || '')}">${options.hosted ? '' : `<button type="button" class="gpi-model-settings" data-gpi-config>${esc(tr('Connection settings', '连接设置'))}</button>`}</div></details>`;
  }

  /* While a server job runs the top bar says so with its elapsed time; the
     activity owner's live clock ticks the <time> element, outside the
     status region so a reader is not interrupted every second. */
  function liveStatus(options) {
    const { tr, esc } = options;
    const since = Number(options.runningSince);
    if (options.runningSince != null && Number.isFinite(since) && since > 0) {
      return `<span class="gpi-live is-running"><span role="status">${esc(tr('Running', '运行中'))}</span><span aria-hidden="true"> · </span><time data-gpi-live-elapsed="${since}">${esc(options.runningElapsed || '')}</time></span>`;
    }
    return `<span class="gpi-live" role="status" aria-live="polite">${options.busy ? tr('working', '工作中') : tr('ready', '就绪')}</span>`;
  }

  function render(options) {
    const { tr, esc, icon } = options;
    const layout = options.layout;
    const scoped = layout && !Object.prototype.hasOwnProperty.call(layout, 'results');
    return `<header class="gpi-head">
      <div class="gpi-head-title"><span class="gpi-kicker" title="${esc(kickerText(options))}">${esc(kickerText(options))}</span><span class="gpi-head-separator" aria-hidden="true">/</span><span class="gpi-title" title="${esc(options.sessionTitle)}"><span class="gpi-session-title-text">${esc(options.sessionTitle)}</span></span>${liveStatus(options)}</div>
      <div class="gpi-head-meta">
        <button class="gpi-head-new" type="button" data-gpi-new>${icon('plus', 13)} ${tr('New conversation', '新对话')}</button>
        ${options.hosted ? `<button class="gpi-head-new gpi-head-artifact-task" type="button" data-gpi-new-workspace ${options.busy ? 'disabled' : ''}>${icon('file', 13)} ${tr('New file task', '新建文件任务')}</button>` : ''}
        <details class="gpi-layout-control" data-popover-menu>
          <summary>${icon('grid', 13)} ${tr('Layout', '布局')}</summary>
          <div class="gpi-layout-popover" role="group" aria-label="${tr('Visible workspace panels', '工作区显示面板')}">
            <strong>${tr('Workspace panels', '工作区面板')}</strong>
            ${[
              ['progress', scoped ? tr('Current task', '当前任务') : tr('Project progress', '项目进度')],
              ['results', tr('Project results', '项目成果')],
              ['notes', tr('Project notes', '项目笔记')],
            ].filter(([key]) => !layout || Object.prototype.hasOwnProperty.call(layout, key))
              .map(([key, label]) => `<button type="button" data-gpi-layout-toggle="${key}" aria-label="${esc(label)}" aria-pressed="${Boolean(layout?.[key])}"><span>${esc(label)}</span><span aria-hidden="true">${layout?.[key] ? '✓' : ''}</span></button>`).join('')}
          </div>
        </details>
        ${options.hosted ? (options.helpHtml || '') : ''}
        ${options.hosted ? '' : `<details class="gpi-head-overflow" data-popover-menu>
          <summary>${tr('More', '更多')}<span aria-hidden="true">⌄</span></summary>
          <div class="gpi-head-overflow-menu" role="menu">
            <div class="gpi-mode-switch" role="group" aria-label="${tr('Agent mode', 'Agent 模式')}">
              <button type="button" data-gpi-mode-switch="research" aria-pressed="${!options.workspace}">${tr('Research', '研究')}</button>
              <button type="button" data-gpi-mode-switch="workspace" aria-pressed="${options.workspace}">${tr('File task', '文件任务')}</button>
            </div>
            <button type="button" role="menuitem" data-gpi-new-workspace ${options.busy ? 'disabled' : ''}>${tr('New file task', '新建文件任务')}</button>
            <button type="button" role="menuitem" data-gpi-study-setup>${tr('Study setup', '研究配置')}</button>
            ${options.helpHtml || ''}
          </div>
        </details>`}
      </div>
    </header>`;
  }

  window.EasyICU.guidedPi.declare('header', { render, renderModelControl });
})();
