/* Owner: Guided startup cover widget. */
/* Guided Copilot startup transaction.
   Owns only the initial full-shell cover so project discovery, model status,
   saved conversations, and StudyContext can settle behind one stable frame. */
(function () {
  'use strict';

  let active = false;
  let watchdog = 0;
  let generation;
  const STARTUP_LIMIT_MS = 10000;
  const reads = /^\/api\/(?:capabilities|workspaces\/registry|guided\/projects\/[^/]+\/notes|copilot\/pi\/(?:status|research-provider\/codex\/(?:status|models)|sessions(?:\/[^/]+)?|projects\/[^/]+\/(?:workflow|runs\/[^/]+\/(?:artifacts|evidence)\/[^/]+)))$/;
  const writes = /^\/api\/(?:guided\/(?:drafts(?:\/list)?|project\/open)|copilot\/pi\/projects\/initialize)$/;
  function track(request) {
    generation.pending.push(request.catch(() => {}));
    return request;
  }
  function restoreFetch(path, options) {
    if (!generation || !(options.method === 'POST' ? writes : reads).test(path.split('?')[0])) return fetch(path, options);
    return track(fetch(path, { ...options, signal: generation.controller.signal, headers: { ...options.headers, 'X-EasyICU-Restore': '1' } }));
  }

  function begin() {
    active = true;
    clearTimeout(watchdog);
    generation = { controller: new AbortController(), started: performance.now(), pending: [] };
    watchdog = setTimeout(() => { if (active) fail('guided_startup_timeout'); }, STARTUP_LIMIT_MS);
  }

  function isActive() {
    return active;
  }

  function markup(t) {
    if (!active) return '';
    return `
      <div class="gd-startup-shield" data-guided-startup-shield role="status" aria-live="polite">
        <div class="gd-startup-card">
          <span>${t('Restoring your research workspace…', '正在恢复研究工作区…')}</span>
          <div class="gd-startup-progress" aria-hidden="true"><span></span></div>
        </div>
      </div>`;
  }

  function lang() {
    return (window.EU_I18N && window.EU_I18N.lang && window.EU_I18N.lang() === 'zh') ||
      String(document.documentElement.lang || '').startsWith('zh');
  }

  function fail(code, error) {
    active = false;
    clearTimeout(watchdog);
    generation?.controller.abort();
    const name = error && error.name ? String(error.name).slice(0, 40) : '';
    const elapsed = generation ? Math.round(performance.now() - generation.started) : 0;
    console.error('[guided-startup]', code, Number.isInteger(error?.status) ? error.status : 0, elapsed);
    window.EU_GUIDED_STARTUP_FAILURE = Object.freeze({ code, error: name });
    const zh = lang();
    document.querySelectorAll('[data-guided-startup-shield]').forEach((shield) => {
      shield.setAttribute('role', 'alert');
      shield.setAttribute('data-guided-startup-failed', code);
      const card = shield.querySelector('.gd-startup-card') || shield;
      card.textContent = '';
      const text = document.createElement('span');
      text.textContent = zh
        ? '研究工作区未能完成加载（' + code + (name ? ' · ' + name : '') + '）。'
        : 'The research workspace did not finish loading (' + code + (name ? ' · ' + name : '') + ').';
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'gd-startup-reload';
      button.textContent = zh ? '重试' : 'Retry';
      button.addEventListener('click', () => window.location.reload(), { once: true });
      card.append(text, button);
      card.insertAdjacentHTML('beforeend', `<button type="button" class="gd-startup-reload">${zh ? '选择/新建项目' : 'Choose or create a project'}</button>`);
      card.lastElementChild.onclick = () => { finish(document, null); window.EU_GUIDED_PROJECTS?.showProjects(true); };
    });
  }

  // Run the first render's synchronous startup. A throw there used to leave
  // the cover in place with no request in flight; it now becomes a typed stop.
  // Outside the initial startup the error propagates as before.
  function guard(fn) {
    try {
      return fn();
    } catch (error) {
      if (!active) throw error;
      fail('guided_startup_render_failed', error);
      return undefined;
    }
  }

  async function finish(root, signal = generation?.controller.signal) {
    if (active) await new Promise(requestAnimationFrame);
    while (active && generation.pending.length) await Promise.all(generation.pending.splice(0));
    if (signal?.aborted) return;
    if (active) console.info('[guided-startup]', 'ready', 0, Math.round(performance.now() - generation.started));
    active = false;
    clearTimeout(watchdog);
    generation = undefined;
    // The app shell may re-render while startup requests are in flight. The
    // callback's original root can therefore be detached; clear the currently
    // connected shell as well so a stale root cannot leave the cover behind.
    const scopes = [root, document].filter(Boolean);
    scopes.forEach((scope) => {
      scope.querySelectorAll('.gd-main.gd-startup-active').forEach((main) => {
        main.classList.remove('gd-startup-active');
        main.setAttribute('aria-busy', 'false');
      });
      scope.querySelectorAll('[data-guided-startup-shield]').forEach((shield) => shield.remove());
    });
  }

  window.EU_GUIDED_STARTUP = Object.freeze({ begin, fail, finish, guard, isActive, markup, fetch: restoreFetch,
    json: (path, response) => active && reads.test(path.split('?')[0]) ? track(response.json()) : response.json() });
})();
