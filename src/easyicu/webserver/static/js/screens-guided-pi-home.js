/* Guided research entry. The workspace still owns the composer, tasks and results. */
(function () {
  'use strict';
  const modules = window.EasyICU.guidedPi;
  const text = window.EU_FIRST_RUN_TEXT;

  function openCatalogue(tab) {
    window.location.hash = '#skills';
    window.SCREENS.skills?.selectTab(tab);
  }

  function create({ state, tr, esc, iconHtml, ask }) {
    const sources = modules.require('firstRun');
    let dataTab = 'demo', data, language, sourcePath = '', demoPath = '', offset = 0, query = '';
    function updateData() {
      const rows = window.EU_WORKSPACE_REGISTRY?.sources;
      const registered = Array.isArray(rows) ? rows.filter(row => row?.ok === true) : [];
      data.querySelector('.gpi-home-empty').hidden = registered.length > 0;
      const names = window.EU_DATABASE_NAMES;
      for (const card of state.host?.querySelectorAll('[data-gpi-home-source]') || []) {
        const demo = card.dataset.gpiHomeSource === 'demo';
        const database = card.dataset.gpiHomeDatabase;
        const available = database && registered.some(row => names.key(row.database) === database &&
          (names.isDemo(row.database) || Boolean(row.source_id?.includes?.('_demo_'))) === demo);
        card.querySelector('.gpi-starter-data').hidden = available;
      }
    }

    function showData(tab, focus = false) {
      if (!data) return;
      dataTab = tab;
      for (const button of data.querySelectorAll('[data-gpi-home-tab]')) {
        const active = button.dataset.gpiHomeTab === tab;
        button.setAttribute('aria-pressed', String(active));
        if (active && focus) button.focus();
      }
      for (const panel of data.querySelectorAll('[data-gpi-home-data]')) {
        panel.hidden = panel.dataset.gpiHomeData !== tab;
      }
    }

    function makeData() {
      const settings = window.SCREENS.settings;
      const section = document.createElement('section');
      section.className = 'gpi-home-data';
      section.setAttribute('aria-label', text('dataNav'));
      section.innerHTML = `<div class="gpi-conversations-heading"><strong>${text('dataNav')}</strong></div>
        <p class="gpi-home-empty" hidden>${text('noData')}</p>
        <div class="gpi-home-tabs">${[['demo', 'sampleData'], ['folder', 'ownData'], ['results', 'projectResults']].map(([id, label]) =>
          `<button class="btn sm" type="button" data-gpi-home-tab="${id}">${text(label)}</button>`).join('')}</div>
        <div class="gpi-first-run-content" data-gpi-home-data="demo">
          ${sources.demoDataHtml()}
          <details><summary>${text('data_dir')}</summary>${settings.setupField('data_dir', { data_dir: demoPath })}</details>
        </div>
        <div class="gpi-first-run-content" data-gpi-home-data="folder">${sources.dataHtml(sourcePath, false)}
          <button type="button" class="btn sm" data-open="extraction">${tr('Data workspace', '数据工作台')}</button></div>
        <div data-gpi-home-data="results"></div>`;
      settings.bindSetupFolders(section);
      sources.bindData(section, updateData, updateData, () => data);
      section.addEventListener('click', event => {
        const button = event.target.closest('[data-gpi-home-tab]');
        if (button) showData(button.dataset.gpiHomeTab);
      });
      section.addEventListener('input', event => {
        if (event.target.matches('[data-setup-source]')) sourcePath = event.target.value;
        if (event.target.matches('[data-setup-key="data_dir"]')) demoPath = event.target.value;
      });
      return section;
    }

    function filter(gallery) {
      const cards = Array.from(gallery.querySelectorAll('[data-gpi-starter-example]'));
      const needle = query.trim().toLocaleLowerCase();
      const ordered = [...cards.slice(offset), ...cards.slice(0, offset)];
      const visible = ordered.filter(card => !needle || (card.textContent + card.dataset.gpiStarterCompose).toLocaleLowerCase().includes(needle)).slice(0, 3);
      for (const [index, card] of ordered.entries()) {
        card.hidden = !visible.includes(card);
        card.style.order = index;
      }
      gallery.querySelector('.gpi-starter-empty').hidden = visible.length > 0;
    }

    function decorateEntry(entry, providerSlot) {
      const title = entry.querySelector('.gpi-entry-title');
      title.insertAdjacentHTML('afterbegin', iconHtml('spark', 27));
      title.querySelector('h2').textContent = tr('Hello', '你好');
      entry.querySelector('.gpi-entry-intro p').textContent = tr('Describe your clinical question to start a research task.', '写下你的临床问题，开始一项研究任务。');
      const composer = entry.querySelector('.gpi-entry-compose');
      if (providerSlot !== null) composer.innerHTML = providerSlot;
      else {
        composer.querySelector('.gpi-action-leading').innerHTML =
          `<button type="button" class="btn sm" data-gpi-choose-data aria-label="${text('chooseData')}" title="${text('chooseData')}">${iconHtml('plus', 15)}</button>
          <button type="button" class="btn sm" data-open="settings" aria-label="${tr('Settings', '设置')}" title="${tr('Settings', '设置')}">${iconHtml('sliders', 15)}</button>`;
        composer.querySelector('.gpi-action-trailing').insertAdjacentHTML('afterbegin', `<span>${tr('Research', '研究')}</span>`);
      }
      composer.insertAdjacentHTML('afterend', `<details class="gpi-home-privacy"><summary>${text('homeLocal')}</summary><p>${text('homePrivacy')}</p></details>
        <section class="gpi-home-apps" aria-label="${text('homeApps')}"><strong>${text('homeApps')}</strong>
          <div><button type="button" data-gpi-choose-data>${iconHtml('grid', 15)}${text('sampleData')}</button>
          <button type="button" data-open="dictionary">${iconHtml('layers', 15)}${text('homeDictionary')}</button></div>
        </section>`);

      const gallery = entry.querySelector('.gpi-starter-actions')?.parentElement;
      if (!gallery) return;
      gallery.classList.add('gpi-home-gallery');
      gallery.setAttribute('aria-label', text('explore'));
      gallery.insertAdjacentHTML('afterbegin', `<div class="gpi-capability-head"><strong>${text('explore')}</strong>
        <div class="gpi-capability-tools"><label><input type="search" data-gpi-home-search aria-label="${tr('Search capabilities', '搜索能力')}" placeholder="${tr('Search…', '搜索…')}" value="${esc(query)}" autocomplete="off"></label>
        <button type="button" data-gpi-starter-shuffle aria-label="${tr('Shuffle capabilities', '换一组能力')}"><svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M16 3h5v5M4 17.5h2.4c2.2 0 3.4-1.1 4.8-3.4l1.6-2.6c1.4-2.3 2.6-3.4 4.8-3.4H21M16 21h5v-5M4 6.5h2.4c1.7 0 2.8.7 3.8 2.1M13.8 15.4c1 1.4 2.1 2.1 3.8 2.1H21" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg></button></div></div>`);
      const browse = gallery.querySelector('[data-gpi-starter-browse]');
      browse.textContent = text('browseCapabilities') + ' →';
      browse.addEventListener('click', () => openCatalogue('skills'));
      gallery.insertAdjacentHTML('beforeend', `<p class="gpi-starter-empty" role="status" hidden>${tr('No matching capabilities.', '没有匹配的能力。')}</p>`);
      const ownDatabase = tr('Needs your own database', '需要自己的数据库');
      for (const card of gallery.querySelectorAll('[data-gpi-starter-example]')) {
        const category = card.querySelector('.gpi-starter-category');
        const own = category.textContent.endsWith(ownDatabase);
        const database = category.textContent.split(' · ', 1)[0].replace(/ demo$/i, '').replaceAll('-', '_');
        card.dataset.gpiHomeSource = own ? 'folder' : 'demo';
        card.dataset.gpiHomeDatabase = window.EU_DATABASE_NAMES.key(database);
        if (own) category.textContent = category.textContent.slice(0, -(ownDatabase.length + 3));
        category.title = category.textContent;
        const description = card.querySelector('small');
        const outputs = card.querySelector('.gpi-starter-gets');
        outputs.querySelector('b').remove();
        description.textContent = outputs.textContent;
        outputs.remove();
        card.querySelector('.gpi-starter-card-foot').innerHTML =
          `<span>${tr('Start', '开始')} ↗</span><span class="gpi-starter-badge">${tr('Skill', '技能')}</span>`;
        card.insertAdjacentHTML('beforeend', `<span class="gpi-starter-data">${own ? ownDatabase : text('homeNeedsDemo')}</span>`);
      }
      filter(gallery);
    }

    function sync(host, enabled, providerSlot) {
      if (!enabled || modules.optional('hosted')?.active()) return;
      const entry = host.querySelector('.gpi-first-question');
      if (entry) decorateEntry(entry, providerSlot);
      const rail = document.getElementById('gdConversationRail');
      const results = rail?.querySelector('.gpi-project-materials');
      if (!results) return;
      const heading = rail.closest('.gd-rail')?.querySelector('.gd-rail-heading');
      if (heading && !heading.querySelector('[data-gpi-home-settings]')) {
        const nav = heading.closest('.gd-rail').querySelector('.gpi-global-nav');
        const skills = nav?.querySelector('[data-open="skills"]');
        const pipeline = tr('Workflows', '流水线');
        skills?.addEventListener('click', () => openCatalogue('skills'));
        if (skills && window.EU_SKILL_WORKFLOWS) {
          skills.insertAdjacentHTML('afterend', `<button type="button" class="gpi-global-item" data-gpi-home-pipeline
            title="${pipeline}">${iconHtml('activity', 19)}<span>${pipeline}</span></button>`);
          nav.querySelector('[data-gpi-home-pipeline]').onclick = () => openCatalogue('workflows');
        }
        nav?.classList.add('gpi-home-nav');
        heading.querySelector('.gd-rail-collapse')?.insertAdjacentHTML('beforebegin',
          `<button type="button" class="gd-rail-create" data-gpi-home-settings data-open="settings" aria-label="${tr('Settings', '设置')}">${iconHtml('gear', 14)}</button>`);
      }
      if (!data || language !== window.EU_LANG) {
        data = makeData();
        language = window.EU_LANG;
      }
      rail.append(data);
      data.querySelector('[data-gpi-home-data="results"]').replaceChildren(results);
      showData(dataTab);
      updateData();
    }

    function chooseData(tab) {
      const rail = document.getElementById('gdResearchProjectRail');
      if (rail?.closest('.gd-project-rail-collapsed')) {
        (rail.querySelector('[data-gpi-show-projects]:not([hidden])') || rail.previousElementSibling)?.click();
      }
      showData(tab, true);
    }

    function bind(host) {
      host.addEventListener('click', event => {
        if (event.target.closest('[data-gpi-choose-data]')) chooseData('demo');
        const gallery = event.target.closest('.gpi-home-gallery');
        if (gallery && event.target.closest('[data-gpi-starter-shuffle]')) {
          offset = (offset + 3) % gallery.querySelectorAll('[data-gpi-starter-example]').length;
          filter(gallery);
        }
        const card = event.target.closest('[data-gpi-starter-example]');
        if (card?.dataset.gpiHomeSource && !card.querySelector('.gpi-starter-data').hidden) {
          chooseData(card.dataset.gpiHomeSource);
        } else if (card) {
          const input = host.querySelector('[data-gpi-first-question]');
          if (!input && !card.dataset.gpiHomeSource) return;
          state.firstQuestionDraft = card.dataset.gpiStarterCompose;
          if (input) input.value = state.firstQuestionDraft;
          if (modules.optional('hosted')?.active() && !ask()) return;
          (input || host.querySelector('[data-gpi-home-provider] h2'))?.focus();
        }
      });
      host.addEventListener('input', event => {
        if (event.target.matches('[data-gpi-first-question]')) state.firstQuestionDraft = event.target.value;
        if (event.target.matches('[data-gpi-home-search]')) {
          query = event.target.value;
          filter(event.target.closest('.gpi-home-gallery'));
        }
      });
    }

    // The shell also binds this shortcut. Give the research home its search.
    document.addEventListener('keydown', event => {
      if (!(event.metaKey || event.ctrlKey) || event.key.toLowerCase() !== 'k' || state.connectPrompt
        || !state.host?.isConnected || !state.host.querySelector('.gpi-entry-home')) return;
      const search = document.querySelector('.gpi-home-task-search');
      if (!search) return;
      event.preventDefault();
      event.stopImmediatePropagation();
      search.click();
    }, true);

    return { sync, bind };
  }

  modules.declare('home', { create });
})();
