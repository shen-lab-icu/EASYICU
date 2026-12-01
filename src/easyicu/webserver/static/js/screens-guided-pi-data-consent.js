/* Owner: Guided Pi data-consent gate widget. */
/* Conversation-level data-source confirmation for Guided Copilot.
   StudyContext remains the scientific owner; this module only renders and
   decodes the per-session consent gate. */
(function () {
  'use strict';

  // Confirmations the researcher made on a validated source EasyICU offered:
  // the project's own, or a registered export of the database they named.
  const CHOSEN_SOURCE_MODES = new Set(['reuse_project_source', 'select_registered_source', 'resolved_from_question']);

  function authorization(session) {
    return session && session.data_source_authorization
      ? session.data_source_authorization
      : { status: 'legacy_confirmed' };
  }

  function requiresConfirmation(session) {
    const status = String(authorization(session).status || '');
    return status === 'pending' || status === 'selection_in_progress';
  }

  function selectionInProgress(session) {
    return authorization(session).status === 'selection_in_progress';
  }

  function sourceLabel(current) {
    const source = current && current.source ? current.source : {};
    const label = String(source.label || '').trim();
    const release = String(source.reference_release || '').trim();
    const name = !release || label.toLowerCase().endsWith(`v${release}`.toLowerCase())
      ? label : [label, `v${release}`].filter(Boolean).join(' ');
    const stays = source.stays;
    return Number.isInteger(stays) && stays >= 0
      ? `${name} · ${stays.toLocaleString('en-US')} ICU stays` : name;
  }

  function isDemoSource(source) {
    // The host omits the full database's reference release for legacy demos.
    return /_demo$/i.test(String(source?.database || '').trim())
      || (!source?.reference_release && /\bdemo v\d+(?:\.\d+)+$/i.test(String(source?.label || '').trim()));
  }

  function matchesSourceSelection(session, text) {
    const current = authorization(session);
    if (current.status !== 'confirmed' || !CHOSEN_SOURCE_MODES.has(current.confirmation_mode)) {
      return false;
    }
    const expected = sourceLabel(current).replace(/\s+/g, ' ').trim().toLowerCase();
    const actual = String(text || '').replace(/\s+/g, ' ').trim().toLowerCase();
    return Boolean(expected && actual === expected);
  }

  function selectedScopeAction(current) {
    if (current.extraction_scope === 'all_supported') return 'begin_full_data_selection';
    if (current.extraction_scope === 'reuse_prepared_full') return 'reuse_project_source';
    return 'use_study_required_data';
  }

  function renderSelectedSource(session, ctx) {
    const current = authorization(session);
    // This is current host state, not a reconstructed user message or approval.
    // A choice made on a card (a picked folder, or an export EasyICU offered)
    // leaves no message in the transcript, so the strip says what was chosen.
    const how = {
      select_local_source: ctx.tr('This source was selected in the data picker and confirmed for this conversation.', '这份数据已在数据选择器中选定，并确认用于本次会话。'),
      select_registered_source: current.confirmation_source === 'system'
        ? ctx.tr('EasyICU confirmed the recommended registered export for this conversation.', 'EasyICU 已确认本次会话使用推荐的已登记数据。')
        : ctx.tr('You chose this validated export EasyICU already held for this conversation.', '这是 EasyICU 中已验证的数据，已按你的选择用于本次会话。'),
      resolved_from_question: ctx.tr('EasyICU matched your question to this registered data source.', 'EasyICU 已将你的问题匹配到这份已登记的数据。'),
    }[current.confirmation_mode];
    if (current.status !== 'confirmed' || !how) return '';
    const label = sourceLabel(current);
    if (!label) return '';
    // In the context strip the body floats over the conversation, so it is a
    // popover menu: an outside press or Escape closes it.
    return `<details class="gpi-data-consent" data-popover-menu aria-label="${ctx.tr('Confirmed study data source', '本研究已确认的数据源')}">
      <summary>${ctx.tr('Data source confirmed: ', '已确认数据源：')}${ctx.esc(label)}</summary>
      <div class="gpi-data-consent-body">
        <p>${how}</p>
        ${current.confirmed_at ? `<p>${ctx.tr('Confirmed at: ', '确认时间：')}${ctx.esc(current.confirmed_at)}</p>` : ''}
        <p>${ctx.tr('Source confirmation does not approve analysis. The research plan and prepared data are reviewed separately.', '确认数据源不等于批准分析。研究计划和准备后的数据仍需分别审阅。')}</p>
      </div>
    </details>`;
  }

  function renderPast(session, ctx) {
    const current = authorization(session);
    if (current.status === 'confirmed' && current.confirmation_mode === 'agent_default_study_required') {
      return `<section class="gpi-data-consent" aria-label="${ctx.tr('Automatic data-preparation policy', '自动数据准备策略')}">
        <span class="gpi-data-consent-icon">${ctx.icon('shield', 16)}</span>
        <div class="gpi-data-consent-body">
          <strong>${ctx.tr('EasyICU will prepare only the data required by the reviewed plan', 'EasyICU 将只准备审阅后计划所需的数据')}</strong>
          <p>${ctx.esc(sourceLabel(current) || ctx.tr('Validated project source', '已验证的项目数据源'))}</p>
          <small>${ctx.tr('This is an automatic system policy, not a choice the researcher had to configure.', '这是系统自动策略，不是要求研究者配置的选项。')}</small>
        </div>
      </section>`;
    }
    if (current.status !== 'confirmed' || !CHOSEN_SOURCE_MODES.has(current.confirmation_mode)) return '';
    const selected = selectedScopeAction(current);
    const decision = current.confirmation_mode === 'select_registered_source'
      ? ctx.tr('An export EasyICU already held · only study-required data', '使用 EasyICU 已有的数据 · 只准备研究所需数据')
      : selected === 'begin_full_data_selection'
      ? ctx.tr('All supported data was selected', '已选择全部支持数据')
      : selected === 'reuse_project_source'
        ? ctx.tr('The existing project package was reused', '已使用项目中已有的数据包')
        : ctx.tr('Only study-required data was selected', '已选择只准备研究所需数据');
    return `<section class="gpi-past-decision" aria-label="${ctx.tr('Historical data-preparation choice', '历史数据准备选择')}">
      <span aria-hidden="true">${ctx.icon('check', 14)}</span>
      <strong>${ctx.tr('Data source confirmed', '已确认数据源')}</strong>
      <span>${ctx.esc(sourceLabel(current) || ctx.tr('Validated project source', '已验证的项目数据源'))} · ${ctx.esc(decision)}</span>
    </section>`;
  }

  // One registered export as the researcher compares it: name, date, size.
  function exportFacts(row, ctx) {
    const stays = Number(row.stays);
    const estimate = typeof row.stays === 'string' && /^>\s*\d+$/.test(row.stays.trim())
      ? `>${Number(row.stays.replace(/[>\s]/g, '')).toLocaleString('en-US')}` : '';
    const count = row.stays != null && row.stays !== '' && Number.isFinite(stays) && stays >= 0
      ? stays.toLocaleString('en-US') : estimate;
    const modules = Number(row.module_count);
    return [
      String(row.label || '').trim(),
      row.generated_date ? ctx.tr(`generated ${row.generated_date}`, `${row.generated_date} 生成`) : '',
      count ? ctx.tr(`${count} ICU stays`, `${count} 例 ICU 住院`) : '',
      row.module_count != null && Number.isFinite(modules) && modules >= 0
        ? ctx.tr(`${modules} modules`, `${modules} 个模块`) : '',
    ].filter(Boolean).join(' · ');
  }

  function useExportButton(database, row, ctx, label, className, accessibleName) {
    const demo = database.officialDemo || isDemoSource(row);
    return `<button class="${className}" type="button" data-gpi-data-source-action="use_registered_source" data-gpi-data-source-database="${ctx.esc(database.key)}" data-gpi-data-source-id="${ctx.esc(row.source_id)}"${demo ? ' data-gpi-official-demo' : ''}${accessibleName ? ` aria-label="${ctx.esc(accessibleName)}"` : ''}>${label}</button>`;
  }

  function appendDistinctFact(choices, fact) {
    const frequencies = new Map();
    choices.forEach(choice => frequencies.set(choice.facts, (frequencies.get(choice.facts) || 0) + 1));
    choices.forEach(choice => {
      if (frequencies.get(choice.facts) > 1) choice.facts = [choice.facts, fact(choice.row)].filter(Boolean).join(' · ');
    });
  }

  function renderQuestionChoices(matches, defaultChoice, ctx) {
    const dates = new Map();
    matches.forEach(row => dates.set(row.generated_date, (dates.get(row.generated_date) || 0) + 1));
    const shortId = row => row.short_id || String(row.source_id).replace(/^src_/, '');
    const choices = matches.map(row => {
      const release = row.reference_release && `v${String(row.reference_release).replace(/^v/i, '')}`;
      const labelWords = row.label.toLowerCase().split(/[\s()（）/·]+/);
      const name = release && !labelWords.includes(release.toLowerCase())
        ? `${row.label} ${release}` : row.label;
      const date = [row.generated_date, dates.get(row.generated_date) > 1 && row.generated_time].filter(Boolean).join(' ');
      return { row, name, date, facts: exportFacts({ ...row, label: name, generated_date: date }, ctx) };
    });
    appendDistinctFact(choices, row => row.export_path_tail);
    choices.forEach(choice => {
      if (!choice.row.generated_date || choice.row.stays == null) choice.facts += ` · ${shortId(choice.row)}`;
    });
    appendDistinctFact(choices, shortId);
    appendDistinctFact(choices, row => row.source_id);

    const recommended = defaultChoice?.confirm_action === defaultChoice?.recommended_option_id
      ? choices.findIndex(choice => choice.row.source_id === defaultChoice?.recommended_option_id
        && (!defaultChoice.database || choice.row.database === defaultChoice.database)) : -1;
    if (recommended >= 0) choices.unshift(...choices.splice(recommended, 1));
    const reason = {
      most_recent_complete_export: ctx.tr('Most recent complete export covering the study’s specified data requirements.', '在覆盖研究已指定数据要求的完整导出中，这份最新。'),
      complete_export_date_unavailable: ctx.tr('Complete export covering the study’s specified data requirements. Export date unavailable.', '这份完整导出覆盖研究已指定的数据要求。导出日期未记录。'),
      coverage_unverified: ctx.tr('Validated export. Coverage of the study’s data requirements still needs review.', '这份导出已验证，仍需核对是否覆盖研究的数据要求。'),
    }[defaultChoice?.recommendation_reason];
    return choices.map(({ row, name, date, facts }, index) => {
      const primary = recommended >= 0 && index === 0;
      const title = date ? ctx.tr(`${name} (${date} export)`, `${name}（${date} 导出）`) : name;
      const label = primary ? ctx.tr(`Use recommended: ${title}`, `使用推荐的数据：${title}`)
        : ctx.tr('Use this one', '使用这份');
      const accessible = primary ? label : ctx.tr(`Use this one: ${facts}`, `使用这份：${facts}`);
      return `<li>
        <span>${primary ? `<strong>${ctx.tr('Recommended', '推荐')}</strong> · ` : ''}${ctx.esc(facts)}
          ${primary && reason ? `<br><small>${ctx.esc(reason)}</small>` : ''}</span>
        ${useExportButton({ key: row.database }, row, ctx, ctx.esc(label), primary ? 'btn sm primary' : 'btn sm', accessible)}
      </li>`;
    }).join('');
  }

  function folderButton(database, ctx, primary) {
    const hosted = window.EasyICU.guidedPi.optional('hosted');
    if ((hosted && hosted.active()) || database.key.endsWith('_demo')) {
      return `<button class="btn" type="button" data-gpi-data-source-action="begin_local_selection">${ctx.tr('Choose another source', '选择其他数据源')}</button>`;
    }
    return `<button class="btn${primary ? ' primary' : ''}" type="button" data-gpi-data-source-action="begin_local_selection" data-gpi-data-source-database="${ctx.esc(database.key)}">${ctx.tr('Choose a data folder', '选择数据文件夹')}</button>`;
  }

  function demoDirectoryHelp(ctx, id, destination) {
    return `<div class="gpi-data-consent-directory" role="status"><p>${ctx.tr('The demo is downloaded here:', 'Demo 数据将下载到：')}</p>${destination ? `<code>${ctx.esc(destination)}</code>` : ''}<div class="gpi-data-consent-actions"><button class="btn primary" type="button" data-gpi-demo-directory-confirm="${ctx.esc(id)}">${ctx.tr('Download here and prepare', '下载到这里并准备')}</button><a class="btn" href="#settings">${ctx.tr('Change the location in Settings', '在设置中更改位置')}</a></div></div>`;
  }

  function render(session, ctx) {
    const current = authorization(session);
    const hasDraft = Boolean(ctx.discussionDraft);
    const matches = current.question_source_choices;
    if (current.status === 'pending' && matches?.length) {
      return `<section class="gpi-data-consent" aria-label="${ctx.tr('Bind data source', '绑定数据源')}"><div class="gpi-data-consent-body">
        <strong>${ctx.tr('Which registered data should this study use?', '这项研究使用哪份已登记的数据？')}</strong>
        <ul class="gpi-data-consent-choices">${renderQuestionChoices(matches, current.question_source_default, ctx)}</ul>
      </div></section>`;
    }
    // A source the question names stays the visible next step even after a
    // draft appears: the reply points at this card.
    if (current.status !== 'pending' || (!Array.isArray(matches)
        && (ctx.namedDemo || ctx.namedDatabase || (!hasDraft && current.source)))) {
      return renderSourceOptions(session, ctx);
    }
    // Once a draft is visible, the existing next-step choices and composer
    // already support continuing the discussion. Keep data selection available
    // without repeating that action after every reply.
    if (hasDraft) {
      return `<section class="gpi-data-consent gpi-data-consent-discussion" aria-label="${ctx.tr('Discuss before selecting data', '先讨论，再选择数据')}"><div class="gpi-data-consent-body">
        <details class="gpi-data-consent-later"><summary>${ctx.tr('Choose data for verification · can be done later', '选择用于核验的数据 · 可稍后')}</summary>${renderSourceOptions(session, ctx)}</details>
      </div></section>`;
    }
    const discussion = ctx.tr(
      'Keep discussing the research draft without binding data. Explain the design choices, candidate data and open decisions; do not prepare data or run analysis.',
      '先不绑定数据，继续完善研究讨论草案，说明设计选择、候选数据和待定事项；不准备数据、不执行分析。'
    );
    return `<section class="gpi-data-consent gpi-data-consent-discussion" aria-label="${ctx.tr('Discuss before selecting data', '先讨论，再选择数据')}"><div class="gpi-data-consent-body">
      <strong>${ctx.tr('You can develop the research draft before choosing data', '可以先完善研究草案，再选择数据')}</strong>
      <p>${ctx.tr('Discuss the question, compare candidate data and resolve design choices here. A validated data source is needed before governed preparation or analysis.', '先在这里梳理问题、比较候选数据和讨论设计。进入正式的数据准备或分析前，再核对并确认数据源。')}</p>
      <button class="btn" type="button" data-gpi-next-choice="${ctx.esc(discussion)}">${ctx.tr('Continue the draft discussion', '继续讨论草案')}</button>
      <details class="gpi-data-consent-later"><summary>${ctx.tr('Choose data for verification · can be done later', '选择用于核验的数据 · 可稍后')}</summary>${renderSourceOptions(session, ctx)}</details>
    </div></section>`;
  }

  function renderSourceOptions(session, ctx) {
    const current = authorization(session);
    if (current.status === 'pending' && current.reason === 'project_source_confirmation_required') {
      const label = sourceLabel(current);
      const demo = isDemoSource(current.source);
      return `<section class="gpi-data-consent" aria-label="${ctx.tr('Confirm data source', '确认数据源')}">
        <span class="gpi-data-consent-icon">${ctx.icon('shield', 16)}</span>
        <div class="gpi-data-consent-body">
          <strong>${ctx.tr('Which data should this study use?', '这项研究使用哪份数据？')}</strong>
          <p>${ctx.esc(label || ctx.tr('Validated project source', '已验证的项目数据源'))}</p>
          <div class="gpi-data-consent-actions">
            <button class="btn primary" type="button" data-gpi-data-source-action="use_study_required_data"${demo ? ' data-gpi-official-demo' : ''}>${ctx.tr('Confirm this source', '确认使用这份数据')}</button>
            <button class="btn" type="button" data-gpi-data-source-action="begin_local_selection">${ctx.tr('Choose another source', '选择其他数据源')}</button>
          </div>
          <small>${demo ? ctx.tr('After you confirm the source and save your study question, EasyICU will propose a plan and prepare only its required data. Analysis requires separate approval.',
            '确认数据源并保存研究问题后，EasyICU 会拟定计划，只准备计划所需的数据。执行分析需要另行批准。')
            : ctx.tr('After you confirm the source, EasyICU will propose a plan and prepare only its required data. Source selection does not approve analysis.', '确认数据源后，EasyICU 会拟定计划，只准备计划所需的数据。选择数据源不等于批准分析。')}</small>
        </div>
      </section>`;
    }
    const hosted = window.EasyICU.guidedPi.optional('hosted');
    const hostedServer = Boolean(hosted && hosted.active());
    const named = current.status === 'pending' && ctx.namedDemo && ctx.namedDemo.id ? ctx.namedDemo : null;
    if (named && hostedServer && !named.prepared) {
      return `<section class="gpi-data-consent"><div class="gpi-data-consent-body">
        <strong>${ctx.esc(exportFacts(named, ctx))}</strong>
        <p>${ctx.tr('On this server, the administrator prepares demo data.', '这台服务器上的 Demo 数据由管理员准备。')}</p>
      </div></section>`;
    }
    if (named && !hostedServer) {
      // The question already names this official demo: offer it directly.
      const verb = named.pending ? ctx.tr('Preparing…', '正在准备…')
        : named.busy ? ctx.tr('Wait for the current response or task', '等待当前回复或任务结束')
        : named.prepared ? ctx.tr('Use it for this conversation', '用于本次会话')
          : ctx.tr('Prepare it and use it here', '准备并用于本次会话');
      return `<section class="gpi-data-consent" aria-label="${ctx.tr('Bind data source', '绑定数据源')}"><div class="gpi-data-consent-body">
        <strong>${ctx.tr('Your question names this data', '你的问题指定了这份数据')}</strong>
        <p>${ctx.esc(exportFacts(named, ctx))}${named.prepared ? ctx.esc(ctx.tr(' · already prepared', ' · 已准备好')) : ''}</p>
        <div class="gpi-data-consent-actions">
          <button class="btn primary" type="button" data-gpi-named-demo="${ctx.esc(named.id)}" ${named.pending || named.busy ? 'disabled' : ''}>${verb}</button>
          <button class="btn" type="button" data-gpi-data-source-action="begin_local_selection">${ctx.tr('Choose another source', '选择其他数据源')}</button>
        </div>
        ${named.directoryRequired ? demoDirectoryHelp(ctx, named.id, named.directoryDestination) : ''}
        <small>${ctx.tr('Official demo data only. EasyICU registers the demo and confirms it as this conversation’s source. Planning continues when the study already has a research question. Confirming a source does not approve analysis.', '仅官方 Demo 数据。EasyICU 注册后将其确认为本次会话的数据源。已有研究问题时会继续拟定计划。确认数据源不等于批准分析。')}</small>
      </div></section>`;
    }
    const database = named && hostedServer
      ? { key: named.database, label: named.label, offer: named.offer, officialDemo: true }
      : current.status === 'pending' && ctx.namedDatabase && ctx.namedDatabase.key ? ctx.namedDatabase : null;
    const offer = database && database.offer ? database.offer : null;
    if (offer && offer.state === 'loading') {
      // Until the host answers, offer only the folder, and not as the primary
      // action, so no button changes under the researcher's pointer.
      return `<section class="gpi-data-consent" aria-label="${ctx.tr('Bind data source', '绑定数据源')}" aria-busy="true"><div class="gpi-data-consent-body">
        <strong>${ctx.tr('Your question names ', '你的问题指定了 ')}${ctx.esc(database.label)}</strong>
        <p>${ctx.tr(`Looking for ${database.label} data EasyICU already holds…`, `正在查找 EasyICU 中已有的 ${database.label} 数据…`)}</p>
        <div class="gpi-data-consent-actions">${folderButton(database, ctx, false)}</div>
      </div></section>`;
    }
    const recommended = offer && offer.state === 'ready' && offer.recommended && offer.recommended.source_id
      ? offer.recommended : null;
    const tied = offer && offer.state === 'ready' && !recommended
      ? (offer.choices || []).filter(row => row && row.source_id).slice(0, 4) : [];
    if (recommended) {
      return `<section class="gpi-data-consent" aria-label="${ctx.tr('Bind data source', '绑定数据源')}"><div class="gpi-data-consent-body">
        <strong>${ctx.tr('Your question names ', '你的问题指定了 ')}${ctx.esc(database.label)}</strong>
        <p>${ctx.tr(`EasyICU already holds validated ${database.label} data:`, `EasyICU 中已有一份验证过的 ${database.label} 数据：`)}</p>
        <p class="gpi-data-consent-facts">${ctx.esc(exportFacts(recommended, ctx))}</p>
        <div class="gpi-data-consent-actions">
          ${useExportButton(database, recommended, ctx, ctx.tr('Use this data', '使用这份数据'), 'btn primary')}
          ${folderButton(database, ctx, false)}
        </div>
        <small>${ctx.tr('EasyICU then proposes the research plan and prepares only the data it needs. Choosing a source does not approve analysis.', '选定后，EasyICU 会拟定研究计划，只准备计划所需的数据。选择数据源不等于批准分析。')}</small>
      </div></section>`;
    }
    if (tied.length) {
      return `<section class="gpi-data-consent" aria-label="${ctx.tr('Bind data source', '绑定数据源')}"><div class="gpi-data-consent-body">
        <strong>${ctx.tr('Your question names ', '你的问题指定了 ')}${ctx.esc(database.label)}</strong>
        <p>${ctx.tr(`EasyICU holds ${tied.length} validated ${database.label} exports and cannot tell which one this study should use.`, `EasyICU 中有 ${tied.length} 份验证过的 ${database.label} 数据，无法替你判断这项研究该用哪一份。`)}</p>
        <ul class="gpi-data-consent-choices">${tied.map(row => `<li>
          <span>${ctx.esc(exportFacts(row, ctx))}</span>
          ${useExportButton(database, row, ctx, ctx.tr('Use this one', '使用这份'), 'btn sm')}
        </li>`).join('')}</ul>
        <div class="gpi-data-consent-actions">${folderButton(database, ctx, false)}</div>
        <small>${ctx.tr('Choosing a source does not approve analysis.', '选择数据源不等于批准分析。')}</small>
      </div></section>`;
    }
    const demo = offer && offer.state === 'ready' ? offer.official_demo : null;
    if (database && demo && demo.id && hostedServer) {
      const demoOffer = demo.registered_offer || { state: 'ready', recommended: null, choices: [] };
      return renderSourceOptions(session, { ...ctx, namedDemo: { ...demo, offer: demoOffer,
        prepared: Boolean(demoOffer.recommended || demoOffer.choices.length) } });
    }
    if (database && demo && demo.id && !hostedServer) {
      const waiting = database.demoBusy;
      const pending = database.demoPending;
      return `<section class="gpi-data-consent" aria-label="${ctx.tr('Bind data source', '绑定数据源')}"><div class="gpi-data-consent-body">
        <strong>${ctx.esc(ctx.tr(`EasyICU has no ${database.label} export`, `EasyICU 中还没有 ${database.label} 导出`))}</strong>
        <p>${ctx.tr('An official demo is available separately:', '可单独选择官方 Demo：')}${ctx.esc(exportFacts(demo, ctx))}</p>
        <div class="gpi-data-consent-actions">
          <button class="btn primary" type="button" data-gpi-named-demo="${ctx.esc(demo.id)}" ${waiting || pending ? 'disabled' : ''}>${pending ? ctx.tr('Preparing…', '正在准备…') : waiting ? ctx.tr('Wait for the current response or task', '等待当前回复或任务结束') : ctx.tr('Prepare this demo and use it here', '准备此 Demo 并用于本次会话')}</button>
          <button class="btn" type="button" data-gpi-data-source-action="begin_local_selection">${ctx.tr('Choose another source', '选择其他数据源')}</button>
        </div>
        ${database.demoDirectoryRequired === demo.id ? demoDirectoryHelp(ctx, demo.id, database.demoDirectoryDestination) : ''}
        <small>${ctx.tr('Demo data only; results describe the demo. Confirming this source does not approve analysis.', '仅 Demo 数据；结果只代表此 Demo。确认数据源不等于批准分析。')}</small>
      </div></section>`;
    }
    if (database && offer && offer.state === 'ready' && hostedServer) {
      // On a hospital server the administrator prepares every source and
      // there is no folder to choose: a database the server holds no export
      // of cannot be used here, so say so instead of opening a selection
      // that cannot offer it.
      const contact = hosted.supportContact();
      return `<section class="gpi-data-consent" aria-label="${ctx.tr('Bind data source', '绑定数据源')}"><div class="gpi-data-consent-body">
        <strong>${ctx.esc(ctx.tr(`${database.label} data have not been added.`, `尚未添加 ${database.label} 数据。`))}</strong>
        <p>${ctx.esc(ctx.tr(`This conversation cannot use ${database.label}. Ask the question of a database this server holds, or ask ${contact || 'the administrator'} to add ${database.label} data.`, `本次会话无法使用 ${database.label}。可以把问题改到这台服务器上已有的数据库，或请${contact || '管理员'}添加 ${database.label} 数据。`))}</p>
        <div class="gpi-data-consent-actions">
          <button class="btn" type="button" data-gpi-data-source-action="begin_local_selection">${ctx.tr('Choose another source', '选择其他数据源')}</button>
        </div>
      </div></section>`;
    }
    if (database) {
      // The question already names this database: open its source selection
      // directly instead of asking which database to use.
      const heading = offer && offer.state === 'ready'
        ? ctx.tr(`${database.label} data have not been added.`, `尚未添加 ${database.label} 数据。`)
        : ctx.tr(`Your question names ${database.label}`, `你的问题指定了 ${database.label}`);
      return `<section class="gpi-data-consent" aria-label="${ctx.tr('Bind data source', '绑定数据源')}"><div class="gpi-data-consent-body">
        <strong>${ctx.esc(heading)}</strong>
        <p>${ctx.tr(`Choose the ${database.label} data for this conversation. EasyICU then proposes the research plan; no analysis starts yet.`, `选择本次会话要用的 ${database.label} 数据，EasyICU 随后拟定研究计划，此时不会开始分析。`)}</p>
        <div class="gpi-data-consent-actions">
          <button class="btn primary" type="button" data-gpi-data-source-action="begin_local_selection" data-gpi-data-source-database="${ctx.esc(database.key)}">${ctx.tr(`Choose ${database.label} data`, `选择 ${database.label} 数据`)}</button>
          <button class="btn" type="button" data-gpi-data-source-action="begin_local_selection">${ctx.tr('Choose another source', '选择其他数据源')}</button>
        </div>
      </div></section>`;
    }
    if (current.status === 'pending') {
      return `<section class="gpi-data-consent" aria-label="${ctx.tr('Bind data source', '绑定数据源')}"><div class="gpi-data-consent-body">
        <strong>${ctx.tr('Next, choose the data for this question', '接下来，请为这个问题选择数据源')}</strong>
        <p>${ctx.tr('Select and confirm the data. EasyICU will then propose the research plan; no analysis starts yet.', '选择并确认数据后，EasyICU 会据此拟定研究计划，此时不会开始分析。')}</p>
        <button class="btn primary" type="button" data-gpi-data-source-action="begin_local_selection">${ctx.tr('Choose data source', '选择数据源')}</button>
      </div></section>`;
    }
    if (!selectionInProgress(session)) return '';
    return `<section class="gpi-data-consent" aria-label="${ctx.tr('Data selection', '数据选择')}">
      <span class="gpi-data-consent-icon">${ctx.icon('shield', 16)}</span>
      <div class="gpi-data-consent-body">
        <strong>${ctx.tr('Data selection is open', '已打开数据选择')}</strong>
        <p>${ctx.tr('Data tools remain locked until EasyICU validates and saves the selected source.', 'EasyICU 验证并保存所选来源之前，数据工具保持锁定。')}</p>
        <div class="gpi-data-consent-actions">
          <button class="btn primary" type="button" data-gpi-data-source-action="begin_local_selection">${ctx.tr('Return to data selection', '返回数据选择')}</button>
          <button class="btn" type="button" data-gpi-data-source-action="cancel_local_selection">${ctx.tr('Leave this selection', '放弃这次选择')}</button>
        </div>
        <small>${ctx.tr('Paths stay in the EasyICU interface and are never sent to the model.', '目录路径只保留在 EasyICU 界面，不会发送给模型。')}</small>
      </div>
    </section>`;
  }

  function actionFromEvent(event) {
    const target = event && event.target && event.target.closest
      ? event.target.closest('[data-gpi-data-source-action]')
      : null;
    return target ? String(target.dataset.gpiDataSourceAction || '') : '';
  }

  // The database a card action is scoped to, when the card names one.
  function databaseFromEvent(event) {
    const target = event && event.target && event.target.closest
      ? event.target.closest('[data-gpi-data-source-action]')
      : null;
    return target ? String(target.dataset.gpiDataSourceDatabase || '') : '';
  }

  // The registered export a "use this data" action names, when it names one.
  function sourceIdFromEvent(event) {
    const target = event && event.target && event.target.closest
      ? event.target.closest('[data-gpi-data-source-action]')
      : null;
    return target ? String(target.dataset.gpiDataSourceId || '') : '';
  }

  window.EasyICU.guidedPi.declare('dataConsent', {
    authorization,
    sourceLabel,
    requiresConfirmation,
    selectionInProgress,
    matchesSourceSelection,
    renderSelectedSource,
    renderPast,
    render,
    actionFromEvent,
    databaseFromEvent,
    sourceIdFromEvent,
  });
})();
