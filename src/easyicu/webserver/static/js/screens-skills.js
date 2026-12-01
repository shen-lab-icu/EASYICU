/* Owner: desktop research Skill Hub. The catalog projects real host contracts. */
(function () {
  'use strict';
  const S = (window.SCREENS = window.SCREENS || {});
  const { esc } = window.EU_HTML;
  const workflows = () => window.EU_SKILL_WORKFLOWS;
  const implementation = () => window.EU_SKILL_IMPLEMENTATION;
  const ui = { catalogMode: 'skills', source: 'all', category: 'all', query: '', hideDisabled: false,
    selected: '', tab: 'overview', install: false, editing: '', draft: '', stages: ['conversation'],
    installEnabled: false, detail: null, loadingDetail: false, packageDetail: null,
    packageFile: '', implementationEntry: null, loadingPackage: false, busy: false, error: '', notice: '', catalogWarning: '',
    upload: null, uploadName: '', referenceFiles: {} };
  const tr = (en, zh) => window.t(en, zh);
  const api = () => window.EU_API || {};
  const registry = () => window.EU_EXTENSIONS || {};
  const capabilityRoot = () => (window.EU_CAPABILITIES || {}).capabilities || {};
  const publicationCapabilities = () => capabilityRoot().publication_skills || {};
  const methodCapabilities = () => capabilityRoot().method_skills || {};
  const builtinZh = {
    'nature-figure': {
      scope: '先确定图件要表达的核心论断，再使用已登记的源数据和代码生成承载结果的图件。',
      inputs: ['文章图件策略', '已登记的结果证据', '源数据与不确定性定义'],
      outputs: ['以论断为中心的 FigureContract', '可编辑的 SVG/PDF 及 PNG/TIFF 导出', '源数据与图件质检证据'],
      invariants: ['一句话核心论断及分图证据链', '数值图件由代码支撑；自由生成不能改变结果', '坐标轴、单位、不确定性、源数据和导出质检均可审计'],
    },
    'nature-writing': {
      scope: '按段落职责撰写面向广泛读者的科学论证，校准措辞，并精确绑定证据和文献。',
      inputs: ['研究背景', '机器生成的证据摘要', '绑定当前运行的文献摘要'],
      outputs: ['按章节组织的论文正文', '论断与证据绑定', '证据缺口、数值、文献及创新性审计'],
      invariants: ['不编造结果、引文、方法、创新性或统计量', '每段承担一项读者可理解的职责，且论断有证据支持', '术语、因果措辞与创新性表述保持审慎'],
    },
  };
  const methodSkills = () => (Array.isArray(methodCapabilities().items) ? methodCapabilities().items : []).map(row => ({
    id: `builtin:${row.id}`, name: row.id,
    title: window.EU_LANG === 'zh' ? row.title_zh : row.title,
    description: window.EU_LANG === 'zh' ? row.description_zh : row.description,
    category: window.EU_LANG === 'zh' ? row.category_zh : row.category,
    source: 'builtin', kind: 'method', skillLayer: row.layer || 'research_workflow', enabled: !!row.enabled, toggleable: false,
    version: row.version, capabilityId: row.capability_id, actionIds: row.action_ids || [],
    includedModuleIds: row.included_module_ids || [],
    notFor: row.not_for || [],
    executionMode: row.execution_mode, claimCeiling: row.claim_ceiling,
    scope: row.scope || '', inputs: row.inputs || [], outputs: row.outputs || [],
    diagnostics: row.diagnostics || [], prompt: window.EU_LANG === 'zh' ? row.prompt_zh : row.prompt,
    useAction: row.use_action || null,
  }));
  const methodComponents = () => (Array.isArray(methodCapabilities().components) ? methodCapabilities().components : []).map(row => ({
    id: `builtin:${row.id}`, name: row.id,
    title: window.EU_LANG === 'zh' ? row.title_zh : row.title,
    description: window.EU_LANG === 'zh' ? row.description_zh : row.description,
    category: window.EU_LANG === 'zh' ? row.category_zh : row.category,
    source: 'builtin', kind: 'method_component', enabled: !!row.enabled, toggleable: false,
    version: row.version, methodFamily: row.method_family, methodKey: row.method_key,
    tier: row.tier, implementation: row.implementation,
    executionMode: row.execution_mode, claimCeiling: row.claim_ceiling,
    outputs: row.outputs || [], reportingItems: row.reporting_items || [], kernelModules: row.kernel_modules || [],
    prompt: window.EU_LANG === 'zh' ? row.prompt_zh : row.prompt,
  }));
  const publicationSkills = () => (Array.isArray(publicationCapabilities().items) ? publicationCapabilities().items : []).map(row => ({
    id: `builtin:${row.id}`, name: row.id, title: row.id === 'nature-figure'
      ? tr('Evidence figures', '证据图件') : tr('Evidence writing', '证据写作'),
    description: row.id === 'nature-figure'
      ? tr('Plan a claim-first figure and render numerical results from registered data and code.', '先确定图件论断，再由已登记的数据和代码生成数值结果图。')
      : tr('Build manuscript claims with explicit evidence and literature bindings.', '围绕证据与文献组织论文论断。'),
    category: row.stage === 'Figure' ? tr('Figures', '图件') : tr('Writing', '写作'),
    source: 'builtin', kind: 'publication', skillLayer: 'analysis_module', enabled: !!row.enabled, settingKey: row.setting_key, toggleable: true,
    version: row.version,
    scope: window.EU_LANG === 'zh' && builtinZh[row.id] ? builtinZh[row.id].scope : row.scope,
    inputs: window.EU_LANG === 'zh' && builtinZh[row.id] ? builtinZh[row.id].inputs : row.inputs || [],
    outputs: window.EU_LANG === 'zh' && builtinZh[row.id] ? builtinZh[row.id].outputs : row.outputs || [],
    invariants: window.EU_LANG === 'zh' && builtinZh[row.id] ? builtinZh[row.id].invariants : row.invariants || [],
    executor: row.executor || '',
  }));
  const builtins = () => [...methodSkills(), ...methodComponents(), ...publicationSkills()];
  const userSkills = () => (Array.isArray(registry().skills) ? registry().skills : []).map(row => ({
    ...row, id: `user:${row.name}`, title: row.name,
    copiedFrom: row.source && typeof row.source === 'object' ? String(row.source.builtin_id || '') : '',
    sourceUpdated: row.source_updated === true, category: row.category || ((row.stages || []).includes('writing')
      ? tr('Writing', '写作') : tr('Conversation', '对话')), source: 'user', skillLayer: 'analysis_module',
  }));
  const allSkills = () => [...builtins(), ...userSkills()];
  // A copied Skill names the built-in it came from by that Skill's current title.
  const copiedFromTitle = skill => (methodSkills().concat(methodComponents()).find(row => row.name === skill.copiedFrom) || {}).title || skill.copiedFrom;
  const copiedFromLabel = skill => tr(`Copied from ${copiedFromTitle(skill)}`, `复制自「${copiedFromTitle(skill)}」`);
  const selectedSkill = () => allSkills().find(item => item.id === ui.selected);
  const date = value => value ? new Date(value).toLocaleDateString(window.EU_LANG === 'zh' ? 'zh-CN' : 'en-US') : '';
  const list = values => `<ul>${(values || []).map(value => `<li>${esc(value)}</li>`).join('')}</ul>`;
  const instructionHtml = text => {
    const owner = window.EasyICU && window.EasyICU.guidedPi
      && window.EasyICU.guidedPi.optional('markdown');
    return owner && typeof owner.render === 'function'
      ? owner.render(text) : `<pre>${esc(text)}</pre>`;
  };
  const sourceLabel = source => source === 'user' ? tr('Created by you', '我创建的') : tr('Built into EasyICU', 'EasyICU 内置');
  const executionLabel = skill => skill.executionMode === 'owner_projection'
    ? tr('Opens the data or definition owner', '打开数据或定义工具') : skill.executionMode === 'deterministic_host'
      ? tr('Computed by EasyICU', '由 EasyICU 直接计算') : tr('Model-written code, checked by EasyICU', '模型编写代码，EasyICU 核验');
  const ceilingLabel = skill => skill.claimCeiling === 'reportable'
    ? tr('Report use after review', '审查后可用于报告') : tr('Analysis only', '仅分析级');
  const catalogEvidence = () => `<p class="eusk-binding">${tr('This catalog describes registered capabilities and expected outputs. Acceptance for your research question and database is determined from each run’s evidence.', '目录描述已登记能力与预期输出；您的研究问题和数据库是否通过验收，以实际运行证据为准。')}</p>`;
  const tierLabel = skill => ({ primary: tr('Primary method', '主要方法'),
    standard_supporting: tr('Supporting method', '配套方法'), exploratory: tr('Exploratory method', '探索方法') }[skill.tier] || skill.tier || '');
  const methodFamilySpecs = () => [
    ['data_preparation', tr('Data preparation', '数据预处理')],
    ['descriptive', tr('Descriptive', '描述性研究')],
    ['association', tr('Association', '关联分析')],
    ['time_to_event', tr('Survival', '生存分析')],
    ['prediction', tr('Prediction', '预测模型')],
    ['causal_emulation', tr('Causal inference', '因果推断')],
    ['phenotyping', tr('Phenotyping', '表型与亚型')],
    ['cross_database', tr('Evidence synthesis', '证据合成')],
  ];
  const familyName = family => (methodFamilySpecs().find(([key]) => key === family) || [])[1] || family;
  // Data-definition and planning Skills carry a working tool (screens-skills-tools.js).
  const TOOL_LAYERS = new Set(['data_definition', 'planning_aid']);
  const isTool = skill => skill.kind === 'method' && TOOL_LAYERS.has(skill.skillLayer);
  const tools = () => window.EU_SKILL_TOOLS || null;
  const layerLabel = skill => skill.skillLayer === 'analysis_module' ? tr('Single analysis', '单项分析')
    : TOOL_LAYERS.has(skill.skillLayer) ? tr('Tool', '工具') : tr('Complete study', '完整研究');

  function rail() {
    if (window.EU_DESKTOP_MODULE_SHELL) return window.EU_DESKTOP_MODULE_SHELL.rail('skills');
    return `<nav class="eusk-rail" aria-label="${tr('Main navigation', '主导航')}">
      <button type="button" class="eusk-brand" data-sk-route="guided" title="EasyICU" aria-label="EasyICU">${icon('spark', 19)}</button>
      <button type="button" data-sk-route="guided" title="${tr('Projects', '项目')}" aria-label="${tr('Projects', '项目')}">${icon('folder', 19)}<span>${tr('Projects', '项目')}</span></button>
      <button type="button" class="active" aria-current="page" title="${tr('Skills', '技能')}" aria-label="${tr('Skills', '技能')}">${icon('layers', 19)}<span>${tr('Skills', '技能')}</span></button>
      <button type="button" data-sk-route="extraction" title="${tr('Data', '数据')}" aria-label="${tr('Data', '数据')}">${icon('grid', 19)}<span>${tr('Data', '数据')}</span></button>
      <div class="eusk-rail-spacer"></div>
      <button type="button" data-sk-route="settings" title="${tr('Settings', '设置')}" aria-label="${tr('Settings', '设置')}">${icon('gear', 18)}<span>${tr('Settings', '设置')}</span></button>
    </nav>`;
  }
  function catalog() {
    const workflowEntries = methodSkills().filter(item => item.skillLayer === 'research_workflow');
    const analysisModuleEntries = methodSkills().filter(item => item.skillLayer === 'analysis_module');
    const toolEntries = methodSkills().filter(isTool);
    const publicationEntries = publicationSkills();
    const personalEntries = userSkills();
    const methodEntries = methodComponents();
    const skillEntries = [...workflowEntries, ...analysisModuleEntries, ...toolEntries, ...publicationEntries, ...personalEntries];
    // Every tab shares one header and the tab bar sits in the same place;
    // only the controls under the tabs belong to the active tab.
    const top = `${head()}${modeTabs(skillEntries.length, methodEntries.length, workflowEntries.length)}`;
    if (ui.catalogMode === 'workflows' && workflows()) return `${top}${workflows().render(workflows().payload(), undefined, allSkills())}`;
    const all = ui.catalogMode === 'methods' ? methodEntries : skillEntries;
    const categories = [...new Set(all.map(item => item.category))].sort((a, b) => a.localeCompare(b));
    const query = ui.query.trim().toLocaleLowerCase();
    const eligible = all.filter(item => !ui.hideDisabled || item.enabled);
    const filtered = eligible.filter(item => (ui.source === 'all' || item.source === ui.source)
      && (ui.category === 'all' || item.category === ui.category)
      && (!query || [item.name, item.title, item.description, item.category, item.scope].some(value => String(value || '').toLocaleLowerCase().includes(query))));
    const counts = { all: all.length, user: all.filter(item => item.source === 'user').length,
      builtin: all.filter(item => item.source === 'builtin').length };
    const plannedCount = Number(methodCapabilities().planned_method_count || 0);
    const builtinGroups = [
      ['workflow', 'builtin', tr('Complete studies', '完整研究')],
      ['module', 'builtin', tr('Single analyses', '单项分析')],
      ['tools', 'builtin', tr('Data and planning', '数据与规划')],
      ['publication', 'builtin', tr('Writing and figures', '写作与图件')],
    ];
    const groupSpecs = ui.catalogMode === 'methods'
      ? methodFamilySpecs().map(([family, heading]) => [`component:${family}`, 'builtin', heading])
      : ui.source === 'user' ? [['user', 'user', tr('Created by you', '我创建的')]]
        : ui.source === 'builtin' ? builtinGroups
          : [...builtinGroups, ['user', 'user', tr('Created by you', '我创建的')]];
    const cards = groupSpecs.map(([group, source, heading]) => {
      const rows = filtered.filter(item => item.source === source && (group === 'workflow' ? item.kind === 'method' && item.skillLayer === 'research_workflow'
        : group === 'module' ? item.kind === 'method' && item.skillLayer === 'analysis_module'
        : group === 'tools' ? isTool(item)
        : group.startsWith('component:') ? item.kind === 'method_component' && item.methodFamily === group.slice(10)
          : group === 'publication' ? item.kind === 'publication' : true));
      if (!rows.length) return '';
      return `<section class="eusk-group"><h2>${heading} <small>${rows.length}</small></h2>
        <div class="eusk-grid">${rows.map(item => `<article class="eusk-card ${item.enabled ? '' : 'disabled'}">
          <button type="button" class="eusk-card-open" data-sk-open="${esc(item.id)}" aria-label="${tr('Inspect skill', '查看技能')} ${esc(item.title)}">
            <strong>${esc(item.title)}</strong><small>${esc(item.category)}</small><p>${esc(item.description)}</p>
          </button><div class="eusk-card-foot"><span>${esc(source === 'user' ? (item.copiedFrom ? copiedFromLabel(item) + (item.sourceUpdated ? tr(' · source updated', ' · 原技能已更新') : '') : date(item.updated_at)) : isTool(item) ? '' : item.kind === 'method' ? ceilingLabel(item) : item.kind === 'method_component' ? tierLabel(item) : '')}</span>
          <span class="eusk-state ${item.enabled ? 'on' : ''}">${item.enabled ? tr('Enabled', '已启用') : tr('Off', '未启用')}</span></div>
        </article>`).join('')}</div></section>`;
    }).join('');
    return `${top}
      <label class="eusk-search">${icon('search', 17)}<input data-sk-search type="search" aria-label="${ui.catalogMode === 'methods' ? tr('Search modules', '搜索模块') : tr('Search research skills', '搜索研究技能')}" placeholder="${ui.catalogMode === 'methods' ? tr('Search modules…', '搜索模块…') : tr('Search research skills…', '搜索研究技能…')}" value="${esc(ui.query)}" autocomplete="off"></label>
      <div class="eusk-filters"><span class="eusk-filter-label">${tr('SOURCE', '来源')}</span>
      ${[['all', tr('All', '全部')], ['user', tr('Mine', '我的')], ['builtin', tr('EasyICU', 'EasyICU')]].map(([key, label]) =>
        `<button type="button" class="eusk-pill ${ui.source === key ? 'active' : ''}" data-sk-source="${key}" aria-pressed="${ui.source === key}">${label} <span>${counts[key]}</span></button>`).join('')}
      <label class="eusk-category"><span class="shell-sr-only">${tr('Category', '类别')}</span><select data-sk-category><option value="all">${tr('All categories', '全部类别')}</option>${categories.map(category => `<option value="${esc(category)}" ${ui.category === category ? 'selected' : ''}>${esc(category)}</option>`).join('')}</select></label>
      <label class="eusk-hide"><input type="checkbox" data-sk-hide ${ui.hideDisabled ? 'checked' : ''}> ${tr('Hide disabled', '隐藏未启用')}</label></div>
      ${ui.catalogMode === 'methods' && plannedCount ? `<p class="eusk-catalog-summary">${tr(`${plannedCount} planned methods are not listed yet.`, `另有 ${plannedCount} 个规划中的方法尚未上架。`)}</p>` : ''}
      ${cards || `<div class="eusk-empty"><strong>${tr('Nothing matches', '没有匹配的技能')}</strong><p>${tr('Try a different source, category, or search term.', '试试其他来源、类别或关键词。')}</p></div>`}`;
  }
  function head() {
    // Imported skills land in the signed-in user's own instance, hosted too.
    const createMenu = `
      <details class="eusk-create-menu" data-popover-menu><summary class="eusk-new">${icon('plus', 15)} ${tr('New skill', '新建技能')}</summary><div role="menu">
        <button type="button" role="menuitem" data-sk-upload aria-label="${tr('Import skill', '导入技能')}"><span>${icon('file', 16)}</span><span><strong>${tr('Import skill', '导入技能')}</strong><small>${tr('SKILL.md, folder or ZIP', 'SKILL.md、文件夹或 ZIP')}</small></span></button>
        <button type="button" role="menuitem" data-sk-create-with aria-label="${tr('Create with EasyICU', '使用 EasyICU 开发')}"><span>${icon('spark', 16)}</span><span><strong>${tr('Create with EasyICU', '使用 EasyICU 开发')}</strong><small>${tr('Open a new task with a Skill Builder draft', '在新任务中打开技能开发草稿')}</small></span></button>
      </div></details>`;
    const title = { workflows: tr('Research workflows', '研究流程'), methods: tr('Modules', '模块') }[ui.catalogMode] || tr('Skills', '技能');
    return `<div class="eusk-head"><div><span class="eusk-eyebrow">${tr('SKILL HUB', '技能中心')}</span><h1>${title}</h1></div>${createMenu}</div>`;
  }
  function modeTabs(skills, methods, studies) {
    return `<div class="eusk-mode-tabs" role="tablist" aria-label="${tr('Catalog level', '目录层级')}">${[
      ['workflows', tr('Research workflows', '研究流程'), studies], ['skills', tr('Skills', '技能'), skills],
      ['methods', tr('Modules', '模块'), methods],
    ].map(([mode, title, count]) => `<button type="button" role="tab" aria-selected="${ui.catalogMode === mode}" data-sk-mode="${mode}">${title} <span>${count}</span></button>`).join('')}</div><p class="eusk-catalog-summary">${tr('Workflows show the structure of a whole study; skills are callable capabilities for whole studies or individual tasks; modules are method components. Start with your research question if you are unsure.', '研究流程展示整项研究结构，技能是可调用的完整研究或单项能力，模块是方法组件。不确定从哪里开始时，先描述研究问题。')}</p>`;
  }
  function detail() {
    const skill = selectedSkill();
    if (!skill) { ui.selected = ''; return catalog(); }
    const user = skill.source === 'user';
    const method = skill.kind === 'method' || skill.kind === 'method_component';
    const component = skill.kind === 'method_component';
    const workflow = skill.kind === 'method' && skill.skillLayer === 'research_workflow';
    const incomplete = method && ui.packageDetail && ui.packageDetail.skill_id === skill.name
      && ui.packageDetail.implementation && ui.packageDetail.implementation.mode === 'unavailable';
    const detail = user && ui.detail && ui.detail.name === skill.name ? ui.detail : null;
    const masterOff = !user && (method ? methodCapabilities().enabled === false : publicationCapabilities().enabled === false);
    // The administrator owns skill state on a hosted instance: show it, offer no toggle.
    const stateOnly = method || Boolean(window.EasyICU?.guidedPi?.optional('hosted')?.active());
    return `<button type="button" class="eusk-back" data-sk-back>← ${skill.kind === 'method_component' ? tr('Back to modules', '返回模块') : tr('Back to skills', '返回技能目录')}</button>
      <div class="eusk-detail-head"><div><span class="eusk-eyebrow">${esc(skill.category)} · ${skill.kind === 'method' ? layerLabel(skill) : skill.kind === 'method_component' ? tr('Module', '模块') : user && skill.copiedFrom ? copiedFromLabel(skill) : sourceLabel(skill.source)}</span>
      <h1>${esc(skill.title)}</h1><p>${esc(skill.description)}</p><small>${esc(user ? date(skill.updated_at) : skill.version)}</small>${user && skill.sourceUpdated ? `<p class="eusk-source-note">${tr('The original Skill has changed; your copy stays as it is.', '原技能已更新，你的副本保持不变。')} <button type="button" data-sk-open="builtin:${esc(skill.copiedFrom)}">${tr('View the original', '查看原技能')}</button></p>` : ''}</div>
      <div class="eusk-detail-actions">${stateOnly
        ? `<span class="eusk-state-button ${skill.enabled && !incomplete ? 'on' : ''}" aria-label="${incomplete ? tr('Implementation incomplete', '实现待补齐') : skill.enabled ? tr('Available', '可用') : tr('Unavailable', '不可用')}">${incomplete ? tr('Implementation incomplete', '实现待补齐') : skill.enabled ? '✓ ' + tr('Available', '可用') : tr('Unavailable', '不可用')}</span>`
        : `<button type="button" class="eusk-state-button ${skill.enabled ? 'on' : ''}" data-sk-toggle="${esc(skill.id)}" ${ui.busy || masterOff ? 'disabled' : ''}>${skill.enabled ? '✓ ' + tr('Enabled', '已启用') : tr('Enable', '启用')}</button>`}
      <button type="button" class="eusk-use" data-sk-use="${esc(skill.id)}" ${skill.enabled ? '' : 'disabled'}>${incomplete ? tr('Discuss in new task', '在新任务中讨论') : skill.useAction && skill.useAction.owner === 'data_extraction' ? tr('Open Data Extraction', '打开数据提取') : workflow ? tr('Start workflow', '启动工作流') : method || (user && skill.enabled && skill.stages.includes('conversation')) ? tr('Use in new task', '在新任务中使用') : tr('Ask in new task', '在新任务中询问')} ↗</button>
      ${method ? `<button type="button" class="eusk-copy" data-sk-copy="${esc(skill.id)}" ${ui.busy ? 'disabled' : ''}>${tr('Copy to my skills', '复制为我的技能')}</button>` : ''}
      ${user ? `<details class="eusk-actions-menu" data-popover-menu><summary aria-label="${tr('Skill actions', '技能操作')}">···</summary><div><button type="button" data-sk-edit-with aria-label="${tr('Edit with EasyICU', '使用 EasyICU 修订')}">${tr('Edit with EasyICU', '使用 EasyICU 修订')}</button><button type="button" data-sk-edit aria-label="${tr('Edit SKILL.md directly', '直接编辑 SKILL.md')}">${tr('Edit SKILL.md', '直接编辑 SKILL.md')}</button><button type="button" data-sk-download aria-label="${tr('Export ZIP', '导出 ZIP')}">${tr('Export ZIP', '导出 ZIP')}</button><button type="button" data-sk-remove aria-label="${tr('Remove skill', '移除技能')}">${tr('Remove skill', '移除技能')}</button></div></details>` : ''}</div></div>
      <div class="eusk-tabs" role="tablist"><button type="button" role="tab" aria-selected="${ui.tab === 'overview'}" data-sk-tab="overview">${tr('Overview', '概览')}</button>${method && implementation() ? `<button type="button" role="tab" aria-selected="${ui.tab === 'implementation'}" data-sk-tab="implementation">${tr('Implementation / functions', '实现 / 函数')}</button>` : ''}<button type="button" role="tab" aria-selected="${ui.tab === 'files'}" data-sk-tab="files">${tr('Files', '文件')}</button></div>
      ${ui.tab === 'implementation' && method && implementation() ? `<div class="eusk-detail-body">${ui.loadingPackage ? `<p>${tr('Loading implementation…', '正在读取实现…')}</p>` : implementation().render(ui.packageDetail, ui.implementationEntry)}</div>` : ui.tab === 'files' ? `<div class="eusk-detail-body">${method ? methodPackage(skill, component) : user ? `<div class="eusk-file-row">${icon('file', 15)} SKILL.md <small>${skill.size_bytes || 0} B</small></div>
        ${ui.loadingDetail ? `<p>${tr('Loading the reviewed file…', '正在读取已审阅文件…')}</p>` : detail
          ? `<div class="eusk-file-preview"><h2>SKILL.md</h2><pre>${esc(detail.skill_md || '')}</pre>${Object.entries(detail.reference_files || {}).map(([path, text]) => `<h2>${esc(path)}</h2><pre>${esc(text)}</pre>`).join('')}</div>`
          : `<p>${tr('This file could not be read.', '无法读取这个文件。')}</p>`}`
        : `<div class="eusk-empty"><strong>${tr('Host contract', '内置契约')}</strong><p>${tr('This built-in capability is implemented in EasyICU code and has no installable SKILL.md package.', '此内置能力由 EasyICU 代码实现，没有可安装的 SKILL.md 文件包。')}</p></div>`}</div>`
      : method ? `<div class="eusk-detail-body">${isTool(skill) && tools() ? tools().html(skill.name) : ''}${methodOverview(skill, component)}</div>`
      : `<div class="eusk-detail-body">${user ? '' : catalogEvidence()}<h2>${tr('When to use', '适用场景')}</h2><p>${esc(user ? skill.description : skill.scope)}</p>
        ${user ? `<div class="eusk-contract"><div><h3>${tr('Activation stages', '启用阶段')}</h3>${list(skill.stages)}</div><div><h3>${tr('Version', '版本')}</h3><code>sha256:${esc(String(skill.digest || '').slice(0, 16))}</code></div></div>`
          : `<div class="eusk-contract"><div><h3>${tr('Inputs', '输入')}</h3>${list(skill.inputs)}</div><div><h3>${tr('Outputs', '输出')}</h3>${list(skill.outputs)}</div><div><h3>${tr('Evidence rules', '证据规则')}</h3>${list(skill.invariants)}</div></div>`}
        ${user ? ui.loadingDetail ? `<p>${tr('Loading reviewed instructions…', '正在读取已审阅指令…')}</p>`
          : detail ? `<section class="eusk-skill-instructions"><h2>${tr('Instructions', '技能说明')}</h2>${instructionHtml(detail.instructions)}</section>`
            : `<p>${tr('Instructions are unavailable.', '技能说明暂不可用。')}</p>` : ''}
        <p class="eusk-binding">${masterOff ? tr('The built-in Skill master switch is off in Settings.', '内置技能总开关已在设置中关闭。') + ' ' : ''}${tr('Changes apply to newly created sessions and runs; existing frozen sessions keep their original skill set.', '启用状态对新建会话和运行生效；已有会话保留原来固化的技能集合。')}</p></div>`}`;
  }
  function packageMarkdown(content) {
    return String(content || '').replace(/^---\s*\n[\s\S]*?\n---\s*(?:\n|$)/, '');
  }
  function methodOverview(skill, component) {
    if (ui.loadingPackage) return `<div class="eusk-document-loading"><span></span><p>${tr('Loading the reviewed SKILL.md…', '正在读取已审阅的 SKILL.md…')}</p></div>`;
    const pkg = ui.packageDetail && ui.packageDetail.skill_id === skill.name ? ui.packageDetail : null;
    const files = pkg && Array.isArray(pkg.files) ? pkg.files : [];
    const preferred = pkg && pkg.overview_paths && pkg.overview_paths[window.EU_LANG === 'zh' ? 'zh' : 'en'];
    const main = files.find(file => file.path === preferred) || files.find(file => file.path === 'SKILL.md') || null;
    if (!main) return `${catalogEvidence()}<div class="eusk-package-fallback">${methodContract(skill, component)}</div>`;
    const markdown = workflows() ? workflows().overviewMarkdown(main.content) : main.content;
    if (implementation()) {
      const exclusions = Array.isArray(pkg.not_for) ? pkg.not_for : [];
      const notFor = exclusions.length ? `<section><h2>${tr('When not to use', '何时不适用')}</h2>${linkSiblings(exclusions.map(item => {
        const sibling = item.sibling_skill_id && methodSkills().find(row => row.name === item.sibling_skill_id);
        return `- ${tr(item.situation_en, item.situation_zh)}${sibling ? ` → ${sibling.title}` : ''}`;
      }).join('\n'), pkg)}</section>` : '';
      return `${implementation().overview(pkg, skill, instructionHtml)}${implementation().preview(pkg)}${notFor}${workflows() ? workflows().sections(workflows().find(skill.name)) : ''}`;
    }
    return `${catalogEvidence()}${workflows() ? workflows().sections(workflows().find(skill.name)) : ''}<article class="eusk-rendered-markdown eusk-overview-document" data-sk-overview-source="${esc(main.path)}">${linkSiblings(packageMarkdown(markdown), pkg)}</article>`;
  }
  // A guide's "when not to use" line names the Skill that fits instead; that
  // name opens it. Lines the guide words differently stay plain text.
  function linkSiblings(markdown, pkg) {
    const links = [];
    const text = (Array.isArray(pkg.not_for) ? pkg.not_for : []).reduce((out, item) => {
      const sibling = item && item.sibling_skill_id ? methodSkills().find(row => row.name === item.sibling_skill_id) : null;
      const situation = item && tr(item.situation_en, item.situation_zh);
      const line = sibling ? `- ${situation} → ${sibling.title}` : '';
      if (!line || !out.includes(line)) return out;
      links.push(`<button type="button" class="eusk-sibling" data-sk-open="${esc(sibling.id)}">${esc(sibling.title)}</button>`);
      return out.replace(line, `- ${situation} → EUSKSIBLING${links.length - 1}X`);
    }, markdown);
    return links.reduce((html, link, index) => html.replace(`EUSKSIBLING${index}X`, link), instructionHtml(text));
  }
  function methodContract(skill, component) {
    return `<div class="eusk-method-summary"><div><span>${component ? tr('Method family', '方法族') : tr('Capability', '能力')}</span>${component ? `<strong>${esc(familyName(skill.methodFamily))}</strong>` : `<code>${esc(skill.capabilityId)}</code>`}</div><div><span>${tr('Execution', '执行方式')}</span><strong>${esc(executionLabel(skill))}</strong></div><div><span>${component ? tr('Method role', '方法角色') : tr('Use of results', '结果用途')}</span><strong>${esc(component ? tierLabel(skill) : ceilingLabel(skill))}</strong></div></div>
      ${!component && skill.inputs.length ? `<h2>${tr('Inputs', '输入')}</h2>${list(skill.inputs)}` : ''}<h2>${component ? tr('Implementation', '实现') : tr('Methods used', '使用的方法')}</h2>${component ? list([...new Set([skill.methodKey, ...skill.kernelModules])]) : skill.actionIds.length ? list(skill.actionIds) : `<p>${tr('This study runs through its own EasyICU capability.', '这项研究由 EasyICU 的对应能力直接运行。')}</p>`}
      ${!component && skill.notFor.length ? `<h2>${tr('When not to use', '何时不适用')}</h2>${list(skill.notFor.map(item => tr(item.situation_en, item.situation_zh)))}` : ''}
      <h2>${component ? tr('Reporting items', '报告规范条目') : tr('Required checks', '必做检查')}</h2>${list(component ? skill.reportingItems : skill.diagnostics)}${skill.skillLayer === 'research_workflow' ? `<h2>${tr('Included single analyses', '包含的单项分析')}</h2>${skill.includedModuleIds.length ? list(skill.includedModuleIds.map(id => (methodSkills().find(row => row.id === `builtin:${id}`) || {}).title || id)) : `<p>${tr('None by default.', '默认不包含。')}</p>`}` : ''}<h2>${tr('Outputs', '产出')}</h2>${list(skill.outputs)}`;
  }
  function methodPackage(skill, component) {
    if (ui.loadingPackage) return `<p>${tr('Loading the reviewed package…', '正在读取已审阅技能包…')}</p>`;
    const pkg = ui.packageDetail && ui.packageDetail.skill_id === skill.name ? ui.packageDetail : null;
    if (!pkg) return methodContract(skill, component);
    const files = Array.isArray(pkg.files) ? pkg.files : [];
    const preferred = pkg.overview_paths && pkg.overview_paths[window.EU_LANG === 'zh' ? 'zh' : 'en'];
    const active = files.find(file => file.path === ui.packageFile) || files.find(file => file.path === preferred) || files.find(file => file.path === 'SKILL.md') || files[0] || null;
    const groups = files.reduce((result, file) => {
      const parts = String(file.path || '').split('/');
      const folder = parts.length > 1 ? parts[0] : 'root';
      // A host excerpt is named by its dotted module path; the tree shows the
      // module's own file name and keeps the full path in the tooltip.
      const name = parts[parts.length - 1];
      const displayName = folder === 'implementation' ? name.replace(/\.py$/, '').split('.').pop() + '.py' : name;
      (result[folder] = result[folder] || []).push({ ...file, displayName });
      return result;
    }, {});
    const order = ['root', 'references', 'scripts', ...Object.keys(groups).filter(key => !['root', 'references', 'scripts'].includes(key))];
    const tree = order.filter(folder => groups[folder] && groups[folder].length).map(folder => `<section class="eusk-package-group"><h3>${folder === 'root' ? tr('Package file', '主文件') : `${icon('folder', 14)} ${esc(folder)}`}</h3>${groups[folder].map(file => `<button type="button" class="${active && active.path === file.path ? 'active' : ''}" data-sk-package-file="${esc(file.path)}" title="${esc(file.path)}">${icon('file', 15)}<span>${esc(file.displayName)}</span><small>${Number(file.size_bytes || 0)} B</small></button>`).join('')}</section>`).join('');
    const renderedMarkdown = active ? packageMarkdown(active.content) : '';
    const activeBody = active && String(active.language || '').toLocaleLowerCase() === 'markdown'
      ? `<div class="eusk-rendered-markdown">${instructionHtml(renderedMarkdown)}</div>`
      : active ? implementation() ? implementation().filePreview(active) : `<pre>${esc(active.content || '')}</pre>` : '';
    const fileKind = active && (active.role === 'host_implementation' || active.path.startsWith('implementation/'))
      ? tr('Read-only excerpts from EasyICU source; original line numbers are shown. This file is not a standalone script.', 'EasyICU 源码的只读摘录，保留原始行号；此文件不能作为独立脚本运行。')
      : active && active.path.startsWith('scripts/') ? tr('Packaged reference script. View its inputs and usage in the guide.', '技能包参考脚本，输入与使用方式见说明。') : '';
    return `<div class="eusk-package-note"><strong>${tr('Read-only built-in package', '只读内置技能包')}</strong><span>sha256:${esc(String(pkg.package_sha256 || '').slice(0, 16))}</span><p>${tr('The guide and references are complete documents. implementation contains read-only source excerpts; scripts, when present, contains reference scripts.', '说明与 references 保留完整文档。implementation 保存只读源码摘录；scripts（如有）保存参考脚本。')}</p></div>
      <div class="eusk-package-layout"><nav class="eusk-package-files" aria-label="${tr('Skill package files', '技能包文件')}"><div class="eusk-package-tree-head">${tr('Package files', '技能包文件')} <span>${files.length}</span></div>${tree}</nav>
      ${active ? `<div class="eusk-file-preview"><h2>${esc(active.path)} <small>${esc(active.language || '')}</small></h2>${fileKind ? `<p class="eusk-file-kind">${fileKind}</p>` : ''}${activeBody}</div>` : `<p>${tr('The package has no readable files.', '技能包没有可读取的文件。')}</p>`}</div>`;
  }
  function installer() {
    return `<button type="button" class="eusk-back" data-sk-cancel>← ${tr('Back to skills', '返回技能目录')}</button>
      <div class="eusk-head"><div><span class="eusk-eyebrow">${tr('SKILL HUB', '技能中心')}</span><h1>${ui.editing ? tr('Edit SKILL.md', '编辑 SKILL.md') : tr('Upload a skill', '上传技能')}</h1><p>${tr('Import instructions and text references for your workspace. Review before enabling in a new conversation.', '导入指令与文字参考资料到自己的工作区，审阅后再对新会话启用。')}</p></div></div>
      <div class="eusk-install"><div class="eusk-upload-note"><span>${icon('file', 18)}</span><div><strong>${tr('SKILL.md and references', 'SKILL.md 与参考资料')}</strong><p>${tr('Main file: 12 KB; unpacked package: 48 KB / 64 entries; ZIP: 256 KB. Only references/*.md and *.txt are kept. Scripts are ignored.', '主文件限 12 KB；解包限 48 KB、64 项；ZIP 限 256 KB。仅保留 references 中的 .md、.txt，忽略脚本。')}</p></div></div>
      ${ui.editing ? '' : `<label>${tr('Select SKILL.md or ZIP', '选择 SKILL.md 或 ZIP')}<input type="file" accept=".md,.zip" data-sk-file></label>
      <label>${tr('Or select a folder', '或选择文件夹')}<input type="file" webkitdirectory multiple data-sk-folder></label>`}
      ${ui.uploadName ? `<p role="status">${esc(ui.uploadName)} · ${tr('Import disabled, then review in My skills.', '导入后默认未启用，请在「我的技能」审阅。')}</p>` : ''}
      <p>${tr('Optional category: add category: Clinical Research to the SKILL.md frontmatter.', '可在 SKILL.md 的 frontmatter 中写 category: Clinical Research，供目录分类。')}</p>
      <label>${tr('Or paste its complete content', '或粘贴完整内容')}<textarea data-sk-draft ${ui.upload ? 'disabled' : ''} rows="12" maxlength="12000" spellcheck="false" placeholder="---&#10;name: concise-writing&#10;description: Keep scientific prose concise.&#10;category: Clinical Research&#10;---&#10;Instructions…">${esc(ui.draft)}</textarea></label>
      <fieldset><legend>${tr('Workflow stages', '工作流阶段')}</legend><label><input type="checkbox" data-sk-stage="conversation" ${ui.stages.includes('conversation') ? 'checked' : ''}> ${tr('Conversation', '对话')}</label><label><input type="checkbox" data-sk-stage="writing" ${ui.stages.includes('writing') ? 'checked' : ''}> ${tr('Writing', '写作')}</label></fieldset>
      ${Object.entries(ui.referenceFiles).map(([path, text]) => `<label>${esc(path)}<textarea data-sk-reference="${esc(path)}" rows="6" maxlength="48000" spellcheck="false">${esc(text)}</textarea></label>`).join('')}
      <label><input type="checkbox" data-sk-install-enabled ${ui.installEnabled ? 'checked' : ''}> ${tr('Enable after installation', '安装后启用')}</label>
      <div class="eusk-install-foot"><button type="button" data-sk-cancel>${tr('Cancel', '取消')}</button><button type="button" class="eusk-new" data-sk-install ${ui.busy ? 'disabled' : ''}>${ui.busy ? tr('Saving…', '保存中…') : ui.editing ? tr('Save skill', '保存技能') : tr('Install skill', '安装技能')}</button></div></div>`;
  }
  function renderContent() {
    syncCatalogAddress();
    const content = `
      ${ui.catalogWarning ? `<div class="eusk-message error" role="alert">${esc(ui.catalogWarning)} <button type="button" data-sk-retry>${tr('Retry', '重试')}</button></div>` : ''}
      ${ui.error ? `<div class="eusk-message error" role="alert">${esc(ui.error)}</div>` : ''}
      ${ui.notice ? `<div class="eusk-message" role="status">${esc(ui.notice)}</div>` : ''}
      ${ui.install ? installer() : ui.selected ? detail() : catalog()}
    `;
    if (window.EU_DESKTOP_MODULE_SHELL) return window.EU_DESKTOP_MODULE_SHELL.render({
      active: 'skills', shellClass: 'eusk-shell', mainClass: 'eusk-main', innerClass: 'eusk-main-inner',
      label: tr('Research skills', '研究技能'), content,
    });
    return `<div class="eusk-shell">${rail()}<main class="eusk-main"><div class="eusk-main-inner">${content}</div></main></div>`;
  }
  async function hydrate() {
    ui.catalogWarning = '';
    const requests = [];
    if (api().loadCapabilities) requests.push(api().loadCapabilities());
    if (api().loadExtensions) requests.push(api().loadExtensions());
    if (workflows()) requests.push(workflows().load());
    const settled = await Promise.allSettled(requests);
    const failed = settled.find(result => result.status === 'rejected');
    if (failed) ui.catalogWarning = tr('Some skill information could not be checked. You can browse the available catalog; execution is checked again before a run.', '部分技能信息暂时无法核对。可浏览已读取的目录；运行前会再次检查可用性。');
    rerender();
    syncSelectionFromHash();
  }
  function rerender(focusSearch) {
    if (window.__euRender) window.__euRender();
    if (focusSearch) requestAnimationFrame(() => {
      const input = document.querySelector('[data-sk-search]');
      if (input) { input.focus(); input.setSelectionRange(ui.query.length, ui.query.length); }
    });
  }
  const catalogAddresses = new Map([
    ['skills', '#skills'], ['workflows', '#skills/catalog/workflows'], ['methods', '#skills/catalog/methods'],
  ]);
  let lastAddress = '';
  function syncCatalogAddress() {
    const address = String(location.hash || '');
    if (address === lastAddress) return;
    lastAddress = address;
    const mode = [...catalogAddresses].find(([, hash]) => hash === address)?.[0];
    if (!mode) return;
    if (ui.catalogMode !== mode) resetCatalogFilters(mode);
    ui.selected = ''; ui.detail = null; ui.packageDetail = null;
    ui.install = false; ui.editing = ''; ui.error = '';
  }

  function skillIdFromHash() {
    const match = /^#skills\/([^/]+)$/.exec(String(location.hash || ''));
    if (!match) return '';
    try { return decodeURIComponent(match[1]); } catch (_) { return ''; }
  }
  function writeSkillHash(id) {
    if (typeof history === 'undefined' || !history || typeof history.pushState !== 'function') return;
    const address = id ? `#skills/${encodeURIComponent(id)}` : catalogAddresses.get(ui.catalogMode);
    const next = `${location.pathname || ''}${location.search || ''}${address}`;
    lastAddress = address;
    if (`${location.pathname || ''}${location.search || ''}${location.hash || ''}` !== next) history.pushState(null, '', next);
  }
  function syncSelectionFromHash() {
    const id = skillIdFromHash();
    // Defer past the render that called us; the catalogue may not be loaded yet.
    if (id && id !== ui.selected && allSkills().some(item => item.id === id)) {
      setTimeout(() => { if (skillIdFromHash() === id && ui.selected !== id) void openSkill(id, { fromHash: true }); }, 0);
    }
  }
  if (typeof window.addEventListener === 'function') window.addEventListener('hashchange', event => {
    if (!/^#skills(?:\/|$)/.test(location.hash)) { lastAddress = ''; return; }
    if (/#skills(?:\/|$)/.test(event.oldURL || '') && lastAddress !== location.hash) rerender();
  });
  async function openSkill(id, options) {
    if (!(options && options.fromHash)) writeSkillHash(id);
    ui.selected = id; ui.install = false; ui.tab = 'overview'; ui.detail = null; ui.packageDetail = null;
    ui.packageFile = ''; ui.implementationEntry = null; ui.loadingPackage = false; ui.error = ''; rerender();
    const skill = selectedSkill();
    if (skill && ['method', 'method_component'].includes(skill.kind)) {
      await loadMethodPackage(id);
      return;
    }
    if (!skill || skill.source !== 'user' || !api().loadExtensionSkill) return;
    ui.loadingDetail = true;
    try { ui.detail = await api().loadExtensionSkill(skill.name); }
    catch (error) { ui.error = String(error && error.message || error); }
    finally { ui.loadingDetail = false; if (ui.selected === id) rerender(); }
  }
  async function loadMethodPackage(expectedSelection = ui.selected) {
    const skill = selectedSkill();
    if (!skill || !['method', 'method_component'].includes(skill.kind)
      || !api().loadBuiltinSkillPackage || ui.loadingPackage) return;
    if (ui.packageDetail && ui.packageDetail.skill_id === skill.name) return;
    ui.loadingPackage = true; ui.error = ''; rerender();
    try {
      const loaded = await api().loadBuiltinSkillPackage(skill.name);
      if (ui.selected === expectedSelection) ui.packageDetail = loaded;
    }
    catch (error) { ui.error = String(error && error.message || error); }
    finally { if (ui.selected === expectedSelection) ui.loadingPackage = false; rerender(); }
  }
  async function toggle(id) {
    const skill = allSkills().find(item => item.id === id);
    if (!skill || ui.busy) return;
    if (skill.source === 'builtin' && !skill.toggleable) return;
    ui.busy = true; ui.error = ''; rerender();
    try {
      if (skill.source === 'builtin' && skill.toggleable) {
        await api().saveSetting(skill.settingKey, !skill.enabled);
        await api().loadCapabilities();
      } else {
        await api().setExtensionState({ kind: 'skill', name: skill.name, enabled: !skill.enabled,
          expected_sha256: registry().activation_sha256 });
      }
      ui.notice = tr('Skill state saved for new sessions and runs.', '技能状态已保存，将用于新会话和运行。');
    } catch (error) {
      ui.error = String(error && error.message || error);
      if (api().loadExtensions) await api().loadExtensions().catch(() => {});
    } finally { ui.busy = false; rerender(); }
  }
  function createPrompt() {
    return tr(
      'Help me create a reusable EasyICU Skill. First clarify its trigger, inputs, outputs, workflow stages, evidence boundaries, and failure behavior. Then return one complete SKILL.md with YAML frontmatter containing name, description, and category. Keep it under 12 KB and make every instruction operational and auditable. Do not install anything until I review the file.',
      '请帮我开发一个可复用的 EasyICU 技能。先和我确认触发条件、输入、输出、工作流阶段、证据边界和失败处理，再返回一个完整的 SKILL.md；YAML frontmatter 必须包含 name、description 和 category。文件控制在 12 KB 内，每条指令都应可执行、可审计。在我审阅文件前不要安装。',
    );
  }
  function editPrompt(file) {
    const intro = tr(
      `Help me revise the installed EasyICU Skill "${file.name}". Preserve its name, identify ambiguous triggers, missing inputs or outputs, evidence-boundary risks, and failure behavior, then return one complete replacement SKILL.md under 12 KB. Do not install it until I review the file.\n\nCurrent reviewed SKILL.md:\n\`\`\`markdown\n`,
      `请帮我修订已安装的 EasyICU 技能「${file.name}」。保持 name 不变，检查触发条件是否含糊、输入输出是否缺失、证据边界和失败处理是否明确，然后返回一个不超过 12 KB 的完整替换版 SKILL.md。在我审阅文件前不要安装。\n\n当前经过审阅的 SKILL.md：\n\`\`\`markdown\n`,
    );
    return `${intro}${file.skill_md}\n\`\`\``;
  }
  function openBuilder(mode, file) {
    const question = mode === 'edit' ? editPrompt(file) : createPrompt();
    if (question.length > 12000) {
      ui.error = tr('This SKILL.md is too long to open safely in the composer. Use the direct editor instead.', '这个 SKILL.md 太长，无法安全放入对话输入框，请改用直接编辑。');
      rerender(); return;
    }
    try {
      window.sessionStorage.setItem('easyicu.skillHub.builder', JSON.stringify({
        mode, name: file && file.name || '', title: mode === 'edit'
          ? tr('Skill revision', '技能修订') : tr('Skill Builder', '技能开发'),
      }));
      window.sessionStorage.setItem('easyicu.skillHub.question', question);
    } catch (_) {}
    location.hash = '#guided';
  }
  async function editWithEasyICU() {
    try {
      const file = await reviewedFile();
      if (file) openBuilder('edit', file);
    } catch (error) { ui.error = String(error && error.message || error); rerender(); }
  }
  function bind(root) {
    const hub = root.querySelector('.eusk-shell');
    if (!hub) return;
    hub.addEventListener('click', event => {
      const target = event.target.closest('button');
      if (!target) return;
      if (target.dataset.skRetry !== undefined) { void hydrate(); return; }
      if (workflows() && workflows().handle(target, allSkills())) { rerender(); return; }
      if (target.dataset.skRoute) { location.hash = '#' + target.dataset.skRoute; return; }
      if (target.dataset.skMode) {
        selectTab(target.dataset.skMode); return;
      }
      if (target.dataset.skSource) { ui.source = target.dataset.skSource; rerender(); return; }
      if (target.dataset.skOpen) { void openSkill(target.dataset.skOpen); return; }
      if (target.dataset.skBack !== undefined || target.dataset.skCancel !== undefined) {
        if (selectedSkill()?.kind === 'method_component') ui.catalogMode = 'methods';
        ui.selected = ''; ui.install = false; ui.editing = ''; ui.error = ''; writeSkillHash(''); rerender(); return;
      }
      if (target.dataset.skTab) {
        ui.tab = target.dataset.skTab; rerender();
        if (ui.tab === 'files' || ui.tab === 'implementation') void loadMethodPackage();
        return;
      }
      if (target.dataset.skFunction !== undefined && implementation()) {
        ui.implementationEntry = Number(target.dataset.skFunction); ui.tab = 'implementation'; rerender(); return;
      }
      if (target.dataset.skPackageFile) { ui.packageFile = target.dataset.skPackageFile; ui.tab = 'files'; rerender(); return; }
      if (target.dataset.skToggle) { void toggle(target.dataset.skToggle); return; }
      if (target.dataset.skCopy) { void copySkill(target.dataset.skCopy); return; }
      if (target.dataset.skEditWith !== undefined) { void editWithEasyICU(); return; }
      if (target.dataset.skEdit !== undefined) { void editSkill(); return; }
      if (target.dataset.skDownload !== undefined) { void downloadSkill(); return; }
      if (target.dataset.skRemove !== undefined) { void removeSkill(); return; }
      if (target.dataset.skUpload !== undefined) { ui.install = true; ui.editing = ''; ui.draft = ''; ui.upload = null; ui.uploadName = ''; ui.referenceFiles = {}; ui.stages = ['conversation']; ui.installEnabled = false; ui.error = ''; rerender(); return; }
      if (target.dataset.skCreateWith !== undefined) { openBuilder('create'); return; }
      if (target.dataset.skUse) {
        const skill = allSkills().find(item => item.id === target.dataset.skUse);
        // A Skill whose host action opens Data Extraction goes there, not to a conversation.
        const action = skill && skill.useAction;
        if (action && action.kind === 'open_owner' && action.owner === 'data_extraction') { location.hash = '#extraction'; return; }
        if (skill && workflows() && (skill.kind === 'method' || skill.kind === 'method_component')) {
          workflows().start(skill, workflows().find(skill.name)); return;
        }
        if (skill) try {
          if (skill.kind === 'method' || skill.kind === 'method_component') {
            window.sessionStorage.setItem('easyicu.skillHub.method', JSON.stringify({
              id: skill.name, title: skill.title, kind: skill.kind,
              layer: skill.skillLayer || 'method_component',
              capability_id: skill.capabilityId || '', action_ids: skill.actionIds || [],
              included_module_ids: skill.includedModuleIds || [],
              method_family: skill.methodFamily || '', method_key: skill.methodKey || '',
              claim_ceiling: skill.claimCeiling,
            }));
            window.sessionStorage.setItem('easyicu.skillHub.question', skill.prompt);
          } else if (skill.source === 'user' && skill.enabled && skill.stages.includes('conversation')) {
            window.sessionStorage.setItem('easyicu.skillHub.use', JSON.stringify({ name: skill.name, digest: skill.digest }));
          } else {
            window.sessionStorage.setItem('easyicu.skillHub.question',
              tr(`How should I use the ${skill.title} skill in this research project?`, `在当前研究项目中，如何使用「${skill.title}」技能？`));
          }
        } catch (_) {}
        location.hash = '#guided'; return;
      }
      if (target.dataset.skInstall !== undefined) { void install(); }
    });
    hub.addEventListener('input', event => {
      if (event.target.matches('[data-sk-search]')) { ui.query = event.target.value; rerender(true); }
      if (event.target.matches('[data-sk-draft]')) ui.draft = event.target.value;
      if (event.target.matches('[data-sk-reference]')) ui.referenceFiles[event.target.dataset.skReference] = event.target.value;
    });
    hub.addEventListener('change', event => {
      const target = event.target;
      if (target.matches('[data-sk-category]')) { ui.category = target.value; rerender(); }
      if (target.matches('[data-sk-hide]')) { ui.hideDisabled = target.checked; rerender(); }
      if (target.matches('[data-sk-stage]')) {
        ui.stages = Array.from(hub.querySelectorAll('[data-sk-stage]:checked')).map(el => el.dataset.skStage);
      }
      if (target.matches('[data-sk-install-enabled]')) ui.installEnabled = target.checked;
      if (target.matches('[data-sk-file]') || target.matches('[data-sk-folder]')) {
        void pickPackage(Array.from(target.files || []), target.matches('[data-sk-folder]'));
      }
    });
  }
  async function pickPackage(files, folder) {
    if (!files.length) return;
    ui.upload = null; ui.uploadName = ''; ui.referenceFiles = {}; ui.error = '';
    try {
      if (files.length > 64) throw new Error(tr('Choose at most 64 files.', '最多选择 64 项。'));
      if (!folder && /\.zip$/i.test(files[0].name)) {
        if (files[0].size > 256000) throw new Error(tr('ZIP exceeds 256 KB.', 'ZIP 超过 256 KB。'));
        const bytes = new Uint8Array(await files[0].arrayBuffer());
        let binary = '';
        for (let offset = 0; offset < bytes.length; offset += 4096) binary += String.fromCharCode(...bytes.subarray(offset, offset + 4096));
        ui.upload = { archive_base64: btoa(binary) };
      } else if (folder) {
        if (files.reduce((sum, file) => sum + file.size, 0) > 48000) throw new Error(tr('Folder exceeds 48 KB.', '文件夹超过 48 KB。'));
        const entries = await Promise.all(files.map(async file => [file.webkitRelativePath || file.name, await file.text()]));
        ui.upload = { files: Object.fromEntries(entries) };
      } else {
        if (files[0].size > 12000 || files[0].name !== 'SKILL.md') throw new Error(tr('Choose SKILL.md up to 12 KB.', '请选择不超过 12 KB 的 SKILL.md。'));
        ui.draft = await files[0].text();
      }
      if (ui.upload) { ui.uploadName = files[0].name; ui.installEnabled = false; ui.draft = ''; }
    } catch (error) { ui.error = String(error.message || error); }
    rerender();
  }
  async function install() {
    if ((!ui.upload && !ui.draft.trim()) || !ui.stages.length) {
      ui.error = tr('Provide a SKILL.md and select at least one stage.', '请填写 SKILL.md 并选择至少一个阶段。'); rerender(); return;
    }
    if (ui.editing) {
      const nameLine = /^name:\s*["']?([^\s"']+)["']?\s*$/m.exec(ui.draft);
      if (!nameLine || nameLine[1] !== ui.editing) {
        ui.error = tr('Keep the Skill name unchanged while editing.', '编辑技能时请保持名称不变。'); rerender(); return;
      }
    }
    ui.busy = true; ui.error = ''; rerender();
    try {
      const options = { stages: ui.stages, enabled: ui.installEnabled, expected_sha256: registry().activation_sha256 };
      const result = ui.upload
        ? await api().importExtensionSkillPackage({ ...ui.upload, ...options })
        : await api().installExtensionSkill({ skill_md: ui.draft, reference_files: ui.referenceFiles, ...options });
      ui.draft = ''; ui.upload = null; ui.uploadName = ''; ui.referenceFiles = {}; ui.install = false; ui.editing = ''; ui.notice = tr('Skill saved for new sessions and runs.', '技能已保存，将用于新会话和运行。');
      if ((result.skill.ignored_files || []).length) ui.notice += tr(' Scripts and unsupported files were ignored.', ' 已忽略脚本及不支持的文件。');
      ui.catalogMode = 'skills'; ui.source = 'user'; ui.category = 'all';
      ui.selected = `user:${result.skill.name}`; ui.tab = 'overview';
      await openSkill(ui.selected);
    } catch (error) {
      ui.error = String(error && error.message || error);
      if (api().loadExtensions) await api().loadExtensions().catch(() => {});
    } finally { ui.busy = false; rerender(); }
  }
  async function reviewedFile() {
    const skill = selectedSkill();
    if (!skill || skill.source !== 'user') return null;
    if (ui.detail && ui.detail.name === skill.name) return ui.detail;
    ui.detail = await api().loadExtensionSkill(skill.name);
    return ui.detail;
  }
  async function editSkill() {
    try {
      const file = await reviewedFile();
      if (!file) return;
      ui.editing = file.name; ui.draft = file.skill_md; ui.stages = file.stages.slice();
      ui.upload = null; ui.uploadName = ''; ui.referenceFiles = file.reference_files || {};
      ui.installEnabled = file.enabled; ui.install = true; ui.error = ''; rerender();
    } catch (error) { ui.error = String(error && error.message || error); rerender(); }
  }
  async function downloadSkill() {
    try {
      const file = await reviewedFile();
      if (!file) return;
      const link = document.createElement('a');
      link.href = '/api/extensions/skills/' + encodeURIComponent(file.name) + '/package.zip';
      link.download = `${file.name}.zip`;
      document.body.append(link); link.click(); link.remove();
    } catch (error) { ui.error = String(error && error.message || error); rerender(); }
  }
  // A copy is a personal, instructions-only Skill that starts off; a taken name gets the next free suffix.
  async function copySkill(id) {
    const skill = allSkills().find(item => item.id === id);
    if (!skill || skill.source !== 'builtin' || ui.busy || !api().postJSON) return;
    ui.busy = true; ui.error = ''; ui.notice = ''; rerender();
    const base = skill.name.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 60);
    let copied = null;
    try {
      for (let n = 1; n <= 9 && !copied; n += 1) {
        try {
          copied = await api().postJSON('/api/extensions/skills/copy', { builtin_id: skill.name,
            name: n === 1 ? base : `${base}-${n}`, expected_sha256: registry().activation_sha256 });
        } catch (error) {
          if (!error || error.code !== 'extension_skill_name_conflict') throw error;
        }
      }
      if (!copied) throw new Error(tr('You already have several copies of this Skill. Remove one you no longer use first.', '这个技能你已经复制了多份，请先删除不用的副本。'));
      if (copied.extensions) window.EU_EXTENSIONS = copied.extensions;
      ui.notice = tr('Copied to your skills. The copy starts off: edit it, then enable it.', '已复制到「我的技能」，副本默认未启用：修改后再启用。');
    } catch (error) {
      ui.error = error && error.code === 'extension_revision_mismatch'
        ? tr('Skills changed in another window. Try again.', '技能在其他窗口中有改动，请再试一次。')
        : String(error && error.message || error);
      if (api().loadExtensions) await api().loadExtensions().catch(() => {});
    } finally { ui.busy = false; }
    if (copied && copied.skill) { const notice = ui.notice; await openSkill(`user:${copied.skill.name}`); ui.notice = notice; }
    rerender();
  }
  async function removeSkill() {
    const skill = selectedSkill();
    if (!skill || skill.source !== 'user' || !window.confirm(tr(`Remove ${skill.name} from future sessions?`, `从后续会话中移除「${skill.name}」？`))) return;
    ui.busy = true; ui.error = ''; rerender();
    try {
      await api().removeExtension({ kind: 'skill', name: skill.name,
        expected_sha256: registry().activation_sha256 });
      ui.selected = ''; ui.detail = null;
      ui.notice = tr('Skill removed from future activation.', '技能已从后续激活中移除。');
    } catch (error) { ui.error = String(error && error.message || error); }
    finally { ui.busy = false; rerender(); }
  }
  function resetCatalogFilters(mode) {
    ui.catalogMode = mode; ui.source = 'all'; ui.category = 'all'; ui.query = '';
  }
  function selectTab(mode) {
    if (!catalogAddresses.has(mode)) return;
    resetCatalogFilters(mode);
    ui.selected = ''; ui.install = false; ui.editing = '';
    writeSkillHash(''); rerender();
  }
  S.skills = { section: 'skills', full: true, selectTab, activeTab: () => ui.catalogMode,
    get crumbs() { return [tr('Skills', '技能')]; },
    render: renderContent, afterRender(root) { bind(root); void hydrateIfStale(); syncSelectionFromHash(); } };
  let hydratedAt = 0;
  function hydrateIfStale() {
    if (Date.now() - hydratedAt < 10_000) return;
    hydratedAt = Date.now();
    return hydrate();
  }
})();
