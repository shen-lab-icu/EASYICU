/* Owner: bilingual EN/中文 helper widget. */
/* Lightweight bilingual helper (EN / 中文).
   t('English', '中文') → returns the active language string.
   setLang('en'|'zh') persists + re-renders the whole shell. */
(function () {
  // Without a stored choice, start from the page's language: a hosted
  // instance serves its index in the language its administrator set (app.py).
  const pageLang = /^zh\b/i.test(document.documentElement.getAttribute('lang') || '') ? 'zh' : 'en';
  try { window.EU_LANG = localStorage.getItem('easyicu_lang') || pageLang; } catch (e) { window.EU_LANG = pageLang; }
  function validLang(l) { return l === 'en' || l === 'zh'; }
  function validMode(m) { return m === 'demo' || m === 'real'; }
  function applyLangDom(l) {
    document.documentElement.setAttribute('lang', l === 'zh' ? 'zh-CN' : 'en');
    document.body && document.body.classList.toggle('lang-zh', l === 'zh');
  }
  function applyDisplayDom(settings) {
    settings = settings || {};
    const density = settings.density === 'compact' ? 'compact' : 'comfortable';
    if (document.body) {
      document.body.setAttribute('data-density', density);
      document.body.setAttribute('data-reduce-motion', settings.reduce_motion ? 'true' : 'false');
    }
  }
  window.applySettingsState = function (settings, opts) {
    settings = settings || {};
    opts = opts || {};
    const previousLang = window.EU_LANG;
    const lang = validLang(settings.language) ? settings.language : (validLang(window.EU_LANG) ? window.EU_LANG : 'en');
    window.EU_LANG = lang;
    if (opts.syncStorage) {
      try { localStorage.setItem('easyicu_lang', lang); } catch (e) {}
    }
    // Every source goes through the same source-backed path; which one is
    // open (an official demo, a synthetic test source or the user's own export)
    // is the source's own label, not a separate mode.
    window.EU_DATA = 'real';
    applyLangDom(lang);
    applyDisplayDom(settings);
    if (previousLang !== lang || opts.notifyLanguage) {
      try { window.dispatchEvent(new CustomEvent('easyicu:languagechange', { detail: { language: lang } })); } catch (e) {}
    }
  };
  window.t = function (en, zh) {
    return window.EU_LANG === 'zh' ? (zh == null ? en : zh) : en;
  };
  window.setLang = function (l) {
    if (!validLang(l)) return;
    window.EU_LANG = l;
    try { localStorage.setItem('easyicu_lang', l); } catch (e) {}
    if (window.EU_SETTINGS) window.EU_SETTINGS.language = l;
    if (window.EU_API && window.EU_API.saveSetting) {
      window.EU_API.saveSetting('language', l).catch(function (err) {
        console.warn('[EasyICU] language setting sync failed', err);
      });
    }
    applyLangDom(l);
    if (window.__euGuidedBeforeLanguageRerender) {
      window.__euGuidedBeforeLanguageRerender();
    }
    if (window.__euRender) window.__euRender();
    try { window.dispatchEvent(new CustomEvent('easyicu:languagechange', { detail: { language: l } })); } catch (e) {}
  };
  // apply on boot
  document.addEventListener('DOMContentLoaded', function () {
    applyLangDom(window.EU_LANG);
    applyDisplayDom(window.EU_SETTINGS || {});
  });

  /* ---- lightweight styled confirm modal (replaces native confirm) ---- */
  window.euConfirm = function (opts) {
    opts = opts || {};
    const ic = (n, s) => (window.icon ? window.icon(n, s || 18) : '');
    const priorFocus = document.activeElement;
    const modalId = 'euConfirm-' + Date.now().toString(36) + '-' + Math.random().toString(36).slice(2, 7);
    /* This helper builds HTML, so everything caller-supplied must be escaped.
       `opts.body` is the one documented exception: it is trusted HTML owned by
       the caller (translated strings with <b> emphasis), never raw user input. */
    const esc = (value) => {
      const owner = window.EU_HTML;
      if (owner && typeof owner.esc === 'function') return owner.esc(value);
      return String(value == null ? '' : value).replace(/[&<>"']/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
    };
    const tone = ({ ok: 'ok', warn: 'warn', bad: 'bad', info: 'info' })[opts.tone] || '';
    const title = esc(opts.title || '');
    const cancelText = esc(opts.cancel || window.t('Cancel', '取消'));
    const okText = esc(opts.ok || window.t('Continue', '继续'));
    const ov = document.createElement('div');
    ov.className = 'eu-modal-ov';
    ov.innerHTML =
      '<div class="eu-modal" role="dialog" aria-modal="true" aria-labelledby="' + modalId + '-title" aria-describedby="' + modalId + '-body">' +
        '<div class="em-ico ' + tone + '">' + ic(opts.icon || 'refresh') + '</div>' +
        '<div class="em-t" id="' + modalId + '-title">' + title + '</div>' +
        '<div class="em-d" id="' + modalId + '-body">' + (opts.body || '') + '</div>' +
        '<div class="em-actions">' +
          '<button type="button" class="btn sm" data-em-cancel>' + cancelText + '</button>' +
          '<button type="button" class="btn primary sm" data-em-ok>' + okText + '</button>' +
        '</div>' +
      '</div>';
    document.body.appendChild(ov);
    const buttons = Array.from(ov.querySelectorAll('button'));
    const close = (callback) => {
      document.removeEventListener('keydown', onKeydown, true);
      ov.remove();
      if (priorFocus && typeof priorFocus.focus === 'function') priorFocus.focus();
      if (callback) callback();
    };
    const cancel = () => close(opts.oncancel);
    const onKeydown = (e) => {
      if (e.key === 'Escape') { e.preventDefault(); cancel(); return; }
      if (e.key !== 'Tab' || buttons.length < 2) return;
      const first = buttons[0], last = buttons[buttons.length - 1];
      if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
      else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
    };
    document.addEventListener('keydown', onKeydown, true);
    ov.addEventListener('click', (e) => { if (e.target === ov) cancel(); });
    ov.querySelector('[data-em-cancel]').addEventListener('click', cancel);
    ov.querySelector('[data-em-ok]').addEventListener('click', () => close(opts.onok));
    setTimeout(() => { const b = ov.querySelector('[data-em-ok]'); if (b) b.focus(); }, 30);
  };

  /* ---- data source processing mode (cross-cutting state) ---- */
  /*
   * There is one processing path: an official demo, a synthetic test source
   * and the user's own export all go through the same source-backed API, so
   * EU_DATA is always 'real' and there is no Demo/Real switch. The immutable
   * context below records what the user opened, so official deidentified
   * records still read as a demo throughout the shell.
   */
  window.EU_DATA = 'real';
  window.EU_DATA_MODE_CONTEXT = null;
  window.setDataModeContext = function (context) {
    if (context == null) {
      window.EU_DATA_MODE_CONTEXT = null;
      return null;
    }
    const displayMode = validMode(context.display_mode) ? context.display_mode : null;
    const processingMode = validMode(context.processing_mode) ? context.processing_mode : null;
    const kind = String(context.kind || '').trim();
    if (!displayMode || !processingMode || !kind) {
      throw new Error('EU_DATA_MODE_CONTEXT_INVALID');
    }
    const value = Object.freeze({
      display_mode: displayMode,
      processing_mode: processingMode,
      kind,
      source_id: String(context.source_id || ''),
      source_label: String(context.source_label || ''),
    });
    window.EU_DATA_MODE_CONTEXT = value;
    return value;
  };
  // becomes true once the user has produced downstream work worth protecting
  window.EU_HASWORK = false;
  window.setDataMode = function (m, opts) {
    // Only leaving an opened official demo remains: there is no synthetic
    // demo mode to switch to.
    const context = window.EU_DATA_MODE_CONTEXT;
    if (m !== 'real' || !context || context.display_mode !== 'demo') return;
    const apply = () => {
      window.EU_STALE = true;  // changing the source invalidates downstream
      window.setDataModeContext(null);
      window.EU_DATA = m;
      window.EU_VIZ_WORKSPACE = null;
      window.EU_CROSSDB_WORKSPACE = null;
      window.EU_PATIENT_DRILLDOWN = null;
      window.EU_COHORT_REVIEW = null;
      if (window.__euVizResetForDataMode) window.__euVizResetForDataMode();
      if (window.__euExtractReset) window.__euExtractReset();  // prev extraction belonged to the old source
      if (window.__euRender) window.__euRender();
      // callers that navigate after a switch must wait for it: a cancelled
      // confirm means onapply never fires, so no navigation happens either
      if (opts && typeof opts.onapply === 'function') opts.onapply();
    };
    // Honest confirm copy: switching cancels a running Cross-DB scan and stops
    // tracking a running extraction/conversion — "nothing is deleted" alone
    // hid that a 20-minute job dies with the flip.
    const runningJobs = [];
    try {
      const xp = window.EU_CROSSDB_PROGRESS && window.EU_CROSSDB_PROGRESS.snapshot && window.EU_CROSSDB_PROGRESS.snapshot();
      if (xp && (xp.starting || xp.jobId)) runningJobs.push(window.t('the running Cross-DB scan will be <b>cancelled</b>', '正在运行的跨库扫描会被<b>取消</b>'));
    } catch (e) {}
    try {
      const continuity = window.EU_EXTRACTION_JOB_CONTINUITY;
      if (continuity && continuity.isRunning && continuity.isRunning()) runningJobs.push(window.t('the running extraction/conversion job will stop being tracked and cannot resume', '正在运行的抽取/转换任务将不再被跟踪，无法续接'));
    } catch (e) {}
    if ((window.EU_HASWORK || runningJobs.length) && !(opts && opts.force) && window.euConfirm) {
      const to = window.t('Real', '真实');
      window.euConfirm({
        icon: 'refresh', tone: 'warn',
        title: window.t('Switch data source?', '切换数据源?'),
        body: window.t(
          'Switching to <b>' + to + '</b> data marks your current cohort, extraction and review as <b>out&#8209;of&#8209;date</b> — you\u2019ll re-run them against the new source. Nothing already computed is deleted.',
          '切换到<b>' + to + '</b>数据会把当前的队列、抽取与审阅标记为<b>过期</b> —— 需基于新数据源重新运行。已计算的结果不会被删除。') + (runningJobs.length ? ' ' + window.t('Also: ', '另外：') + runningJobs.join(window.t('; ', '；')) + window.t('.', '。') : ''),
        ok: window.t('Switch \u00b7 mark stale', '切换 · 标记过期'),
        onok: apply,
      });
    } else {
      apply();
    }
  };

  /* ---- downstream staleness: upstream edits invalidate review / analyze ---- */
  window.EU_STALE = false;
  window.setStale = function (b) {
    window.EU_STALE = !!b;
    if (window.__euRender) window.__euRender();
  };

  /* ---- clinical-term glossary (inline hover definitions) ---- */
  window.GLOSS = {
    'SOFA': ['Sequential Organ Failure Assessment — a 0–24 organ-dysfunction severity score.', 'SOFA(序贯器官衰竭评估):0–24 的器官功能障碍严重度评分。'],
    'Sepsis-3': ['2016 consensus: suspected infection + organ dysfunction (SOFA rise ≥ 2).', 'Sepsis-3(2016 共识):疑似感染 + 器官功能障碍(SOFA 升高 ≥ 2)。'],
    'cohort': ['The set of ICU stays your study includes — it defines your denominator.', '队列:研究纳入的 ICU 住院集合,决定你的分母。'],
    'denominator': ['The population every rate and p-value is computed against.', '分母:所有比率与 p 值据以计算的总体。'],
    'concept': ['A standardized clinical variable (e.g. lactate), mapped consistently across databases.', '概念:跨库一致映射的标准化临床变量(如乳酸)。'],
    'KDIGO': ['Kidney Disease: Improving Global Outcomes — the staging criteria for AKI.', 'KDIGO:急性肾损伤(AKI)的分期标准。'],
    'AKI': ['Acute kidney injury — a sudden drop in kidney function, staged by KDIGO.', 'AKI(急性肾损伤):肾功能急剧下降,按 KDIGO 分期。'],
    'RRT': ['Renal replacement therapy — dialysis or related kidney support.', 'RRT(肾脏替代治疗):透析等肾脏支持。'],
    'LOS': ['Length of stay — time the patient is admitted in the ICU.', 'LOS(住院时长):患者在 ICU 的停留时间。'],
  };
  window.gloss = function (term, shown) {
    const g = window.GLOSS[term];
    const label = shown || term;
    if (!g) return label;
    const tip = (window.EU_LANG === 'zh' ? g[1] : g[0]).replace(/"/g, '&quot;');
    return '<span class="term" tabindex="0" data-tip="' + tip + '">' + label + '</span>';
  };

  const firstRun = {
    dataNav: ['Project data', '项目数据'],
    sampleData: ['Sample data', '示例数据'],
    ownData: ['My database folder', '我的数据库文件夹'],
    projectResults: ['Project results', '项目结果'],
    explore: ['Explore capabilities', '探索能力'],
    browseCapabilities: ['Browse all capabilities', '浏览全部能力'],
    noData: ['No data selected for research yet.', '尚未选择研究数据。'],
    homeApps: ['EasyICU apps', 'EasyICU 应用'],
    homeDictionary: ['Concept dictionary', '概念词典'],
    homeNeedsDemo: ['Needs demo data', '需要演示数据'],
    homeLocal: ['Extraction, review, and analysis run on your machine.', '抽取、审阅和分析在本机运行。'],
    chooseData: ['Choose data', '选择数据'],
    // Shared wording from Help’s local data and provider notice.
    homePrivacy: ['If you enable model calls, your messages, analysis plans and code, variable names, error details, and summary statistics with very small counts hidden may be sent to the configured model. The data tools block patient-level rows from model requests. Do not paste patient records into messages.', '开启模型调用后，你的消息、分析计划及代码、变量名称、错误详情，以及隐藏了极小计数的汇总统计可能发送给已配置的模型。数据工具会阻止患者逐行记录进入模型请求；请勿在消息中粘贴患者记录。'],
    model: ['Connect a model', '连接模型'],
    modelHint: ['Sign in with your OpenAI account or enter an API key. EasyICU sends a short test prompt to check the connection.', '登录 OpenAI 账户或输入 API 密钥。EasyICU 会发送一条简短的测试消息来检查连接。'],
    modelError: ['The model check failed. Check the connection and try again.', '模型检查失败。请检查连接后重试。'],
    verify: ['Verify and continue', '验证并继续'],
    verifying: ['Checking model…', '正在检查模型…'],
    data: ['Choose data', '选择数据'],
    workspace: ['Workspace', '工作区'],
    defaults: ['Defaults', '默认设置'],
    review: ['Review setup', '确认设置'],
    project_dir: ['Default project folder', '默认项目目录'],
    data_dir: ['Demo data folder', '演示数据目录'],
    sourceFolder: ['Database or EasyICU export folder', '数据库或 EasyICU 导出文件夹'],
    export_dir: ['Default export folder', '默认导出文件夹'],
    language: ['Interface language', '界面语言'],
    inference: ['Inference location', '推理位置'],
    online: ['Online', '在线'],
    local: ['On this computer', '本机'],
    discover: ['Look for existing EasyICU exports in my home folders', '在我的主目录中查找已有的 EasyICU 导出'],
    detect: ['Detect database folders in Home, Data, Documents and Downloads', '在主目录、Data、Documents 和 Downloads 下查找数据库文件夹'],
    noFolders: ['No database folders found.', '未找到数据库文件夹。'],
    resume: ['Resume the official demo already stored in this folder?', '继续准备已保存在此文件夹中的官方演示数据？'],
    next: ['Continue', '继续'],
    back: ['Back', '上一步'],
    save: ['Save setup', '保存设置'],
    saveError: ['Could not save settings. Check the folders and try again.', '无法保存设置。请检查目录后重试。'],
    demo: ['Download official demo data (MIMIC-IV demo / eICU demo)', '下载官方演示数据（MIMIC-IV demo / eICU demo）'],
    destination: ['Download and prepare the official demo in this folder?', '在此文件夹中下载并准备官方演示数据？'],
    folder: ['Use my own MIMIC-IV / eICU folder', '使用自己的 MIMIC-IV / eICU 文件夹'],
    validate: ['Validate folder', '验证文件夹'],
    working: ['Validating or preparing data…', '正在验证或准备数据…'],
    download: ['Downloading the official demo…', '正在下载官方演示数据…'],
    prepare: ['Preparing the official demo…', '正在准备官方演示数据…'],
    register: ['Registering the official demo…', '正在登记官方演示数据…'],
    dataReady: ['Data validated and registered.', '数据已验证并登记。'],
    dataError: ['Data setup could not finish. Check the folder or download location and try again.', '数据设置未完成。请检查文件夹或下载位置后重试。'],
    raw: ['Database folder detected. Prepare an EasyICU export before registering it.', '已识别数据库文件夹。请先准备 EasyICU 导出，再进行登记。'],
    extract: ['Open Data Extraction', '打开数据提取'],
    examples: ['Try an example question', '试用示例问题'],
    exampleHint: ['Choose a question to fill the composer.', '选择一个问题填入输入框。'],
    draft: ['Your question', '你的问题'],
    skip: ['Skip for now', '暂时跳过'],
    finish: ['Finish', '完成'],
    status: ['Model connection', '模型连接'],
    checking: ['Reading connection status…', '正在读取连接状态…'],
    connected: ['Connected', '已连接'],
    disconnected: ['No model connected', '未连接模型'],
    modelSection: ['Model', '模型'],
    change: ['Change connection', '更改连接'],
    relogin: ['Sign in again', '重新登录'],
    logout: ['Sign out', '退出登录'],
    apiKey: ['API key', 'API 密钥'],
    keySaved: ['API key saved', '已保存 API 密钥'],
    unavailable: ['Connection status could not be read.', '无法读取连接状态。'],
  };
  window.EU_FIRST_RUN_TEXT = key => window.t(...firstRun[key]);

  /* ---- study depth / goal: where the study STOPS (mirrors copilot DEPTH axis) ---- */
  try { window.EU_GOAL = localStorage.getItem('easyicu_goal') || 'full'; } catch (e) { window.EU_GOAL = 'full'; }
  window.goalPhase = function () { return { extract: 1, review: 2, full: 3 }[window.EU_GOAL] || 3; };
  window.goalLabel = function () {
    return {
      extract: window.t('Extract only', '仅抽取'),
      review: window.t('Extract + review', '抽取 + 审阅'),
      full: window.t('Full study', '完整研究'),
    }[window.EU_GOAL] || window.t('Full study', '完整研究');
  };
  window.cycleGoal = function () {
    const order = ['extract', 'review', 'full'];
    window.EU_GOAL = order[(order.indexOf(window.EU_GOAL) + 1) % order.length];
    try { localStorage.setItem('easyicu_goal', window.EU_GOAL); } catch (e) {}
    if (window.__euRender) window.__euRender();
  };
})();
