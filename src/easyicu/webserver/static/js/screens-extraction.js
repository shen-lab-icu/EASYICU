/* Owner: Data Extraction route. */
/* Screen: Data Extraction (redesigned, bilingual).
   The setup keeps one decision per page:
     • modules and features
     • cohort and time window
     • export and final extraction
   Bilingual via window.t(en, zh). */
(function () {
  const S = (window.SCREENS = window.SCREENS || {});

  /* ================= DATA EXTRACTION (simplified) ================= */
  // A hosted instance runs on the hospital server (screens-guided-pi-hosted.js).
  function hostedServer() { const owner = window.EasyICU?.guidedPi?.optional('hosted'); return Boolean(owner && owner.active()); }
  function runsWhere() { return hostedServer() ? t('on the server', '在服务器上') : t('on your machine', '在本机'); }
  function hostedCopy(key, local, arg) { return hostedServer() ? window.EU_EXTRACTION_HOSTED.text(key, arg) : local; }  // screens-extraction-hosted.js
  const minuteModules = window.EU_EXTRACTION_MINUTE?.create({ t, escHtml, hosted: hostedServer, repaint, backgroundRepaint });
  const DEFAULT_OBSERVATION_WINDOW_HOURS = 24 * 30;
  const MAX_OBSERVATION_WINDOW_HOURS = 24 * 30;
  let exView = 'home';          // home | running | done
  let exMaxPatients = 0;        // full cohort by default; a positive value is an explicit sample cap
  let exportJobId = null;       // current extract job id for cooperative cancel
  let exportProg = null;        // {current,total,module} latest extract progress
  let exportResult = null;      // terminal export summary {out_dir,files,total_rows,...}
  let exportErr = null;         // terminal export error
  let exportCancelled = null;   // terminal user-requested cancel (partial result payload)
  let exportCohortReport = null; // cohort report from the job's start event (selected / before-cap)
  let exportResourcePlan = null; // owner-issued one-shot / fallback decision
  let exportCancelRequested = false;
  let exOutputNotice = '';
  let exOutputError = '';
  let exSyncNotice = '';
  let exSyncError = '';
  let exportRunMode = 'custom';  // custom | recommended
  let exportRunModules = null;   // module keys used by the current/last run
  let exCustomOpen = true;
  let exSetupStep = 'modules';   // modules | cohort | export
  let exAdvCohort = false, exAdvExport = false, exIncludeDefinitions = true;
  let exFormat = 'parquet';     // parquet | csv | excel
  let exMerge = 'separate';
  let exExportDir = null;
  let exReal = 'connect';   // connect | scanning | scanresult | converting | ready
  let exPath = '';   // the local folder the user points at; never prefilled
  let exManualSourceOpen = false;
  let exExpandedMod = null;
  let exSelectedConcepts = {};
  let convJobId = null;     // live convert job id (SSE-driven)
  let convProg = null;      // {current,total,file,counts} latest progress
  let convResult = null;    // terminal summary {converted,failed,skipped,nothing_to_do}
  let convErr = null;       // terminal error message
  let exSource = null;      // 'prepared' | 'module' | 'raw' — what the user pointed at
  let exScanResult = null;  // live /api/data/scan payload for exPath (null until scanned)
  let exScanError = null;   // scan failure message, if any
  let exExpectedDatabase = ''; // path-free Copilot requirement; scan must match it
  let exDatabaseMismatch = null;
  let exHydratedStudyCoordinate = '';
  let exHydratedStudySource = '';
  let exHydratedStudyId = '';
  let exStudyCohortFields = null;
  let exStudyFormatSpecified = false;
  let exStudyConfigurationEdited = false;
  let exCohortPreset = 'all_icu';
  let exAgeMin = 0;
  let exAgeMax = 100;
  let exMinLosHours = 0;
  let exWindowHours = DEFAULT_OBSERVATION_WINDOW_HOURS;
  let exExcludeReadmissions = false;

  const COHORT_PRESETS = [
    ['all_icu', 'All ICU stays', '全部 ICU 住院', 'Broad denominator; no diagnosis filter is applied.', '宽队列;不预设诊断筛选。'],
    ['adult_first', 'Adult first ICU stay', '成年首次 ICU', 'Aged 18 or over; each patient\'s first ICU stay only.', '18 岁及以上；每位患者只取首次 ICU 住院。'],
    ['sepsis3', 'Sepsis-3 / suspected infection', 'Sepsis-3 / 疑似感染', 'Uses Sepsis concepts when available; ICD is not prefilled.', '可用时使用 Sepsis 概念;不会预填 ICD。'],
    ['aki', 'AKI / renal dysfunction', 'AKI / 肾功能异常', 'Renal cohort starting point for AKI studies.', 'AKI 研究的肾功能队列起点。'],
    ['ventilation', 'Mechanical ventilation', '机械通气', 'Ventilator exposure cohort starting point.', '机械通气暴露队列起点。'],
    ['vasopressor', 'Vasopressor exposure', '血管活性药物暴露', 'Shock/pressor cohort starting point.', '休克/升压药队列起点。'],
    ['respiratory', 'Respiratory failure', '呼吸衰竭', 'Respiratory support and blood-gas focused cohort.', '呼吸支持与血气相关队列。'],
    ['icd', 'Diagnosis / ICD cohort', '诊断 / ICD 队列', 'Enter ICD prefixes or diagnosis terms manually.', '手动输入 ICD 前缀或诊断关键词。'],
  ];
  const REAL_EXPORT_COHORT_PRESETS = new Set(['all_icu', 'adult_first', 'adult_all', 'sepsis3', 'aki', 'ventilation', 'vasopressor', 'respiratory', 'icd']);
  const CONCEPT_DERIVED_COHORT_PRESETS = new Set(['sepsis3', 'aki', 'ventilation', 'vasopressor', 'respiratory']);
  // The export applies these as part of the preset (primary_cohort.py:
  // ADULT_COHORT_PRESETS, and dataio keeps only the first ICU stay for
  // adult_first), so the controls show them instead of contradicting them.
  const ADULT_COHORT_PRESETS = new Set(['adult_all', 'adult_first']);
  const ADULT_AGE_FLOOR_YEARS = 18;

  // Feature modules — aligned to the real concept catalog (concept_catalog.py:
  // CONCEPT_GROUP_NAMES, 20 groups). Counts are a fallback; render-time values
  // come from window.EU_CATALOG.groupConcepts so the UI follows the backend.
  // [name_en, name_zh, fallbackConceptCount, selected, isCore]
  const MODS = [
    // —— recommended core ——
    ['Demographics', '人口统计', 8, false, true],
    ['Vital signs', '生命体征', 16, false, true],
    ['Lab — Chemistry', '实验室-生化', 49, false, true],
    ['SOFA-2 scores', 'SOFA-2 评分', 10, false, true],
    ['Sepsis-3 (SOFA-2)', 'Sepsis-3 (SOFA-2)', 1, false, true],
    ['Outcome', '结局', 17, false, true],
    // —— additional modules ——
    ['SOFA-1 scores', 'SOFA-1 评分', 7, false, false],
    ['Sepsis-3 (SOFA-1)', 'Sepsis-3 (SOFA-1)', 1, false, false],
    ['Sepsis shared', 'Sepsis 共享概念', 6, false, false],
    ['Respiratory', '呼吸系统', 20, false, false],
    ['Ventilator', '呼吸机参数', 19, false, false],
    ['Blood gas', '血气分析', 10, false, false],
    ['Lab — Hematology', '实验室-血液学', 25, false, false],
    ['Vasopressors', '血管活性药物', 18, false, false],
    ['Other medications', '其他药物', 54, false, false],
    ['Renal & urine output', '肾脏与尿量', 73, false, false],
    ['Urine chemistry & renal history', '尿液生化与肾病史', 7, false, false],
    ['Neurological', '神经系统', 14, false, false],
    ['Circulatory', '循环系统', 10, false, false],
    ['Other scores', '其他评分', 9, false, false],
  ];
  const CORE = MODS.filter(m => m[4]).map(m => m[0]);
  const EX_KEYS = {
    'Demographics': 'demographics', 'Vital signs': 'vitals', 'Lab — Chemistry': 'chemistry',
    'SOFA-2 scores': 'sofa2_score', 'Sepsis-3 (SOFA-2)': 'sepsis3_sofa2', 'Outcome': 'outcome',
    'SOFA-1 scores': 'sofa1_score', 'Sepsis-3 (SOFA-1)': 'sepsis3_sofa1', 'Sepsis shared': 'sepsis_shared',
    'Respiratory': 'respiratory', 'Ventilator': 'ventilator', 'Blood gas': 'blood_gas',
    'Lab — Hematology': 'hematology', 'Vasopressors': 'vasopressors', 'Other medications': 'medications',
    'Renal & urine output': 'renal', 'Neurological': 'neurological', 'Circulatory': 'circulatory',
    'Urine chemistry & renal history': 'renal_urine_chem',
    'Other scores': 'other_scores',
  };
  const EX_EXT = { csv: 'csv', excel: 'xlsx', parquet: 'parquet' };
  const MODULE_DESCRIPTIONS = {
    demographics: ['Age, sex, body size and admission context', '年龄、性别、体格与入院背景'],
    vitals: ['Heart rate, blood pressure, temperature and bedside observations', '心率、血压、体温等床旁生命体征'],
    chemistry: ['Renal, liver, electrolyte and metabolic laboratory results', '肝肾功能、电解质与代谢指标'],
    sofa2_score: ['SOFA-2 total and organ-component scores', 'SOFA-2 总分与器官分项'],
    sepsis3_sofa2: ['Sepsis-3 definition derived with the SOFA-2 profile', '基于 SOFA-2 的 Sepsis-3 定义'],
    outcome: ['Mortality, length of stay and discharge outcomes', '死亡、住院时长与离院结局'],
    sofa1_score: ['Legacy SOFA total and organ-component scores', '传统 SOFA 总分与器官分项'],
    sepsis3_sofa1: ['Sepsis-3 definition derived with the legacy SOFA profile', '基于传统 SOFA 的 Sepsis-3 定义'],
    sepsis_shared: ['Shared infection, culture and antibiotic anchors', '感染、培养与抗菌药物共享锚点'],
    respiratory: ['Respiratory support and oxygenation measures', '呼吸支持与氧合指标'],
    ventilator: ['Ventilator settings and mechanics', '呼吸机设置与力学参数'],
    blood_gas: ['Arterial and venous blood-gas measurements', '动静脉血气测量'],
    hematology: ['Blood counts, coagulation and related laboratory results', '血细胞计数、凝血等实验室指标'],
    vasopressors: ['Vasoactive exposure, timing and dose', '血管活性药物暴露、时间与剂量'],
    medications: ['Other medication exposures and administrations', '其他药物暴露与给药记录'],
    renal: ['Urine output, renal support and kidney markers', '尿量、肾脏支持与肾功能指标'],
    renal_urine_chem: ['Urine laboratory measurements and SICdb pre-existing renal dysfunction', '尿液检验与 SICdb 既往肾功能障碍'],
    neurological: ['Neurological observations and scores', '神经系统观察与评分'],
    circulatory: ['Circulatory support and hemodynamic measures', '循环支持与血流动力学指标'],
    other_scores: ['Additional severity and risk scores', '其他严重度与风险评分'],
  };

  function selMods() { return MODS.filter(m => m[3]); }
  function moduleKey(m) { return EX_KEYS[m[0]] || m[0].toLowerCase(); }
  function moduleConceptCount(m) {
    const groups = window.EU_CATALOG && window.EU_CATALOG.groupConcepts;
    const members = groups && groups[moduleKey(m)];
    return Array.isArray(members) ? members.length : (m[2] || 0);
  }
  function conceptIdsForModuleKey(key) {
    const groups = window.EU_CATALOG && window.EU_CATALOG.groupConcepts;
    const members = groups && groups[key];
    return Array.isArray(members) ? members.slice() : [];
  }
  function conceptIdsForModule(m) { return conceptIdsForModuleKey(moduleKey(m)); }
  function conceptMeta(id) {
    const dict = window.EU_CATALOG && window.EU_CATALOG.dict;
    const desc = window.EU_CATALOG && window.EU_CATALOG.desc;
    const row = dict && dict[id];
    const note = desc && desc[id];
    return {
      id,
      name: row ? t(row[0], row[1]) : id,
      unit: row && row[2] ? row[2] : '',
      desc: note ? t(note[0], note[1]) : '',
    };
  }
  function selectedConceptIdsForModule(m) {
    const key = moduleKey(m);
    const ids = conceptIdsForModule(m);
    if (!ids.length) return [];
    const saved = Array.isArray(exSelectedConcepts[key]) ? exSelectedConcepts[key] : (m[3] ? ids : []);
    const savedSet = new Set(saved);
    return ids.filter(id => savedSet.has(id));
  }
  function selectedConceptCount(m) {
    const ids = conceptIdsForModule(m);
    if (!ids.length) return m[3] ? moduleConceptCount(m) : 0;
    return m[3] ? selectedConceptIdsForModule(m).length : 0;
  }
  function conceptTotal(modules) { return (modules || []).reduce((a, m) => a + selectedConceptCount(m), 0); }
  function conceptN() { return conceptTotal(selMods()) + (minuteModules?.count() || 0); }
  function coreConceptN() { return conceptTotal(MODS.filter(m => m[4])); }
  function recommendedSelectionActive() {
    const selected = selMods();
    return !minuteModules?.keys().length && selected.length === CORE.length
      && selected.every(m => m[4])
      && selected.every(m => selectedConceptCount(m) === moduleConceptCount(m));
  }
  function modKeys() { return selMods().map(moduleKey).concat(minuteModules?.keys() || []); }
  function coreModuleKeys() { return MODS.filter(m => m[4]).map(moduleKey); }
  function runModuleKeys(mode) { return mode === 'recommended' ? coreModuleKeys() : modKeys(); }
  function selectedConceptPayload(moduleKeys) {
    const wanted = new Set(moduleKeys || modKeys());
    const payload = minuteModules?.payload(wanted) || {};
    MODS.forEach(m => {
      const key = moduleKey(m);
      if (!wanted.has(key)) return;
      const ids = conceptIdsForModule(m);
      const selected = ids.length ? selectedConceptIdsForModule(m) : [];
      if (selected.length) payload[key] = selected;
    });
    return payload;
  }
  function setModuleConceptSelection(m, ids) {
    const key = moduleKey(m);
    const all = conceptIdsForModule(m);
    const allowed = new Set(all);
    const clean = (ids || []).filter(id => allowed.has(id));
    if (!all.length || clean.length === all.length) delete exSelectedConcepts[key];
    else exSelectedConcepts[key] = clean;
    m[3] = !all.length ? !!m[3] : clean.length > 0;
  }
  function setAllConceptsInModule(m, on) {
    if (on) {
      delete exSelectedConcepts[moduleKey(m)];
      m[3] = true;
    } else {
      setModuleConceptSelection(m, []);
    }
    window.EU_STALE = true;
  }
  function toggleConceptInModule(m, concept) {
    const selected = new Set(selectedConceptIdsForModule(m));
    if (selected.has(concept)) selected.delete(concept);
    else selected.add(concept);
    setModuleConceptSelection(m, conceptIdsForModule(m).filter(id => selected.has(id)));
    window.EU_STALE = true;
  }
  function repaint() {
    const embedded = window.EU_EXTRACTION_EMBEDDED_WORKSPACE;
    if (embedded && typeof embedded.isMounted === 'function' && embedded.isMounted()) {
      embedded.repaint();
      return;
    }
    if (window.__euRender) window.__euRender();
  }
  // Background job events (SSE progress / continuity restore) must never
  // trigger a full-shell re-render while the user works on another route —
  // that wipes focus, IME composition, and uncommitted input there. Module
  // state is already updated; this screen re-renders from state on revisit.
  function backgroundRepaint() {
    const embedded = window.EU_EXTRACTION_EMBEDDED_WORKSPACE;
    if (embedded && typeof embedded.isMounted === 'function' && embedded.isMounted()) {
      embedded.repaint();
      return;
    }
    const raw = (location.hash || '#entry').slice(1).trim();
    if (raw === 'extraction' || raw === 'icd') repaint();
  }
  function escHtml(v) {
    return String(v == null ? '' : v).replace(/[&<>"']/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
  }
  function rememberExportPath(path, opts, registeredByJob) {
    if (!path) return Promise.resolve(null);
    try { localStorage.setItem('easyicu_last_export_dir', path); } catch (e) {}
    window.EU_LAST_EXPORT = Object.assign({}, window.EU_LAST_EXPORT || {}, { out_dir: path });
    const api = window.EU_API || {};
    // The extract job registers its own export (label, comparison choice): re-read the list, never re-register.
    const update = registeredByJob && api.hydrateWorkspaceRegistry ? api.hydrateWorkspaceRegistry()
      : (api.registerWorkspaceSource ? api.registerWorkspaceSource(path, opts || { active: true, crossdb: true }) : null);
    if (!update) return Promise.resolve(null);
    return update.then(registry => {
      window.EU_WORKSPACE_REGISTRY = registry;
      window.EU_VIZ_WORKSPACE = window.EU_CROSSDB_WORKSPACE = window.EU_PATIENT_DRILLDOWN = window.EU_COHORT_REVIEW = null;
      window.EU_PATIENT_SOURCES = null;
      backgroundRepaint();
      return registry;
    }).catch(err => {
      console.warn('[EasyICU] source registry update failed:', err);
      throw err;
    });
  }
  function exportDestinationLabel() {
    return hostedCopy('workspace', currentExportDir() || t('No export destination selected', '尚未选择导出目录'));
  }
  function exportDestinationHint() {
    if (currentExportDir() || hostedServer()) {
      return hostedCopy('destinationHint', t(
        'Each extraction creates a timestamped folder inside the selected destination.',
        '每次抽取都会在所选目录下创建带时间戳的文件夹。'
      ));
    }
    return t(
      'Choose an export destination before extraction starts.',
      '开始抽取前必须先选择导出目录。'
    );
  }
  function exportDestinationRequiredMessage() {
    return t('Choose an export destination before extracting.', '请先选择导出目录再开始抽取。');
  }
  function currentExportDir() {
    return hostedServer() ? '' : (exExportDir || (window.EU_SETTINGS && window.EU_SETTINGS.export_dir) || '');
  }
  // Consume the Copilot handoff config into real form state — the handoff was
  // previously take()n and discarded, leaving the classic form blank despite
  // everything the conversation had collected. exPath is deliberately NOT
  // prefilled (see its declaration): the folder scan stays the authoritative
  // source binding.
  function extractionTaskRunning() {
    const continuity = window.EU_EXTRACTION_JOB_CONTINUITY;
    return Boolean(continuity && continuity.isRunning && continuity.isRunning());
  }
  function applyGuidedPrefill(handoff) {
    const cfg = handoff && handoff.config;
    if (!cfg || typeof cfg !== 'object' || extractionTaskRunning()) return;
    if (cfg.cohort_preset && COHORT_PRESETS.some(p => p[0] === cfg.cohort_preset)) exCohortPreset = cfg.cohort_preset;
    if (Array.isArray(cfg.modules) && cfg.modules.length) {
      minuteModules?.setSelection(cfg.modules, cfg.concepts);
      const want = new Set(cfg.modules);
      MODS.forEach(m => { m[3] = want.has(moduleKey(m)) || want.has(m[0]); });
    }
    if (cfg.format && EX_EXT[cfg.format]) exFormat = cfg.format;
    if (cfg.export_dir) setExportDir(cfg.export_dir);
    if (Number.isFinite(cfg.max_patients)) exMaxPatients = cfg.max_patients;
    if (Number.isFinite(cfg.observation_window_hours) && cfg.observation_window_hours > 0) exWindowHours = cfg.observation_window_hours;
  }

  function applyStudySetup(setup, studySource) {
    if (!setup || typeof setup !== 'object') return null;
    // A server revision alone does not replace the currently displayed run.
    // Local pending changes still differ even before the server allocates one.
    const coordinate = setup.study_context_id ? JSON.stringify({ ...setup, revision: 0 }) : '';
    const sourcePath = String(studySource?.path || '').trim();
    const sourceDatabase = String(studySource?.database || '').trim();
    const source = sourcePath ? JSON.stringify([sourcePath, sourceDatabase]) : '';
    const sourceChanged = source !== exHydratedStudySource;
    const sameForm = coordinate && coordinate === exHydratedStudyCoordinate;
    if (sameForm && !sourceChanged) return setup;
    // A job's form values and study association describe that exact run.
    // Even a same-study revision (or the first study on a native run) must
    // wait: replacing those values would relabel the old terminal result.
    if (extractionTaskRunning()) return null;
    const nextStudyId = String(setup.study_context_id || '');
    const changingStudy = exHydratedStudyId && nextStudyId !== exHydratedStudyId;
    // Saving the scanned folder or its completed export preserves the local connection.
    const keepsConnection = sourcePath && (sourcePath === exPath.trim() || sourcePath === exportResult?.out_dir)
      && sourceDatabase === exScanResult?.db_key;
    const disconnect = changingStudy || (sourceChanged && (exReal !== 'connect' || exportJobId) && !keepsConnection);
    exHydratedStudySource = source;
    if (disconnect || (!sameForm && (exportJobId || exportResult || exportErr || exportCancelled))) {
      // A settled result describes its original source and configuration.
      abandonExtractionContinuity();
      exView = 'home';
      exportJobId = null; exportProg = null; exportResult = null; exportErr = null;
      exportCancelled = null; exportCohortReport = null; exportResourcePlan = null;
      exportRunMode = 'custom'; exportRunModules = null;
    }
    if (disconnect) {
      minuteModules?.reset();
      exReal = 'connect'; exPath = ''; exSource = null; exSetupStep = 'modules';
      exScanResult = null; exScanError = null; exDatabaseMismatch = null;
      convJobId = null; convProg = null; convResult = null; convErr = null;
    }
    if (!sameForm || disconnect) minuteModules?.setSelection(setup.modules, setup.concepts);
    if (sameForm) {
      if (disconnect) backgroundRepaint();
      return setup;
    }
    exHydratedStudyCoordinate = coordinate;
    exHydratedStudyId = nextStudyId;
    exportRunMode = 'custom'; exportRunModules = null;
    exExpectedDatabase = String(setup.expected_database || '').trim();
    exDatabaseMismatch = null;

    const cohort = setup.cohort && typeof setup.cohort === 'object' ? setup.cohort : {};
    exStudyCohortFields = coordinate ? new Set(Object.keys(cohort)) : null;
    exStudyFormatSpecified = !!EX_EXT[setup.export_format];
    exStudyConfigurationEdited = false;
    // Sparse/new studies must not inherit the previous study's form choices.
    exCohortPreset = 'all_icu';
    exAgeMin = 0; exAgeMax = 100; exMinLosHours = 0;
    exWindowHours = DEFAULT_OBSERVATION_WINDOW_HOURS;
    exExcludeReadmissions = false; exMaxPatients = 0;
    exFormat = 'parquet';
    const includeDiagnoses = Array.isArray(cohort.include_diagnoses) ? cohort.include_diagnoses : [];
    const excludeDiagnoses = Array.isArray(cohort.exclude_diagnoses) ? cohort.exclude_diagnoses : [];
    const requestedPreset = (cohort.icd_enabled || includeDiagnoses.length || excludeDiagnoses.length)
      ? 'icd' : String(cohort.preset || '');
    if (COHORT_PRESETS.some(row => row[0] === requestedPreset)) exCohortPreset = requestedPreset;
    if (Number.isFinite(cohort.age_min)) exAgeMin = Math.max(0, Math.min(100, cohort.age_min));
    if (Number.isFinite(cohort.age_max)) exAgeMax = Math.max(exAgeMin, Math.min(100, cohort.age_max));
    if (Number.isFinite(cohort.min_icu_los_hours)) exMinLosHours = Math.max(0, Math.min(168, cohort.min_icu_los_hours));
    const windowHours = Number.isFinite(cohort.observation_window_hours)
      ? cohort.observation_window_hours
      : (setup.time_window && (setup.time_window.observation_hours ?? setup.time_window.hours));
    if (Number.isFinite(windowHours)) {
      exWindowHours = Math.max(1, Math.min(MAX_OBSERVATION_WINDOW_HOURS, windowHours));
      if (exStudyCohortFields) exStudyCohortFields.add('observation_window_hours');
    }
    if (typeof cohort.exclude_readmissions === 'boolean') exExcludeReadmissions = cohort.exclude_readmissions;
    if (Number.isFinite(cohort.max_patients)) exMaxPatients = Math.max(0, cohort.max_patients);
    if (window.EUIcd && typeof window.EUIcd.apply === 'function') window.EUIcd.apply(cohort);

    const requestedModules = new Set(Array.isArray(setup.modules) ? setup.modules.map(String) : []);
    MODS.forEach(module => { module[3] = requestedModules.has(moduleKey(module)) || requestedModules.has(module[0]); });
    exSelectedConcepts = {};
    const execution = setup.execution_concepts && typeof setup.execution_concepts === 'object'
      ? setup.execution_concepts : {};
    const requestedConcepts = new Set([
      execution.outcome,
      execution.primary_exposure,
      ...(Array.isArray(execution.covariates) ? execution.covariates : []),
    ].map(value => String(value || '').trim()).filter(Boolean));
    if (requestedConcepts.size) {
      MODS.forEach(module => {
        const selected = conceptIdsForModule(module).filter(id => requestedConcepts.has(id));
        if (!selected.length) return;
        module[3] = true;
        setModuleConceptSelection(module, selected);
      });
    }
    if (EX_EXT[setup.export_format]) exFormat = setup.export_format;
    exAdvCohort = true;
    exCustomOpen = true;
    window.EU_STALE = true;
    if (disconnect) backgroundRepaint();
    return setup;
  }
  function noteStudyConfigurationEdit(...cohortFields) {
    if (!exHydratedStudyCoordinate) return;
    exStudyConfigurationEdited = true;
    cohortFields.forEach(key => exStudyCohortFields.add(key));
  }
  function setExportDir(path) {
    exExportDir = path || null;
    if (window.EU_API && window.EU_API.saveSetting) {
      window.EU_API.saveSetting('export_dir', exExportDir).catch(err => {
        console.warn('[EasyICU] export_dir setting save failed:', err);
      });
    }
  }
  function preparedDestinationHint() {
    return t('local prepared-data folder', '本地预处理数据文件夹');
  }
  function pathDisplay(path) {
    return path ? (hostedServer() ? String(path).replace(/\/+$/, '').split('/').pop() : path) : t('No folder selected', '尚未选择文件夹');  // hosted: no server path
  }
  function pathNeedsFolderChoice(path) {
    const raw = String(path || '').trim();
    if (!raw) return true;
    const normalized = raw.replace(/\/+$/, '') || '/';
    return normalized === '/' || normalized === '/Volumes';
  }

  /* continuity hook for Copilot / resume */
  window.__euExtractApply = function (modules) {
    abandonExtractionContinuity();
    if (Array.isArray(modules) && modules.length) {
      MODS.forEach(m => { m[3] = modules.includes(m[0]); });
    } else if (modules && typeof modules === 'object') {
      const keys = Array.isArray(modules.modules) ? new Set(modules.modules) : null;
      if (keys) MODS.forEach(m => { m[3] = keys.has(moduleKey(m)) || keys.has(m[0]); });
      if (modules.concepts && typeof modules.concepts === 'object') exSelectedConcepts = modules.concepts;
    }
    exView = 'done';
  };

  /* Switching the global data source invalidates any completed extraction:
     the previous run belonged to the other source. Reset to the start so the
     screen never shows a stale "Extraction complete" for the new source. */
  window.__euExtractReset = function () {
    abandonExtractionContinuity();
    minuteModules?.reset();
    exView = 'home';
    exReal = 'connect';
  };

  function runExtract(mode) {
    const runMode = mode === 'recommended' ? 'recommended' : 'custom';
    const modules = runModuleKeys(runMode);
    if (!modules.length) return;
    const outDir = currentExportDir();
    // An extraction writes files, so it needs a destination.
    if (!outDir && !hostedServer()) {
      exAdvExport = true;
      exCustomOpen = true;
      repaint();
      return;
    }
    const support = (exSource === 'module' && window.EU_EXTRACTION_EXPORT_SOURCE.refusal()) || (runMode === 'recommended' ? { ok: true, reason: 'recommended' } : cohortExportSupport());
    if (!support.ok) {
      abandonExtractionContinuity();
      exportRunMode = runMode;
      exportRunModules = modules;
      exportProg = null;
      exportResult = null;
      exportJobId = null;
      exportCancelRequested = false;
      exportErr = support.message || t('This cohort cannot be exported yet.', '这个队列暂不能导出。');
      exView = 'running';
      repaint();
      return;
    }
    abandonExtractionContinuity();
    exportRunMode = runMode;
    exportRunModules = modules;
    exportProg = null; exportResult = null; exportErr = null; exportCancelled = null; exportCohortReport = null; exportResourcePlan = null; exportJobId = null; exportCancelRequested = false;
    exOutputNotice = ''; exOutputError = ''; exSyncNotice = ''; exSyncError = '';
    exView = 'running'; repaint();
    const database = (exScanResult && exScanResult.db_key) || 'miiv';
    const conceptSelection = selectedConceptPayload(modules);
    // Needs a scanned/ready folder + live backend.
    const continuity = window.EU_EXTRACTION_JOB_CONTINUITY;
    if (exPath && window.EU_API && window.EU_API.postJSON && window.EventSource && continuity) {
      const payload = {
        path: exPath, database: database, modules: modules,
        format: hostedServer() ? 'parquet' : exFormat, merge: exMerge === 'merged', max_patients: exMaxPatients,
        include_feature_definitions: exIncludeDefinitions,
        cohort: runMode === 'recommended' ? recommendedCohortContract() : cohortContract(),
      };
      if (hostedServer()) payload.label = window.EU_EXTRACTION_HOSTED.exportLabel(database); else payload.out_dir = outDir;  // hosted: a new, recognisably named folder in the clinician's workspace
      if (Object.keys(conceptSelection).length) payload.concepts = conceptSelection;
      const ticket = continuity.prepare({
        kind: 'extract',
        source: { path: exPath, database },
        config: {
          run_mode: runMode,
          modules,
          concepts: payload.concepts,
          format: exFormat,
          merge: exMerge === 'merged',
          max_patients: exMaxPatients,
          out_dir: outDir,
        },
      });
      if (!ticket) {
        exportErr = t('The extraction reconnect metadata is invalid; the task was not started.', '抽取任务的续接信息无效；任务未启动。');
        repaint();
        return;
      }
      window.EU_API.postJSON('/api/jobs/extract', payload).then(r => {
        if (!continuity.attach(ticket, r.job_id) && continuity.isPending(ticket)) {
          continuity.abandon();
          exportErr = t('The extraction job returned an invalid task identifier.', '抽取任务返回了无效的任务标识。');
          repaint();
        }
      }).catch(err => {
        if (!continuity.isPending(ticket)) return;
        continuity.abandon();
        exportErr = String(err && err.message || err); repaint();
      });
    } else {
      exportErr = t(
        'Real extraction could not start. Reconnect a local source and restart the EasyICU WebApp so the job API and event stream are available.',
        '真实抽取无法启动。请重新连接本地数据源，并重启 EasyICU WebApp，确保任务 API 与事件流可用。'
      );
      repaint();
    }
  }
  function resetToCore() { minuteModules?.clear(); MODS.forEach(m => { m[3] = m[4]; }); exSelectedConcepts = {}; window.EU_STALE = true; }
  function setAllModules(on) { MODS.forEach(m => { m[3] = !!on; }); exSelectedConcepts = {}; if (!on) minuteModules?.clear(); window.EU_STALE = true; }
  function cancelExportJob() {
    if (!exportJobId || exportCancelRequested || !window.EU_API || !window.EU_API.postJSON) return;
    exportCancelRequested = true;
    exportProg = { phase: 'cancel', message: t('Cancel accepted. Stopping the current database query…', '已接受取消，正在停止当前数据库查询…') };
    repaint();
    window.EU_API.postJSON('/api/jobs/' + exportJobId + '/cancel', { reason: 'user_requested' })
      .catch(err => { exportErr = String(err && err.message || err); repaint(); });
  }

  /* ---- real-data connect + convert (the onboarding cliff) ---- */
  const CONV_STEPS = [
    ['Scan source tables', '扫描源数据表'],
    ['Convert to Parquet', '转换为 Parquet'],
    ['Write shard layout', '写入分片布局'],
    ['Index & freeze', '建立索引并冻结'],
  ];
  function copilotPrefillSummary() {
    return window.EU_EXTRACTION_STUDY_CONTEXT.renderPrefill(window.EU_EXTRACTION_CONTEXT.snapshot(), {
      t, icon, esc: escHtml, edited: exStudyConfigurationEdited,
      cohortLabel: t(cohortPresetMeta()[1], cohortPresetMeta()[2]), adult: adultPreset(),
      ageLabel: fmtAgeRange(), firstOnly: firstStayOnly(), windowLabel: fmtObservationWindow(exWindowHours),
    });
  }
  function connectFolderHint() {
    return window.EU_EXTRACTION_STUDY_CONTEXT.folderHint(exExpectedDatabase, { t, hostedCopy });
  }
  // Folders EasyICU already registered are one click away; the folder field
  // below stays for a new one. A hosted server's sources are the administrator's.
  function registeredSources() {
    if (hostedServer()) return [];
    return ((window.EU_WORKSPACE_REGISTRY || {}).sources || []).filter(row => row && row.ok && row.path);
  }
  function registeredSourcesHtml() {
    const rows = registeredSources();
    if (!rows.length) return '';
    return `<div class="ex-connect-registered"><span class="ex-connect-label">${t('Registered data', '已登记的数据')}</span>
      ${rows.map((row, i) => `<button type="button" class="ex-connect-registered-row" data-ex-registered="${i}">${icon('layers', 14)}<span><strong>${escHtml(row.label || row.database || '')}</strong><small>${escHtml(row.database || '')}</small></span></button>`).join('')}
    </div>`;
  }
  function connectState() {
    const opt = (src, ico, tEn, tZh, dEn, dZh) => `
      <button class="modcard" data-ex-src="${src}" style="align-items:flex-start;padding:14px;">
        <span style="flex:none;color:var(--ink-3);margin-top:1px;">${icon(ico, 17)}</span>
        <span style="min-width:0;"><span class="nm" style="display:block;">${t(tEn, tZh)}</span><span style="display:block;font-size:11px;color:var(--ink-4);margin-top:2px;font-weight:400;">${t(dEn, dZh)}</span></span>
      </button>`;
    return `
      <div class="cfg ex-connect-card">
        <div class="cfg-head">
          <div class="cfg-ico">${icon('folder', 17)}</div>
          <div class="grow"><div class="cfg-h">${t('Connect your data', '连接你的数据')}</div><div class="cfg-sub">${hostedServer() ? t('processed on the server only', '数据只在服务器上处理') : t('local-only · nothing is uploaded', '仅本地 · 不上传任何数据')}</div></div>
        </div>
        <div class="cfg-body">
          ${copilotPrefillSummary()}
          ${registeredSourcesHtml()}
          <label class="ex-connect-label" for="exPathInput">${t('Data folder', '数据文件夹')}</label>
          <div class="path-field editable ex-connect-path">
            <span class="pf-ico">${icon('folder', 14)}</span>
            <input class="pf-input" id="exPathInput" type="text" spellcheck="false" autocomplete="off" value="${escHtml(exPath)}" placeholder="${hostedCopy('placeholder', t('Paste or browse to an ICU data folder', '粘贴或浏览选择 ICU 数据文件夹'))}" aria-label="${t('Data folder path', '数据文件夹路径')}" />
            <button class="btn sm ghost ex-connect-browse" data-ex-browse>${icon('folder', 13)} ${t('Browse…', '浏览…')}</button>
          </div>
          <div class="ex-connect-primary">
            <div class="ex-connect-copy">
              <div class="ex-connect-copy-ico">${icon('shield', 15)}</div>
              <div>
                <div class="ex-connect-copy-title">${t('Select the ICU data folder', '选择 ICU 数据文件夹')}</div>
                <div class="ex-connect-copy-desc">${connectFolderHint()}</div>
              </div>
            </div>
            <button class="btn primary ex-connect-analyze" data-ex-analyze>${icon('folder', 14)} ${t('Choose folder and identify', '选择文件夹并识别')}</button>
          </div>
          <div class="ex-connect-actions">
            <button class="ex-linkbtn" data-ex-manual>${icon('sliders', 13)} ${t('Advanced: choose manually', '高级:手动选择')} <span class="chev">${icon('chevdown', 13)}</span></button>
          </div>
          <div class="adv-body mt-12" ${exManualSourceOpen ? '' : 'hidden'} data-ex-manual-body>
            <div class="pf-hint" style="font-size:11px;color:var(--ink-4);margin-bottom:10px;">${t('Use this only if automatic detection is wrong:', '仅在自动识别不正确时使用:')}</div>
            <div class="col gap-8">
              ${opt('prepared', 'layers', 'Prepared data path', '已转换的路径', 'Converted ICU tables such as Parquet/FST — ready now.', '已转换的 ICU 表(如 Parquet/FST),可直接使用。')}
              ${opt('module', 'download', 'Module export folder', '模块导出文件夹', 'A prior EasyICU export with a manifest — ready now.', '带 manifest 的既有 EasyICU 导出,可直接使用。')}
              ${opt('raw', 'db', 'Raw ICU files (CSV / CSV.GZ)', '原始 ICU 文件', 'Original CSV/CSV.GZ — needs one-time conversion first.', '原始 CSV/CSV.GZ,需先做一次性转换。')}
            </div>
          </div>
        </div>
      </div>`;
  }
  /* what a folder scan reports for each source kind */
  const DETECTED = {
    prepared: { db: 'MIMIC-IV v3.1', layout: ['Prepared (Parquet)', '已转换 (Parquet)'], tables: 26, modules: 19, ready: true },
    module:   { db: 'MIMIC-IV v3.1', layout: ['EasyICU module export', 'EasyICU 模块导出'], tables: 8, modules: 8, ready: true },
    raw:      { db: 'MIMIC-IV v3.1', layout: ['Raw CSV.GZ', '原始 CSV.GZ'], tables: 26, modules: 19, ready: false, size: '~2.1 GB', est: t('~3 min', '约 3 分钟') },
  };
  function scanningState() {
    return `
      <div class="cfg" style="max-width:680px;">
        <div class="cfg-head">
          <div class="cfg-ico"><span class="spin sm" style="width:17px;height:17px;"></span></div>
          <div class="grow"><div class="cfg-h">${t('Scanning folder…', '正在扫描文件夹…')}</div><div class="cfg-sub mono">${escHtml(pathDisplay(exPath))}</div></div>
          <span class="pill warn" style="height:20px;"><span class="dot"></span>${t('reading', '读取中')}</span>
        </div>
        <div class="cfg-body">
          <div class="col gap-8">
            ${/* The scan is a single opaque backend call: it reports no per-step
                  progress, so pinning step 1 to "done" and step 2 to "running"
                  asserted work we cannot observe. All three stay indeterminate
                  until /api/data/scan returns. */''}
            ${[['Locate source folder', '定位源文件夹'], ['Identify database layout', '识别数据库结构'], ['Count tables & columns', '统计表与字段']].map((s) =>
              `<div class="conv-step run" data-progress-source="live-indeterminate"><div class="conv-node"><span class="spin sm" style="width:12px;height:12px;border-top-color:#fff;"></span></div><div><div class="conv-t">${t(s[0], s[1])}</div></div><div></div></div>`).join('')}
          </div>
          <div class="note info mt-16" style="padding:10px 12px;"><div class="ico">${icon('shield', 14)}</div><div class="body"><div class="d" style="font-size:11px;margin:0;">${t('Read-only — EasyICU only inspects structure here, it doesn’t open patient rows yet.', '只读 —— 此处仅检查结构,尚未读取任何患者数据。')}</div></div></div>
        </div>
      </div>`;
  }
  // Map the live /api/data/scan payload onto the shape scanResultState renders.
  function scanFacts() {
    if (exScanResult) {
      const r = exScanResult;
      return {
        db: r.db || t('Unknown', '未知'),
        layout: r.layout || ['—', '—'],
        source: r.source || 'unknown',
        tables: r.tables, modules: r.modules,
        ready: !!r.ready,
        size: r.size_hint || '',
        est: r.source === 'raw' ? t('one-time', '一次性') : '',
        missing: r.missing_tables || [], sourceDataPath: r.source === 'module' ? String(r.source_data_path || '') : '',
      };
    }
    const d = DETECTED[exSource] || DETECTED.prepared;  // offline fallback
    return { db: d.db, layout: d.layout, source: exSource || 'prepared', tables: d.tables, modules: d.modules,
             ready: d.ready, size: d.size || '', est: d.est || '', missing: [] };
  }
  function scanErrorState() {
    const errorOwner = window.EasyICU?.guidedPi?.optional('errorText');
    const msg = errorOwner ? errorOwner.scanErrorText(exScanError, t)
        : t('This folder could not be scanned; choose another folder.', '无法扫描该文件夹，请选择其他文件夹。');
    return `
      <div class="cfg" style="max-width:680px;">
        <div class="cfg-head">
          <div class="cfg-ico" style="color:var(--bad,#c0392b);">${icon('alert', 17)}</div>
          <div class="grow"><div class="cfg-h">${exScanError === 'database_mismatch' ? t('Database does not match this study', '数据库与当前研究不匹配') : t('Folder not recognized', '未识别该文件夹')}</div><div class="cfg-sub mono">${escHtml(pathDisplay(exPath))}</div></div>
        </div>
        <div class="cfg-body">
          <div class="note mt-4" style="padding:11px 13px;background:color-mix(in srgb,var(--bad,#c0392b) 7%,transparent);border-color:color-mix(in srgb,var(--bad,#c0392b) 22%,transparent);">
            <div class="ico" style="color:var(--bad,#c0392b);">${icon('alert', 15)}</div>
            <div class="body"><div class="d" style="font-size:11.5px;margin:0;">${escHtml(msg)}</div></div>
          </div>
          <div class="row gap-8 mt-16">
            <button class="btn primary" data-ex-browse>${icon('folder', 13)} ${t('Choose another folder', '换一个文件夹')}</button>
            <button class="btn ghost" data-ex-rescan>${t('Back', '返回')}</button>
          </div>
        </div>
      </div>`;
  }
  function scanResultState() {
    if (exScanError) return scanErrorState();
    const d = scanFacts();
    const okHead = `
        <div class="cfg-head">
          <div class="cfg-ico" style="color:var(--ok);">${icon('check', 17, 2.6)}</div>
          <div class="grow"><div class="cfg-h">${t('Folder recognized', '已识别该文件夹')}</div><div class="cfg-sub mono">${escHtml(pathDisplay(exPath))}</div></div>
          <span class="pill ok" style="height:20px;"><span class="dot"></span>${escHtml(d.db)}</span>
        </div>`;
    const facts = [
      [t('Database', '数据库'), d.db],
      [t('Layout', '结构'), t(d.layout[0], d.layout[1])],
      [t('Source tables', '源数据表'), String(d.tables)],
      [t('Mappable modules', '可映射模块'), String(d.modules)],
    ];
    const sourceLabel = d.source === 'module'
      ? t('EasyICU module export', 'EasyICU 模块导出')
      : d.source === 'raw'
      ? t('Raw ICU files', '原始 ICU 文件')
      : t('Prepared ICU data path', '已转换 ICU 数据路径');
    const sourceCta = window.EU_EXTRACTION_EXPORT_SOURCE.sourceCta(d, hostedServer()), cta = d.ready
      ? `${sourceCta}<button class="btn ${sourceCta ? '' : 'primary'}" data-ex-usedata>${icon('arrow', 14)} ${d.source === 'module' ? t('Use this export', '使用这个导出') : t('Continue with prepared data', '继续使用已转换数据')}</button>`
      : hostedServer() ? '' : `<button class="btn primary" data-ex-startconv>${icon('refresh', 14)} ${t('Convert raw files', '转换原始文件')}${d.size ? ` · ${escHtml(d.size)}` : ''}${d.est ? ` · ${escHtml(d.est)}` : ''}</button>`;
    const note = d.ready
      ? `<div class="note ok mt-16" style="padding:10px 12px;"><div class="ico">${icon('check', 14, 2.6)}</div><div class="body"><div class="t" style="font-size:12px;">${t('Detected', '已识别')}: ${sourceLabel}</div><div class="d" style="font-size:11px;margin:0;">${d.source === 'module' ? hostedCopy('exportNote', t('This is an existing EasyICU export: its cohort and features are already fixed. Use it as a local source for review, or define a new cohort from the source data it was made from.', '这是已有的 EasyICU 导出：它的队列和特征已经固定。可以把它作为本地来源用于审阅；要定义新队列，请从生成它的源数据开始。')) : t('Already analysis-ready — no conversion needed. You can extract straight away.', '已是可分析格式 —— 无需转换,可直接抽取。')}</div></div></div>`
      : `<div class="note info mt-16" style="padding:10px 12px;"><div class="ico">${icon('shield', 14)}</div><div class="body"><div class="d" style="font-size:11px;margin:0;">${hostedCopy('rawNote', t(`One-time conversion to Parquet. Runs ${runsWhere()}; results are cached so a re-run is instant.`, `一次性转换为 Parquet，${runsWhere()}运行；结果会缓存，再次运行会很快。`))}</div></div></div>`;
    return `
      <div class="cfg" style="max-width:680px;">
        ${okHead}
        <div class="cfg-body">
          <div class="cols-2" style="gap:10px 18px;">
            ${facts.map(([k, v]) => `<div class="setup-row"><span class="k">${k}</span><span class="vv">${escHtml(v)}</span></div>`).join('')}
          </div>
          ${note}
          <div class="row gap-8 mt-16">
            ${cta}
            <button class="btn ghost" data-ex-rescan>${icon('back', 13)} ${t('Pick another folder', '换一个文件夹')}</button>
          </div>
        </div>
      </div>`;
  }

  // Driven by the live convert job (/api/jobs/convert + SSE). Renders real
  // per-file progress instead of the four fake CONV_STEPS.
  function convertingState() {
    const done = !!convResult && !convErr;
    const err = !!convErr;
    // A raw converter error (a Python exception, or text in another language)
    // reads as a plain sentence; the original stays folded below it.
    const errRaw = err ? String(convErr) : '';
    const errTechnical = err && (/Traceback|Error\b|Exception|errno|\.py\b|HTTP \d{3}/.test(errRaw)
      || (t('', 'zh') === 'zh' && !/[\u3400-\u9fff]/.test(errRaw)));
    const p = convProg || {};
    const cur = p.current || 0, tot = p.total || 0;
    const pct = tot ? Math.round((cur / tot) * 100) : (done ? 100 : 0);
    const c = (convResult && convResult.converted != null) ? convResult
            : (p.counts || { converted: 0, failed: 0, skipped: 0 });
    // A job that finishes with per-file failures still ends status='done'
    // (jobs.py). Treat that as a partial/degraded outcome, not a clean pass.
    const badRows = Number(c.bad_rows_skipped || 0);
    const partial = done && (Number(c.failed || 0) > 0 || badRows > 0 || c.data_quality_status === 'partial');
    const headIco = err ? `<div class="cfg-ico" style="color:var(--bad,#c0392b);">${icon('alert', 17)}</div>`
                  : partial ? `<div class="cfg-ico" style="color:var(--warn,#a66a00);">${icon('alert', 17)}</div>`
                  : done ? `<div class="cfg-ico" style="color:var(--ok);">${icon('check', 17, 2.6)}</div>`
                  : `<div class="cfg-ico"><span class="spin sm" style="width:17px;height:17px;"></span></div>`;
    const headTitle = err ? t('Conversion failed', '转换失败')
                    : partial ? t('Conversion finished with errors', '转换完成但有错误')
                    : done ? (convResult.nothing_to_do ? t('Already converted', '已转换') : t('Conversion complete', '转换完成'))
                    : t('Converting raw files…', '正在转换原始文件…');
    const pill = err ? `<span class="pill" style="height:20px;background:color-mix(in srgb,var(--bad,#c0392b) 14%,transparent);color:var(--bad,#c0392b);"><span class="dot" style="background:var(--bad,#c0392b);"></span>${t('failed', '失败')}</span>`
               : partial ? `<span class="pill warn" style="height:20px;flex-shrink:0;"><span class="dot"></span>${t('incomplete data', '数据不完整')}</span>`
               : done ? `<span class="pill ok" style="height:20px;"><span class="dot"></span>${t('done', '完成')}</span>`
               : `<span class="pill warn" style="height:20px;"><span class="dot"></span>${t('running', '进行中')}</span>`;
    let body;
    if (err) {
      body = `
        <div class="note mt-4" style="padding:11px 13px;background:color-mix(in srgb,var(--bad,#c0392b) 7%,transparent);border-color:color-mix(in srgb,var(--bad,#c0392b) 22%,transparent);">
          <div class="ico" style="color:var(--bad,#c0392b);">${icon('alert', 15)}</div>
          <div class="body">${errTechnical ? `<div class="d" style="margin:0;">${t('The files were not converted. Common causes: a file did not finish downloading or is damaged, it is not this database\'s original file, or the disk is full. You can retry.', '文件没有转换成功。常见原因：文件没下载完整或已损坏、不是该数据库的原始文件，或磁盘空间不足。可以重试。')} ${hostedServer() ? t('If it keeps failing, send the technical details to the administrator.', '如果反复失败，请把技术细节发给管理员。') : ''}</div>
            <details class="ex-conv-detail mt-4"><summary class="d">${t('Technical details', '技术细节')}</summary><div class="d mono" style="font-size:11.5px;margin:4px 0 0;white-space:pre-wrap;word-break:break-word;">${escHtml(errRaw)}</div></details>` : `<div class="d mono" style="font-size:11.5px;margin:0;">${escHtml(convErr)}</div>`}</div>
        </div>
        <div class="row gap-8 mt-16">
          <button class="btn primary" data-ex-startconv>${icon('refresh', 14)} ${t('Retry conversion', '重试转换')}</button>
          <button class="btn ghost" data-ex-rescan>${t('Start over', '重新开始')}</button>
        </div>`;
    } else {
      const bar = `
        <div style="height:8px;border-radius:999px;background:var(--surface-2,#eef0f4);overflow:hidden;margin:4px 0 10px;">
          <div style="height:100%;width:${pct}%;background:var(--accent,#2f7d6b);transition:width .25s;"></div>
        </div>`;
      const line = done
        ? (convResult.nothing_to_do
            ? t('All source tables were already converted — nothing to do.', '所有源表此前已转换 —— 无需重复处理。')
            : `${t('Converted', '已转换')} <b>${c.converted}</b> ${t('tables', '张表')}${c.skipped ? ` · ${c.skipped} ${t('cached', '缓存')}` : ''}${c.failed ? ` · ${c.failed} ${t('failed', '失败')}` : ''}.`)
        : `${tot ? `[${cur}/${tot}] ` : ''}${p.file ? `<span class="mono">${escHtml(p.file)}</span>` : t('preparing…', '准备中…')}${p.rows != null ? ` · ${Number(p.rows).toLocaleString()} ${t('rows', '行')}` : ''}`;
      const partialNote = partial
        ? `<div class="note warn mt-12" data-conversion-quality="partial" style="padding:10px 12px;"><div class="ico">${icon('alert', 14)}</div><div class="body"><div class="t" style="font-size:12px;">${c.failed || 0} ${t('source table(s) failed to convert', '张源表转换失败')} · ${badRows.toLocaleString()} ${t('malformed rows dropped', '行格式错误数据被丢弃')}</div><div class="d" style="font-size:11px;margin:0;">${t('This conversion does not establish complete analysis data. Repair the source and reconvert before extraction; cached outputs retain their quality warnings.', '此次转换不能证明分析数据完整。请修复源数据并重新转换后再抽取；缓存结果仍保留质量警告。')}</div></div></div>`
        : '';
      body = `
        ${bar}
        <div style="font-size:12px;color:var(--ink-3);min-height:18px;">${line}</div>
        ${done
          ? `${partialNote}<div class="row gap-8 mt-16"><button class="btn primary" data-ex-convdone ${partial ? 'disabled' : ''}>${icon('arrow', 14)} ${t('Continue to extraction', '继续抽取')}</button>${partial ? `<button class="btn ghost" data-ex-startconv>${icon('refresh', 13)} ${t('Re-run conversion', '重新转换')}</button>` : ''}</div>`
          : `<div class="note info mt-16" style="padding:10px 12px;"><div class="ico">${icon('shield', 14)}</div><div class="body"><div class="d" style="font-size:11px;margin:0;">${t(`Runs entirely ${runsWhere()}. Already-converted tables are skipped, so a re-run is fast.`, `全程${runsWhere()}运行。已转换的表会跳过，再次运行很快。`)}</div></div></div>`}`;
    }
    return `
      <div class="cfg" style="max-width:680px;">
        <div class="cfg-head">
          ${headIco}
          <div class="grow" style="min-width:0;"><div class="cfg-h">${headTitle}</div><div class="cfg-sub mono" style="overflow-wrap:anywhere;white-space:normal;">${escHtml(pathDisplay(exPath))} → ${preparedDestinationHint()}</div></div>
          ${pill}
        </div>
        <div class="cfg-body">${body}</div>
      </div>`;
  }
  function startConvert() {
    abandonExtractionContinuity();
    minuteModules?.resetForConnection();
    convProg = null; convResult = null; convErr = null; convJobId = null;
    exReal = 'converting'; repaint();
    const database = (exScanResult && exScanResult.db_key) || 'miiv';
    const continuity = window.EU_EXTRACTION_JOB_CONTINUITY;
    // Live path: submit a convert job, stream progress over SSE.
    if (window.EU_API && window.EU_API.postJSON && window.EventSource && continuity) {
      const ticket = continuity.prepare({
        kind: 'convert',
        source: { path: exPath, database },
        config: {},
      });
      if (!ticket) {
        convErr = t('The conversion reconnect metadata is invalid; the task was not started.', '转换任务的续接信息无效；任务未启动。');
        repaint();
        return;
      }
      window.EU_API.postJSON('/api/jobs/convert', { path: exPath, database: database })
        .then(r => {
          if (!continuity.attach(ticket, r.job_id) && continuity.isPending(ticket)) {
            continuity.abandon();
            convErr = t('The conversion job returned an invalid task identifier.', '转换任务返回了无效的任务标识。');
            repaint();
          }
        })
        .catch(err => {
          if (!continuity.isPending(ticket)) return;
          continuity.abandon();
          convErr = String(err && err.message || err); if (exReal === 'converting') repaint();
        });
    } else {
      convErr = t(
        'Real conversion could not start because the local job API or event stream is unavailable. Restart the EasyICU WebApp and retry.',
        '真实转换无法启动，因为本地任务 API 或事件流不可用。请重启 EasyICU WebApp 后重试。'
      );
      repaint();
    }
  }
  function startScan(src) {
    abandonExtractionContinuity();
    minuteModules?.resetForConnection();
    if (!String(exPath || '').trim()) {
      exSource = src || null;
      exScanResult = null;
      exScanError = 'no_path';
      exReal = 'scanresult';
      repaint();
      return;
    }
    exSource = src || null; exScanResult = null; exScanError = null; exDatabaseMismatch = null;
    exReal = 'scanning'; repaint();
    // Real folder recognition is authoritative only when returned by FastAPI.
    if (window.EU_API && window.EU_API.scanPath) {
      window.EU_API.scanPath(exPath, src).then(r => {
        if (exReal !== 'scanning') return;          // user navigated away
        if (r && r.ok) {
          exScanResult = r;
          exSource = r.source || src || null;
          const bridge = window.EU_EXTRACTION_STUDY_CONTEXT;
          if (exExpectedDatabase && (!bridge || !bridge.matchesDatabase(exExpectedDatabase, r.db_key))) {
            exDatabaseMismatch = { expected: exExpectedDatabase, actual: String(r.db_key || '') };
            exScanError = 'database_mismatch';
          }
          exReal = 'scanresult';
        }
        else { exScanError = (r && r.error) ? r : 'scan_failed'; exReal = 'scanresult'; }
        repaint();
      }).catch(err => {
        if (exReal !== 'scanning') return;
        exScanError = String(err && (err.code || err.message) || err); exReal = 'scanresult'; repaint();
      });
    } else {
      exScanError = 'scan_api_unavailable';
      exReal = 'scanresult';
      repaint();
    }
  }

  /* cross-mode hand-off → Copilot (same pipeline, conversational) */
  function handoffBar() {
    return `
    <div class="handoff">
      <span class="ho-ico">${icon('spark', 17)}</span>
      <div class="ho-body"><b>${t('Prefer to talk it through?', '想用对话完成？')}</b> ${t('Guided Copilot can pick the cohort, modules and export for you in plain conversation — same pipeline, same result.', '研究对话可以替你选好队列、模块和导出，走同一条流水线，结果相同。')}</div>
      <button class="btn" data-nav="guided">${icon('spark', 13)} ${t('Start Guided Copilot', '打开研究对话')} ${icon('arrow', 13)}</button>
    </div>`;
  }

  /* ---- the express recommended card ---- */
  function expressCard() {
    const exportReady = hostedServer() || !!currentExportDir();
    const cohortLead = t('all ICU stays', '全部 ICU 住院');
    return `
    <div class="express">
      <div class="express-grid">
        <div>
          <div class="eyebrow">${icon('spark', 13)} ${t('Recommended', '推荐')}</div>
          <h2>${t('Recommended extraction', '推荐抽取')}</h2>
          <p class="lead">${t('Sensible defaults for this database — ', '适用于当前数据库的合理默认 —— ')}${cohortLead}, ${t('the full available ICU window with a 30-day cap, and the six core feature modules. One click gives you analysis-ready tables.', '全可用 ICU 时间窗（30 天上限），以及六个核心特征模块。一键得到可直接分析的数据表。')}</p>
          <div class="express-chips">
            ${CORE.map((n, i) => `<span class="chip solid">${t(n, MODS.find(m => m[0] === n)[1])}</span>`).join('')}
          </div>
          <div class="express-meta">
            <span>${t('Cohort', '队列')} · <b>${cohortLead} · ${t('full window', '全窗口')}</b></span>
            <span>${t('Modules', '模块')} · <b>${CORE.length}</b></span>
            <span>${t('Concepts', '概念')} · <b>~${coreConceptN()}</b></span>
            <span>${t('Stays', '住院数')} · <b>${escHtml(fmtSampleCap())}</b></span>
          </div>
        </div>
        <div class="express-cta">
          <button class="btn primary lg" data-ex-run="recommended" ${exportReady ? '' : 'disabled'}>${icon('play', 16)} ${t('Run recommended extraction', '运行推荐抽取')}</button>
          ${exportReady ? '' : `<button class="btn sm ex-express-setdest" data-ex-express-setdest style="margin-top:8px;">${icon('folder', 13)} ${t('Choose export folder', '选择导出目录')}</button>`}
          <div class="note-line" style="${exportReady ? '' : 'color:var(--warn,#a66a00);'}">${icon(exportReady ? 'shield' : 'alert', 12)} ${exportReady ? hostedCopy('readyNote', t('local-only · nothing uploaded', '仅本地 · 不上传')) : exportDestinationRequiredMessage()}</div>
        </div>
      </div>
    </div>`;
  }

  function cohortPresetMeta() {
    return COHORT_PRESETS.find(p => p[0] === exCohortPreset) || COHORT_PRESETS[0];
  }
  function cohortPresetIsRealExportReady(id) {
    return REAL_EXPORT_COHORT_PRESETS.has(id);
  }
  function cohortPresetUsesConceptPrefilter(id) {
    return CONCEPT_DERIVED_COHORT_PRESETS.has(id);
  }
  function fmtHours(v) {
    return window.EU_EXTRACTION_STUDY_CONTEXT.formatHours(v, t);
  }
  function fmtObservationWindow(v) {
    return window.EU_EXTRACTION_STUDY_CONTEXT.formatObservationWindow(v, { t, defaultHours: DEFAULT_OBSERVATION_WINDOW_HOURS, maxHours: MAX_OBSERVATION_WINDOW_HOURS });
  }
  function adultPreset() { return ADULT_COHORT_PRESETS.has(exCohortPreset); }
  function effectiveAgeMin() { return adultPreset() ? Math.max(ADULT_AGE_FLOOR_YEARS, exAgeMin) : exAgeMin; }
  function firstStayOnly() { return exExcludeReadmissions || exCohortPreset === 'adult_first'; }
  function fmtAgeRange() {
    return window.EU_EXTRACTION_STUDY_CONTEXT.formatAgeRange(effectiveAgeMin(), exAgeMax, t);
  }
  function sepsisDefinitionRelevant() {
    const sepsis = window.EUExtractionSepsis;
    return sepsis && sepsis.relevant ? sepsis.relevant(modKeys()) : false;
  }
  function sepsisDefinitionContract() {
    const sepsis = window.EUExtractionSepsis;
    return sepsis && sepsis.contract ? sepsis.contract() : {};
  }
  function cohortContract() {
    const icd = (window.EUIcd && window.EUIcd.contract) ? window.EUIcd.contract() : {};
    return {
      preset: exCohortPreset,
      age_min: exAgeMin,
      age_max: exAgeMax,
      min_icu_los_hours: exMinLosHours,
      observation_window_hours: exWindowHours,
      exclude_readmissions: exExcludeReadmissions,
      icd_enabled: exCohortPreset === 'icd',
      sepsis_definition: sepsisDefinitionContract(),
      ...icd,
    };
  }
  function recommendedCohortContract() {
    return {
      preset: 'all_icu',
      age_min: 0,
      age_max: 100,
      min_icu_los_hours: 0,
      observation_window_hours: DEFAULT_OBSERVATION_WINDOW_HOURS,
      exclude_readmissions: false,
      icd_enabled: false,
      sepsis_definition: sepsisDefinitionContract(),
    };
  }
  window.EU_EXTRACTION_CONTEXT = {
    applyStudySetup,
    snapshot() {
    const recommended = exportRunMode === 'recommended';
    const cohort = recommended ? recommendedCohortContract() : cohortContract();
    const preset = COHORT_PRESETS.find(row => row[0] === cohort.preset) || COHORT_PRESETS[0];
    const active = window.EU_SOURCES && window.EU_SOURCES.activeSource ? window.EU_SOURCES.activeSource() : null;
    const resultPath = exportResult && exportResult.out_dir;
    const detectedDatabase = String(exScanResult && exScanResult.db_key || '').trim();
    const sourcePath = resultPath || (exReal === 'ready' ? exPath : '') || '';
    const matchingActive = active && active.path === sourcePath ? active : null;
    const sourceLabel = (matchingActive && matchingActive.label) || (resultPath
      ? 'EasyICU extraction'
      : (exExpectedDatabase ? exExpectedDatabase.toUpperCase() : 'Local EasyICU data'));
    const modules = (exportRunModules || runModuleKeys(recommended ? 'recommended' : 'custom')).slice();
    return {
      data_source: sourcePath ? {
        source_id: String(matchingActive && matchingActive.id || ''),
        path: sourcePath,
        label: sourceLabel,
        database: detectedDatabase || exExpectedDatabase || '',
      } : null,
      cohort: { ...cohort, max_patients: exMaxPatients },
      modules,
      preset_label: preset[1],
      export_format: exFormat,
      observation_hours: cohort.observation_window_hours,
      expected_database: exExpectedDatabase,
      study_context_id: exHydratedStudyId,
      configuration_fields: exStudyCohortFields ? {
        cohort: Array.from(exStudyCohortFields), export_format: exStudyFormatSpecified,
      } : null,
      completed: !!(exportResult && resultPath),
    };
    },
  };

  /* Minimal closure adapter for the dedicated long-job continuity owner. */
  function abandonExtractionContinuity() {
    if (window.EU_EXTRACTION_JOB_CONTINUITY) window.EU_EXTRACTION_JOB_CONTINUITY.abandon();
  }
  window.EU_EXTRACTION_JOB_HOST = {
    begin(record) {
      const source = record.source || {};
      const config = record.config || {};
      exPath = source.path || '';
      exScanResult = Object.assign({}, exScanResult || {}, { ok: true, db_key: source.database || '' });
      if (record.kind === 'extract') {
        const keepsForm = minuteModules ? minuteModules.reset(source) : exReal === 'ready';
        if (!keepsForm) {
          const modules = new Set(config.modules || []);
          MODS.forEach(m => { m[3] = modules.has(moduleKey(m)); });
          const concepts = config.concepts || {};
          exSelectedConcepts = Object.fromEntries(MODS.map(moduleKey).filter(key => Array.isArray(concepts[key]))
            .map(key => [key, concepts[key]]));
          minuteModules?.setSelection(config.modules, concepts);
        }
        exReal = 'ready';
        exportJobId = record.job_id;
        exportRunMode = config.run_mode === 'recommended' ? 'recommended' : 'custom';
        exportRunModules = Array.isArray(config.modules) ? config.modules.slice() : [];
        exFormat = config.format || 'parquet';
        exMerge = config.merge ? 'merged' : 'separate';
        exMaxPatients = Number(config.max_patients || 0);
        if (config.out_dir) exExportDir = config.out_dir;
        exportProg = null; exportResult = null; exportErr = null; exportCancelled = null; exportCohortReport = null; exportResourcePlan = null; exportCancelRequested = false;
        exView = 'running';
      } else {
        minuteModules?.resetForConnection();
        convJobId = record.job_id;
        convProg = null; convResult = null; convErr = null;
        exReal = 'converting';
      }
      repaint();
    },
    applyEvent(record, message) {
      if (!message || typeof message !== 'object') return;
      if (record.kind === 'extract') {
        if (exportJobId !== record.job_id) return;
        if (message.type === 'progress') {
          exportProg = message;
          if (message.resource_plan && typeof message.resource_plan === 'object') exportResourcePlan = message.resource_plan;
        }
        else if (message.type === 'start') {
          // The start event carries the resolved cohort report — the only
          // honest source for 'sampled N of M' truncation disclosure.
          exportCohortReport = message.cohort && typeof message.cohort === 'object' ? message.cohort : null;
          exportResourcePlan = message.resource_plan && typeof message.resource_plan === 'object' ? message.resource_plan : null;
        }
        else if (message.type === 'cancel_requested') {
          exportCancelRequested = true;
          exportProg = { phase: 'cancel', message: t('Cancel accepted. Stopping the current database query…', '已接受取消，正在停止当前数据库查询…') };
        } else if (message.type === 'end') {
          if (message.status === 'done') {
            exportResult = message.result && typeof message.result === 'object' ? message.result : {};
            window.EU_LAST_EXPORT = exportResult;
            exView = 'done'; window.EU_STALE = false; window.EU_HASWORK = true;
            const registeredByJob = Boolean(exportResult.registered_source && exportResult.registered_source.ok);
            if (exportResult.out_dir) rememberExportPath(exportResult.out_dir, null, registeredByJob).catch(() => {
              // Extraction itself succeeded; only the reusable-source
              // registration failed (rememberExportPath already logged the
              // cause). Keep that visible on the done card instead of
              // swallowing it — the files on disk are unaffected.
              exOutputError = t(
                'Extraction finished, but the export folder could not be registered as a reusable source. The files on disk are unaffected.',
                '抽取已完成，但导出目录未能注册为可复用数据源。磁盘上的文件不受影响。'
              );
              backgroundRepaint();
              return null;
            });
          } else if (message.status === 'cancelled') {
            // A user-requested cancel is not a failure: keep the partial result
            // payload (files already written + out_dir) so the terminal card can
            // say exactly what remains on disk instead of a red error.
            exportCancelled = message.result && typeof message.result === 'object' ? message.result : {};
          } else {
            exportErr = message.error || t('Extraction failed.', '抽取失败。');
          }
        }
      } else {
        if (convJobId !== record.job_id) return;
        if (message.type === 'progress') convProg = message;
        else if (message.type === 'end') {
          if (message.status === 'done') {
            convResult = message.result && typeof message.result === 'object' ? message.result : {};
          } else if (message.status === 'cancelled') {
            convErr = t('Conversion cancelled before completion.', '转换已在完成前取消。');
          } else {
            convErr = message.error || t('Conversion failed.', '转换失败。');
          }
        }
      }
      backgroundRepaint();
    },
    missing(record) {
      const message = window.EU_EXTRACTION_JOB_CONTINUITY.continuityMessage(record, true, null, t);
      if (record.kind === 'extract') { exportJobId = null; exportErr = message; exView = 'running'; }
      else { convJobId = null; convErr = message; exReal = 'converting'; }
      backgroundRepaint();
    },
    connectionLost(record, error) {
      const message = window.EU_EXTRACTION_JOB_CONTINUITY.continuityMessage(record, false, error, t);
      if (record.kind === 'extract') { exportErr = message; exView = 'running'; }
      else { convErr = message; exReal = 'converting'; }
      backgroundRepaint();
    },
  };
  function cohortExportSupport() {
    if (!cohortPresetIsRealExportReady(exCohortPreset)) {
      return {
        ok: false,
        reason: 'unsupported_preset',
        message: t(
          'This cohort preset is not wired to a real export denominator yet. Use All ICU, Adult first ICU stay, or Diagnosis / ICD cohort.',
          '这个队列预设还没有真实导出分母接线。请先使用全部 ICU、成年首次 ICU，或诊断 / ICD 队列。'
        ),
      };
    }
    if (exCohortPreset === 'icd') {
      const icd = (window.EUIcd && window.EUIcd.contract) ? window.EUIcd.contract() : {};
      const hasTokens = (icd.include_diagnoses || []).length || (icd.exclude_diagnoses || []).length;
      if (!hasTokens) {
        return {
          ok: false,
          reason: 'empty_icd_filter',
          message: t(
            'Add at least one ICD include or exclude token before exporting a diagnosis cohort.',
            '导出诊断队列前，请至少填写一个 ICD 包含或排除条件。'
          ),
        };
      }
    }
    return { ok: true, reason: 'ready' };
  }
  function cohortPresetCards() {
    return `
      <div class="cohort-preset-grid">
        ${COHORT_PRESETS.map(([id, en, zh, den, dzh]) => `
          <button class="cohort-preset ${exCohortPreset === id ? 'on' : ''} ${!cohortPresetIsRealExportReady(id) ? 'pending' : ''}" data-ex-cohort-preset="${id}">
            <span class="cp-dot"></span>
            <span class="cp-body"><span class="cp-title">${t(en, zh)}</span><span class="cp-sub">${t(den, dzh)}${!cohortPresetIsRealExportReady(id) ? ' · ' + t('planned, not export-ready', '计划中，暂不可真实导出') : ''}${cohortPresetUsesConceptPrefilter(id) ? ' · ' + t('concept prefilter, slower', '概念预筛，较慢') : ''}</span></span>
          </button>`).join('')}
      </div>`;
  }
  function rangeCtl(key, value, min, max, step, display) {
    return `
      <div class="range-ctl">
        <input type="range" min="${min}" max="${max}" step="${step}" value="${value}" data-ex-range="${key}" />
        <span class="range-val mono" data-ex-range-value="${key}">${display}</span>
      </div>`;
  }
  function ageRangeCtl() {
    const floor = adultPreset() ? ADULT_AGE_FLOOR_YEARS : 0;
    return `
      <div class="ex-age-range">
        <input type="number" inputmode="numeric" min="${floor}" max="100" step="1" value="${effectiveAgeMin()}" data-ex-range="age_min" aria-label="${t('Minimum age', '最小年龄')}" />
        <span>–</span>
        <input type="number" inputmode="numeric" min="${floor}" max="100" step="1" value="${exAgeMax}" data-ex-range="age_max" aria-label="${t('Maximum age; 100 means no upper limit', '最大年龄；100 表示不设上限')}" />
        <span class="ex-age-unit">${t('years', '岁')}${exAgeMax >= 100 ? t(' · no upper limit', ' · 不设上限') : ''}</span>
      </div>`;
  }
  function updateRangeLabel(root, key) {
    const el = root.querySelector(`[data-ex-range-value="${key}"]`);
    if (!el) return;
    if (key === 'los_min') el.textContent = fmtHours(exMinLosHours);
    else if (key === 'window') el.textContent = fmtObservationWindow(exWindowHours);
  }
  function fmtSampleCap() {
    return exMaxPatients > 0
      ? t('≤ ', '≤ ') + exMaxPatients.toLocaleString() + t(' stays (sample cap)', ' 次住院（采样上限）')
      : t('full cohort (no cap)', '完整队列（不限）');
  }
  function sampleCapCtl() {
    const opts = [[200, '200'], [500, '500'], [2000, '2,000'], [0, t('All', '全部')]];
    return `<div class="row gap-6" data-ex-cap>
      ${opts.map(([v, lbl]) => `<button type="button" class="chip ${exMaxPatients === v ? 'solid on' : ''}" data-cap="${v}">${escHtml(lbl)}</button>`).join('')}
    </div>`;
  }
  function cohortSummaryLine() {
    const preset = cohortPresetMeta();
    const icd = exCohortPreset === 'icd' && window.EUIcd && window.EUIcd.contract ? window.EUIcd.contract() : null;
    const included = icd ? (icd.include_diagnoses || []).join(', ') : '';
    const parts = [
      included ? 'ICD ' + included : t(preset[1], preset[2]),
      t('age ', '年龄 ') + fmtAgeRange(),
    ];
    if (exMinLosHours) parts.push(t('ICU LOS ≥ ', 'ICU 时长 ≥ ') + fmtHours(exMinLosHours));
    if (firstStayOnly()) parts.push(t('first ICU stay', '首次 ICU 住院'));
    parts.push(t('observe ', '观察 ') + fmtObservationWindow(exWindowHours));
    return parts.map(escHtml).join(' · ');
  }

  function extractionSetupSummary() {
    const preset = cohortPresetMeta();
    return {
      cohort: t(preset[1], preset[2]) + ' · ' + fmtObservationWindow(exWindowHours),
      moduleCount: modKeys().length,
      conceptCount: conceptN(),
      runnable: modKeys().length > 0,
    };
  }

  function icdSourceContext() {
    const result = exScanResult && typeof exScanResult === 'object' ? exScanResult : {};
    const database = String(result.db_key || '').trim();
    const databaseLabel = String(result.db || '').trim();
    return {
      database,
      databaseLabel,
      real: true,
    };
  }

  /* ---- cohort cfg ---- */
  function cohortPresetDetail(support) {
    if (exCohortPreset === 'icd') {
      return `<div class="ex-cohort-detail">
        ${window.EUIcd ? window.EUIcd.block(icdSourceContext()) : ''}
        ${support.ok ? '' : `<div class="ex-cohort-missing" role="status">${icon('alert', 12)} ${support.message}</div>`}
      </div>`;
    }
    return support.ok ? '' : `<div class="ex-cohort-missing" role="status">${icon('alert', 12)} ${support.message}</div>`;
  }
  function firstStayCtl() {
    if (exCohortPreset === 'adult_first') {
      return `<span class="ex-locked-switch"><span class="switch on is-locked" role="switch" aria-checked="true" aria-disabled="true"></span><span>${t('part of Adult first ICU stay', '「成年首次 ICU」已包含')}</span></span>`;
    }
    return switchEl(exExcludeReadmissions, 'readmissions');
  }
  function cohortCfg(options) {
    const stepMode = !!(options && options.stepMode);
    const cohortOpen = stepMode || exAdvCohort;
    const preset = cohortPresetMeta();
    const support = cohortExportSupport();
    return `
    <div class="cfg ex-collapsible ${cohortOpen ? 'open' : ''} ${stepMode ? 'ex-step-panel' : ''}">
      ${stepMode ? '' : `<div class="cfg-head">
        <div class="cfg-ico">${icon('cohort', 17)}</div>
        <div class="grow"><div class="cfg-h">${t('Cohort and time window', '队列与时间窗')}</div><div class="cfg-sub">${escHtml(t(preset[1], preset[2]))} · ${escHtml(fmtAgeRange())} · ${escHtml(fmtObservationWindow(exWindowHours))}</div></div>
        <button class="ex-section-toggle" data-ex-advc aria-expanded="${exAdvCohort ? 'true' : 'false'}">${exAdvCohort ? t('Collapse', '收起') : t('Edit', '修改')} <span class="chev">${icon('chevdown', 13)}</span></button>
      </div>`}
      <div class="cfg-body ex-advanced-body" ${cohortOpen ? '' : 'hidden'}>
        <section class="ex-cohort-group">
          <h3>${t('Starting population', '起点人群')}</h3>
          ${cohortPresetCards()}
          ${cohortPresetDetail(support)}
        </section>
        <section class="ex-cohort-group">
          <h3>${t('Inclusion criteria', '纳入条件')}</h3>
          ${advRow(t('Age at admission', '入院年龄'), ageRangeCtl())}
          ${advRow(t('Minimum ICU LOS', '最短 ICU 时长'), rangeCtl('los_min', exMinLosHours, 0, 168, 1, fmtHours(exMinLosHours)))}
          ${advRow(t('First ICU stay only', '只取首次 ICU 住院'), firstStayCtl())}
        </section>
        <section class="ex-cohort-group">
          <h3>${t('Observation time', '观察时间')}</h3>
          ${advRow(t('Window after ICU admission', '入 ICU 后观察'), rangeCtl('window', exWindowHours, 1, MAX_OBSERVATION_WINDOW_HOURS, 1, fmtObservationWindow(exWindowHours)))}
        </section>
      </div>
    </div>`;
  }
  function advRow(label, ctl) {
    return `<div class="adv-row"><span class="adv-label">${label}</span><span class="adv-control">${ctl}</span></div>`;
  }
  function switchEl(on, key) { return `<span class="switch ${on ? 'on' : ''}" role="switch" aria-checked="${on}" tabindex="0" ${key ? `data-ex-switch="${key}"` : ''}></span>`; }

  /* ---- modules cfg ---- */
  function sepsisDefinitionPanel() {
    const sepsis = window.EUExtractionSepsis;
    return sepsis && sepsis.panel
      ? sepsis.panel({
        moduleKeys: modKeys(),
        database: (exScanResult && exScanResult.db_key) || 'miiv',
        t,
        icon,
        escHtml,
      })
      : '';
  }
  function conceptRows(m) {
    const ids = conceptIdsForModule(m);
    const selected = new Set(selectedConceptIdsForModule(m));
    if (!ids.length) {
      return `<div class="mod-empty">${t('Concept catalog is still loading for this module.', '这个模块的特征字典仍在加载。')}</div>`;
    }
    return ids.map(id => {
      const meta = conceptMeta(id);
      const on = selected.has(id);
      return `
        <button class="concept-toggle ${on ? 'on' : ''}" data-ex-concept="${escHtml(id)}" title="${escHtml(meta.desc || meta.name)}">
          <span class="mk">${on ? icon('check', 10, 3) : ''}</span>
          <span class="cx-main"><span class="cx-name">${escHtml(meta.name)}</span><span class="cx-id mono">${escHtml(id)}</span></span>
          ${meta.unit ? `<span class="cx-unit mono">${escHtml(meta.unit)}</span>` : ''}
        </button>`;
    }).join('');
  }
  function modCard(m, i) {
    const on = m[3];
    const key = moduleKey(m);
    const description = MODULE_DESCRIPTIONS[key] || ['', ''];
    const total = moduleConceptCount(m);
    const selected = selectedConceptCount(m);
    const open = exExpandedMod === key;
    // A module that is not picked shows its size; "0/7" read like a failed count.
    const featureCount = selected === total || selected === 0 ? String(total) : `${selected}/${total}`;
    return `
    <article class="modcard ${on ? 'on' : ''} ${open ? 'open' : ''} ${m[4] ? 'core' : ''}" data-ex-mod-card="${i}">
      <div class="modcard-head">
        <button class="mod-pick" data-ex-mod="${i}">
          <span class="mk">${on ? icon('check', 11, 3) : ''}</span>
          <span class="mod-copy"><span class="nm">${t(m[0], m[1])}</span></span>
        </button>
        <button class="mod-detail-btn" data-ex-mod-details="${i}" aria-expanded="${open ? 'true' : 'false'}" aria-label="${open ? t('Hide features', '收起特征') : t('Choose features', '选择特征')}: ${t(m[0], m[1])}">
          <span>${featureCount} ${t('features', '项')}</span>${icon('chevdown', 12)}
        </button>
      </div>
      ${open ? `
        <div class="mod-concepts">
          <p class="mod-open-desc">${escHtml(t(description[0], description[1]))}</p>
          <div class="mod-concept-toolbar">
            <span class="hint">${selected} / ${total} ${t('features selected', '个特征已选')}</span>
            <span class="spacer"></span>
            <button class="linkbtn" data-ex-concepts-all="${i}">${t('All in module', '本模块全选')}</button>
            <button class="linkbtn" data-ex-concepts-clear="${i}">${t('Clear module', '清空本模块')}</button>
          </div>
          <div class="concept-list">${conceptRows(m)}</div>
        </div>` : ''}
    </article>`;
  }
  function modulesCfg() {
    const selectedCount = modKeys().length;
    return `
    <div class="cfg ex-modules-primary">
      <div class="cfg-head">
        <div class="grow"><div class="cfg-h">${t('Data modules', '提取模块')}</div></div>
        <div class="ex-module-actions">
          <span class="ex-selection-count"><b>${selectedCount}</b> ${t('modules', '个模块')} · <b>${conceptN()}</b> ${t('features', '个特征')}</span>
          ${recommendedSelectionActive() ? '' : `<button class="linkbtn ex-restore-modules" data-ex-core>${t('Use recommended modules', '选择推荐模块')}</button>`}
        </div>
      </div>
      <div class="cfg-body">
        <div class="ex-module-toolbar"><span>${t('Hourly modules', '小时级模块')}</span><span class="grow"></span><button class="linkbtn" data-ex-selectall ${selMods().length === MODS.length ? 'disabled' : ''}>${t('Select all', '全选')}</button><button class="linkbtn" data-ex-clearmods ${selectedCount === 0 ? 'disabled' : ''}>${t('Clear all', '清空')}</button></div>
        <div class="modgrid" id="exModGrid">
          ${MODS.map(modCard).join('')}
        </div>
        ${exExpandedMod && String(exExpandedMod).startsWith('sepsis3_') ? sepsisDefinitionPanel() : ''}
        ${minuteModules?.markup() || ''}
      </div>
    </div>`;
  }

  const EX_SETUP_STEPS = [
    ['modules', 'Features', '特征'],
    ['cohort', 'Cohort', '队列'],
    ['export', 'Export', '导出'],
  ];
  function setupStepIndex() {
    const index = EX_SETUP_STEPS.findIndex(step => step[0] === exSetupStep);
    return index < 0 ? 0 : index;
  }
  function setupStepper() {
    const current = setupStepIndex();
    return `
      <nav class="ex-setup-steps" aria-label="${t('Extraction setup progress', '抽取设置进度')}">
        ${EX_SETUP_STEPS.map((step, index) => `
          <button type="button" class="ex-setup-step ${index === current ? 'current' : ''} ${index < current ? 'complete' : ''}"
            data-ex-step-target="${step[0]}" ${index > current ? 'disabled' : ''} ${index === current ? 'aria-current="step"' : ''}>
            <span class="ex-step-number">${index < current ? icon('check', 10, 3) : index + 1}</span>
            <span>${t(step[1], step[2])}</span>
          </button>`).join('')}
      </nav>`;
  }
  function setupStepPage() {
    if (exSetupStep === 'cohort') {
      const support = cohortExportSupport();
      return `
        <section class="ex-step-page" data-ex-step-page="cohort">
          <div class="ex-step-copy">
            <span>${t('Step 2 of 3', '第 2 步，共 3 步')}</span>
            <h2 class="ex-step-heading" tabindex="-1">${t('Define the cohort and time window', '设置队列与时间窗')}</h2>
            <p>${t('Choose who enters the cohort and how much ICU time is observed.', '确定哪些住院进入队列，以及需要观察多长时间。')}</p>
          </div>
          ${cohortCfg({ stepMode: true })}
          <div class="ex-step-actions">
            <button class="btn ghost" data-ex-step-back="modules">${icon('back', 13)} ${t('Back to features', '返回特征')}</button>
            <span class="ex-step-summary">${cohortSummaryLine()}</span>
            <button class="btn primary" data-ex-step-next="export" ${support.ok ? '' : 'disabled'}>${t('Confirm cohort', '确认队列')} ${icon('arrow', 13)}</button>
          </div>
        </section>`;
    }
    if (exSetupStep === 'export') {
      return `
        <section class="ex-step-page" data-ex-step-page="export">
          <div class="ex-step-copy">
            <span>${t('Step 3 of 3', '第 3 步，共 3 步')}</span>
            <h2 class="ex-step-heading" tabindex="-1">${t('Choose export settings', '设置导出方式')}</h2>
            <p>${t('Choose the file format and destination, then review the final extraction summary.', '选择文件格式和保存位置，然后核对最终抽取摘要。')}</p>
          </div>
          ${exportCfg({ stepMode: true })}
          ${summaryRail({ showBack: true })}
        </section>`;
    }
    return `
      <section class="ex-step-page" data-ex-step-page="modules">
        <h2 class="ex-step-heading sr-only" tabindex="-1">${t('Choose modules and features', '选择模块与特征')}</h2>
        ${modulesCfg()}
        <div class="ex-step-actions ex-step-actions-modules">
          <span>${modKeys().length} ${t('modules', '个模块')} · ${conceptN()} ${t('features selected', '个特征已选')}</span>
          <button class="btn primary" data-ex-step-next="cohort" ${modKeys().length ? '' : 'disabled'}>${t('Confirm features', '确认模块与特征')} ${icon('arrow', 13)}</button>
        </div>
      </section>`;
  }
  function setupFlow() {
    return `<div class="ex-setup-flow">${setupStepper()}${setupStepPage()}</div>`;
  }
  function setupStepSubtitle() {
    if (exSetupStep === 'cohort') return t('Set the cohort and observation window. Your feature selection is already saved.', '设置队列与观察窗口；上一页的特征选择已经保留。');
    if (exSetupStep === 'export') return hostedServer() ? t('Review the extraction before it starts.', '开始前核对本次抽取。') : t('Choose the output format and review the extraction before it starts.', '选择导出格式，并在开始前核对本次抽取。');
    return t('Choose the modules and features to extract. Cohort settings come next.', '先选择要提取的模块与特征；确认后再设置队列。');
  }
  function moveToSetupStep(next) {
    if (!EX_SETUP_STEPS.some(step => step[0] === next)) return;
    if (exSetupStep === 'cohort' && next === 'export') noteStudyConfigurationEdit(...Object.keys(cohortContract()));
    exSetupStep = next;
    exExpandedMod = null;
    repaint();
    setTimeout(() => {
      const heading = document.querySelector('[data-ex-step-page] .ex-step-heading');
      if (!heading) return;
      const reducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      heading.focus({ preventScroll: true });
      const scroller = document.querySelector('.eudata-main');
      if (scroller && scroller.scrollTo) scroller.scrollTo({ top: 0, behavior: reducedMotion ? 'auto' : 'smooth' });
      else if (window.scrollTo) window.scrollTo({ top: 0, behavior: reducedMotion ? 'auto' : 'smooth' });
    }, 30);
  }

  /* ---- export cfg ---- */
  function exportCfg(options) {
    const stepMode = !!(options && options.stepMode);
    const exportOpen = stepMode || exAdvExport;
    const fmtSeg = hostedServer() ? `<span>${hostedCopy('format')}</span>` : `<div class="seg" data-ex-fmt><button class="${exFormat === 'parquet' ? 'active' : ''}" data-val="parquet">Parquet</button><button class="${exFormat === 'csv' ? 'active' : ''}" data-val="csv">CSV</button><button class="${exFormat === 'excel' ? 'active' : ''}" data-val="excel">Excel</button></div>`;
    const destination = currentExportDir();
    const hintTone = destination || hostedServer() ? 'var(--ink-4)' : 'var(--warn,#a66a00)';
    return `
    <div class="cfg ex-collapsible ${exportOpen ? 'open' : ''} ${stepMode ? 'ex-step-panel' : ''}" data-ex-export-panel>
      ${stepMode ? '' : `<div class="cfg-head">
        <div class="cfg-ico">${icon('download', 17)}</div>
        <div class="grow"><div class="cfg-h">${t('Export settings', '导出设置')}</div><div class="cfg-sub">${exFormat.toUpperCase()} · ${exIncludeDefinitions ? t('definition manifest included', '包含定义清单') : t('definition manifest off', '不含定义清单')} · ${hostedServer() ? hostedCopy('savedSub') : destination ? escHtml(destination) : t('choose a local folder', '请选择本地目录')}</div></div>
        <span class="pill"><span class="dot"></span>${exFormat.toUpperCase()}</span>
        <button class="ex-section-toggle" data-ex-adve aria-expanded="${exAdvExport ? 'true' : 'false'}">${exAdvExport ? t('Collapse', '收起') : t('Edit', '修改')} <span class="chev">${icon('chevdown', 13)}</span></button>
      </div>`}
      <div class="cfg-body ex-advanced-body" ${exportOpen ? '' : 'hidden'}>
        ${advRow(t('Format', '格式'), fmtSeg)}
        <div class="ex-export-destination">
          <div class="path-field ex-export-path"><span class="pf-ico">${icon('folder', 14)}</span><span class="pf-path ${destination || hostedServer() ? '' : 'muted'}">${escHtml(exportDestinationLabel())}</span></div>
          ${hostedServer() ? '' : `<button class="btn sm ghost ex-export-browse" data-ex-export-browse>${icon('folder', 13)} ${t('Browse...', '浏览...')}</button>
          <button class="btn sm ghost ex-export-create" data-ex-export-create>${icon('plus', 13)} ${t('New folder', '新建目录')}</button>`}
        </div>
        <div class="note-line mt-8" style="font-size:11px;color:${hintTone};">${icon(destination || hostedServer() ? 'shield' : 'alert', 11)} ${exportDestinationHint()}</div>
        <div class="ex-definition-option">
          <div>
            <div class="def-title">${t('Feature definition manifest', '特征定义清单')}</div>
            <div class="def-copy">${t('Write feature_definitions.json/csv with selected IDs, units, exported files, callback provenance, and project path.', '写入 feature_definitions.json/csv：包含已选特征 ID、单位、导出文件、callback 来源和项目路径。')}</div>
            <details class="def-example">
              <summary>${t('What will be written?', '会导出什么?')}</summary>
              <div class="def-example-grid">
                <span>${t('concept_id', '特征 ID')}</span><b>age</b>
                <span>${t('module file', '模块文件')}</span><b>demographics.parquet</b>
                <span>${t('unit', '单位')}</span><b>years</b>
                <span>${t('callback', '回调')}</span><b>easyicu.api.load_concepts</b>
                <span>${t('project path', '项目路径')}</span><b>${hostedCopy('definitionPath', t('your local EasyICU repo path', '本机 EasyICU 项目路径'))}</b>
              </div>
              <div class="def-example-note">${t('Raw table/column lineage is included only when the catalog declares it; otherwise the manifest says not_declared_in_current_catalog instead of guessing.', '只有 catalog 明确声明原始表/列来源时才写入 raw table/column；否则清单会写 not_declared_in_current_catalog，不会猜。')}</div>
            </details>
          </div>
          ${switchEl(exIncludeDefinitions, 'definitions')}
        </div>
        <div class="col gap-12">
          ${advRow(t('Stay sample cap', '抽取住院数上限'), sampleCapCtl())}
          ${advRow(t('Merge mode', '合并方式'), `<div class="seg" data-ex-merge><button class="${exMerge === 'separate' ? 'active' : ''}" data-val="separate">${t('Separate', '分文件')}</button><button class="${exMerge === 'merged' ? 'active' : ''}" data-val="merged">${t('Merge one', '合并单文件')}</button></div>`)}
        </div>
      </div>
    </div>`;
  }

  /* ---- compact action summary ---- */
  function summaryRail(options) {
    const showBack = !!(options && options.showBack);
    const support = cohortExportSupport();
    const exportReady = hostedServer() || !!currentExportDir();
    const extractDisabled = !modKeys().length || !support.ok || !exportReady;
    // Recommended features do not authorize replacing the reviewed cohort.
    const runMode = 'custom';
    const summaryMessage = !exportReady ? exportDestinationRequiredMessage() : (support.ok ? hostedCopy('dockLine', t('local-only · reproducible manifest', '仅本地 · 可复现清单')) : support.message);
    return `
    <div class="ex-action-dock">
      <div class="ex-action-summary">
        <div class="ex-action-title">${t('Ready to extract', '准备抽取')}</div>
        <div class="ex-action-line">
          <span>${escHtml(fmtSampleCap())}</span>
          <span id="exSumMods">${modKeys().length} ${t('modules', '个模块')}</span>
          <span id="exSumConc">${conceptN()} ${t('features', '个特征')}</span>
          <span>${exFormat.toUpperCase()}</span>
        </div>
        <div class="note-line">${icon(support.ok && exportReady ? 'shield' : 'alert', 11)} ${summaryMessage}</div>
      </div>
      <div class="ex-action-buttons">
        ${showBack ? `<button class="btn ghost" data-ex-step-back="cohort">${icon('back', 13)} ${t('Back to cohort', '返回队列')}</button>` : ''}
        ${exportReady ? '' : `<button class="btn ghost" data-ex-express-setdest>${icon('folder', 13)} ${t('Choose folder', '选择目录')}</button>`}
        <button class="btn primary ex-run-primary" data-ex-run="${runMode}" ${extractDisabled ? 'disabled' : ''}>${icon('download', 14)} ${t('Start extraction', '开始抽取')}</button>
      </div>
    </div>`;
  }

  /* ---- running / done states ---- */
  function cohortScaleNote() {
    // Truncation transparency: a capped sample must never masquerade as the
    // full cohort downstream (Patient Review / Agent read this export).
    const rep = exportCohortReport;
    if (!rep) return '';
    const sel = Number(rep.selected || 0);
    const before = Number(rep.selected_before_cap || 0);
    if (rep.sampling && before > sel) return t(`random sample of ${sel.toLocaleString()} from ${before.toLocaleString()} matched stays`, `从 ${before.toLocaleString()} 条匹配住院中随机抽取 ${sel.toLocaleString()} 条`);
    if (rep.max_patients_applied && before > sel) {
      return t(`sampled ${sel.toLocaleString()} of ${before.toLocaleString()} matched stays (sample cap)`, `已从 ${before.toLocaleString()} 条匹配住院中采样 ${sel.toLocaleString()} 条（采样上限）`);
    }
    if (rep.max_patients_applied) {
      return t(`first ${sel.toLocaleString()} stays (sample cap applied at selection)`, `前 ${sel.toLocaleString()} 条住院（选择时已应用采样上限）`);
    }
    return sel ? t(`${sel.toLocaleString()} stays · full matched cohort`, `${sel.toLocaleString()} 条住院 · 完整匹配队列`) : '';
  }
  function extractionSupportFiles(result) {
    if (!result || typeof result !== 'object') return [];
    const rows = [];
    if (result.manifest) rows.push({ file: result.manifest, manifest: true });
    if (Array.isArray(result.definition_files)) rows.push(...result.definition_files);
    if (result.column_metadata) rows.push({ file: result.column_metadata, metadata: true });
    if (result.readme) rows.push({ file: result.readme, readme: true });
    return rows.filter((row, index, all) => row.file && all.findIndex(item => item.file === row.file) === index);
  }
  function extractionHandoffReceipt() {
    const result = exportResult && typeof exportResult === 'object' ? exportResult : {};
    const snapshot = window.EU_EXTRACTION_CONTEXT && window.EU_EXTRACTION_CONTEXT.snapshot
      ? window.EU_EXTRACTION_CONTEXT.snapshot() : {};
    const source = snapshot.data_source || {};
    const databaseKey = String(source.database || '').toLowerCase();
    const databaseLabel = window.EU_DATABASE_NAMES.name(databaseKey) || String(source.database || source.label || '');
    return {
      id: 'extraction-' + String(exportJobId || Date.now()),
      job_id: String(exportJobId || ''),
      database: databaseLabel,
      source_label: String(source.label || ''),
      output_dir: String(result.out_dir || ''),
      data_file_count: Number(result.file_count || (Array.isArray(result.files) ? result.files.length : 0)),
      support_file_count: extractionSupportFiles(result).length,
      total_rows: result.total_rows == null ? null : Number(result.total_rows),
      cohort_summary: cohortScaleNote() || extractionSetupSummary().cohort,
      modules: Array.isArray(snapshot.modules) ? snapshot.modules.slice(0, 30) : [],
      export_format: String(snapshot.export_format || ''),
      expected_database: String(snapshot.expected_database || ''),
      receipt_kind: result.out_dir ? 'extraction_result' : 'extraction_setup',
    };
  }
  function sourceBindingSnapshot() {
    const active = window.EU_SOURCES && window.EU_SOURCES.activeSource
      ? window.EU_SOURCES.activeSource() : null;
    const database = String(exScanResult && exScanResult.db_key || exExpectedDatabase || '').trim();
    const path = String(exPath || active && active.path || '').trim();
    // The scan reports "Unknown" for families without a display label (demo
    // exports); that placeholder must not become the persisted source label.
    const scanned = String(exScanResult && exScanResult.db || '').trim();
    const label = String(
      (scanned && !/^(unknown|未知)$/i.test(scanned) ? scanned : '')
      || active && active.label
      || database.toUpperCase()
      || t('Local ICU data', '本地 ICU 数据')
    ).trim();
    return {
      ready: exReal === 'ready' && !!path && !!database,
      data_source: {
        source_id: String(active && active.id || ''),
        path,
        label,
        database,
      },
    };
  }
  function bindSourceToCopilot() {
    const snapshot = sourceBindingSnapshot();
    const store = window.EU_STUDY_CONTEXT;
    if (!snapshot.ready || !store || typeof store.update !== 'function' || typeof store.persist !== 'function') {
      return Promise.reject(new Error(t(
        'Select and validate a local ICU data folder first.',
        '请先选择并验证本地 ICU 数据文件夹。'
      )));
    }
    const refreshed = typeof store.refreshActiveFromServer === 'function'
      ? store.refreshActiveFromServer()
      : Promise.resolve();
    return Promise.resolve(refreshed).then(() => {
      store.update(
        { data_source: snapshot.data_source },
        { persist: false, reason: 'extraction-source-binding' },
      );
      return store.persist();
    }).then(saved => ({
      id: 'source-binding-' + Date.now(),
      receipt_kind: 'data_source_binding',
      database: snapshot.data_source.database,
      source_label: snapshot.data_source.label,
      study_context_id: String(saved && saved.id || ''),
      study_revision: Number(saved && saved.revision || 0),
    }));
  }
  function syncExtractionToCopilot() {
    const store = window.EU_STUDY_CONTEXT;
    if (!store || typeof store.handoff !== 'function') {
      return Promise.reject(new Error(t('StudyContext sync is unavailable.', '研究配置同步暂不可用。')));
    }
    if (exDatabaseMismatch) {
      return Promise.reject(new Error(t(
        'The selected folder does not match the database requested in Copilot. Choose the matching folder before syncing.',
        '所选文件夹与 Copilot 要求的数据库不匹配。请先选择正确的数据库目录再同步。'
      )));
    }
    const snapshot = window.EU_EXTRACTION_CONTEXT && window.EU_EXTRACTION_CONTEXT.snapshot
      ? window.EU_EXTRACTION_CONTEXT.snapshot() : {};
    const current = typeof store.active === 'function' ? store.active() : null;
    const currentDatabase = current && current.data_source ? current.data_source.database : '';
    const nextDatabase = snapshot && snapshot.data_source ? snapshot.data_source.database : '';
    const bridge = window.EU_EXTRACTION_STUDY_CONTEXT;
    const allowSourceRebind = !currentDatabase || !!(
      bridge && typeof bridge.matchesDatabase === 'function'
      && bridge.matchesDatabase(currentDatabase, nextDatabase)
    );
    const handoff = store.handoff({
      sourceRoute: 'extraction', targetRoute: 'guided',
      continueExisting: true, allowSourceRebind,
    });
    return Promise.resolve(handoff && handoff.persisted).then(saved => Object.assign(
      extractionHandoffReceipt(),
      {
        study_context_id: String(saved && saved.id || ''),
        study_revision: Number(saved && saved.revision || 0),
      },
    ));
  }
  function notifyCopilotOfExtraction(receipt) {
    const copilot = window.EasyICU.guidedPi.optional('shell');
    const rebound = copilot && typeof copilot.rebind === 'function' ? copilot.rebind() : null;
    return Promise.resolve(rebound).then(() => {
      if (copilot && typeof copilot.notifyExtractionHandoff === 'function') {
        copilot.notifyExtractionHandoff(receipt);
      }
      return receipt;
    });
  }
  function continueInGuidedCopilot(button) {
    if (button) { button.disabled = true; button.textContent = t('Syncing…', '正在同步…'); }
    exSyncError = '';
    syncExtractionToCopilot()
      .then(notifyCopilotOfExtraction)
      .then(() => {
        exSyncNotice = t('Synced to Copilot and added a conversation receipt.', '已同步到 Copilot，并写入对话回执。');
        location.hash = '#guided';
      })
      .catch(error => {
        exSyncError = String(error && error.message || error);
        repaint();
      });
  }
  function openExtractionOutput(file, button) {
    const api = window.EU_API;
    if (!exportJobId || !api || typeof api.openExtractionOutput !== 'function') return;
    if (button) button.disabled = true;
    exOutputNotice = '';
    exOutputError = '';
    api.openExtractionOutput(exportJobId, file || '').then(result => {
      exOutputNotice = result && result.target === 'file'
        ? (result.method === 'finder'
          ? t(`Located ${result.name} in Finder because no default app could open it.`, `本机没有可直接打开该文件的默认应用，已在 Finder 中定位 ${result.name}。`)
          : t(`Opened ${result.name} with the default local app.`, `已使用本机默认应用打开 ${result.name}。`))
        : t('Opened the export folder in Finder.', '已在 Finder 中打开导出文件夹。');
      repaint();
    }).catch(error => {
      exOutputError = String(error && error.message || error);
      repaint();
    });
  }
  function cancelledState() {
    // Neutral terminal state for a user-requested cancel: not red, and honest
    // about the partial module files the cooperative cancel left on disk.
    const r = exportCancelled || {};
    const files = Array.isArray(r.files) ? r.files : [];
    const tot = (exportRunModules || modKeys()).length;
    const where = hostedServer() ? escHtml(hostedCopy('workspace')) : r.out_dir ? `<span class="mono" style="font-size:11px;word-break:break-all;">${escHtml(r.out_dir)}</span>` : '';
    const partial = files.length
      ? t(`${files.length} of ${tot} module files were already written to`, `${files.length}/${tot} 个模块文件已写入`) + ' ' + where + hostedCopy('cancelTail', t(' — keep them or delete the folder.', ' —— 可保留，也可删除该文件夹。'))
      : t('No module files had been written yet.', '尚未写入任何模块文件。');
    return `
    <div class="card pad" style="max-width:680px;margin:0 auto;">
      <div class="load-strip">
        <span style="color:var(--warn,#a66a00);">${icon('alert', 18)}</span>
        <div class="grow"><div style="font-weight:600;font-size:13px;">${t('Extraction cancelled', '抽取已取消')}</div><div style="font-size:11.5px;color:var(--ink-4);margin-top:2px;">${t('Stopped at your request — this is not an error.', '按你的请求停止 —— 这不是错误。')}</div></div>
      </div>
      <div class="note mt-12" style="padding:11px 13px;"><div class="ico">${icon('folder', 15)}</div><div class="body"><div class="d" style="font-size:12px;margin:0;">${partial}</div></div></div>
      <div class="row gap-8 mt-16"><button class="btn primary" data-ex-run="${exportRunMode}">${icon('refresh', 14)} ${t('Extract again', '重新抽取')}</button><button class="btn ghost" data-ex-reset>${t('Back', '返回')}</button></div>
    </div>`;
  }
  function runningState() {
    if (exportCancelled) return cancelledState();
    const p = exportProg || {};
    const cur = p.current || 0, tot = p.total || 0;
    const pct = tot ? Math.round((cur / tot) * 100) : 0;
    const err = !!exportErr;
    const progressText = p.message || (p.module
      ? `${p.module}${p.rows != null ? ` · ${Number(p.rows).toLocaleString()} ${t('rows', '行')}` : ''}`
      : t('selecting cohort…', '正在选择队列…'));
    const localizedProgressText = p.message_zh ? t(progressText, p.message_zh) : progressText;
    const memoryAdvisory = exportResourcePlan && exportResourcePlan.mode === 'patient_batches'
      ? t(exportResourcePlan.advisory || '', exportResourcePlan.advisory_zh || exportResourcePlan.advisory || '')
      : '';
    return `
    <div class="card pad" style="max-width:680px;margin:0 auto;">
      <div class="load-strip">
        ${err ? `<span style="color:var(--bad,#c0392b);">${icon('alert', 18)}</span>` : `<span class="spin accent"></span>`}
        <div class="grow"><div style="font-weight:600;font-size:13px;">${err ? t('Extraction failed', '抽取失败') : exportCancelRequested ? t('Stopping extraction…', '正在停止抽取…') : t('Extracting feature modules…', '正在抽取特征模块…')}</div><div class="mono" style="font-size:11px;color:var(--ink-4);margin-top:2px;">${hostedCopy('running', t('local-only · writing to a timestamped export folder', '仅本地 · 写入带时间戳的导出文件夹'))}</div></div>
        ${tot ? `<span class="mono" style="font-size:11px;color:var(--ink-3);">${cur}/${tot}</span>` : ''}
      </div>
      ${err
        ? `<div class="note mt-12" style="padding:11px 13px;background:color-mix(in srgb,var(--bad,#c0392b) 7%,transparent);border-color:color-mix(in srgb,var(--bad,#c0392b) 22%,transparent);"><div class="ico" style="color:var(--bad,#c0392b);">${icon('alert', 15)}</div><div class="body"><div class="d mono" style="font-size:11.5px;margin:0;">${escHtml(exportErr)}</div></div></div>
           <div class="row gap-8 mt-16"><button class="btn primary" data-ex-run="${exportRunMode}">${icon('refresh', 14)} ${t('Retry', '重试')}</button><button class="btn ghost" data-ex-reset>${t('Back', '返回')}</button></div>`
        : `<div style="height:8px;border-radius:999px;background:var(--surface-2,#eef0f4);overflow:hidden;margin:12px 0 8px;"><div style="height:100%;width:${pct}%;background:var(--accent,#2f7d6b);transition:width .25s;"></div></div>
           <div style="font-size:12px;color:var(--ink-3);min-height:18px;">${p.phase === 'cohort' || p.phase === 'cancel' ? `${escHtml(localizedProgressText)}` : `<span class="mono">${escHtml(localizedProgressText)}</span>`}</div>
           ${cohortScaleNote() ? `<div style="font-size:11.5px;color:var(--ink-4);margin-top:4px;">${icon('cohort', 11)} ${escHtml(cohortScaleNote())}</div>` : ''}
           ${memoryAdvisory ? `<div class="note mt-12" style="padding:10px 12px;background:color-mix(in srgb,var(--warn,#b45309) 8%,transparent);border-color:color-mix(in srgb,var(--warn,#b45309) 22%,transparent);"><div class="ico">${icon('alert', 14)}</div><div class="body"><div class="d" style="font-size:11.5px;margin:0;">${escHtml(memoryAdvisory)}</div></div></div>` : ''}
           <div class="row mt-12" style="justify-content:flex-end;"><button class="btn sm ghost" data-ex-cancel ${exportCancelRequested || !exportJobId ? 'disabled' : ''}>${icon('alert', 13)} ${exportCancelRequested ? t('Cancel requested', '已请求取消') : t('Request cancel', '请求取消')}</button></div>`}
    </div>`;
  }
  function doneState() {
    const r = exportResult;
    // Live result from the export job; fall back to a descriptive summary offline.
    const files = (r && r.files) ? r.files
      : (exportRunModules || modKeys()).map(k => ({ file: k + '.' + EX_EXT[exFormat], module: k, rows: null }));
    const outDir = hostedServer() ? hostedCopy('workspace') : ((r && r.out_dir) || t('timestamped export folder', '带时间戳导出文件夹'));
    const totalRows = r ? r.total_rows : null;
    const supportFiles = extractionSupportFiles(r);
    const fileList = files.concat(supportFiles);
    const canOpen = Boolean(r && exportJobId) && !hostedServer();  // the server has no desktop to open a folder on
    const dataFileCount = r ? Number(r.file_count || files.length) : files.length;
    const supportFileCount = supportFiles.length;
    return `
      <div class="state-hero success solid" style="max-width:720px;margin:0 auto;">
        <div class="glyph">${icon('check', 26, 2.6)}</div>
        <div class="st-t">${t('Extraction complete', '抽取完成')}</div>
        <div class="st-d">${r
          ? `${dataFileCount} ${t('data files', '个数据文件')} + ${supportFileCount} ${t('supporting files', '个配套文件')}${totalRows != null ? ` · ${Number(totalRows).toLocaleString()} ${t('rows total', '行(合计)')}` : ''}. ${t('Written to', '写入')} ${canOpen ? `<button type="button" class="ex-output-path" data-ex-open-output title="${t('Open this folder in Finder', '在 Finder 中打开此文件夹')}"><span class="mono">${escHtml(outDir)}</span>${icon('folder', 12)}</button>` : `<span class="${hostedServer() ? '' : 'mono'}">${escHtml(outDir)}</span>`}. ${cohortScaleNote() ? `${t('Cohort', '队列')}: ${escHtml(cohortScaleNote())}. ` : ''}${hostedCopy('doneTail', t('Everything stayed on your machine.', '全部留在你的机器上。'))}`
          : t('No export result is attached here. The list below shows the selected modules; run the extraction to write the files.', '这里没有附带导出结果。下方列出所选模块；运行抽取后才会写出文件。')}</div>
        ${exOutputNotice ? `<div class="ex-output-feedback ok" role="status">${icon('check', 13)} ${escHtml(exOutputNotice)}</div>` : ''}
        ${exOutputError ? `<div class="ex-output-feedback bad" role="alert">${icon('alert', 13)} ${escHtml(exOutputError)}</div>` : ''}
        ${exSyncNotice ? `<div class="ex-output-feedback ok" role="status">${icon('check', 13)} ${escHtml(exSyncNotice)}</div>` : ''}
        ${exSyncError ? `<div class="ex-output-feedback bad" role="alert">${icon('alert', 13)} ${escHtml(exSyncError)}</div>` : ''}
        <div class="st-actions">
          <button class="btn primary" data-nav="patient">${icon('patient', 14)} ${t('Open in Patient Review', '打开患者审阅')}</button>
          <button class="btn" data-ex-sync-guided>${icon('agent', 14)} ${t('Continue in Guided Copilot', '在研究引导中继续')}</button>
          <button class="btn ghost" data-ex-reset>${icon('refresh', 14)} ${t('New extraction', '新建抽取')}</button>
        </div>
      </div>
      <div class="cols-2 mt-20" style="max-width:720px;margin-left:auto;margin-right:auto;">
        ${fileList.map(f => {
          const resolution = minuteModules && minuteModules.resultDetail(f);
          return `
          <${canOpen ? 'button type="button"' : 'div'} class="ledger-row ex-output-file" ${canOpen ? `data-ex-open-output="${escHtml(f.file)}" title="${t('Open this file', '打开此文件')}"` : ''}><span class="ledger-ico">${icon(f.manifest || f.metadata ? 'shield' : 'file', 14)}</span><span class="ex-output-file-copy"><span class="mono ex-output-file-name">${escHtml(f.file)}</span><span class="ex-output-file-detail">${f.manifest ? t('reproducibility manifest', '可复现清单') : (f.metadata ? t('digest-bound column metadata', '摘要绑定列元数据') : (String(f.kind || '').startsWith('feature_definitions') ? `${t('selected feature definitions', '已选特征定义')} · ${Number(f.records || 0).toLocaleString()} ${t('records', '条')}` : (f.readme ? t('human-readable extraction README', '可读抽取说明') : (f.rows != null ? Number(f.rows).toLocaleString() + ' ' + t('rows', '行') : escHtml(f.module || '')))))}${resolution ? ' · ' + resolution : ''}</span></span>${canOpen ? `<span class="ex-output-open-icon">${icon('arrow', 12)}</span>` : ''}</${canOpen ? 'button' : 'div'}>`;
        }).join('')}
      </div>`;
  }

  S.extraction = {
    section: 'extraction',
    nav: 'extraction',
    full: true,
    get crumbs() { return [t('Home', '首页'), t('Data Extraction', '数据抽取')]; },
    get status() {
      if (exView === 'done') return `<span class="pill ok"><span class="dot"></span>${t('extracted', '已抽取')}</span>`;
      return '';
    },
    rail() {
      return `
      <div class="rail-sep"></div>
      <div class="rail-block">
        <div class="rail-head"><span class="t">${t('Extraction', '抽取')}</span></div>
        <div class="col gap-6" style="font-size:12px;">
          <div class="setup-row"><span class="k">${t('Source', '数据源')}</span><span class="vv">${hostedServer() ? t('Server', '服务器') : t('This computer', '本机')}</span></div>
          <div class="setup-row"><span class="k">${t('Modules', '模块')}</span><span class="vv">${modKeys().length}</span></div>
          <div class="setup-row"><span class="k">${t('Format', '格式')}</span><span class="vv">${exFormat.toUpperCase()}</span></div>
        </div>
        <div class="eyebrow mt-16" style="margin-bottom:8px;">${t('Two ways', '两种方式')}</div>
        <div class="col gap-6" style="font-size:11.5px;color:var(--ink-3);">
          <div class="row gap-6">${icon('spark', 13)} ${t('One-click recommended', '一键推荐')}</div>
          <div class="row gap-6">${icon('sliders', 13)} ${t('Customize if needed', '需要时再自定义')}</div>
        </div>
      </div>`;
    },
    render() {
      if (window.__euExtractFocusICD) { exSetupStep = 'cohort'; exAdvCohort = true; exCustomOpen = true; exCohortPreset = 'icd'; }
      if (window.EU_GUIDED_HANDOFF && window.EU_GUIDED_HANDOFF.take) applyGuidedPrefill(window.EU_GUIDED_HANDOFF.take('extraction'));
      if (minuteModules) minuteModules.render({ path: exPath, database: exScanResult?.db_key || '', ready: exReal === 'ready' });
      const guidedNote = window.EU_GUIDED_HANDOFF && window.EU_GUIDED_HANDOFF.noteHtml ? window.EU_GUIDED_HANDOFF.noteHtml('extraction') : '';
      let body;
      if (exView === 'running') body = runningState();
      else if (exView === 'done') body = doneState();
      else if (exReal === 'connect') body = connectState();
      else if (exReal === 'scanning') body = scanningState();
      else if (exReal === 'scanresult') body = scanResultState();
      else if (exReal === 'converting') body = convertingState();
      else {
        body = `${setupFlow()}${exSetupStep === 'modules' ? handoffBar() : ''}`;
      }
      const content = `
        <header class="eudata-head">
          <div><h1>${t('Data Extraction', '数据抽取')}</h1>
          <p>${setupStepSubtitle()}</p></div>
          <div class="eudata-head-actions">
            <button type="button" class="eudata-dictionary-link" data-nav="dictionary">${t('Data dictionary', '数据字典')}</button>
          </div>
        </header>
        ${guidedNote}${hostedServer() ? '' : window.EasyICU?.guidedPi?.optional('firstRun')?.demoDataHtml() || ''}
        <section class="eudata-workspace">${body}</section>`;
      if (window.EU_DESKTOP_MODULE_SHELL) return window.EU_DESKTOP_MODULE_SHELL.renderData({
        active: 'extraction', label: t('Data workspace', '数据工作台'), content,
      });
      return `<div class="euh-shell eudata-shell"><main class="eudata-main"><div class="eudata-main-inner">${content}</div></main></div>`;
    },
    afterRender(root) {
      const c = root.querySelector('.content') || root;
      window.EasyICU?.guidedPi?.optional('firstRun')?.bindDemoData(root, backgroundRepaint);
      // real-data connect / scan / convert
      const pathInput = root.querySelector('#exPathInput');
      if (pathInput) pathInput.addEventListener('input', () => { exPath = pathInput.value; });
      const chooseDataFolder = () => {
        if (window.EU_API && window.EU_API.listDir) {
          window.EU_EXTRACTION_FOLDER_PICKER.open(exPath, picked => {
            exPath = picked;
            startScan(null);
          }, t('Select the ICU data folder', '选择 ICU 数据文件夹'));
        } else if (pathInput) {
          pathInput.focus();
          pathInput.select();
        }
      };
      const analyzeBtn = root.querySelector('[data-ex-analyze]');
      if (analyzeBtn) analyzeBtn.addEventListener('click', () => {
        if (pathInput) exPath = pathInput.value || exPath;
        if (pathNeedsFolderChoice(exPath)) {
          chooseDataFolder();
          return;
        }
        startScan(null);
      });
      root.querySelectorAll('[data-ex-registered]').forEach(button => button.addEventListener('click', () => {
        const row = registeredSources()[Number(button.dataset.exRegistered)];
        if (!row) return;
        exPath = row.path;
        startScan(null);
      }));
      const manualBtn = root.querySelector('[data-ex-manual]');
      if (manualBtn) manualBtn.addEventListener('click', () => {
        exManualSourceOpen = !exManualSourceOpen;
        repaint();
      });
      root.querySelectorAll('[data-ex-browse]').forEach(browseBtn => browseBtn.addEventListener('click', chooseDataFolder));
      const openExportDestinationPicker = () => {
        if (window.EU_API && window.EU_API.listDir) {
          window.EU_EXTRACTION_FOLDER_PICKER.open(currentExportDir(), picked => {
            setExportDir(picked);
            repaint();
          }, t('Choose or create export destination', '选择或创建导出目录'), { allowCreate: true, pickCreated: true });
        }
      };
      root.querySelectorAll('[data-ex-export-browse], [data-ex-export-create]').forEach(browseBtn => browseBtn.addEventListener('click', () => {
        if (window.EU_API && window.EU_API.listDir) openExportDestinationPicker();
        else browseBtn.focus();
      }));
      root.querySelectorAll('[data-ex-src]').forEach(b => b.addEventListener('click', () => {
        if (pathInput) exPath = pathInput.value || exPath;
        startScan(b.dataset.exSrc);
      }));
      window.EU_EXTRACTION_EXPORT_SOURCE.bind(root, () => scanFacts().sourceDataPath, path => { exPath = path; startScan(null); });
      const useDataBtn = root.querySelector('[data-ex-usedata]'); if (useDataBtn) useDataBtn.addEventListener('click', () => {
        useDataBtn.disabled = true;
        const registered = exSource === 'module'
          ? rememberExportPath(exPath)
          : Promise.resolve(null);
        Promise.resolve(registered).then(() => {
          exReal = 'ready';
          repaint();
        }).catch(() => {
          useDataBtn.disabled = false;
        });
      });
      const startConvBtn = root.querySelector('[data-ex-startconv]'); if (startConvBtn) startConvBtn.addEventListener('click', () => { startConvert(); });
      root.querySelectorAll('[data-ex-rescan]').forEach(b => b.addEventListener('click', () => { abandonExtractionContinuity(); minuteModules?.resetForConnection(); exReal = 'connect'; exSource = null; exScanResult = null; exScanError = null; convProg = null; convResult = null; convErr = null; repaint(); }));
      const convDoneBtn = root.querySelector('[data-ex-convdone]'); if (convDoneBtn) convDoneBtn.addEventListener('click', () => { abandonExtractionContinuity(); exReal = 'ready'; repaint(); });
      // run
      root.querySelectorAll('[data-ex-run]').forEach(b => b.addEventListener('click', () => runExtract(b.dataset.exRun || 'custom')));
      root.querySelectorAll('[data-ex-express-setdest]').forEach(b => b.addEventListener('click', () => {
        exCustomOpen = true; exAdvExport = true; repaint();
        setTimeout(() => { const el = document.querySelector('[data-ex-export-panel]'); if (el) el.scrollIntoView({ behavior: 'smooth', block: 'center' }); }, 60);
      }));
      root.querySelectorAll('[data-ex-cancel]').forEach(b => b.addEventListener('click', cancelExportJob));
      root.querySelectorAll('[data-ex-open-output]').forEach(b => b.addEventListener('click', () => openExtractionOutput(b.dataset.exOpenOutput || '', b)));
      root.querySelectorAll('[data-ex-sync-guided]').forEach(b => b.addEventListener('click', () => continueInGuidedCopilot(b)));
      root.querySelectorAll('[data-ex-reset]').forEach(b => b.addEventListener('click', () => { abandonExtractionContinuity(); exView = 'home'; exSetupStep = 'modules'; exExpandedMod = null; exportProg = null; exportResult = null; exportErr = null; exportCancelled = null; exportCohortReport = null; exportResourcePlan = null; exportJobId = null; exportCancelRequested = false; exportRunModules = null; exOutputNotice = ''; exOutputError = ''; exSyncNotice = ''; exSyncError = ''; repaint(); }));
      root.querySelectorAll('[data-ex-step-next], [data-ex-step-back], [data-ex-step-target]').forEach(button => button.addEventListener('click', () => {
        moveToSetupStep(button.dataset.exStepNext || button.dataset.exStepBack || button.dataset.exStepTarget || 'modules');
      }));
      // advanced toggles
      const advc = root.querySelector('[data-ex-advc]'); if (advc) advc.addEventListener('click', () => { exAdvCohort = !exAdvCohort; repaint(); });
      const adve = root.querySelector('[data-ex-adve]'); if (adve) adve.addEventListener('click', () => { exAdvExport = !exAdvExport; repaint(); });
      root.querySelectorAll('[data-ex-cohort-preset]').forEach(b => b.addEventListener('click', () => {
        exCohortPreset = b.dataset.exCohortPreset || 'adult_first';
        noteStudyConfigurationEdit('preset', ...(exCohortPreset === 'icd' ? ['icd_enabled', 'include_diagnoses', 'exclude_diagnoses', 'icd_include', 'icd_exclude'] : []));
        window.EU_STALE = true;
        repaint();
      }));
      root.querySelectorAll('[data-ex-range]').forEach(input => {
        const applyRange = () => {
          const key = input.dataset.exRange;
          const val = Number(input.value || 0);
          noteStudyConfigurationEdit(({ los_min: 'min_icu_los_hours', window: 'observation_window_hours' })[key] || key);
          if (key === 'age_min') {
            exAgeMin = Math.min(Math.max(0, val), exAgeMax);
            if (val > exAgeMax) input.value = String(exAgeMin);
          } else if (key === 'age_max') {
            exAgeMax = Math.max(Math.min(100, val), exAgeMin);
            if (val < exAgeMin) input.value = String(exAgeMax);
          } else if (key === 'los_min') {
            exMinLosHours = Math.max(0, Math.min(168, val));
          } else if (key === 'window') {
            exWindowHours = Math.max(1, Math.min(MAX_OBSERVATION_WINDOW_HOURS, val));
          }
          updateRangeLabel(root, key);
          window.EU_STALE = true;
        };
        if (input.type !== 'number') input.addEventListener('input', applyRange);
        input.addEventListener('change', () => { applyRange(); repaint(); });
      });
      root.querySelectorAll('[data-ex-switch="readmissions"]').forEach(s => s.addEventListener('click', () => {
        exExcludeReadmissions = !exExcludeReadmissions;
        noteStudyConfigurationEdit('exclude_readmissions');
        window.EU_STALE = true;
        repaint();
      }));
      const capCtl = root.querySelector('[data-ex-cap]'); if (capCtl) capCtl.addEventListener('click', e => {
        const b = e.target.closest('[data-cap]'); if (!b) return;
        exMaxPatients = Math.max(0, Number(b.dataset.cap || 0));
        noteStudyConfigurationEdit('max_patients');
        window.EU_STALE = true;
        repaint();
      });
      root.querySelectorAll('[data-ex-switch="definitions"]').forEach(s => s.addEventListener('click', () => {
        exIncludeDefinitions = !exIncludeDefinitions;
        repaint();
      }));
      if (window.EUExtractionSepsis && window.EUExtractionSepsis.bind) {
        window.EUExtractionSepsis.bind(root, {
          database: (exScanResult && exScanResult.db_key) || 'miiv',
          markStale: () => { noteStudyConfigurationEdit('sepsis_definition'); window.EU_STALE = true; },
          repaint,
        });
      }
      // reset to core
      const core = root.querySelector('[data-ex-core]'); if (core) core.addEventListener('click', () => { resetToCore(); noteStudyConfigurationEdit(); repaint(); });
      const selectAll = root.querySelector('[data-ex-selectall]'); if (selectAll) selectAll.addEventListener('click', () => { setAllModules(true); noteStudyConfigurationEdit(); repaint(); });
      const clearMods = root.querySelector('[data-ex-clearmods]'); if (clearMods) clearMods.addEventListener('click', () => { setAllModules(false); noteStudyConfigurationEdit(); repaint(); });
      if (minuteModules) minuteModules.bind(root, () => { noteStudyConfigurationEdit(); window.EU_STALE = true; });
      // module toggle
      const grid = root.querySelector('#exModGrid');
      if (grid) grid.addEventListener('click', e => {
        const detail = e.target.closest('[data-ex-mod-details]');
        if (detail) {
          const i = +detail.dataset.exModDetails;
          const key = moduleKey(MODS[i]);
          exExpandedMod = exExpandedMod === key ? null : key;
          repaint();
          return;
        }
        if (e.target.closest('[data-ex-concepts-all], [data-ex-concepts-clear], [data-ex-concept], [data-ex-mod]')) noteStudyConfigurationEdit();
        const allConcepts = e.target.closest('[data-ex-concepts-all]');
        if (allConcepts) {
          setAllConceptsInModule(MODS[+allConcepts.dataset.exConceptsAll], true);
          repaint();
          return;
        }
        const clearConcepts = e.target.closest('[data-ex-concepts-clear]');
        if (clearConcepts) {
          setAllConceptsInModule(MODS[+clearConcepts.dataset.exConceptsClear], false);
          repaint();
          return;
        }
        const concept = e.target.closest('[data-ex-concept]');
        if (concept) {
          const card = concept.closest('.modcard');
          const i = card ? +card.dataset.exModCard : -1;
          if (i >= 0) toggleConceptInModule(MODS[i], concept.dataset.exConcept);
          repaint();
          return;
        }
        const card = e.target.closest('[data-ex-mod]'); if (!card) return;
        const i = +card.dataset.exMod;
        MODS[i][3] = !MODS[i][3];
        window.EU_STALE = true;  // selection changed → downstream out of date
        repaint();
      });
      // format
      const fmt = root.querySelector('[data-ex-fmt]'); if (fmt) fmt.addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; exFormat = b.dataset.val; exStudyFormatSpecified = true; noteStudyConfigurationEdit(); repaint(); });
      const merge = root.querySelector('[data-ex-merge]'); if (merge) merge.addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; exMerge = b.dataset.val; repaint(); });
      // Rule for this card: every control visible at configure/confirm time must
      // round-trip into the job payload — display-only switches were removed.
      // ICD disease-cohort filter (folded in from the former standalone screen)
      root.querySelectorAll('#icdIncInput, #icdExcInput').forEach(input => input.addEventListener('input', () => {
        noteStudyConfigurationEdit('icd_enabled', 'include_diagnoses', 'exclude_diagnoses', 'icd_include', 'icd_exclude');
      }));
      if (window.EUIcd && window.EUIcd.bind) window.EUIcd.bind(root, icdSourceContext());
      if (window.__euExtractFocusICD) window.__euExtractFocusICD = false;
    },
  };

  window.EU_EXTRACTION_NATIVE_OWNER = {
    render: () => S.extraction.render(),
    bind: host => S.extraction.afterRender(host),
    isPreparedExport: () => exSource === 'module' && exReal === 'ready',
    setupSummary: extractionSetupSummary,
    sourceBindingSnapshot,
    bindSourceToCopilot,
    syncToCopilot: syncExtractionToCopilot,
    handoffReceipt: extractionHandoffReceipt,
    applyExtractionScope(scope) {
      if (extractionTaskRunning()) return false;
      if (scope === 'all_supported') {
        setAllModules(true);
        exCustomOpen = true;
      }
      return true;
    },
    beginSourceBinding(path = '') {
      if (extractionTaskRunning()) return false;
      abandonExtractionContinuity();
      minuteModules?.resetForConnection();
      exView = 'home';
      exSetupStep = 'modules';
      exReal = 'connect';
      exPath = path;
      exSource = null;
      exScanResult = exScanError = exDatabaseMismatch = null;
      if (path) startScan(null);
      return true;
    },
  };
})();
