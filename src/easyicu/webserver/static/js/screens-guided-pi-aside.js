/* Guided Copilot workflow-authority panel owner.

   Owner: projecting 7 required stages plus optional idea mining into the panel --
   current stage, its reason, progress, and the full stage list. Split out of
   screens-guided-pi.js, which was hundreds of lines past its size ratchet.

   Read-only by contract: it renders host state into #gdStudyAside and never
   mutates it. The legacy Guided shell must not write this panel while the
   Copilot shell is mounted; screens-guided.js guards its own renderAside for
   exactly that reason. */
(function () {
  'use strict';

  function create(host) {
    const tr = host.tr;
    const esc = host.esc;
    const iconHtml = host.iconHtml;
    const projectId = host.projectId;
    const displayProjectTitle = host.displayProjectTitle;
    let resultQuery = '';
    let resultProjectId = '';
    const LAYOUT_KEY = 'easyicu.pi.workspacePanels.v1';
    // Three panels, each backed by an EasyICU owner: the governed workflow
    // stages, the run's artifacts, and per-project notes. A "Compute" panel
    // was dropped: EasyICU executes locally (remote compute is a disabled
    // capability) and has no machines, background workers, or pipelines to
    // list; the run facts it carried live on the current to-do row.
    const panelKeys = ['progress', 'results', 'notes'];
    const panelsByTask = new Map();
    try {
      const saved = JSON.parse(window.localStorage.getItem(LAYOUT_KEY) || '{}');
      for (const kind of ['study', 'workspace', 'synthetic', 'discussion']) {
        const panels = saved?.[kind] ?? (kind === 'study' ? saved : null);
        const valid = panelKeys.filter(key => typeof panels?.[key] === 'boolean');
        if (valid.length) panelsByTask.set(kind, Object.fromEntries(valid.map(key => [key, panels[key]])));
      }
    } catch (_) {}
    let resultSort = 'recommended';
    let resultView = 'list';

    const taskKind = () => (!host.demoMode() && host.taskScope?.()) || 'study';
    const scopedTask = () => taskKind() !== 'study';
    const availablePanels = () => scopedTask() ? ['progress', 'notes'] : panelKeys;

    function togglePanel(key) {
      const visiblePanels = layoutOptions();
      if (!Object.hasOwn(visiblePanels, key)) return false;
      visiblePanels[key] = !visiblePanels[key];
      panelsByTask.set(taskKind(), visiblePanels);
      try { window.localStorage.setItem(LAYOUT_KEY, JSON.stringify(Object.fromEntries(panelsByTask))); } catch (_) {}
      syncProjectWorkflowAside();
      return visiblePanels[key];
    }

    function layoutOptions() {
      const visiblePanels = panelsByTask.get(taskKind()) || panelsByTask.get('study');
      return Object.fromEntries(availablePanels().map(key => [key, visiblePanels?.[key] ?? true]));
    }

    // Project notes are project memory: they live as `project_notes.md` in
    // the project's local folder (guided_sessions owns the file) so they
    // survive browsers and machines. The browser copy remains the fallback
    // for a project without a registered folder, and a browser-only note
    // from before this owner is offered into the folder once.
    const NOTES_SAVE_DELAY_MS = 800;
    let notes = { projectId: '', text: '', available: null, loading: false, saving: false, savedAt: '', error: '', timer: null };
    function notesKey(id) { return `easyicu.pi.projectNotes.v1.${id}`; }
    function localNotes(id) { try { return window.localStorage.getItem(notesKey(id)) || ''; } catch (_) { return ''; } }
    function rememberLocalNotes(id, text) { try { window.localStorage.setItem(notesKey(id), text); } catch (_) {} }
    function notesApi() { return host.api ? host.api() : (window.EU_API || {}); }
    function ensureNotesLoaded(retry = false) {
      const id = projectId();
      if (!id || (!retry && notes.projectId === id)) return;
      if (notes.timer) { clearTimeout(notes.timer); notes.timer = null; }
      const draft = retry && notes.projectId === id && notes.draft;
      const requestNotes = notes = { projectId: id, text: draft ? notes.text : localNotes(id), available: null, loading: true, saving: false, savedAt: '', error: '', timer: null, draft };
      const client = notesApi();
      if (typeof client.loadGuidedProjectNotes !== 'function') { notes.available = false; notes.loading = false; return; }
      void client.loadGuidedProjectNotes(id).then(payload => {
        if (notes !== requestNotes) return;
        notes.loading = false;
        notes.available = Boolean(payload && payload.available);
        notes.savedAt = String(payload && payload.updated_at || '');
        if (notes.available && !notes.draft) {
          if (payload.present) notes.text = String(payload.text || '');
          else if (notes.text.trim()) scheduleNotesSave();
        }
        paintNotes();
      }).catch(() => {
        if (notes !== requestNotes) return;
        notes.loading = false; notes.available = false; notes.readFailed = true;
        paintNotes();
      });
    }
    function scheduleNotesSave() {
      if (notes.timer) clearTimeout(notes.timer);
      notes.timer = setTimeout(() => { notes.timer = null; void saveNotes(); }, NOTES_SAVE_DELAY_MS);
    }
    async function saveNotes() {
      const id = notes.projectId;
      const client = notesApi();
      if (!id || notes.available !== true || typeof client.saveGuidedProjectNotes !== 'function') return;
      const text = notes.text;
      notes.saving = true; notes.error = ''; notes.draft = false; paintNotes();
      try {
        const payload = await client.saveGuidedProjectNotes(id, text);
        if (notes.projectId !== id) return;
        notes.savedAt = String(payload && payload.updated_at || '');
        if (notes.text === text) try { window.localStorage.removeItem(notesKey(id)); } catch (_) {}
      } catch (error) {
        if (notes.projectId !== id) return;
        notes.error = String((error && error.message) || tr('Could not save the project notes.', '保存项目笔记失败。')).slice(0, 200);
        rememberLocalNotes(id, text);
      } finally {
        if (notes.projectId === id) { notes.saving = false; paintNotes(); }
      }
    }
    function notesStatusText() {
      if (notes.loading) return tr('Reading the project folder…', '正在读取项目文件夹……');
      if (notes.readFailed) return tr('Could not read project notes. Edits stay in this browser.', '读取项目笔记失败。编辑仅保存在此浏览器。');
      if (notes.error) return notes.error;
      if (notes.available === false) return tr('This project has no local folder; notes stay in this browser.', '此项目没有本地文件夹，笔记仅保存在此浏览器。');
      if (notes.saving) return tr('Saving to the project folder…', '正在保存到项目文件夹……');
      if (notes.timer || notes.draft) return tr('Unsaved changes', '有未保存的改动');
      const contracts = window.EU_GUIDED_CONTRACTS || {};
      const when = notes.savedAt && typeof contracts.fmtRunTime === 'function' ? contracts.fmtRunTime(notes.savedAt) : '';
      return when
        ? `${tr('Saved in the project folder', '已保存到项目文件夹')} · ${when}`
        : tr('Saved as project_notes.md in the project folder.', '保存为项目文件夹里的 project_notes.md。');
    }
    function paintNotes() {
      const body = document.getElementById('gdAsideBody');
      const status = body && body.querySelector('[data-gpi-notes-status]');
      if (status) status.textContent = notesStatusText();
      const area = body && body.querySelector('[data-gpi-project-notes]');
      if (area && (area.readOnly || document.activeElement !== area) && area.value !== notes.text) area.value = notes.text;
      if (area) area.readOnly = notes.loading;
      const retry = body && body.querySelector('[data-gpi-notes-retry]');
      if (retry) retry.hidden = !notes.readFailed;
    }
    function notesPanel() {
      ensureNotesLoaded();
      document.getElementById('gdAsideBody').addEventListener?.('click', retryNotes);
      return `<div class="gpi-project-notes"><textarea data-gpi-project-notes aria-label="${tr('Project notes', '项目笔记')}" placeholder="${tr('Add notes for this project…', '记录当前项目的备忘……')}"${notes.loading ? ' readonly' : ''}>${esc(notes.text)}</textarea><small data-gpi-notes-status role="status">${esc(notesStatusText())}</small><button type="button" data-gpi-notes-retry${notes.readFailed ? '' : ' hidden'}>${tr('Retry reading notes', '重试读取笔记')}</button></div>`;
    }
    function retryNotes(event) {
      if (!notes.readFailed || notes.projectId !== projectId() || !event.target.closest('[data-gpi-notes-retry]')) return;
      ensureNotesLoaded(true);
      paintNotes();
    }
    function handleNotesInput(target) {
      const id = projectId();
      notes.projectId = notes.projectId || id;
      notes.text = target.value;
      if (notes.readFailed) notes.draft = true;
      if (notes.available === true) { rememberLocalNotes(id, notes.text); scheduleNotesSave(); }
      else rememberLocalNotes(id, notes.text);
      paintNotes();
    }

    // The two run facts the current to-do row shows under its task text:
    // the stage sentence of the job EasyICU is running now, and — once the
    // previous governed run stopped — the cause, named with its run id.
    function runFacts(workflow) {
      const job = workflow && workflow.active_job && workflow.active_job.present
        ? workflow.active_job : null;
      const running = job && job.status === 'running';
      const progress = running ? window.EasyICU.guidedPi.jobProgress(job).slice(-1)[0] : null;
      // The raw lifecycle step ("planning · 1/4") reads like a progress bar
      // but 1/4 is a validation attempt count; show the researcher-facing
      // stage sentence instead.
      const stage = progress && progress.step && typeof host.progressLabel === 'function'
        ? String(host.progressLabel(progress) || '') : '';
      const last = host.latestRun && host.latestRun();
      const row = !running && last && last.present ? last : null;
      // A saved run row carries its gate reason rather than an error code; the
      // workflow projection names it `gate_reason_code` with `gate_status`.
      const blocked = row && ['failed', 'blocked'].includes(String(row.run_status || row.status || row.gate_status || ''));
      const gateReason = String(row && (row.gate_reason_code || row.gate_reason) || '');
      // A blocked gate that is merely waiting for review is not a failure.
      const failureGate = blocked && /^research_pipeline_|^data_foundation_blocked$|^research_agent_pipeline_failed_closed$/.test(gateReason) ? gateReason : '';
      const failureCode = String(row && (row.error_code || failureGate) || '');
      const detail = row ? { code: row.gate_detail_code, missing: row.gate_missing_concepts, cause: row.gate_detail_cause_code, mismatchFields: row.gate_detail_mismatch_fields || (row.gate_detail && row.gate_detail.mismatch_fields), statedVariable: row.gate_detail && row.gate_detail.stated_variable } : null;
      const failure = failureCode
        ? String(typeof host.runFailureText === 'function' ? host.runFailureText(failureCode, detail) || failureCode : failureCode)
        : '';
      return { stage, failure };
    }

    // The project's run record: every governed run bound to this study,
    // newest first, as facts (type, outcome, time, file count, cause) — the
    // results shelf above shows only the run that currently owns the
    // workflow. Rows are informational; historical artifacts stay closed.
    function planPending(run) {
      return run.run_status === 'human_review_pending' || run.gate_reason_code === 'human_plan_review_required';
    }
    function analysisComplete(run) {
      return !planPending(run) && (run.analysis_outcome
        ? run.analysis_outcome.status === 'completed'
        : run.gate_status === 'analysis_only' && run.gate_reason_code === 'research_agent_pipeline_complete_human_interpretation_required');
    }
    // Read reached-stage receipts, never the requested run_type or filenames:
    // result files can be placeholders even before a plan is approved.
    // Planning stopped on a design choice the researcher makes in the conversation.
    const decisionPending = run => String(run.run_status || '') === 'plan_decision_pending';
    function runStage(run) {
      if (planPending(run) || decisionPending(run)) return tr('Plan generation', '计划生成');
      const codes = [run.gate_reason_code, run.gate_detail_code, run.gate_detail_cause_code];
      if (analysisComplete(run) || codes.includes('research_pipeline_execution_failed')) return tr('Analysis', '分析');
      if (codes.includes('data_foundation_blocked')) return tr('Data preparation', '数据准备');
      if (codes.some(code => /^research_pipeline_(?:plan_|planner_|planning_|progressive_compile_failed$)/.test(String(code || '')))) return tr('Plan generation', '计划生成');
      return tr('Research task', '研究任务');
    }
    function runStatus(run) {
      if (planPending(run)) return { key: 'review', label: tr('Awaiting review', '待审阅') };
      if (decisionPending(run)) return { key: 'review', label: tr('Awaiting your choice', '待你选择') };
      if (analysisComplete(run)) return { key: 'done', label: tr('Analysis complete', '分析完成') };
      const status = String(run.run_status || '');
      const gate = String(run.gate_status || '');
      if (status === 'failed') return { key: 'failed', label: tr('Failed', '失败') };
      if (status === 'cancelled') return { key: 'cancelled', label: tr('Cancelled', '已取消') };
      if (status === 'running') return { key: 'running', label: tr('Running', '运行中') };
      if (status === 'blocked' || gate === 'blocked') return { key: 'blocked', label: tr('Blocked', '阻断') };
      if (status === 'pass' || gate === 'pass') return { key: 'done', label: tr('Passed', '已通过') };
      return { key: 'recorded', label: tr('Recorded', '已有记录') };
    }
    function runHistoryOpen(body, fallback) {
      const previous = body && body.querySelector && body.querySelector('[data-gpi-run-history]');
      return previous ? Boolean(previous.open) : Boolean(fallback);
    }
    function runHistoryHtml(workflow, open) {
      const runs = Array.isArray(workflow && workflow.runs) ? workflow.runs : [];
      if (!runs.length) return '';
      const contracts = window.EU_GUIDED_CONTRACTS || {};
      const when = typeof contracts.fmtRunTime === 'function' ? contracts.fmtRunTime : value => String(value || '');
      const rows = runs.map(run => {
        const status = runStatus(run);
        const cause = decisionPending(run) ? tr('Make one design choice in the conversation.', '需要你在对话中做一项设计选择。')
          : run.manuscript_outcome && run.manuscript_outcome.status === 'not_passed' && status.key === 'done'
          ? host.manuscriptNotPassedText(run.manuscript_outcome.reason_code)
          : run.manuscript_outcome && run.manuscript_outcome.status === 'draft_with_open_items' && status.key === 'done'
          ? tr('Evidence-bound draft delivered; editorial items remain for the researcher to complete.', '已生成证据绑定草稿；仍有编辑项待研究者完善。')
          : ['failed', 'blocked'].includes(status.key) && run.gate_reason_code && typeof host.runFailureText === 'function'
          ? String(host.runFailureText(run.gate_reason_code, { code: run.gate_detail_code, missing: run.gate_missing_concepts, cause: run.gate_detail_cause_code, mismatchFields: run.gate_detail_mismatch_fields || (run.gate_detail && run.gate_detail.mismatch_fields), statedVariable: run.gate_detail && run.gate_detail.stated_variable }) || '') : '';
        const count = Number(run.artifact_count || 0);
        const title = analysisComplete(run) ? status.label : `${runStage(run)} · ${status.label}`;
        return `<li class="gpi-run-row is-${status.key}${run.authoritative ? ' is-current' : ''}"><span class="gpi-run-mark" aria-hidden="true"></span><div class="gpi-run-copy"><strong>${esc(title)}${run.authoritative ? `<span class="gpi-run-current">${tr('current', '当前')}</span>` : ''}</strong><small>${esc(when(run.updated_at))}${count ? ` · ${count} ${tr('files', '个文件')}` : ''}</small>${cause ? `<small class="gpi-run-cause">${esc(cause)}</small>` : ''}<details data-gpi-run-support><summary>${tr('Technical details', '技术详情')}</summary><code>${esc(run.run_id)}</code></details></div></li>`;
      });
      // Attempts older than the current run that never reached an analysis
      // were superseded by it; they fold behind one count so an early
      // failure does not read as the project's present state.
      const current = runs.findIndex(run => run.authoritative);
      const superseded = current < 0 ? [] : runs.map((run, index) => index).filter(index => index > current && !analysisComplete(runs[index]));
      const shown = rows.filter((_, index) => !superseded.includes(index)).join('');
      // The fold keeps the state the researcher left it in across repaints.
      const prior = typeof document !== 'undefined' && document.querySelector ? document.querySelector('[data-gpi-run-superseded]') : null;
      const folded = superseded.length ? `<li class="gpi-run-superseded"><details data-gpi-run-superseded${prior && prior.open ? ' open' : ''}><summary>${tr(`${superseded.length} earlier attempts`, `较早的尝试 ${superseded.length}`)}</summary><ol>${superseded.map(index => rows[index]).join('')}</ol></details></li>` : '';
      return `<details class="gpi-run-history" data-gpi-run-history${open ? ' open' : ''}><summary>${tr('Run record', '运行记录')}<small class="gpi-aside-count">${runs.length}</small></summary><ol>${shown}${folded}</ol></details>`;
    }

    function readProducers(demo) {
      const activity = window.EasyICU.guidedPi.optional('activity');
      const producers = new Map();
      const conversation = document.getElementById('gdPiShell');
      if (!activity?.checklistProducer || !conversation) return producers;
      const runId = host.latestRun?.()?.run_id;
      conversation.querySelectorAll('[data-gpi-log] [data-gpi-checklist-stage]').forEach(button => {
        const producer = activity.checklistProducer(button, runId, demo);
        if (!producer) return;
        producers.set(producer.key, producers.has(producer.key) ? null : producer);
      });
      return producers;
    }

    function checklistDetail(title, stage, producers, body) {
      const matches = [...producers.values()].filter(row => row?.stage === stage);
      if (!matches.length) return `<div class="si-t">${title}</div>`;
      const latestTrace = matches[matches.length - 1].trace;
      const rows = matches.filter(row => row.trace === latestTrace);
      const key = JSON.stringify(rows.map(row => row.key));
      const previous = body.querySelector?.(`[data-gpi-checklist-disclosure="${stage}"]`);
      const open = previous?.open && previous.dataset.gpiChecklistKey === key;
      return `<details data-gpi-checklist-disclosure="${stage}" data-gpi-checklist-key="${esc(key)}"${open ? ' open' : ''}>
        <summary class="si-t" style="display:list-item;cursor:pointer">${title}</summary>
        <ul class="gd-pipeline-list">${rows.map(({ key, step, outputs }) => `<li class="si-txt">
          <div class="si-v">${esc(step.title)}</div>
          ${outputs ? `<div class="si-s">${esc(outputs)}</div>` : ''}
          ${step.run ? `<div class="si-s" data-gpi-checklist-output="${esc(key)}" role="status"></div>` : ''}
          <div class="si-s" style="display:flex;flex-wrap:wrap"><button type="button" class="gpi-link" data-gpi-checklist-detail="${esc(key)}">${tr('View step detail', '查看步骤详情')}</button>
          <button type="button" class="gpi-link" data-gpi-checklist-trace="${esc(key)}">${tr('View trace', '查看执行过程')}</button></div>
        </li>`).join('')}</ul></details>`;
    }

    function bindChecklistOutputs(body, producers) {
      const owner = window.EasyICU.guidedPi.optional('stepDetail');
      if (!owner || !body.querySelectorAll) return;
      body.querySelectorAll('[data-gpi-checklist-output]').forEach(node => {
        const { step } = producers.get(node.dataset.gpiChecklistOutput);
        const id = projectId();
        const details = node.closest('[data-gpi-checklist-disclosure]');
        const read = async () => {
          if (!details.open || node.textContent || !owner.coordinates(step.run, step.step)) return;
          node.textContent = tr('Loading outputs…', '正在读取输出…');
          try {
            const detail = await owner.load(id, step.run, step.step);
            if (node.isConnected && id === projectId()) node.textContent = owner.checklistOutputs(detail);
          } catch (_) {
            if (node.isConnected) node.textContent = tr('Step outputs are unavailable.', '步骤输出暂不可用。');
          }
        };
        details.addEventListener('toggle', read);
        if (details.open) void read();
      });
    }

    function syncProjectWorkflowAside() {
      const draftOwner = window.EasyICU.guidedPi.optional('researchDraft');
      const draft = !host.demoMode() && draftOwner && typeof host.messages === 'function'
        ? draftOwner.current(host.messages()) : null;
      const demo = host.demoMode() && window.EasyICU.guidedPi.optional('demo');
      // The demo replay advances its stages chapter by chapter.
      const walkthrough = host.demoMode() && window.EasyICU.guidedPi.optional('demoWalkthrough');
      const workflow = walkthrough ? walkthrough.workflow()
        : demo && typeof demo.workflow === 'function' ? demo.workflow() : host.workflow();
      const draftHtml = draft ? draftOwner.render(draft, { tr, esc, workflow }) : '';
      if (host.shell() !== 'pi' || (!host.demoMode() && !projectId())) return;
      if (resultProjectId !== projectId()) { resultProjectId = projectId(); resultQuery = ''; }
      const aside = document.getElementById('gdStudyAside');
      const body = document.getElementById('gdAsideBody');
      const head = aside && aside.querySelector('.gd-aside-head');
      if (!aside || !body || !head) return;
      const layout = layoutOptions();
      const showPanels = Object.values(layout).some(Boolean);
      const main = aside.closest?.('.gd-main');
      if (main) {
        if (showPanels) main.style.removeProperty('--gd-context-aside-width');
        else main.style.setProperty('--gd-context-aside-width', '0px');
        aside.style.display = showPanels ? '' : 'none';
        const collapse = aside.parentElement.querySelector('.gd-aside-collapse');
        if (collapse) collapse.style.display = showPanels ? '' : 'none';
      }
      const section = (key, title, content) => {
        if (!layout[key]) return '';
        const previousSection = body.querySelector && body.querySelector(`[data-gpi-aside-section="${key}"]`);
        const open = !previousSection || previousSection.open;
        return `<details class="gpi-aside-section" data-gpi-aside-section="${key}"${open ? ' open' : ''}><summary>${title}</summary><div>${content}</div></details>`;
      };
      const emptyResults = `<p class="gpi-aside-empty">${tr('Results will appear here when available.', '生成的成果将在这里集中展示。')}</p>`;
      head.innerHTML = `<div class="at">${host.demoMode() ? tr('Workflow demo', '流程演示') : tr('Research workspace', '研究工作区')}</div>`;
      if (scopedTask()) {
        const progress = `<p class="gpi-aside-empty">${tr('This conversation follows your current task. A complete clinical study has its own reviewed plan and progress.', '本对话按当前任务推进；完整临床研究另有经审阅的计划与进度。')}</p>`;
        body.innerHTML = section('progress', tr('Current task', '当前任务'), draftHtml + progress)
          + section('notes', tr('Project notes', '项目笔记'), notesPanel());
        body.oninput = event => {
          if (event.target.matches && event.target.matches('[data-gpi-project-notes]')) handleNotesInput(event.target);
        };
        body.onclick = null; body.onchange = null;
        return;
      }
      if (!workflow) {
        const error = host.workflowError && host.workflowError();
        // A project is initialized by its first conversation; until then the
        // server has no progress to read, so the panel says what fills it.
        const notStarted = !error && typeof host.projectNotStarted === 'function' && host.projectNotStarted();
        const progress = notStarted
          ? `<div class="gd-pipeline-summary" data-gpi-project-workflow-not-started><div class="gd-pipeline-value">${tr('The research steps appear here once the first conversation starts.', '开始第一次对话后，研究步骤会列在这里。')}</div></div>`
          : `<div class="gd-pipeline-summary" data-gpi-project-workflow-loading role="status" aria-live="polite"><div class="gd-pipeline-value">${esc(error || tr('Loading project progress…', '正在读取项目进度…'))}</div></div>`;
        body.innerHTML = section('progress', draft ? tr('Research discussion draft', '研究讨论草案') : tr('Project progress', '项目进度'), draftHtml + progress)
          + section('results', tr('Project results', '项目成果'), emptyResults)
          + section('notes', tr('Project notes', '项目笔记'), notesPanel());
        body.oninput = event => {
          if (event.target.matches && event.target.matches('[data-gpi-project-notes]')) handleNotesInput(event.target);
        };
        body.onclick = null;
        body.onchange = null;
        return;
      }
      const stages = Array.isArray(workflow.stages) ? workflow.stages : [];
      const names = {
        question: tr('Scientific question', '科学问题'),
        idea: tr('Idea mining', '想法发掘'),
        setup: tr('Study setup', '研究配置'),
        extraction: tr('Research data preparation', '研究数据准备'),
        plan: tr('Analysis plan', '分析计划'), analysis: tr('Analysis and validation', '分析与验证'),
        interpretation: tr('Result interpretation', '结果解读'), manuscript: tr('Manuscript', '稿件'),
      };
      const reasons = {
        question_bound: tr('Question is bound to this project', '科学问题已绑定到当前项目'),
        idea_handoff_accepted: tr('Selected idea is digest-bound', '所选想法已用摘要绑定'),
        prior_art_authority_not_established: tr('Prior-art authority and novelty are not established', '先前研究权限与新颖性未成立'),
        idea_feasibility_refresh_required: tr('Recheck feasibility against the current data source', '需要按当前数据源重新核验可行性'),
        study_setup_complete: tr('Required study setup is complete', '必需研究配置已完成'),
        approved_plan_setup_receipt: tr('The approved plan records the study setup used for this analysis', '已批准的计划记录了本次分析采用的研究配置'),
        active_export_ready: tr('A matching EasyICU export is ready', '同一项目的 EasyICU 数据包已就绪'),
        approved_analysis_input_receipt: tr('The completed analysis records its prepared input', '已完成的分析记录了本次使用的研究输入'),
        bound_research_input_prepared: tr('The bound research input is prepared; scientific validation remains separate', '本次研究输入已备妥；科学验证仍需单独完成'),
        metadata_only_input_not_prepared: tr('This candidate uses metadata only; research data are not prepared yet', '当前候选计划仅使用元数据，本次研究数据尚未备妥'),
        research_input_preparation_required: tr('The source is registered; prepare this question’s research input', '数据源已登记，仍需准备本次研究输入'),
        plan_ready: tr('Ready to create the analysis plan', '可以生成分析计划'),
        provider_ready_to_generate_plan: tr('Question and data source are ready; generate a candidate plan for review', '问题和数据源已就绪，可以生成候选计划供审阅'),
        study_primary_outcome_confirmation_required: tr('Confirm the primary outcome before the plan', '生成计划前需确认主要结局'),
        demo_planning_source_reconfirm_required: tr('The study settings were updated; confirm the data source once more to continue', '研究设置已更新，请再确认一次数据源后继续'),
        bound_export_cohort_mismatch: tr('The bound data package was not extracted for this study’s cohort under the current rule; extract this study’s cohort, or choose another data source, before planning', '绑定的数据包不是按本研究的人群和当前规则提取的；请先为本研究的人群提取数据，或改用其他数据源，再生成计划'),
        bound_export_cohort_invalid: tr('The study’s cohort or the bound data package’s recorded cohort cannot be executed; check the study’s cohort, or choose another data source', '本研究的人群设置或绑定数据包记录的人群无法执行；请检查人群设置，或改用其他数据源'),
        agent_plan_ready: tr('The digest-bound analysis plan is ready', '摘要绑定分析计划已就绪'),
        operator_plan_approval_required: tr('Review and approve the digest-bound plan before analysis', '请在分析前审核并批准摘要绑定的计划'),
        plan_execution_upgrade_required: tr('Generate one package-bound plan before analysis', '需要先生成一份与数据包绑定的可执行计划'),
        plan_scientific_changes_required: tr('The scientific plan review requires a new study/plan version before analysis', '科学计划审阅要求先形成新的研究/计划版本，当前不能继续分析'),
        plan_configuration_superseded: tr('The study configuration changed; the old plan is superseded and cannot be approved', '研究配置已变化；旧计划已失效，不能再批准'),
        plan_review_not_resumable: tr('The old plan no longer has a live resume authority and must be regenerated', '旧计划的可恢复执行权限已失效，必须重新生成'),
        // A reviewed plan whose cohort leaves out a stated inclusion: one code per
        // remedy (population_compile.POPULATION_APPROVAL_STOPS).
        population_inclusion_requires_extraction: tr('A stated inclusion criterion cannot be applied with the bound data package; extract the data for this study’s population, then plan again. This plan cannot be approved', '研究写明的纳入条件，当前数据包无法施加；按本研究人群重新提取数据后再生成计划，此计划不能批准'),
        population_inclusion_not_applied: tr('A stated inclusion criterion cannot be applied as written, so this plan cannot be approved; revise the criterion or generate a new plan', '研究写明的纳入条件按原文无法施加，此计划不能批准；请修改该条件或重新生成计划'),
        population_criterion_decision_unconfirmed: tr('The population criteria need explicit missing-value decisions and measurement units, so this plan cannot be approved; request a revised plan', '人群条件需要明确缺失值的处理方式和测量单位，此计划不能批准；请要求修订计划'),
        // A causal study states and approves its target trial before it plans
        // (target_trial_card.TARGET_TRIAL_WORKFLOW_CODES).
        target_trial_statement_needed: tr('State the target trial in the conversation before planning', '先在对话里说明所模拟的目标试验，再生成计划'),
        target_trial_review: tr('See the target trial card; planning waits until the trial is approved', '请查看试验卡片；试验批准后才能生成计划'),
        target_trial_plan_ready: tr('The target trial is approved; the plan can be generated on this study’s data', '目标试验已批准，可以按本研究数据生成计划'),
        // An analysis the question asks for that the plan leaves unanswered or
        // cannot answer, or a plan the host could not check against the question
        // (question_requirements.QUESTION_REQUIREMENT_APPROVAL_STOPS).
        question_requirement_not_covered: tr('An analysis the question asks for is not answered by any step of this plan, so it cannot be approved; generate a new plan', '题面要求的一项分析，这份计划没有任何步骤回答，此计划不能批准；请重新生成计划'),
        agent_plan_configuration_loop_stopped: tr('This plan\'s execution settings were applied twice without a new plan; generate a fresh plan or request changes', '这份计划的执行设置在没有新计划的情况下已应用两次；请重新生成计划或提出修改'),
        question_requirement_capability_gap: tr('Planning found that this plan cannot do an analysis the question asks for, so it cannot be approved; revise that requirement or generate a new plan', '规划发现题面要求的一项分析，这份计划做不到，此计划不能批准；请修改这项要求或重新生成计划'),
        question_requirements_unreadable: tr('The record of what the question asks for could not be read or did not validate, so this plan was not checked against the question and cannot be approved; generate the plan again', '题面要求的核对记录读取或校验失败，这份计划未按题面核对，不能批准；请重新生成计划'),
        host_delivery_request_ambiguous: workflow.plan_review_summary?.deliverables_recommendation
          ? tr('Confirm the recommended deliverables or edit the selection', '确认推荐交付物，或编辑交付选项')
          : tr('Choose the requested deliverables on the plan card', '在方案卡片上确认交付物'),
        first_result_delivery_requires_article: tr('A paper with its PDF and references needs the container runtime (Docker and the EasyICU runner image); without it this computer can only give first-round tables and figures, so this plan cannot be approved.', '需要论文、PDF 和参考文献时，请先启动 Docker 并确保 EasyICU 运行镜像可用，再重新运行；当前只能给出表格和图形的首轮结果，这份计划不能批准。'),
        failed_pipeline_requires_fresh_plan: tr('The previous run failed. Review the record before creating a fresh plan.', '上次任务未完成，请查看记录后重新生成计划。'),
        failed_pipeline_execution_retry_available: tr('The approved analysis stopped at one step; it can be retried from that step', '已批准的分析停在某一步，可从该步重试'),
        failed_pipeline_execution_retry_futile: tr('A retry would repeat the failure; generate a fresh plan or update EasyICU first', '重试只会重复同样的失败；请重新生成计划，或先更新 EasyICU'),
        scientific_plan_review_policy_stale: tr('The scientific review policy changed; regenerate the plan while keeping the prepared data', '科学审阅规则已更新；保留已准备数据并重新生成计划'),
        operator_plan_approved: tr('Digest-bound plan approved by the user', '摘要绑定计划已由用户批准'),
        analysis_ready: tr('Ready for analysis after plan approval', '计划确认后可以执行分析'),
        starting: tr('Checking the data and plan before the task starts', '任务启动前正在核对数据和计划'),
        research_planning_running: tr('The research task is running; no analysis execution progress is available yet', '科研任务运行中；尚无分析执行进度回执'),
        analysis_running: tr('The approved analysis is running', '已批准的分析正在执行'),
        report_repair_running: tr('Revising the report from sealed evidence; analysis is not being rerun', '正在用封存证据修订报告；不会重跑分析'),
        planner_checkpoint_resume_available: tr('Continue planning from a preserved checkpoint after validating its binding', '校验绑定后，从保留的检查点继续生成计划'),
        validated_analysis_required: tr('Validated analysis is required first', '需要先完成并验证分析'),
        validated_analysis_complete: tr('Analysis, validation, and numeric checks are complete', '分析、验证与数值核验已完成'),
        validated_analysis_ready: tr('Analysis, validation, and numeric checks are complete', '分析、验证与数值核验已完成'),
        evidence_bound_interpretation_ready: tr('Review the evidence-bound result interpretation', '请审阅证据约束的结果解读'),
        manuscript_draft_ready_for_review: tr('Review the evidence-bound manuscript draft', '请审阅证据绑定的稿件草稿'),
        interpretation_complete: tr('Evidence-bounded interpretation is complete', '证据约束的结果解读已完成'),
        human_review_required: tr('Draft is locked pending clinical and methods review', '初稿已锁定，等待临床与方法学审阅'),
        source_population_scope_open: tr('Prepared data are traceable, but source-population scope is open', '准备数据可追踪，但来源人群范围未闭合'),
        publication_analysis_incomplete: tr('The executable plan is not a complete publication analysis', '可执行计划不是完整投稿分析'),
        paper_authority_not_granted: tr('Draft generated; publication authority was not granted', '初稿已生成；未授予论文发表权限'),
        full_agent_manuscript_required: tr('A governed Agent manuscript is required', '需要由受治理的 Agent 生成稿件'),
        report_revision_ready_for_review: tr('Current report revision is ready for review', '当前报告修订可供审阅'),
        reviewer_protocol_bound: tr('Six reviewer criteria were bound before results', '已在查看结果前绑定 6 项审稿标准'),
        bounded_validation_objective_selected: tr('The systems-validation objective is explicit', '系统验证目标已明确'),
        prepared_data_contract_verified: tr('The prepared-data and descriptive claim contracts are verified', '准备后数据与描述性结论合同已核验'),
        aggregate_projection_verified: tr('The aggregate-only browser projection passed', '仅聚合浏览器投影已通过'),
        exact_plan_reviewed: tr('The exact six-step plan was reviewed', '精确六步计划已审阅'),
        six_of_six_steps_complete: tr('All six required steps completed', '6 个必需步骤全部完成'),
        descriptive_ceiling_preserved: tr('Interpretation stayed within the descriptive ceiling', '结果解读保持在描述性上限内'),
        reviewer_dossier_complete: tr('The reviewer HTML and PDF dossier are complete', '审稿 HTML 与 PDF 报告已完整生成'),
        question_required: tr('Describe the research question in the conversation', '在对话中说明研究问题'),
        study_setup_incomplete: tr('The research plan fills in the remaining setup', '其余配置由研究计划补齐'),
        cohort_eligibility_confirmation_required: tr('Confirm the inclusion criteria before the plan is approved', '批准计划前需确认纳入条件'),
        extraction_ready: tr('Ready to prepare the research data', '可以准备研究数据'),
        extraction_running: tr('Preparing the research data', '正在准备研究数据'),
        // The workflow demo's locked last stage.
        manuscript_withheld_by_design: tr('No clinical manuscript: novelty search and independent review are open', '没有生成临床论文：新颖性检索和独立审阅尚未完成'),
      };
      // A plan cannot fill in the data source; the researcher chooses it.
      const missingSetup = Array.isArray(workflow.missing_setup_fields) ? workflow.missing_setup_fields : [];
      const reasonText = stage => (stage && stage.reason_code === 'study_setup_incomplete' && missingSetup.includes('data_source')
        ? tr('Choose the data source for this study', '请为这项研究选择数据源')
        : reasons[stage && stage.reason_code])
        || tr('Waiting for the previous step', '等待上一步完成');
      // Once a plan exists, the setup fields it covers are written back when
      // the plan is confirmed; missing inclusion criteria get their own card
      // before approval. Say so, so the open setup row is not read as a
      // step the researcher skipped.
      const planStage = stages.find(stage => stage.id === 'plan');
      const planExists = Boolean(planStage && ['review_required', 'complete'].includes(planStage.status));
      const setupNote = stage => (stage.id === 'setup' && stage.status !== 'complete' && planExists
        && !missingSetup.includes('data_source')
        ? stage.reason_code === 'cohort_eligibility_confirmation_required'
          ? tr('Filled in from the plan; inclusion criteria are confirmed before approval', '由计划补齐；纳入条件在批准前确认')
          : tr('Filled in from the plan; nothing to enter by hand', '由计划补齐，无需手动填写')
        : '');
      const done = Number(workflow.completed_required_stages || 0);
      const total = Math.max(1, Number(workflow.required_stage_count || 7));
      const current = stages.find(stage => stage.id === workflow.current_stage)
        || stages.find(stage => stage.status !== 'complete') || stages[stages.length - 1];
      const currentIndex = Math.max(0, stages.indexOf(current));
      const next = stages.slice(currentIndex + 1).find(stage => stage.status !== 'complete');
      const nextIsActionable = next && ['ready', 'running', 'review_required'].includes(next.status);
      const nextCaption = nextIsActionable
        ? tr('Next step', '下一步')
        : tr('Later stage', '后续阶段');
      // The demo lists its own read-only files; a project lists its run's.
      const demoFiles = host.demoMode() && demo && typeof demo.shelfResources === 'function'
        && typeof host.resourceButton === 'function'
        ? `<div class="gpi-study-results-links">${demo.shelfResources().map(resource => `<div class="gpi-study-file">${host.resourceButton(resource)}</div>`).join('')}</div>` : '';
      const results = host.demoMode() ? demoFiles : host.resultsHtml
        ? host.resultsHtml(resultQuery, { sort: resultSort, view: resultView }) : '';
      const pending = !host.demoMode() && host.hasPendingReview && host.hasPendingReview();
      const reviewAction = !host.demoMode() && host.reviewActionHtml ? host.reviewActionHtml() : '';
      // The to-do list reads like a task checklist: every stage is a row, and
      // the current row says what is needed now in the words of the decision
      // card the conversation is showing (or what EasyICU is doing), not in
      // gate vocabulary. The stage reason is the fallback.
      const activeTask = !host.demoMode() && typeof host.activeTaskTitle === 'function'
        ? String(host.activeTaskTitle() || '') : '';
      const decision = !host.demoMode() && typeof host.pendingDecisionTitle === 'function'
        ? String(host.pendingDecisionTitle() || '') : '';
      const currentText = activeTask || decision || reasonText(current);
      const facts = host.demoMode() ? { stage: '', failure: '' } : runFacts(workflow);
      const stageLine = activeTask && facts.stage && facts.stage !== currentText
        ? `<div class="si-s">${esc(facts.stage)}</div>` : '';
      // Plain words for why the run stopped, clamped to two lines (the
      // conversation says it in full); hover shows the whole sentence. The
      // run record below names the run.
      const failureLine = !activeTask && facts.failure
        ? `<div class="si-s gpi-run-failure" title="${esc(facts.failure)}">${esc(facts.failure)}</div>` : '';
      const currentAction = pending
        ? `<button type="button" class="btn sm gpi-study-pending" data-gpi-aside-pending>${tr('View pending decision', '查看待确认事项')}</button>`
        : !results && reviewAction ? `<div class="gpi-study-pending">${reviewAction}</div>` : '';
      const producers = readProducers(demo);
      const progress = `
      <div class="gd-pipeline-summary gd-pipeline-checklist" data-gpi-project-workflow-aside>
      <ol class="gd-pipeline-list" data-gpi-project-workflow-list aria-label="${tr('Research to-dos', '研究待办')}">${stages.map(stage => {
        const optional = stage.required_for_completion === false;
        const isCurrent = stage === current && stage.status !== 'complete';
        const status = stage.status === 'complete' ? 'done' : stage.status === 'optional' ? 'optional' : stage.status === 'ready' || stage.status === 'running' || stage.status === 'review_required' ? 'active' : 'locked';
        const running = isCurrent && Boolean(activeTask);
        const marker = status === 'done' ? iconHtml('check', 11)
          : running ? '<span class="gpi-running-spinner" aria-hidden="true"></span>'
          : status === 'locked' ? iconHtml('lock', 10) : iconHtml('dot', 10);
        const caption = stage === next && !results
          ? `<span class="gd-pipeline-next">${nextCaption}</span>` : '';
        const note = isCurrent ? '' : setupNote(stage);
        const detail = isCurrent
          ? `<div class="si-v">${esc(currentText)}</div>${stageLine}${failureLine}${currentAction}`
          : note ? `<div class="si-s">${esc(note)}</div>` : '';
        const title = esc(names[stage.id] || stage.label || stage.id) + (optional ? tr(' · Optional', ' · 可选') : '') + caption;
        const disclosure = checklistDetail(title, stage.id, producers, body);
        return `<li class="study-item ${status}${isCurrent ? ' current' : ''}"${isCurrent ? ' aria-current="step"' : ''}><span class="si-dot">${marker}</span><div class="si-txt">${disclosure}${detail}</div></li>`;
      }).join('')}</ol>
      <div class="gd-pipeline-meta"><span><strong>${done}/${total}</strong> ${tr('required stages complete', '个必需阶段已完成')}</span></div>
      </div>`;
      // A discussion draft must not hide a live task or an actual plan review.
      const formalVisible = Boolean(activeTask || pending || planExists || workflow.active_job?.present);
      const draftProgress = draftHtml
        ? draftHtml + `<details class="gpi-formal-progress"${formalVisible ? ' open' : ''}><summary>${tr('Formal research progress', '正式研究进度')} · ${done}/${total}</summary>${progress}</details>`
        : progress;
      body.innerHTML = section('progress', draft ? tr('Research discussion draft', '研究讨论草案') : `${tr('Project progress', '项目进度')}<small class="gpi-aside-count">${done}/${total}</small>`, draftProgress)
        + section('results', tr('Project results', '项目成果'), (results || emptyResults) + runHistoryHtml(workflow, runHistoryOpen(body, !results)))
        + section('notes', tr('Project notes', '项目笔记'), notesPanel());
      bindChecklistOutputs(body, producers);
      body.oninput = event => {
        if (event.target.matches && event.target.matches('[data-gpi-project-notes]')) { handleNotesInput(event.target); return; }
        if (!event.target.matches || !event.target.matches('[data-gpi-results-search]')) return;
        resultQuery = event.target.value;
        const needle = resultQuery.trim().toLocaleLowerCase();
        let visible = 0;
        body.querySelectorAll('[data-gpi-result-file]').forEach(row => {
          const haystack = `${row.dataset.gpiResultFile || ''} ${row.dataset.gpiResultTitle || ''}`.toLocaleLowerCase();
          row.hidden = !haystack.includes(needle);
          if (!row.hidden) visible++;
        });
        // A match inside the folded audit group opens it.
        body.querySelectorAll('.gpi-study-results-audit').forEach(group => {
          if (needle && group.querySelector('[data-gpi-result-file]:not([hidden])')) group.open = true;
        });
        const empty = body.querySelector('[data-gpi-results-empty]');
        if (empty) empty.hidden = visible !== 0;
      };
      body.onclick = event => {
        const jump = event.target.closest('[data-gpi-checklist-detail], [data-gpi-checklist-trace]');
        if (jump) {
          const { gpiChecklistDetail, gpiChecklistTrace } = jump.dataset;
          const producer = producers.get(gpiChecklistDetail || gpiChecklistTrace);
          if (producer?.button.isConnected) {
            if (gpiChecklistDetail) producer.button.click();
            else window.EasyICU.guidedPi.require('activity').revealChecklistTrace(producer.button);
          }
          return;
        }
        const view = event.target.closest('[data-gpi-results-view]');
        if (view) {
          resultView = view.dataset.gpiResultsView === 'details' ? 'details' : 'list';
          syncProjectWorkflowAside();
          return;
        }
        const resource = event.target.closest('[data-gpi-resource-kind]');
        if (resource && host.openResource) { host.openResource(resource); return; }
        if (event.target.closest('[data-gpi-aside-pending]') && host.revealPendingReview) host.revealPendingReview();
      };
      body.onchange = event => {
        if (!event.target.matches('[data-gpi-results-sort]')) return;
        resultSort = ['recommended', 'name', 'size'].includes(event.target.value)
          ? event.target.value : 'recommended';
        syncProjectWorkflowAside();
      };
    }

    // The answer's 运行记录 N: show the results panel, open the run record
    // and bring it into view. The record itself is this owner's.
    function revealRunRecord() {
      if (!visiblePanels.results) togglePanel('results');
      const body = document.getElementById('gdAsideBody');
      const section = body && body.querySelector('[data-gpi-aside-section="results"]');
      const record = body && body.querySelector('[data-gpi-run-history]');
      if (section) section.open = true;
      if (!record) return false;
      record.open = true;
      record.scrollIntoView({ block: 'nearest' });
      return true;
    }

    return { syncProjectWorkflowAside, togglePanel, layoutOptions, revealRunRecord };
  }

  window.EasyICU.guidedPi.declare('aside', { create });
})();
