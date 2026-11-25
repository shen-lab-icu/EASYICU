/* Owner: Guided Pi plan-action widget. */
/* Governed Plan action owner for Guided Copilot.
   Owns authority calculation and the complete user-action lifecycle from one
   explicit click/edit through review, retry, fresh planning, and terminal job
   handoff. Conversation rendering and HTTP transport remain injected adapters. */
(function () {
  'use strict';

  const FRESH_PLAN_CODES = new Set([
    'provider_ready_to_generate_plan',
    'plan_scientific_changes_required',
    'failed_pipeline_requires_fresh_plan',
    'plan_configuration_superseded',
    'plan_review_not_resumable',
    'scientific_plan_review_policy_stale',
    // routes/agent.py keeps a plan generated from these metadata-only.
    'population_inclusion_not_applied',
    'question_requirement_not_covered',
    'question_requirement_capability_gap',
    // S1542: a stopped compile loop continues with a fresh plan.
    'agent_plan_configuration_loop_stopped',
    'question_requirements_unreadable',
  ]);
  const REPLAY_GRANT_INTENTS = new Set([
    'user_edited_message',
    'replace_plan_response_preserve_study',
  ]);
  const FRESH_REPLAY_CODES = new Set([
    'failed_pipeline_requires_fresh_plan',
    'plan_configuration_superseded',
    'plan_review_not_resumable',
    'scientific_plan_review_policy_stale',
    'plan_scientific_changes_required',
  ]);
  // Both states describe a failed approved execution; they differ only in
  // whether retrying the failed step could change its outcome.
  const FAILED_EXECUTION_WORKFLOW_CODES = new Set([
    'failed_pipeline_execution_retry_available',
    'failed_pipeline_execution_retry_futile',
  ]);
  const AUTOMATIC_PROVIDER_RUN_CODES = new Set([
    'provider_ready_to_generate_plan',
    'scientific_plan_review_policy_stale',
    'plan_configuration_superseded',
    'plan_scientific_changes_required',
  ]);
  const BARE_CONTINUATION = /^(?:(?:请|麻烦)?\s*(?:继续|开始|往下做|接着做)(?:一下|吧|做|执行|推进)?|(?:please\s+)?(?:continue|proceed|go\s+ahead))(?:[。.!！]?)$/i;

  // Shared by the read-only card and the action boundary. A stopped automatic
  // loop is not approval, nor permission to discard the reviewed source.
  function canRetryStoppedPlan(workflow) {
    const summary = (workflow || {}).plan_review_summary || {};
    const repairs = (summary.remediation_buckets || {}).agent_plan_revision;
    return (workflow || {}).next_action_code === 'agent_plan_revision_nonconvergent'
      && Boolean(String(summary.run_id || '').trim())
      && Array.isArray(summary.authorization_questions)
      && summary.authorization_questions.length === 0
      && Array.isArray(summary.automatic_revision_blockers)
      && summary.automatic_revision_blockers.length === 0
      && Array.isArray(repairs) && repairs.length > 0;
  }

  const DELIVERABLE_KINDS = ['manuscript_pdf', 'article_preview', 'references'];

  function deliverablesField(selection, { tr, esc, disabled, clarification, recommendation }) {
    if (!selection) return '';
    const names = ['PDF', tr('Online preview', '在线预览'), tr('References', '参考文献')];
    const suggested = recommendation?.decision_context?.selection;
    const requested = suggested?.requested || selection.requested || [];
    const check = suggested ? [] : selection.check || [];
    const defaults = selection.recommended_default;
    const outputNames = {
      manuscript_pdf: 'PDF', article_preview: names[1], references: names[2],
      result_tables: tr('Result tables', '结果表格'), figures: tr('Figures', '图形'),
      methods_results_summary: tr('Short methods and results summary', '简要方法与结果摘要'),
    };
    const basis = {
      stated_manuscript_requirement: tr('The plan’s stated requirements call for a manuscript.', '方案记录的明确要求包含论文。'),
      request_manuscript_intent: tr('The research request calls for a manuscript.', '研究请求提出撰写论文。'),
      no_manuscript_intent: tr('The research request states no manuscript intent.', '研究请求未提出撰写论文。'),
    };
    const chosen = selection.source === 'system_default';
    const summary = defaults && (recommendation || chosen)
      ? `<p>${esc(defaults.outputs.map(kind => outputNames[kind]).filter(Boolean).join(tr(', ', '、')))}${chosen
        ? `<br><small>${esc(tr('System-confirmed default.', '系统已确认默认交付物。'))} ${esc(basis[defaults.basis] || '')}</small>`
        : ''}</p>`
      : '';
    const action = recommendation
      ? window.EasyICU.guidedPi.optional('planDecisions')?.preferredOptionsHtml?.(
          recommendation, null, { tr, esc, disabled },
        ) || ''
      : '';
    const fields = DELIVERABLE_KINDS.map((kind, index) => {
      const pending = check.includes(kind);
      const deferred = selection.deferred?.includes(kind);
      const unanswered = selection.unanswered?.includes(kind);
      const omission = selection.excluded?.includes(kind) ? 'excluded' : '';
      const value = pending ? '' : requested.includes(kind) ? 'yes'
        : deferred ? 'deferred' : unanswered ? 'unanswered' : 'no';
      const option = (key, label) => `<option value="${key}"${value === key ? ' selected' : ''}>${esc(label)}</option>`;
      return `<label>${esc(names[index])}<select name="${kind}" required data-gpi-deliverable-original="${value}" data-gpi-deliverable-omission="${omission}"${disabled ? ' disabled' : ''}>
        ${pending ? option('', tr('Choose', '请选择')) : ''}${option('yes', tr('Yes', '是'))}${option('no', tr('No', '否'))}
        ${deferred ? option('deferred', tr('Deferred to an article run', '留待论文任务')) : ''}
        ${unanswered ? option('unanswered', tr('Unanswered', '未选择')) : ''}
      </select></label>`;
    }).join('');
    const articleConflict = !recommendation && selection.article_required && requested.length;
    const stop = clarification?.type === 'human_stop' && clarification.location === 'plan_review_deliverables';
    const pending = stop ? DELIVERABLE_KINDS.flatMap((kind, index) =>
      clarification.pending_fields.includes(kind) ? [names[index]] : []).join(tr(', ', '、')) : '';
    return `<form data-gpi-plan-deliverables${stop ? ' data-gpi-human-stop="plan_deliverables"' : ''}${selection.article_required ? ' data-gpi-analysis-deliverables' : ''}>
      <fieldset class="gpi-plan-deliverables">
        <legend>${esc(tr('Deliverables', '交付物'))}</legend>
        ${summary}${action}
        ${stop ? `<p role="status">${esc(tr(
          `Choose Yes or No below for ${pending}, then generate the revised plan.`,
          `请为下方的 ${pending} 选择“是”或“否”，然后重新生成计划。`,
        ))}</p>` : ''}
        <div class="gpi-plan-deliverable-choices">${fields}</div>
        <div data-gpi-deliverables-article${articleConflict ? '' : ' hidden'}>
          <small>${esc(tr('A paper with its PDF and references needs the container runtime: start Docker and make sure the EasyICU runner image is available, then run again.', '需要论文、PDF 和参考文献时，请先启动 Docker 并确保 EasyICU 运行镜像可用，再重新运行。'))}</small>
          <small>${esc(tr('Generate a fresh plan for analysis only to defer the items marked Yes.', '重新生成仅分析计划，将选“是”的交付物留到论文任务。'))}</small>
          ${chosen && articleConflict ? '' : `<button type="button" class="btn sm" data-gpi-confirm-edit${disabled ? ' disabled' : ''}>${esc(tr('Revise in the conversation', '在对话里修改'))}</button>`}
        </div>
        <button type="submit" class="btn primary sm" data-gpi-deliverables-apply${disabled || (!stop && (!articleConflict || check.length)) ? ' disabled' : ''}>${esc(tr('Generate fresh plan', '重新生成计划'))}</button>
      </fieldset>
    </form>`;
  }

  function deliverableSelection(form) {
    const fields = Array.from(form.querySelectorAll('select[data-gpi-deliverable-original]'));
    const requested = fields.filter(field => field.value === 'yes').map(field => field.name);
    const requiresArticle = form.hasAttribute('data-gpi-analysis-deliverables') && requested.length > 0;
    // Compare the choice that would be saved. Yes on an analysis-only card defers the item.
    const valueForRun = field => requiresArticle && field.value === 'yes' ? 'deferred' : field.value;
    const changed = fields.some(field => valueForRun(field) !== field.dataset.gpiDeliverableOriginal);
    const complete = fields.length === DELIVERABLE_KINDS.length
      && fields.every(field => ['yes', 'no', 'deferred', 'unanswered'].includes(field.value));
    const forward = form.querySelector('[data-gpi-deliverables-apply]');
    const guidedChoice = form.hasAttribute('data-gpi-human-stop');
    forward.disabled = (!guidedChoice && !complete) || (complete && !changed) || fields.some(field => field.disabled);
    form.querySelector('[data-gpi-deliverables-article]').hidden = !requiresArticle;
    const approve = form.closest('.gpi-confirmation')?.querySelector('[data-gpi-confirm-action]');
    if (approve) {
      approve.dataset.originalDisabled ??= String(approve.disabled);
      approve.disabled = approve.dataset.originalDisabled === 'true' || changed;
    }
    if (!complete || forward.disabled) return null;
    const excluded = fields.filter(field => field.value === 'unanswered' || (field.value === 'no'
      && (field.dataset.gpiDeliverableOriginal !== 'no' || field.dataset.gpiDeliverableOmission === 'excluded')));
    const unanswered = fields.filter(field => field.value === 'unanswered').map(field => field.name);
    return {
      requested: requiresArticle ? [] : requested,
      excluded: excluded.map(field => field.name),
      deferred: fields.filter(field => valueForRun(field) === 'deferred').map(field => field.name),
      ...(unanswered.length ? { unanswered } : {}),
    };
  }

  function create(host) {
    const tr = host.tr;
    const regeneration = host.regeneration;
    const nextActions = host.nextActions;
    const replay = host.replay;
    const startedTransitions = new Set();

    function unavailable() {
      return !host.session() || host.busy() || host.sessionIsStale()
        || (typeof host.researchSourceReady === 'function' && !host.researchSourceReady());
    }

    function workflowCode() {
      return String((host.workflow() && host.workflow().next_action_code) || '');
    }

    // The decision a job-starting button answers, as the host's projection
    // offers it. The host starts one job per decision of the study, refuses a
    // stale one, and records the click in this conversation itself
    // (webserver/host_action_jobs.py); a page without the projection submits
    // without it, as before.
    function hostAction(actionCode, family) {
      const session = host.session() || {};
      if (!session.session_id || typeof host.workflow !== 'function') return null;
      const decisions = (host.workflow() || {}).host_decisions || {};
      const decision = decisions[family];
      if (!decision) return null;
      return {
        session_id: String(session.session_id),
        project_id: String((typeof host.projectId === 'function' && host.projectId()) || ''),
        action_code: actionCode,
        decision,
      };
    }

    // A reopened page can meet a decision whose job the host is still
    // starting; follow the projection until the job exists or the start ends.
    // A repaint replaces the log, closing what the researcher opened and
    // moving the view, so a poll repaints only when the start moved on.
    const STARTING_REFRESH_MS = 3000;
    let startingRefresh = null;
    function startingState() {
      const workflow = host.workflow() || {};
      return `${workflowCode()}|${String(workflow.starting && workflow.starting.started_at || '')}`;
    }
    function followStartingDecision() {
      if (startingRefresh || typeof host.loadWorkflow !== 'function') return;
      startingRefresh = setTimeout(async () => {
        startingRefresh = null;
        const before = startingState();
        try { await host.loadWorkflow(); } catch (error) { return; }
        if (startingState() !== before) host.render(true);
        if (workflowCode() === 'starting') followStartingDecision();
      }, STARTING_REFRESH_MS);
    }

    // The host's answer to a repeated or stale decision is the study's state,
    // not a failure of this click: reload the projection so the page shows
    // it. A decision still starting needs no banner.
    function followHostDecisionRefusal(error) {
      const code = String(error && error.code || '');
      if (!['host_action_in_progress', 'study_job_running', 'host_action_decision_stale'].includes(code)) return false;
      if (typeof host.loadWorkflow === 'function') {
        void Promise.resolve(host.loadWorkflow()).then(() => {
          host.render(true);
          if (workflowCode() === 'starting') followStartingDecision();
        }).catch(() => null);
      }
      if (code !== 'host_action_in_progress') return false;
      host.render();
      return true;
    }

    function showRunReadiness(fallback) {
      // A retry can come from a transcript or report without a confirmation card.
      if (host.runReadinessVisible) {
        host.render(true);
        if (host.runReadinessVisible()) return;
      }
      host.setError(fallback);
      host.render(true);
    }

    function runBlocked(code) {
      const readiness = host.runReadiness?.(code);
      if (!readiness) return false;
      showRunReadiness(readiness.reason);
      return true;
    }

    function showRunFailure(error, checkReadiness = true) {
      if (checkReadiness && host.noteRunRefusal?.(error)) {
        showRunReadiness(host.errorText(error));
      } else if (!followHostDecisionRefusal(error)) {
        host.setError(host.errorText(error));
        host.render();
      }
    }

    function automaticRevisionBlocked() {
      const summary = (host.workflow() || {}).plan_review_summary || {};
      return Array.isArray(summary.automatic_revision_blockers)
        && summary.automatic_revision_blockers.length > 0;
    }

    function transitionKey(reasonCode) {
      const session = host.session() || {};
      const binding = session.binding || {};
      // Host-action persistence may advance the study revision even when the
      // scientific configuration and reviewed run are unchanged.  A failed
      // candidate-to-package upgrade must therefore stay deduplicated by its
      // exact source run; otherwise each bookkeeping revision starts the same
      // failed job again. Initial plan generation still uses the revision
      // because it has no source run coordinate yet.
      const revisionCoordinate = reasonCode === 'provider_ready_to_generate_plan'
        || reasonCode === 'agent_plan_configuration_required'
        ? String(binding.study_revision || '')
        : '';
      return [
        String(session.session_id || ''),
        String(binding.study_context_id || ''),
        revisionCoordinate,
        String(reasonCode === 'agent_plan_revision_nonconvergent'
          ? ((host.workflow() || {}).plan_review_summary || {}).run_id || ''
          : binding.run_id || ''),
        String(reasonCode || ''),
      ].join(':');
    }

    function latestArchivedAgentRunFailed() {
      const session = host.session() || {};
      const rows = Array.isArray(session.archived_child_jobs)
        ? session.archived_child_jobs : [];
      let latest = null;
      rows.forEach(row => {
        if (!row || String(row.kind || '') !== 'agent-run') return;
        if (!latest || Number(row.created_at_epoch || 0) >= Number(latest.created_at_epoch || 0)) {
          latest = row;
        }
      });
      return Boolean(latest && ['failed', 'cancelled'].includes(String(latest.status || '')));
    }

    function setPending(value) {
      host.setBusy(Boolean(value));
      if (value) host.setError('');
      host.render();
    }

    function retrySourceRunId() {
      // The retry offer is computed from the authoritative latest run, so the
      // retry action must name that same run. The session binding is only a
      // fallback: it keeps the coordinate of the reviewed candidate plan, and
      // the server's retry owner refuses a source whose gate reason is not a
      // failed approved execution.
      const latest = typeof host.latestRun === 'function' ? host.latestRun() : null;
      const projected = String((latest && latest.run_id) || '').trim();
      if (projected) return projected;
      const session = host.session() || {};
      return String((session.binding && session.binding.run_id) || '').trim();
    }

    function generationRequest(reasonCode) {
      const retryExecution = reasonCode === 'failed_pipeline_execution_retry_available';
      const executionUpgrade = reasonCode === 'plan_execution_upgrade_required';
      const resumeCheckpoint = reasonCode === 'planner_checkpoint_resume_available';
      // A causal study whose target trial is approved plans on its data; the
      // request is the ordinary formal generation (routes/agent.py decides).
      const trialPlan = reasonCode === 'target_trial_plan_ready';
      const fresh = reasonCode !== 'provider_ready_to_generate_plan'
        && !trialPlan
        && !resumeCheckpoint
        && !retryExecution
        && !executionUpgrade;
      return {
        text: reasonCode === 'agent_plan_revision_nonconvergent'
          ? tr('Replan once after repair', '修复后重新规划一次')
          : retryExecution
          ? tr('Retry analysis from the failed step', '从失败步骤重试分析')
          : executionUpgrade
            ? tr('Confirm the plan and prepare analysis data', '确认方案并准备分析数据')
          : resumeCheckpoint
            ? tr('Continue generating the candidate research plan', '继续生成候选研究计划')
          : trialPlan
            ? tr('Generate the plan on this study’s data', '按本研究数据生成计划')
          : fresh
            ? tr('Generate a fresh research plan', '重新生成研究计划')
            : tr('Generate the candidate research plan', '生成候选研究计划'),
        grants: ['provider_run'],
        intent: fresh
          ? 'confirm_fresh_plan_generation'
          : reasonCode === 'provider_ready_to_generate_plan' || trialPlan
            ? 'confirm_formal_plan_generation'
            : '',
      };
    }

    async function startFormalPlanGeneration(reasonCode, options = {}) {
      if (unavailable()) return false;
      if (runBlocked(reasonCode)) return false;
      const automatic = Boolean(options && options.automatic);
      const retryingStoppedPlan = reasonCode === 'agent_plan_revision_nonconvergent';
      if (retryingStoppedPlan && (automatic || !canRetryStoppedPlan(host.workflow()))) return false;
      // A newly generated candidate is not a reviewed plan. The existing
      // confirmation action owns this transition; job completion cannot
      // manufacture approval to prepare its data package.
      if (automatic && reasonCode === 'plan_execution_upgrade_required') return false;
      if (reasonCode === 'plan_scientific_changes_required') {
        const review = (host.workflow() || {}).plan_review_summary || {};
        const repairs = (review.remediation_buckets || {}).agent_plan_revision;
        if (automaticRevisionBlocked() || (review.authorization_questions || []).length
          || !Array.isArray(repairs) || !repairs.length) return false;
      }
      const request = generationRequest(String(reasonCode || ''));
      const session = host.session() || {};
      const expectedProjectId = host.projectId();
      const expectedSessionId = session.session_id;
      const selectionRevision = host.selectionRevision ? host.selectionRevision() : null;
      const isCurrent = () => host.projectId() === expectedProjectId
        && host.session() && host.session().session_id === expectedSessionId
        && (!host.selectionRevision || host.selectionRevision() === selectionRevision);
      const binding = session.binding || {};
      const provider = session.research_provider || {};
      const studyContextId = String(binding.study_context_id || '').trim();
      const revisingScientificPlan = reasonCode === 'plan_scientific_changes_required'
        || retryingStoppedPlan;
      const executionUpgrade = reasonCode === 'plan_execution_upgrade_required';
      const retryingFailedPlan = reasonCode === 'failed_pipeline_requires_fresh_plan';
      const replanningFailedExecution = retryingFailedPlan
        && FAILED_EXECUTION_WORKFLOW_CODES.has(workflowCode());
      const staleScientificPolicy = reasonCode === 'scientific_plan_review_policy_stale';
      // Both a plan-owned revision and a candidate-to-package upgrade must be
      // bound to the exact reviewed run.  The server distinguishes the two by
      // the digest-verified scientific review: non-approvable reviews produce
      // a bounded repair contract, while approvable metadata-only plans grant
      // only their exact materialization roster.
      const revisionSourceRunId = retryingStoppedPlan
        ? String(host.workflow().plan_review_summary.run_id).trim()
        : revisingScientificPlan || executionUpgrade
          ? String(((host.workflow() || {}).plan_review_summary || {}).run_id || binding.run_id || '').trim()
          : replanningFailedExecution ? String(binding.run_id || '').trim()
          : '';
      if (replanningFailedExecution && !revisionSourceRunId) {
        host.setError(tr(
          'The failed plan source is unavailable. Refresh this project before generating a new plan.',
          '失败计划的来源不可用，请刷新项目后再生成新计划。',
        ));
        host.render();
        return false;
      }
      // A user- or agent-initiated transition consumes only this exact
      // session/revision/run coordinate. A page can host several studies, so a
      // process-wide boolean would incorrectly suppress later conversations.
      const guardedTransition = [
        'provider_ready_to_generate_plan',
        'target_trial_plan_ready',
        'plan_scientific_changes_required',
        'plan_execution_upgrade_required',
        'scientific_plan_review_policy_stale',
        'agent_plan_revision_nonconvergent',
      ].includes(String(reasonCode || ''));
      const guardKey = transitionKey(reasonCode);
      if (retryingStoppedPlan && startedTransitions.has(guardKey)) return false;
      if (guardedTransition) startedTransitions.add(guardKey);
      const api = host.api();
      if (
        !studyContextId
        || typeof api.loadStudyContext !== 'function'
        || typeof api.startAgentRun !== 'function'
      ) {
        host.setError(tr(
          'The prepared study is unavailable. Refresh this project and try again.',
          '当前已准备研究不可用，请刷新项目后重试。',
        ));
        host.render();
        if (guardedTransition) startedTransitions.delete(guardKey);
        return false;
      }
      // Confirming the plan leaves the host's record line, not a quotation
      // this page cannot keep (showRecordedDecision).
      if (!automatic && !executionUpgrade) {
        host.appendMessage({
          id: 'plan-generation-' + Date.now(), role: 'user', complete: true,
          text: request.text,
        });
      }
      // Until the host answers with a job the page has nothing to follow or
      // stop; the composer says this plan is starting (session-view).
      const starting = { sessionId: expectedSessionId, startedAt: Date.now(), preparesData: executionUpgrade };
      const endStarting = () => {
        if (host.planStarting && host.planStarting() === starting) host.setPlanStarting(null);
      };
      if (host.setPlanStarting) host.setPlanStarting(starting);
      setPending(true);
      let jobStarted = false;
      const stillCurrent = () => {
        if (isCurrent()) return true;
        endStarting();
        // A stale request that has not crossed the job-creation boundary did
        // not consume this transition. Let the same session retry if reopened.
        if (guardedTransition && !jobStarted) startedTransitions.delete(guardKey);
        return false;
      };
      try {
        const response = await api.loadStudyContext(studyContextId);
        if (!stillCurrent()) return false;
        const study = response && (response.context || response.study || response);
        const source = study && study.data_source;
        const sourcePath = String((source && source.path) || '').trim();
        if (!study || !sourcePath) throw new Error('prepared_data_source_unavailable');
        const decision = hostAction(
          automatic && !executionUpgrade
            ? reasonCode === 'provider_ready_to_generate_plan'
              ? 'auto_generate_plan'
              : 'auto_revise_plan'
            : executionUpgrade
            ? 'prepare_analysis_data'
            : 'generate_plan',
          'plan_transition',
        );
        if (options.requireConfirmedDecision
          && (!decision || JSON.stringify(decision.decision) !== options.confirmedDecision)) {
          throw new Error('plan_configuration_changed_after_confirmation');
        }
        const payload = await api.startAgentRun({
          path: sourcePath,
          study_id: studyContextId,
          study_context_id: studyContextId,
          question: study.question,
          run_type: 'full',
          llm_provider: String(provider.provider || ''),
          credential_source: String(provider.credential_source || ''),
          external_llm_opt_in: true,
          ...(decision ? { host_action: decision } : {}),
          // The natural research request authorizes evidence gathering for the
          // candidate plan. Dropping this flag made every Web revision repeat
          // the same "no direct evidence search" finding.
          literature_search_authorized: true,
          engine: 'research_agent_pipeline',
          // A scientific revision is not a fresh, context-free plan.  Bind the
          // immutable review that requested changes so Planner can repair its
          // own findings instead of rediscovering them on every user click.
          planner_start_mode: reasonCode === 'planner_checkpoint_resume_available'
            ? 'resume_checkpoint'
            : revisingScientificPlan || executionUpgrade || replanningFailedExecution || staleScientificPolicy
              ? 'auto'
              : 'fresh',
          plan_revision_source_run_id: revisionSourceRunId,
        });
        jobStarted = true;
        if (!stillCurrent()) return false;
        endStarting();
        host.setBusy(false);
        host.watchChildJob(
          String(payload.job_id || ''),
          executionUpgrade
            ? 'easyicu_full_run_upgrade_submitted'
            : 'easyicu_full_run_submitted',
        );
        showRecordedDecision();
        return true;
      } catch (error) {
        if (!stillCurrent()) return false;
        if (guardedTransition) startedTransitions.delete(guardKey);
        endStarting();
        host.setBusy(false);
        showRunFailure(error);
        return false;
      }
    }

    async function useOfficialDemoPlanningSource() {
      if (unavailable()) return false;
      const workflow = host.workflow() || {};
      const offer = (workflow.bound_export_cohort_refusal || {}).planning_source;
      const session = host.session() || {};
      const binding = session.binding || {};
      const api = host.api();
      const code = String(workflow.next_action_code || '');
      const reconfirming = code === 'demo_planning_source_reconfirm_required';
      if ((code !== 'bound_export_cohort_mismatch' && !reconfirming)
        || !offer || offer.action !== 'use_official_demo_raw_for_plan'
        || offer.study_id !== binding.study_context_id
        || offer.expected_revision !== binding.study_revision
        || !offer.offer_sha256 || startedTransitions.has(offer.offer_sha256)
        || typeof api.authorizePiCopilotDataSource !== 'function') return false;
      const projectId = host.projectId();
      const stillCurrent = () => host.projectId() === projectId
        && (host.session() || {}).session_id === session.session_id
        && ((host.session() || {}).binding || {}).study_context_id === binding.study_context_id;
      startedTransitions.add(offer.offer_sha256);
      setPending(true);
      try {
        await api.authorizePiCopilotDataSource(session.session_id, {
          project_id: projectId, action: offer.action,
          expected_revision: offer.expected_revision, offer_sha256: offer.offer_sha256,
        });
        if (!stillCurrent()) return false;
        await host.refreshSession(true);
        if (!stillCurrent()) return false;
        await host.loadWorkflow();
        if (!stillCurrent()) return false;
        // This click selects a source. The next plan card owns planning;
        // no extraction, Provider or analysis action is started here.
        host.setBusy(false);
        host.render();
        // Confirming a source again continues the plan the settings change
        // was for (the card says "continue"); a first choice does not.
        // A first plan keeps its own holds (mined ideas, quick answers).
        const next = workflowCode();
        if (reconfirming && next === 'provider_ready_to_generate_plan') return continueSystemOwnedPlanProgression();
        if (reconfirming && FRESH_PLAN_CODES.has(next)) return startFormalPlanGeneration(next);
        return true;
      } catch (error) {
        startedTransitions.delete(offer.offer_sha256);
        if (!stillCurrent()) return false;
        host.setBusy(false);
        host.setError(host.errorText(error));
        host.render();
        return false;
      }
    }

    async function applyPopulationReviewChoice(kind) {
      if (unavailable()) return false;
      const workflow = host.workflow() || {};
      const accepting = kind === 'acceptance';
      const code = accepting ? 'population_inclusion_not_applied' : 'population_inclusion_requires_extraction';
      const proposal = (workflow.plan_review_summary || {})[accepting ? 'population_acceptance' : 'population_preparation'];
      const criterion = accepting && proposal && (proposal.criteria || []).find(row => !row.accepted);
      const session = host.session() || {};
      const binding = session.binding || {};
      const api = host.api();
      const apply = accepting ? api.acceptPiCopilotPopulationInclusion : api.applyPiCopilotPopulationPreparation;
      if (workflow.next_action_code !== code
        || (accepting && !criterion)
        || !proposal || proposal.available !== true
        || proposal.run_id !== binding.run_id
        || proposal.study_revision !== binding.study_revision
        || typeof apply !== 'function') return false;
      const guardKey = proposal.proposal_sha256;
      if (!guardKey || startedTransitions.has(guardKey)) return false;
      const projectId = host.projectId();
      const stillCurrent = () => host.projectId() === projectId
        && (host.session() || {}).session_id === session.session_id
        && ((host.session() || {}).binding || {}).run_id === binding.run_id;
      startedTransitions.add(guardKey);
      setPending(true);
      try {
        await apply.call(api, session.session_id, {
          ...(accepting ? {criterion_id: criterion.id} : {}),
          project_id: projectId, run_id: binding.run_id,
          expected_revision: binding.study_revision, proposal_sha256: guardKey,
        });
        if (!stillCurrent()) return false;
        await host.refreshSession(true);
        if (!stillCurrent()) return false;
        await host.loadWorkflow();
        if (!stillCurrent()) return false;
        // Saving a population choice grants no extraction, Provider call or analysis.
        host.setBusy(false);
        host.render();
        return true;
      } catch (error) {
        startedTransitions.delete(guardKey);
        if (!stillCurrent()) return false;
        host.setBusy(false);
        host.setError(host.errorText(error));
        host.render();
        return false;
      }
    }

    async function compileAgentPlanConfiguration() {
      if (unavailable()) return false;
      const actionCode = 'agent_plan_configuration_required';
      const guardKey = transitionKey(actionCode);
      if (startedTransitions.has(guardKey)) return false;
      const session = host.session() || {};
      const binding = session.binding || {};
      const expectedRevision = Number(binding.study_revision || 0);
      const runId = String(binding.run_id || '').trim();
      const api = host.api();
      if (
        !expectedRevision
        || !runId
        || typeof api.applyPiCopilotAgentPlanConfiguration !== 'function'
      ) return false;
      startedTransitions.add(guardKey);
      setPending(true);
      if (typeof host.setPlanConfigurationError === 'function') host.setPlanConfigurationError('');
      try {
        const payload = await api.applyPiCopilotAgentPlanConfiguration(
          session.session_id,
          {
            project_id: host.projectId(),
            expected_revision: expectedRevision,
            run_id: runId,
          },
        );
        await host.refreshSession(true);
        await host.loadWorkflow();
        host.setBusy(false);
        host.render();
        // A raw official-Demo study confirms its source again first (its card).
        if (payload && payload.next_action === 'fresh_plan'
          && workflowCode() !== 'demo_planning_source_reconfirm_required') {
          return startFormalPlanGeneration(
            'plan_configuration_superseded', {automatic: true},
          );
        }
        return true;
      } catch (error) {
        startedTransitions.delete(guardKey);
        host.setBusy(false);
        // A refused configuration is a researcher decision, not a banner:
        // keep the code so the confirmation card can explain and offer it.
        if (typeof host.setPlanConfigurationError === 'function') {
          host.setPlanConfigurationError(String(error && error.code || 'agent_plan_configuration_failed'));
        } else {
          host.setError(host.errorText(error));
        }
        host.render();
        return false;
      }
    }

    async function continueSystemOwnedPlanProgression(options = {}) {
      const workflow = host.workflow() || {};
      const actionCode = String(workflow.next_action_code || '');
      if (actionCode === 'starting') {
        followStartingDecision();
        return false;
      }
      if (unavailable()) return false;
      // Opening, restoring, or rebinding a conversation is a read operation.
      // It must never be treated as fresh user authority to start another
      // Provider-backed plan (or a deterministic hop that immediately starts
      // one). Active message/job completion calls omit this passive flag and
      // may continue the already-authorized workflow once.
      if (Boolean(options && options.passive)) return false;
      if (actionCode === 'agent_plan_configuration_required') {
        return compileAgentPlanConfiguration();
      }
      // Automatic continuation is allowed once after the natural request, but
      // never as an automatic retry.  All Provider-backed plan paths share the
      // same failure boundary so reopening a project cannot bounce between
      // several reason-code branches and repeatedly spend on the same question.
      if (
        AUTOMATIC_PROVIDER_RUN_CODES.has(actionCode)
        && latestArchivedAgentRunFailed()
      ) return false;
      if (actionCode === 'provider_ready_to_generate_plan') {
        if (startedTransitions.has(transitionKey(actionCode))) return false;
        // A qualified quick-answer card is the next step; its full-study
        // button or the plan card starts the plan (quick-answers owner).
        const modules = window.EasyICU && window.EasyICU.guidedPi;
        const quick = modules && typeof modules.optional === 'function' ? modules.optional('quickAnswers') : null;
        if (quick && typeof quick.holdsAutomaticPlan === 'function'
          && quick.holdsAutomaticPlan(host.session(), host.workflow())) return false;
        // Mined ideas await a choice; the plan card's button starts the plan.
        if ((host.session() || {}).idea_exploration_open === true) return false;
        return startFormalPlanGeneration(actionCode, {automatic: true});
      }
      if (actionCode === 'plan_execution_upgrade_required') {
        return false;
      }
      if (actionCode === 'scientific_plan_review_policy_stale') {
        if (startedTransitions.has(transitionKey(actionCode))) return false;
        return startFormalPlanGeneration(actionCode, {automatic: true});
      }
      if (actionCode === 'plan_configuration_superseded') {
        if (startedTransitions.has(transitionKey(actionCode))) return false;
        return startFormalPlanGeneration(actionCode, {automatic: true});
      }
      if (!plannerRevisionCanStart()) return false;
      return startFormalPlanGeneration(
        'plan_scientific_changes_required', {automatic: true},
      );
    }

    // Every condition under which the planner-owned revision of a reviewed
    // plan starts. A bare continuation claims the researcher's message only
    // when the revision can start; otherwise (an unconfirmed data source, a
    // failed last run, a revision already started) the message goes to the
    // conversation once, as any other message does.
    function plannerRevisionCanStart() {
      const actionCode = 'plan_scientific_changes_required';
      const workflow = host.workflow() || {};
      const questions = workflow.plan_review_summary
        && Array.isArray(workflow.plan_review_summary.authorization_questions)
        ? workflow.plan_review_summary.authorization_questions
        : [];
      const repairs = workflow.plan_review_summary
        && workflow.plan_review_summary.remediation_buckets
        && Array.isArray(workflow.plan_review_summary.remediation_buckets.agent_plan_revision)
        ? workflow.plan_review_summary.remediation_buckets.agent_plan_revision
        : [];
      return String(workflow.next_action_code || '') === actionCode
        && !unavailable()
        && !latestArchivedAgentRunFailed()
        && !automaticRevisionBlocked()
        && !questions.length
        && repairs.length > 0
        && !startedTransitions.has(transitionKey(actionCode));
    }

    async function continueUserRequestedSystemProgression(text) {
      const message = String(text || '').trim();
      if (!BARE_CONTINUATION.test(message) || !plannerRevisionCanStart()) return false;
      host.appendMessage({
        id: 'user-' + Date.now(), role: 'user', text: message, complete: true,
      });
      if (typeof host.setDraft === 'function') host.setDraft('');
      host.render();
      // The message is claimed and shown once. A start that then fails reports
      // its own error; it must not also reach the conversation as a copy.
      await continueSystemOwnedPlanProgression();
      return true;
    }

    function regenerationAuthority(text, regenerationIntent) {
      const code = workflowCode();
      const planGrants = REPLAY_GRANT_INTENTS.has(String(regenerationIntent || ''))
        && nextActions && typeof nextActions.governedPlanGrants === 'function'
        ? nextActions.governedPlanGrants(text, code)
        : [];
      const grants = Array.from(new Set([
        ...host.turnGrants().filter(action => action === 'configure'),
        ...planGrants,
      ]));
      const intent = planGrants.includes('provider_run')
        && code === 'provider_ready_to_generate_plan'
        ? 'confirm_formal_plan_generation'
        : planGrants.includes('provider_run')
          && code === 'planner_checkpoint_resume_available'
          ? 'confirm_planner_checkpoint_resume'
          : planGrants.includes('provider_run') && FRESH_REPLAY_CODES.has(code)
            ? 'confirm_fresh_plan_generation'
            : '';
      return Object.freeze({ grants: Object.freeze(grants), intent });
    }

    function resubmitHostGenerated(row, text) {
      const id = String((row && row.id) || '');
      const original = String((row && row.text) || '').trim();
      const message = String(text || '').trim();
      const isPlanAction = value => regeneration
        && typeof regeneration.isPlanActionText === 'function'
        && regeneration.isPlanActionText(value);
      if (!id.startsWith('plan-generation-') && !isPlanAction(original)) return false;
      if (!isPlanAction(message)) return false;
      const code = workflowCode();
      const grants = nextActions && typeof nextActions.governedPlanGrants === 'function'
        ? nextActions.governedPlanGrants(message, code)
        : [];
      if (!grants.includes('provider_run')) return false;
      host.truncateMessagesAt(id);
      void startFormalPlanGeneration(
        FAILED_EXECUTION_WORKFLOW_CODES.has(code)
          ? 'failed_pipeline_requires_fresh_plan'
          : code,
      );
      return true;
    }

    // The host records a decision in the request that starts its job; the
    // session it returns carries the decision's record line and the rail
    // state, so the page shows what a reload would.
    function showRecordedDecision() {
      Promise.resolve()
        .then(() => host.refreshSession(true))
        .then(() => host.render())
        .catch(() => null);
    }

    async function submitReview(decision) {
      if (unavailable()) return;
      const approving = decision === 'approved';
      if (approving && runBlocked('operator_plan_approval_required')) return;
      const session = host.session() || {};
      const binding = session.binding || {};
      const runId = String(binding.run_id || '').trim();
      const studyContextId = String(binding.study_context_id || '').trim();
      const api = host.api();
      if (!runId || !studyContextId || typeof api.submitAgentRunReview !== 'function') {
        host.setError(tr(
          'The current plan review coordinates are unavailable. Refresh this project and try again.',
          '当前计划的审核坐标不可用，请刷新该项目后重试。',
        ));
        host.render();
        return;
      }
      const hostDecision = hostAction('execute_plan', 'plan_review');
      setPending(true);
      try {
        const payload = await api.submitAgentRunReview({
          run_id: runId,
          study_context_id: studyContextId,
          decision,
          external_llm_opt_in: true,
          ...(hostDecision && hostDecision.decision.run_id === runId ? { host_action: hostDecision } : {}),
        });
        host.setBusy(false);
        host.watchChildJob(String(payload.job_id || ''), 'easyicu_review_submitted');
        showRecordedDecision();
      } catch (error) {
        host.setBusy(false);
        showRunFailure(error, approving);
      }
    }

    async function retryFailedExecution(reason) {
      if (unavailable()) return;
      if (runBlocked('failed_pipeline_execution_retry_available')) return;
      if (!replay || typeof replay.retryFailedExecution !== 'function') {
        host.setError(tr(
          'The failed run coordinates are unavailable. Refresh this project and try again.',
          '失败运行的恢复坐标不可用，请刷新当前项目后重试。',
        ));
        host.render();
        return;
      }
      const reportOnly = reason === 'report_only';
      const restore = reason === 'restore';
      const validationRepair = reason === 'validation_repair' || reportOnly || restore;
      // A workflow/session refresh can settle while the report request is in
      // flight. Its fallback must retain this action's approved run and route.
      const session = host.session() || {};
      const resumeRunId = retrySourceRunId();
      const hostDecision = hostAction('retry_analysis', 'execution_retry');
      const retryOptions = {
        api: host.api(),
        session: {
          ...session,
          binding: { ...session.binding },
          research_provider: { ...session.research_provider },
        },
        resumeRunId,
        // The decision names the run the projection reads; a retry of any
        // other run submits without it.
        hostAction: hostDecision && hostDecision.decision.source_run_id === resumeRunId
          ? hostDecision : null,
      };
      host.appendMessage({
        id: 'execution-retry-' + Date.now(), role: 'user', complete: true,
        text: restore
          ? tr('Restore the report and its checks using the approved study', '按已批准的研究恢复报告与校验')
          : reportOnly
          ? tr('Repair only the report from sealed results; do not rerun analysis', '只使用封存结果修订报告，不重跑分析')
          : validationRepair
          ? tr('Repair the remaining validation item', '修复剩余校验项')
          : tr('Retry analysis from the failed step', '从失败步骤重试分析'),
      });
      setPending(true);
      try {
        let payload;
        try {
          payload = await replay.retryFailedExecution({
            ...retryOptions, reportOnly: reportOnly || restore,
          });
        } catch (error) {
          // A general Restore action may revalidate the same approved run
          // when old report inputs were not sealed or their aggregate
          // reporting contract needs refresh. Explicit report-only
          // requests never widen scope, and all other failures stay closed.
          const restoreCode = String(error && (error.code || error.message) || '');
          if (!restore || ![
            'WRITER_ONLY_REGISTERED_INPUT_CHANGED',
            'WRITER_ONLY_REPORT_PROJECTION_REFRESH_REQUIRED',
          ].includes(restoreCode)) throw error;
          host.appendMessage({
            id: 'report-recovery-' + Date.now(), role: 'assistant', complete: true,
            text: tr(
              'The saved report checks need restoration. I am revalidating the existing run against its approved plan before continuing the report; the research question and data source stay unchanged.',
              '报告的历史校验记录需要恢复。正在按原批准方案重新核验现有运行，再继续报告；研究问题和数据来源不变。',
            ),
          });
          payload = await replay.retryFailedExecution({
            ...retryOptions, reportOnly: false,
          });
        }
        host.setBusy(false);
        host.watchChildJob(
          String(payload.job_id || ''),
          validationRepair
            ? 'easyicu_full_run_report_resume_submitted'
            : 'easyicu_full_run_resume_submitted',
        );
      } catch (error) {
        host.setBusy(false);
        showRunFailure(error);
      }
    }

    async function confirmWorkflow(confirmation, exposureOption) {
      if (!confirmation || (exposureOption !== undefined && !confirmation.exposureArrangement)) return;
      if (confirmation.compileTrialProposal) {
        await compileTargetTrialProposal();
        return;
      }
      if (confirmation.exposureArrangement) {
        if (confirmation.approveDisabled || unavailable()) return;
        const proposal = confirmation.exposureArrangement;
        const option = exposureOption ?? proposal.defaultOption;
        if (!Object.hasOwn(proposal.options, option)) return;
        await host.sendText(proposal.options[option], confirmation.grants, 'confirm_exposure_arrangement', true, 'host_prompt');
        return;
      }
      if (confirmation.code === 'approve_quick_answer' || confirmation.code === 'expand_into_full_study') {
        await quickAnswerAction(confirmation);
        return;
      }
      if (confirmation.code === 'bound_export_cohort_mismatch'
        || confirmation.code === 'demo_planning_source_reconfirm_required') {
        await useOfficialDemoPlanningSource();
        return;
      }
      if (confirmation.code === 'population_inclusion_requires_extraction') {
        await applyPopulationReviewChoice('preparation');
        return;
      }
      if (confirmation.code === 'population_inclusion_not_applied'
        && ((host.workflow() || {}).plan_review_summary || {}).population_acceptance) {
        await applyPopulationReviewChoice('acceptance');
        return;
      }
      if (confirmation.code === 'agent_plan_revision_nonconvergent') {
        if (confirmation.retryPlanRevision) await startFormalPlanGeneration(confirmation.code);
        return;
      }
      if (confirmation.code === 'operator_plan_approval_required') {
        await submitReview('approved');
        return;
      }
      if (confirmation.code === 'plan_execution_upgrade_required') {
        await startFormalPlanGeneration(confirmation.code);
        return;
      }
      if (confirmation.code === 'failed_pipeline_execution_retry_available') {
        await retryFailedExecution();
        return;
      }
      if (confirmation.code === 'failed_pipeline_execution_retry_futile') {
        // The retry is not offered; the card's only action is the same fresh
        // plan the retry card offers as its alternative.
        await startFormalPlanGeneration('failed_pipeline_requires_fresh_plan');
        return;
      }
      if (confirmation.code === 'agent_plan_configuration_required') {
        // Explicit researcher authority for the deterministic host compile;
        // a passive page open never applies it by itself.
        await compileAgentPlanConfiguration();
        return;
      }
      if (FRESH_PLAN_CODES.has(confirmation.code)) {
        await startFormalPlanGeneration(confirmation.code);
        return;
      }
      if (confirmation.code === 'planner_checkpoint_resume_available') {
        await startFormalPlanGeneration(confirmation.code);
        return;
      }
      if (confirmation.code === 'target_trial_plan_ready') {
        await startFormalPlanGeneration(confirmation.code);
        return;
      }
      if (confirmation.approveTrial) {
        await approveTargetTrial();
        return;
      }
      await host.sendText(confirmation.message, confirmation.grants, undefined, true, 'host_prompt');
    }

    function currentTrialSelection(sessionId, project) {
      const selection = host.selectionRevision ? host.selectionRevision() : null;
      return () => host.projectId() === project && host.session()?.session_id === sessionId
        && (!host.selectionRevision || host.selectionRevision() === selection);
    }

    async function compileTargetTrialProposal() {
      if (unavailable()) return;
      const owner = window.EasyICU.guidedPi.optional('targetTrial');
      const session = host.session() || {};
      const project = host.projectId();
      const isCurrent = currentTrialSelection(session.session_id, project);
      const body = owner?.proposalRequest(host.workflow(), session, project);
      const api = host.api();
      if (!body || typeof api.compilePiCopilotTargetTrialProposal !== 'function') return;
      setPending(true);
      let jobId;
      try {
        const result = await api.compilePiCopilotTargetTrialProposal(session.session_id, body);
        if (!isCurrent()) return;
        jobId = result.job_id;
      } catch (error) {
        if (!isCurrent()) return;
        await Promise.resolve(host.loadWorkflow()).catch(() => null);
        if (!isCurrent()) return;
        host.setError(owner.refusalText(error, tr) || host.errorText(error));
      } finally {
        if (isCurrent()) setPending(false);
      }
      if (jobId && isCurrent()) host.watchChildJob(jobId, 'easyicu_target_trial_compile_submitted');
    }

    // The researcher's click on an approvable target trial card, every line
    // ticked: the host records it against the record the card shows
    // (webserver/target_trial_card.py) and writes the conversation's row.
    async function approveTargetTrial() {
      if (unavailable()) return;
      const owner = window.EasyICU.guidedPi.optional('targetTrial');
      const session = host.session() || {};
      const project = host.projectId();
      const isCurrent = currentTrialSelection(session.session_id, project);
      const body = owner?.approvalRequest(host.workflow(), session, project);
      const switchedMethod = host.workflow()?.target_trial_card?.method_switch;
      const api = host.api();
      if (!body || typeof api.approvePiCopilotTargetTrial !== 'function') return;
      let approved = false;
      setPending(true);
      try {
        await api.approvePiCopilotTargetTrial(session.session_id, body);
        if (!isCurrent()) return;
        await host.refreshSession(true);
        if (!isCurrent()) return;
        await host.loadWorkflow();
        approved = true;
      } catch (error) {
        if (!isCurrent()) return;
        await Promise.resolve(host.loadWorkflow()).catch(() => null);
        if (!isCurrent()) return;
        host.setError(owner.refusalText(error, tr) || host.errorText(error));
      } finally {
        if (isCurrent()) setPending(false);
      }
      if (approved && switchedMethod && isCurrent() && workflowCode() === 'target_trial_plan_ready') {
        await startFormalPlanGeneration('target_trial_plan_ready');
      }
    }

    async function rejectWorkflow(confirmation) {
      if (!confirmation || !confirmation.rejectMessage) return;
      if (confirmation.code === 'operator_plan_approval_required') {
        await submitReview('rejected');
        return;
      }
      await host.sendText(confirmation.rejectMessage, confirmation.grants, undefined, true, 'host_prompt');
    }

    async function saveDeliverables(selection) {
      const session = host.session() || {};
      const binding = session.binding || {};
      const project = host.projectId();
      const review = (host.workflow() || {}).plan_review_summary || {};
      if (!review.deliverables || !review.run_id || !binding.study_context_id || !binding.study_revision) return;
      const stillCurrent = () => host.projectId() === project && host.session()?.session_id === session.session_id;
      setPending(true);
      try {
        await host.api().saveStudyContext({
          id: binding.study_context_id, expected_revision: binding.study_revision, active: false,
          deliverables_source_run_id: review.run_id,
          plan_deliverables: { ...selection, confirmed: true, source: 'user_edit' },
        });
        if (!stillCurrent()) return;
        await host.refreshSession(true);
        await host.loadWorkflow();
        if (!stillCurrent()) return;
        host.setBusy(false);
        if (workflowCode() === 'plan_configuration_superseded') {
          await startFormalPlanGeneration('plan_configuration_superseded');
        } else {
          host.render();
        }
      } catch (error) {
        if (!stillCurrent()) return;
        host.setBusy(false);
        showRunFailure(error, false);
      }
    }

    // The bound outcome route records the choice before candidate planning.
    async function confirmPrimaryOutcome(selection) {
      const session = host.session() || {};
      const expectedRevision = Number((session.binding || {}).study_revision || 0);
      const api = host.api();
      if (!expectedRevision || typeof api.confirmPiCopilotPrimaryOutcome !== 'function') return;
      const project = host.projectId();
      const selectionRevision = host.selectionRevision?.();
      const stillCurrent = () => host.projectId() === project && host.session()?.session_id === session.session_id
        && host.selectionRevision?.() === selectionRevision;
      setPending(true);
      try {
        await api.confirmPiCopilotPrimaryOutcome(session.session_id, {
          project_id: project, expected_revision: expectedRevision, option_id: selection.option_id,
        });
        if (!stillCurrent()) return;
        if (typeof host.setDraft === 'function') host.setDraft('');
        await host.refreshSession(true);
        await host.loadWorkflow();
        if (!stillCurrent()) return;
        host.setBusy(false);
        if (workflowCode() === 'provider_ready_to_generate_plan' && await continueSystemOwnedPlanProgression()) return;
        host.render();
      } catch (error) {
        if (!stillCurrent()) return;
        await Promise.resolve().then(() => host.refreshSession(true)).then(() => host.loadWorkflow()).catch(() => null);
        if (!stillCurrent()) return;
        host.setBusy(false);
        host.setError(host.errorText(error));
        host.render();
      }
    }

    async function confirmDecision(selection) {
      if (!selection || unavailable()) return;
      if (selection.decision_code === 'study_primary_outcome_scope_required') return confirmPrimaryOutcome(selection);
      if (selection.deliverables) return saveDeliverables(selection.deliverables);
      if (selection.decision_code === 'ROSTER_ARRANGEMENT_CHOICE' && selection.option_id === 'analyse_both') {
        const review = (host.workflow() || {}).plan_review_summary || {};
        const card = (review.authorization_questions || [])
          .find(item => item.code === selection.decision_code)?.decision_context;
        const option = card?.options?.find(item => item.option_id === selection.option_id && item.kind === 'decision');
        if (card?.role === 'exposure' && card.card_sha256 === selection.card_sha256 && option) {
          return host.sendText(tr(option.label_en, option.label_zh), [], 'confirm_exposure_arrangement', true, 'host_prompt');
        }
      }
      const session = host.session() || {};
      const binding = session.binding || {};
      const expectedRevision = Number(selection.study_revision ?? binding.study_revision ?? 0);
      const runId = String(binding.run_id || '').trim();
      const api = host.api();
      if (!expectedRevision || !runId || typeof api.confirmPiCopilotPlanDecision !== 'function') return;
      setPending(true);
      try {
        const payload = await api.confirmPiCopilotPlanDecision(session.session_id, {
          project_id: host.projectId(),
          decision_code: selection.decision_code,
          option_id: selection.option_id,
          expected_revision: expectedRevision,
          run_id: runId,
          // A host-proposed card is bound to its digest; a changed card is refused.
          ...(selection.card_sha256 ? { card_sha256: selection.card_sha256 } : {}),
          ...(selection.confirm_recommended_default ? { confirm_recommended_default: true } : {}),
        });
        // An edited fallback question may still be present in the composer
        // when the researcher answers through the structured decision card.
        // The card response is already the authoritative answer, so retaining
        // that draft suggests the same decision still needs to be sent.
        if (typeof host.setDraft === 'function') host.setDraft('');
        await host.refreshSession(true);
        await host.loadWorkflow();
        host.setBusy(false);
        host.render();
        if (payload && payload.next_action === 'replan') {
          await startFormalPlanGeneration(
            'plan_configuration_superseded', {automatic: true},
          );
        } else if (payload && payload.next_action === 'revise_study') {
          // The researcher edits and sends the revision; nothing is sent here.
          const draft = payload.revision_draft && typeof payload.revision_draft === 'object' ? payload.revision_draft : {};
          const text = String(tr(draft.en || '', draft.zh || '') || '');
          if (text && typeof host.setDraft === 'function') host.setDraft(text);
          host.render();
          const composer = document.querySelector('[data-gpi-input]');
          if (composer && typeof composer.focus === 'function') composer.focus();
        } else if (payload && payload.next_action === 'reextract') {
          host.setError(tr(
            'This option needs a new timestamped extraction. EasyICU has saved the choice and kept analysis paused.',
            '该方案需要重新提取带时间戳的数据；EasyICU 已保存选择并保持分析暂停。',
          ));
          host.render();
        }
      } catch (error) {
        if (error?.code === 'plan_decision_source_superseded') {
          await Promise.resolve().then(() => host.refreshSession(true))
            .then(() => host.loadWorkflow()).catch(() => null);
        }
        host.setBusy(false);
        host.setError(host.errorText(error));
        host.render();
      }
    }

    function governedNextChoiceGrants(element, message) {
      const projected = String((element && element.dataset && element.dataset.gpiNextGrants) || '')
        .split(',').map(value => value.trim()).filter(Boolean);
      const projectedAllowlist = new Set(['extract', 'configure']);
      if (projected.length && projected.every(value => projectedAllowlist.has(value))) return projected;
      const planGrants = nextActions && typeof nextActions.governedPlanGrants === 'function'
        ? nextActions.governedPlanGrants(message, workflowCode())
        : [];
      return planGrants.length ? planGrants : null;
    }

    // Called by the same explicit card-click surface as plan approval. Never
    // reached by chat continuation or automatic plan progression.
    async function quickAnswerAction(choice) {
      if (unavailable()) return;
      const session = host.session();
      const projectId = host.projectId();
      const attachment = (session.quick_answers || []).find(row => row.quick_answer_id === choice.quick_answer_id);
      if (!attachment) return;
      const approving = choice.code === 'approve_quick_answer';
      if (!approving && choice.code !== 'expand_into_full_study') return;
      const card = attachment.proposal && attachment.proposal.card;
      if (approving && (!card || choice.card_sha256 !== card.sha256)) return;
      host.setBusy(true);
      try {
        if (approving) {
          await host.api().approvePiQuickAnswer(session.session_id, choice.quick_answer_id, {
            project_id: projectId, card_sha256: choice.card_sha256,
            accept_substitutions: choice.accept_substitutions === true,
          });
        } else {
          await host.api().expandPiQuickAnswer(session.session_id, choice.quick_answer_id, { project_id: projectId });
        }
        if (host.session()?.session_id !== session.session_id || host.projectId() !== projectId) return;
        await host.refreshSession();
        await host.loadWorkflow();
      } catch (error) {
        if (host.session()?.session_id === session.session_id) host.setError(host.errorText(error));
      } finally {
        host.setBusy(false);
        host.render();
      }
    }

    return Object.freeze({
      quickAnswerAction,
      confirmDecision,
      confirmWorkflow,
      continueSystemOwnedPlanProgression,
      continueUserRequestedSystemProgression,
      governedNextChoiceGrants,
      regenerationAuthority,
      rejectWorkflow,
      resubmitHostGenerated,
      retryFailedExecution,
      startFormalPlanGeneration,
      submitReview,
    });
  }

  window.EasyICU.guidedPi.declare('planActions', { create, canRetryStoppedPlan, deliverablesField, deliverableSelection });
})();
