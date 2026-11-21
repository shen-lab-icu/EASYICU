/* Guided Copilot transcript projection owner.

   Owner: turning one persisted Pi session into the renderable message
   timeline -- user turns, assistant turns, their activity rows, and the
   lifecycle replay merged onto them. Split out of screens-guided-pi.js, which
   was several hundred lines past its size ratchet and mixed this projection
   with session lifecycle, event wiring and rendering.

   Pure by contract: it reads a session and returns a new array. It never
   touches host state, never sends, and never renders. */
(function () {
  'use strict';

  const CHILD_JOB_SUBMISSION_CODES = new Set([
    'easyicu_extraction_submitted',
    'easyicu_run_submitted',
    'easyicu_full_run_submitted',
    'easyicu_report_repair_submitted',
    'easyicu_review_submitted',
    'easyicu_target_trial_compile_submitted',
  ]);
  const IDEA_EXPLORATION_TOOLS = new Set([
    'easyicu_mine_ideas',
    'easyicu_search_literature',
  ]);
  const PLAN_HOST_ACTION_CODES = new Set([
    'auto_generate_plan',
    'auto_revise_plan',
    'generate_plan',
  ]);
  // A host-issued fresh-plan key names the failed wrapper it follows. Use the
  // explicit link, never chronology alone, to label an earlier live trace.
  function markSupersededPlanAttempts(rows, session) {
    const turns = session && session.conversation_replay && session.conversation_replay.turns;
    if (!Array.isArray(rows) || !Array.isArray(turns) || !Array.isArray(session.archived_child_jobs)) return;
    const jobs = session.archived_child_jobs;
    const keyPattern = /^plan:([0-9a-f]{16}):(run_[A-Za-z0-9][A-Za-z0-9_-]{0,79}|-):([a-z0-9_]+)$/;
    const validHost = turn => turn && turn.kind === 'host_action'
      && /^host_[0-9a-f]{24}$/.test(String(turn.job_id || ''))
      && PLAN_HOST_ACTION_CODES.has(String(turn.action_code || ''));
    const byJob = new Map();
    turns.filter(validHost).forEach(turn => {
      const id = String(turn.child_job_id || '');
      if (!id) return;
      const entries = byJob.get(id) || [];
      entries.push(turn);
      byJob.set(id, entries);
    });
    turns.filter(validHost).forEach(next => {
      if (next.action_code !== 'generate_plan') return;
      const key = keyPattern.exec(String(next.action_key || ''));
      if (!key || key[3] !== 'failed_pipeline_requires_fresh_plan' || key[2] === '-') return;
      const oldId = key[2].slice(4);
      const nextId = String(next.child_job_id || '');
      if (!nextId || oldId === nextId || (byJob.get(nextId) || []).length !== 1) return;
      const prior = byJob.get(oldId) || [];
      if (prior.length !== 1 || prior[0].status !== 'failed') return;
      const oldKey = keyPattern.exec(String(prior[0].action_key || ''));
      if (!oldKey || oldKey[1] !== key[1]) return;
      const oldEnd = Date.parse(prior[0].ended_at || '');
      const nextStart = Date.parse(next.started_at || '');
      if (!Number.isFinite(oldEnd) || !Number.isFinite(nextStart) || oldEnd > nextStart) return;
      const priorJobs = jobs.filter(job => job && String(job.job_id || '') === oldId);
      if (priorJobs.length !== 1 || priorJobs[0].kind !== 'agent-run' || priorJobs[0].status !== 'failed') return;
      const nextJobs = jobs.filter(job => job && String(job.job_id || '') === nextId);
      if (nextJobs.length !== 1 || nextJobs[0].kind !== 'agent-run'
          || !['running', 'done', 'failed', 'cancelled'].includes(String(nextJobs[0].status || ''))) return;
      rows.forEach(row => {
        if (row && row.role === 'activity' && String(row.childJobId || '') === oldId
            && ['error', 'failed'].includes(row.status)) {
          row.supersededAttempt = true;
          row.supersededByPlanAttempt = true;
        }
      });
    });
  }
  // Host receipts prove that EasyICU ran a plan task; they are not authored
  // conversation turns. A manual click is already shown immediately by the
  // UI, while replay must never manufacture an editable user quotation.
  const PASSIVE_HOST_ACTION_CODES = new Set([
    'review_prepared_data', 'review_results', 'review_result_tables',
    'review_figures', 'review_manuscript', 'review_scientific_review',
  ]);
  const PLAN_ARTIFACTS = [
    ['agent_plan.json', 'Open full plan', '打开完整计划'],
    ['scientific_plan_review.json', 'Open scientific plan review', '打开计划科学审阅'],
    ['scientific_readiness.json', 'Open scientific readiness review', '打开科学就绪审阅'],
    ['literature_evidence.json', 'Open literature evidence', '打开文献依据'],
  ];
  const HOST_ACTION_ARTIFACTS = {
    auto_generate_plan: PLAN_ARTIFACTS,
    auto_revise_plan: PLAN_ARTIFACTS,
    generate_plan: PLAN_ARTIFACTS,
    prepare_analysis_data: [
      ['cohort_summary.json', 'Open cohort summary', '打开队列摘要'],
      ['source_run_manifest.json', 'Open source manifest', '打开数据来源清单'],
      ['run_context.json', 'Open run context', '打开运行上下文'],
      ['agent_plan.json', 'Open executable plan', '打开可执行计划'],
    ],
    execute_plan: [
      ['result_tables.json', 'Open result tables', '打开结果表'],
      ['figure_gallery.json', 'Open figure gallery', '打开图表'],
      ['manuscript_provenance.json', 'Open evidence-bound article', '打开证据绑定文章'],
      ['evidence_ledger.json', 'Open evidence ledger', '打开证据台账'],
      ['scientific_readiness.json', 'Open scientific review', '打开科学审阅'],
    ],
    retry_analysis: [
      ['result_tables.json', 'Open refreshed result tables', '打开更新后的结果表'],
      ['figure_gallery.json', 'Open refreshed figures', '打开更新后的图表'],
      ['evidence_ledger.json', 'Open evidence ledger', '打开证据台账'],
      ['scientific_readiness.json', 'Open scientific review', '打开科学审阅'],
    ],
    review_prepared_data: [
      ['cohort_summary.json', 'Open cohort summary', '打开队列摘要'],
      ['source_run_manifest.json', 'Open source manifest', '打开数据来源清单'],
      ['run_context.json', 'Open run context', '打开运行上下文'],
    ],
    review_results: [
      ['result_tables.json', 'Open result tables', '打开结果表'],
      ['figure_gallery.json', 'Open figure gallery', '打开图表'],
      ['manuscript_provenance.json', 'Open evidence-bound article', '打开证据绑定文章'],
      ['evidence_ledger.json', 'Open evidence ledger', '打开证据台账'],
    ],
    review_result_tables: [
      ['result_tables.json', 'Open result tables', '打开结果表'],
      ['evidence_ledger.json', 'Open evidence ledger', '打开证据台账'],
    ],
    review_figures: [
      ['figure_gallery.json', 'Open figure gallery', '打开图表'],
      ['result_tables.json', 'Open source result tables', '打开图表来源结果表'],
    ],
    review_manuscript: [
      ['manuscript_provenance.json', 'Open evidence-bound article', '打开证据绑定文章'],
      ['evidence_ledger.json', 'Open evidence ledger', '打开证据台账'],
      ['scientific_readiness.json', 'Open scientific review', '打开科学审阅'],
    ],
    review_scientific_review: [
      ['scientific_readiness.json', 'Open scientific review', '打开科学审阅'],
      ['evidence_ledger.json', 'Open evidence ledger', '打开证据台账'],
    ],
  };

  function latestTurnCompletedIdeaExploration(timeline) {
    const rows = Array.isArray(timeline) ? timeline : [];
    let latestUserIndex = -1;
    rows.forEach((row, index) => {
      if (row && row.role === 'user') latestUserIndex = index;
    });
    if (latestUserIndex < 0) return false;
    return rows.slice(latestUserIndex + 1).some(row => (
      row && row.role === 'activity' && Array.isArray(row.steps)
      && row.steps.some(step => (
        step && step.kind === 'tool' && step.status === 'complete'
        && IDEA_EXPLORATION_TOOLS.has(String(step.toolName || ''))
      ))
    ));
  }

  function markReplyContinuations(messages, turns, timeMs) {
    (Array.isArray(turns) ? turns : []).filter(turn => turn
      && ['reply_continuation', 'workspace_retry'].includes(turn.kind)).forEach(turn => {
      const entryId = String(turn.assistant_entry_id || '');
      const events = Array.isArray(turn.events) ? turn.events : [];
      const start = timeMs((events[0] && events[0].at) || turn.started_at);
      const end = timeMs((events[events.length - 1] && events[events.length - 1].at) || turn.ended_at);
      const candidates = (Array.isArray(messages) ? messages : []).filter(message => message.role === 'assistant'
        && (entryId ? String(message.entryId || '') === entryId
          : Number(message.timelineAt) >= start - 1000 && Number(message.timelineAt) <= end + 1000));
      // Older completed continuation receipts did not carry the assistant's
      // entry id. Its final assistant is still bound by the job event window;
      // never depend on reply text, which the public replay deliberately omits.
      const target = candidates.sort((left, right) => Number(left.timelineAt) - Number(right.timelineAt)).at(-1);
      if (target) target.replyContinuation = true;
    });
  }

  function create(host) {
    const tr = typeof host.tr === 'function' ? host.tr : (en => en);
    const ACTIVITY = host.activity;
    const upsertActivityStep = host.upsertActivityStep;
    const timeMs = host.timeMs;
    const resourceKey = host.resourceKey;
    const modelErrorText = host.modelErrorText;
    const activityHasCompletedAction = host.activityHasCompletedAction || (() => false);
    const activityHasSideEffectAttempt = host.activityHasSideEffectAttempt || (() => false);
    const workflowActionCode = host.workflowActionCode;
    const runFailureText = typeof host.runFailureText === 'function' ? host.runFailureText : (() => '');

    /* A job the model submitted from a conversation turn -- a report rewrite,
       a replan -- settles after that turn ended. Its handoff reply is hidden
       and no host action records it, so without this message a reloaded
       conversation shows the researcher's request with no answer at all. */
    function submittedJobOutcome(job) {
      if (!job || !['agent-run', 'extract'].includes(String(job.kind || ''))) return null;
      const status = String(job.status || '');
      if (!['done', 'failed', 'cancelled', 'interrupted'].includes(status)) return null;
      const refs = Array.isArray(job.artifact_refs) ? job.artifact_refs : [];
      const reason = String(runFailureText(job.error_code || job.gate_reason_code || '') || '').replace(/[。.]\s*$/, '');
      if (job.kind === 'extract') {
        return {
          text: status === 'done'
            ? tr('Data extraction completed. Review the prepared data and complete analysis plan before approving analysis.', '数据提取已完成。请核对准备的数据和完整分析计划，再批准分析。')
            : status === 'cancelled'
              ? tr('Data extraction was cancelled.', '数据提取已取消。')
              : tr(`Data extraction did not complete${reason ? `: ${reason}` : ''}.`, `数据提取没有完成${reason ? `：${reason}` : ''}。`),
          resources: [],
        };
      }
      if (job.report_only === true) {
        if (status === 'done' && job.report_revision_ready === true) {
          const pdf = refs.find(ref => ref && ref.artifact === 'manuscript_revision.pdf');
          return {
            text: tr('The report was rewritten from the sealed analysis results and a new PDF was generated; no analysis was re-run.',
              '报告已基于封存的分析结果重写，并生成了新的 PDF；没有重跑分析。'),
            resources: pdf ? [{ ...pdf, conversation_label: tr('Current report PDF', '当前报告 PDF') }] : [],
          };
        }
        if (status === 'cancelled') return { text: tr('The report rewrite was cancelled; the existing report is unchanged.', '报告重写已取消，原报告保持不变。'), resources: [] };
        return {
          text: status === 'done'
            ? tr('The report rewrite ended without a new verified revision; the existing report is unchanged.', '报告重写已结束，但没有生成通过校验的新版本；原报告保持不变。')
            : /保留|kept/.test(reason)
              ? tr(`The report rewrite did not complete: ${reason}.`, `报告重写没有完成：${reason}。`)
              : tr(`The report rewrite did not complete${reason ? `: ${reason}` : ''}. The existing report is unchanged.`,
                `报告重写没有完成${reason ? `：${reason}` : ''}。原报告保持不变。`),
          resources: [],
        };
      }
      if (status === 'cancelled') return { text: tr('The research task was cancelled.', '科研任务已取消。'), resources: [] };
      if (status !== 'done') {
        return { text: tr(`The research task did not complete${reason ? `: ${reason}` : ''}.`, `科研任务没有完成${reason ? `：${reason}` : ''}。`), resources: [] };
      }
      if (job.human_review_pending === true) {
        return { text: tr('The research plan is ready for your review below; analysis has not started.', '研究计划已生成，请在下方审阅；分析尚未开始。'), resources: [] };
      }
      const limitations = (Array.isArray(job.limitations) ? job.limitations : [])
        .map(item => String(item && item.message || '')).filter(Boolean).join(' ');
      if (job.analysis_results_available === true && limitations) {
        return { text: tr('The validated analysis results are available. ', '已验证的分析结果可以查看。') + limitations, resources: [] };
      }
      return job.analysis_results_available === true
        ? { text: tr('The research task finished; its results are summarised below.', '科研任务已完成，结果汇总见下方。'), resources: [] }
        : { text: tr(`The research task ended${reason ? `: ${reason}` : ''}.`, `科研任务已结束${reason ? `：${reason}` : ''}。`), resources: [] };
    }

    function hostActionFailed(actionCode, job, status) {
      const normalizedStatus = String(status || '');
      if (['failed', 'cancelled', 'interrupted'].includes(normalizedStatus)) return true;
      if (normalizedStatus !== 'done') return false;
      if (actionCode === 'prepare_analysis_data') {
        return Boolean(job && job.gate_status === 'blocked' && !job.human_review_pending);
      }
      if (!PLAN_HOST_ACTION_CODES.has(String(actionCode || ''))) return false;
      if (job && job.plan_decision_pending === true) return false;
      const refs = Array.isArray(job && job.artifact_refs) ? job.artifact_refs : [];
      return !refs.some(ref => ref && String(ref.artifact || '') === 'agent_plan.json');
    }

    function preparedDataAvailable(job, status) {
      // A diagnostic manifest and job completion do not prove extraction.
      // This enum comes from the host's typed-context/Parquet-footer check.
      return Boolean(job && job.research_input_state === 'prepared' && status === 'done'
        && !hostActionFailed('prepare_analysis_data', job, status));
    }

    // A target trial line from its copy owner (screens-guided-pi-target-trial-copy.js).
    function trialLine(code, fallback) {
      const copy = window.EasyICU.guidedPi.optional('targetTrialCopy');
      return (copy && copy.line(code, tr)) || fallback;
    }

    function hostActionCopy(actionCode, job, status, turn) {
      const normalizedStatus = String(status || '');
      const interrupted = normalizedStatus === 'interrupted';
      const failed = hostActionFailed(actionCode, job, normalizedStatus);
      const copies = {
        auto_generate_plan: {
          user: '',
          running: tr('EasyICU is automatically generating the research plan', 'EasyICU 正在自动生成研究计划'),
          done: tr('EasyICU automatically generated the plan. Open the complete plan, scientific review, and literature evidence below; analysis has not started.', 'EasyICU 已自动生成计划。可在下方打开完整计划、科学审阅和文献依据；分析尚未开始。'),
          failed: tr('EasyICU could not complete the automatic research plan. Open the execution details before retrying.', 'EasyICU 未能完成自动研究计划，请查看执行明细后重试。'),
        },
        auto_revise_plan: {
          user: '',
          running: tr('EasyICU is automatically revising the research plan', 'EasyICU 正在自动修订研究计划'),
          done: tr('EasyICU automatically revised the plan after its scientific checks. Open the current plan and review evidence below; analysis has not started.', 'EasyICU 已根据科学检查自动修订计划。可在下方打开当前计划和审阅依据；分析尚未开始。'),
          failed: tr('EasyICU could not complete the automatic plan revision. Open the execution details before retrying.', 'EasyICU 未能完成自动计划修订，请查看执行明细后重试。'),
        },
        generate_plan: {
          user: tr('Generate the candidate research plan', '生成候选研究计划'),
          running: tr('Generating the research plan', '正在生成研究计划'),
          done: tr('The plan is ready. Open the complete plan, scientific review, and literature evidence below; analysis has not started.', '计划已生成。可在下方打开完整计划、科学审阅和文献依据；分析尚未开始。'),
          failed: tr('The research plan was not completed. Open the execution details before retrying.', '研究计划未生成完成，请查看执行明细后重试。'),
        },
        prepare_analysis_data: {
          // A persisted host job proves preparation, not who approved it.
          // Older automatic upgrades used this same action code. Preserve
          // actual transcript messages but never synthesize user consent.
          user: '',
          running: tr('Preparing the analysis data and executable plan', '正在准备分析数据和可执行计划'),
          done: tr('The analysis dataset and executable plan are ready. Review distributions and missingness in the EasyICU Data Workbench first, then verify the cohort summary and source manifest below. Analysis has not started.', '分析数据与可执行计划已准备完成。请先在 EasyICU 数据工作台审阅分布与缺失情况，再核对下方队列摘要和数据来源清单；分析尚未开始。'),
          failed: tr('The analysis data or executable plan could not be prepared. Review the failed step before retrying.', '分析数据或可执行计划未准备完成，请查看失败步骤后重试。'),
        },
        execute_plan: {
          user: tr('Approve the plan and start analysis', '批准计划并开始分析'),
          running: tr('Running the approved research plan', '正在执行已批准的研究计划'),
          done: tr('Analysis and numeric validation are complete. Open the result tables, figures, evidence-bound article, evidence ledger, and scientific review below. These are analysis artifacts, not publication approval.', '分析与数值校验已完成。可在下方逐项打开结果表、图表、证据绑定文章、证据台账和科学审阅；这些是分析产物，不代表论文或发表获批。'),
          failed: tr('The approved analysis did not complete. Review the failed step before retrying.', '已批准的分析未完成，请查看失败步骤后重试。'),
        },
        retry_analysis: {
          user: tr('Retry the incomplete analysis', '重试未完成的分析'),
          running: tr('Retrying the approved research run', '正在重试已批准的科研任务'),
          done: tr('The retry re-ran the unfinished approved steps and re-validated the results. The refreshed results are below.', '重试已补跑未完成的获批步骤并重新校验，更新后的结果见下方。'),
          failed: tr('The retry did not complete. Review the execution details before trying again.', '重试仍未完成，请查看执行明细后再试。'),
        },
        review_prepared_data: {
          user: tr('Open EasyICU data review and visualization', '打开 EasyICU 数据审阅与可视化'),
          running: tr('Preparing the data review', '正在准备数据审阅'),
          done: tr('The native EasyICU Data Workbench is open. It shows the prepared cohort, selected-feature distributions, coverage, and missingness; the bound receipts below prove the data source and run context, not a causal claim.', 'EasyICU 原生数据工作台已打开，可查看准备队列、已选特征分布、覆盖率与缺失情况；下方绑定回执证明数据来源与运行上下文，不证明因果关系。'),
          failed: tr('The source-data review could not be opened.', '源数据审阅未能打开。'),
        },
        review_results: {
          user: tr('Review the analysis results and figures', '审阅分析结果和图表'),
          running: tr('Preparing the result review', '正在准备结果审阅'),
          done: tr('The governed result view is open. Reopen the result tables, figures, article, and evidence ledger from the verified links below.', '受治理的结果视图已打开。可从下方已绑定链接重新打开结果表、图表、文章和证据台账。'),
          failed: tr('The result review could not be opened.', '结果审阅未能打开。'),
        },
        review_result_tables: {
          user: tr('View the analysis result tables', '查看分析结果表'),
          running: tr('Preparing the result tables', '正在准备分析结果表'),
          done: tr('The result tables are open in reader order: core estimates first, supporting audits second. Display rounding improves readability; JSON retains the exact values and lineage.', '结果表已按阅读顺序打开：先看核心估计，再看支持性审计。可读视图只调整显示精度，JSON 仍保留原始数值与溯源。'),
          failed: tr('The analysis result tables could not be opened.', '分析结果表未能打开。'),
        },
        review_figures: {
          user: tr('Review the analysis figures', '审阅分析图表'),
          running: tr('Preparing the figure review', '正在准备图表审阅'),
          done: tr('The figures regenerated from this run’s registered result tables are open. The primary publication figure is shown at full width; supporting figures remain available below it.', '由本轮登记结果表重新生成的图件已打开。主要投稿图按整栏优先展示，辅助图保留在其下方。'),
          failed: tr('The analysis figures could not be opened.', '分析图表未能打开。'),
        },
        review_manuscript: {
          user: tr('Preview the evidence-bound article', '预览证据绑定文章'),
          running: tr('Preparing the article preview', '正在准备文章预览'),
          done: tr('The evidence-bound article generated after this run’s tables and figures is open. Use the bound scientific review to check which statements remain analysis-only.', '在本轮结果表和图件之后重新生成的证据绑定文章已打开；请结合绑定的科学审阅核对哪些表述仍只属于分析级结论。'),
          failed: tr('The evidence-bound article could not be opened.', '证据绑定文章未能打开。'),
        },
        // Written by the host when the researcher approves the trial card;
        // the click itself is the conversation's record, so no user line.
        target_trial_approved: {
          user: '',
          running: '',
          done: trialLine('target_trial_approved', tr('The target trial is approved.', '已批准目标试验。')),
          failed: '',
        },
        review_scientific_review: {
          user: tr('View the scientific review', '查看科学审阅'),
          running: tr('Preparing the scientific review', '正在准备科学审阅'),
          done: tr('The scientific readiness review is open. Use the links below to inspect each claim limit and its evidence ledger.', '科学就绪审阅已打开。可用下方链接核对每项结论边界及其证据台账。'),
          failed: tr('The scientific review could not be opened.', '科学审阅未能打开。'),
        },
      };
      const copy = copies[String(actionCode || '')] || null;
      if (!copy) return null;
      const resultsVerified = Boolean(job && job.analysis_results_available
        && job.analysis_validated && job.numeric_verified);
      const progress = window.EasyICU.guidedPi.jobProgress(job);
      const completedSteps = progress.map(row => {
        const match = /Step\s+(\d+)\/(\d+)\s+complete/i.exec(String(row && row.label || ''));
        return match ? [Number(match[1]), Number(match[2])] : null;
      }).filter(Boolean).sort((left, right) => right[0] - left[0])[0];
      const actionArtifact = String(turn && turn.action_key || '').split(':').slice(1).join(':');
      let doneCopy = copy.done;
      if (PLAN_HOST_ACTION_CODES.has(String(actionCode || '')) && job && job.plan_decision_pending === true) {
        doneCopy = tr('Planning paused on one design choice for you; once you choose, the plan is generated again with it.',
          '规划停在一项需要你决定的设计选择上；你选择后，会按你的选择重新生成计划。');
      }
      const figureLimitations = (Array.isArray(job && job.limitations) ? job.limitations : [])
        .map(item => String(item && item.message || '')).filter(Boolean).join(' ');
      if (['execute_plan', 'retry_analysis'].includes(actionCode) && job && job.analysis_results_available && figureLimitations) {
        doneCopy = tr('The validated analysis results are available. ', '已验证的分析结果可以查看。') + figureLimitations;
      } else if (actionCode === 'execute_plan' && resultsVerified) {
        const stepText = completedSteps
          ? tr(`${completedSteps[0]}/${completedSteps[1]} approved steps`, `${completedSteps[0]}/${completedSteps[1]} 个批准步骤`)
          : tr('the approved steps', '批准的分析步骤');
        doneCopy = tr(
          `EasyICU completed ${stepText}, numeric validation, figure regeneration, and evidence-bound article generation in this run. Review each output below; publication approval remains separate.`,
          `EasyICU 已在本轮完成 ${stepText}、数值校验、图件重绘和证据绑定文章生成。请在下方逐项审阅；投稿授权仍需另行完成。`,
        );
      } else if (actionCode === 'retry_analysis' && normalizedStatus === 'done') {
        // Say what the retry actually did: which steps it reused and how far
        // the approved plan got, from the job's own progress receipts.
        const reused = progress.filter(row => /^Skipped completed step/i.test(String(row && row.label || ''))).length;
        const reach = completedSteps
          ? tr(` The approved plan reached step ${completedSteps[0]}/${completedSteps[1]}.`, `获批计划已执行到第 ${completedSteps[0]}/${completedSteps[1]} 步。`) : '';
        if (reused) {
          doneCopy = tr(
            `The retry reused ${reused} completed steps, re-ran the unfinished ones and re-validated the results.${reach} The refreshed results are below.`,
            `这次重试复用了 ${reused} 个已完成的步骤，补跑了其余步骤并重新校验。${reach}更新后的结果见下方。`,
          );
        } else if (reach) {
          doneCopy = tr(`The retry re-ran the unfinished approved steps and re-validated the results.${reach} The refreshed results are below.`,
            `重试已补跑未完成的获批步骤并重新校验。${reach}更新后的结果见下方。`);
        }
      } else if (actionCode === 'review_results' && actionArtifact === 'full_analysis_report.json') {
        doneCopy = tr('The complete analysis report is open. It connects the approved plan, executed steps, results, figures, and evidence boundaries.', '完整分析报告已打开，按批准计划、执行步骤、结果、图件和证据边界组织本轮分析。');
      } else if (actionCode === 'review_results' && actionArtifact === 'technical_report.json') {
        doneCopy = tr('The technical analysis report is open. It contains method and validation detail for audit, rather than the reader-facing article narrative.', '技术分析报告已打开，包含供审计的方法与校验细节，不与面向读者的文章叙事混在一起。');
      } else if (actionCode === 'review_manuscript' && actionArtifact === 'manuscript_scaffold.pdf') {
        doneCopy = tr('The LaTeX manuscript draft PDF generated by this run is open. Its claims remain bounded by the same evidence and scientific review.', '本轮生成的 LaTeX 论文草稿 PDF 已打开；其中论断仍受同一证据与科学审阅约束。');
      }
      if (actionCode === 'prepare_analysis_data') {
        const refs = Array.isArray(job && job.artifact_refs) ? job.artifact_refs : [];
        const hasPlan = refs.some(ref => ref && ref.artifact === 'agent_plan.json');
        if (!preparedDataAvailable(job, normalizedStatus) || !hasPlan) {
          doneCopy = tr('The preparation task ended, but the available receipts do not confirm both a prepared dataset and an executable plan. Review the run status and evidence before continuing.', '数据准备任务已结束，但现有回执不足以确认分析数据和可执行计划均已就绪。请先核对运行状态与证据再继续。');
        }
      }
      return {
        user: copy.user,
        running: copy.running,
        assistant: interrupted
          ? tr('The background task stopped when the EasyICU service restarted. No result was claimed; retry this step.', 'EasyICU 服务重启时后台任务已中断，未生成或认领结果；请重试这一步。')
          : failed ? copy.failed
          : (actionCode === 'execute_plan' && !resultsVerified && job
            ? tr('Plan execution finished. Review the run status and available evidence before continuing.', '计划执行已结束，请先审阅运行状态和现有证据再继续。')
            : doneCopy),
      };
    }

    function runIdFromActionKey(actionKey) {
      const match = String(actionKey || '').match(/^(run_[^:]+)/);
      return match ? match[1] : '';
    }

    function hostActionHistoryKey(turn) {
      const actionCode = String(turn && turn.action_code || '');
      if (!actionCode) return '';
      if (PLAN_HOST_ACTION_CODES.has(actionCode)) return 'plan';
      if (actionCode === 'execute_plan' || actionCode === 'retry_analysis') {
        return 'analysis_execution';
      }
      const artifact = String(turn && turn.action_key || '')
        .split(':').slice(1).join(':');
      return actionCode === 'review_results' && artifact
        ? `${actionCode}:${artifact}`
        : actionCode;
    }

    function sourceJobForHostAction(turn, childJob, session, archivedJobs) {
      if (childJob) {
        return Array.isArray(childJob.artifact_refs) && childJob.artifact_refs.length ? childJob : null;
      }
      const boundRunId = String(session && session.binding && session.binding.run_id || '');
      const runId = runIdFromActionKey(turn && turn.action_key) || boundRunId;
      if (!runId) return null;
      return archivedJobs.slice().reverse().find(job => (
        job && String(job.run_id || '') === runId
        && Array.isArray(job.artifact_refs) && job.artifact_refs.length
        && (job.analysis_results_available || job.analysis_validated || job.numeric_verified)
      )) || archivedJobs.slice().reverse().find(job => (
        job && String(job.run_id || '') === runId
        && Array.isArray(job.artifact_refs) && job.artifact_refs.length
      )) || null;
    }

    function hostActionResources(actionCode, job) {
      const requested = HOST_ACTION_ARTIFACTS[String(actionCode || '')] || [];
      const refs = Array.isArray(job && job.artifact_refs) ? job.artifact_refs : [];
      const seen = new Set();
      return requested.map(([artifact, en, zh]) => {
        const ref = refs.find(row => row && String(row.artifact || '') === artifact);
        if (!ref || seen.has(artifact)) return null;
        seen.add(artifact);
        return { ...ref, conversation_label: tr(en, zh) };
      }).filter(Boolean);
    }

    function hostJobProgressSteps(actionCode, job, copy, startedAt) {
      const steps = [{
        id: 'pipeline-submitted', kind: 'pipeline', step: 'submitted',
        label: copy.running, status: 'complete', at: startedAt, owner: 'EasyICU',
      }];
      const progress = window.EasyICU.guidedPi.jobProgress(job);
      const jobStatus = String(job && job.status || '');
      const failed = hostActionFailed(actionCode, job, jobStatus);
      if (actionCode === 'prepare_analysis_data' && preparedDataAvailable(job, jobStatus)) {
        steps.push({
          id: 'pipeline-inputs', kind: 'pipeline', step: 'inputs', status: 'complete', at: startedAt + 1,
          text: tr('The prepared cohort and source manifest were registered before analysis.', '分析前已登记准备队列和数据来源清单。'),
        });
      }
      if (typeof ACTIVITY.notePipelineEvent === 'function') {
        const activity = { steps };
        progress.forEach(event => ACTIVITY.notePipelineEvent(activity, event));
        if (jobStatus !== 'running') ACTIVITY.finishPipelineSteps(activity,
          Number.isFinite(Number(job && job.finished_at_epoch)) ? Number(job.finished_at_epoch) * 1000 : null,
          failed ? 'error' : 'complete');
        return steps;
      }
      const completedSteps = progress.map(row => {
        const match = /Step\s+(\d+)\/(\d+)\s+complete/i.exec(String(row && row.label || ''));
        return match ? [Number(match[1]), Number(match[2])] : null;
      }).filter(Boolean).sort((left, right) => right[0] - left[0])[0];
      const stageDetails = {
        planning: tr('Candidate drafts are contract-checked; unsuccessful drafts remain in the immutable run receipt.', '候选草案会经过结构校验；未通过的草案仍保留在不可变运行回执中。'),
        plan: tr('The complete candidate plan and its scientific review were registered for researcher review.', '完整候选计划及其科学审阅已登记，供研究者审阅。'),
        step: completedSteps ? tr(`${completedSteps[0]}/${completedSteps[1]} approved steps completed.`, `已完成 ${completedSteps[0]}/${completedSteps[1]} 个批准步骤。`) : '',
        coder: completedSteps ? tr(`${completedSteps[0]}/${completedSteps[1]} approved steps completed.`, `已完成 ${completedSteps[0]}/${completedSteps[1]} 个批准步骤。`) : '',
        runner: completedSteps ? tr(`${completedSteps[0]}/${completedSteps[1]} approved steps completed.`, `已完成 ${completedSteps[0]}/${completedSteps[1]} 个批准步骤。`) : '',
        visual_qa: tr('Figure geometry was checked after rendering; the registered result tables remain the numeric source of truth.', '图件渲染后已核查版式；登记结果表仍是数值事实来源。'),
        figure: tr('The publication figure bundle was regenerated from registered run evidence without refitting the model.', '投稿图件包已从本轮登记证据重新生成，图件渲染器不会重新拟合模型。'),
        writer: tr('This stage drafts from registered results. Its completion alone does not establish that a usable article passed review.', '此阶段根据登记结果起草文章。流程结束不等于已生成通过审阅的完整文章。'),
        latex: tr('This stage attempts manuscript exports. Available files and their validation status are listed with the results.', '此阶段尝试导出稿件。实际可用的文件及校验状态以结果列表为准。'),
      };
      progress.forEach((row, index) => {
        const step = String(row && row.step || '').trim();
        if (!step || step === 'run') return;
        // Approved plan steps keep one row each; their coder/runner rows
        // become that step's detail.
        const planStep = typeof ACTIVITY.planStepFacts === 'function' ? ACTIVITY.planStepFacts(row) : null;
        if (planStep) {
          const planRow = ACTIVITY.planStepRow(planStep, startedAt + index + 2, { durationKnown: false });
          const existing = steps.findIndex(item => item.id === planRow.id);
          const settled = planRow.status === 'running' && (jobStatus === 'done' || failed)
            ? { ...planRow, status: failed ? 'error' : 'complete' } : planRow;
          if (existing >= 0) steps[existing] = { ...steps[existing], ...settled };
          else steps.push(settled);
          return;
        }
        if (typeof ACTIVITY.planSubStepFacts === 'function'
          && ACTIVITY.notePlanSubStep(steps, ACTIVITY.planSubStepFacts(row))) return;
        const complete = row.status !== 'failed'
          && (row.status === 'complete' || (jobStatus === 'done' && !failed));
        steps.push({
          id: `pipeline-${step}`, kind: 'pipeline', step,
          status: complete ? 'complete' : (row.status === 'failed' || failed ? 'error' : 'running'),
          at: startedAt + index + 2,
          text: complete ? stageDetails[step] || '' : '',
        });
      });
      return steps;
    }

    function transcriptMessages(session) {
      const rows = Array.isArray(session && session.transcript) ? session.transcript : [];
      const messages = [];
      const tools = new Map();
      const assistantByActivity = new Map();
      const childJobHandoffReplies = new Set();
      let activity = null;
      let turnResources = [];
      let lastTimestamp = Date.now();
      function addTurnResources(resources) {
        if (typeof host.mergeResources === 'function') {
          turnResources = host.mergeResources(turnResources, resources);
          return;
        }
        (Array.isArray(resources) ? resources : []).forEach(resource => {
          const key = resourceKey(resource);
          if (key && !turnResources.some(item => resourceKey(item) === key)) turnResources.push(resource);
        });
      }
      function closeHistoryActivity(at) {
        if (!activity || activity.status !== 'running') return;
        const endedAt = Number(at || lastTimestamp || activity.startedAt);
        upsertActivityStep(activity, { id: 'terminal', kind: 'settled', status: 'complete', at: endedAt });
        activity.status = 'complete'; activity.endedAt = endedAt;
      }
      rows.forEach((row, index) => {
        const rowAt = timeMs(row.timestamp);
        lastTimestamp = rowAt;
        const parts = Array.isArray(row.content) ? row.content : [];
        const text = parts.filter(p => p && p.type === 'text').map(p => p.text || '').join('');
        if (text && row.role === 'user') {
          closeHistoryActivity(rowAt);
          turnResources = [];
          messages.push({
            id: 'history-' + index, role: 'user', text, complete: true,
            entryId: String(row.entry_id || ''),
            timelineAt: rowAt, timelineOrder: index * 10,
          });
          activity = {
            id: 'history-activity-' + index, role: 'activity', status: 'running',
            startedAt: rowAt, steps: [], timelineAt: rowAt, timelineOrder: index * 10 + 1,
          };
          upsertActivityStep(activity, { id: 'submitted', kind: 'submitted', status: 'complete', at: rowAt });
          messages.push(activity);
        }
        // An assistant row's text precedes its own tool calls, so the segment
        // follows only the tool calls recorded before this row.
        const toolsBeforeRow = activity ? activity.steps.filter(step => step.kind === 'tool').length : 0;
        // The SDK marker records that reasoning occurred; only its measured
        // lifecycle time is displayed. Historical prose stays in the SDK store.
        if (activity && row.role === 'assistant') {
          // One assistant row is one model phase; the phase's lifecycle
          // timing (below) gives the persisted reasoning row its duration.
          activity.assistantRows = Number(activity.assistantRows || 0) + 1;
          const phase = activity.assistantRows;
          parts.filter(p => p && p.type === 'thinking').forEach(() => {
            upsertActivityStep(activity, {
              id: `thinking-${phase}`, kind: 'thinking', status: 'complete',
              phase, at: rowAt, durationKnown: false,
            });
          });
        }
        parts.filter(p => p && p.type === 'tool_call').forEach((tool, partIndex) => {
          const id = tool.tool_call_id || `history-tool-${index}-${partIndex}`;
          const toolStep = {
            id: 'tool-' + id, kind: 'tool', toolName: tool.tool_name,
            status: 'running', at: rowAt, startedAt: rowAt,
            resource: tool.resource || null,
          };
          tools.set(id, toolStep);
          if (activity) upsertActivityStep(activity, {
            ...toolStep,
          });
        });
        parts.filter(p => p && p.type === 'tool_result').forEach((receipt, partIndex) => {
          const id = receipt.tool_call_id || `history-result-${index}-${partIndex}`;
          let toolStep = tools.get(id);
          if (!toolStep) {
            toolStep = {
              id: 'tool-' + id, kind: 'tool', toolName: receipt.tool_name,
              startedAt: rowAt,
            };
            tools.set(id, toolStep);
          }
          const failedReceipt = receipt.is_error === true || ['blocked', 'failed', 'error'].includes(receipt.status);
          const suppliedResource = receipt.resource || null;
          const previousResource = toolStep.resource;
          const governedFallback = previousResource && !['file', 'webpage'].includes(previousResource.kind || 'file')
            ? previousResource : null;
          const answerResources = (Array.isArray(receipt.resources) ? receipt.resources : [])
            .filter(resource => !failedReceipt || !['file', 'webpage'].includes(resource?.kind || 'file'));
          Object.assign(toolStep, {
            status: failedReceipt ? 'error' : 'complete', receipt: receipt.receipt || null,
            code: receipt.code || '', owner: receipt.owner || '',
            requiredAction: receipt.required_action || '', grantable: receipt.grantable_by_turn === true,
            resource: failedReceipt && ['file', 'webpage'].includes(suppliedResource?.kind || 'file')
              ? null : suppliedResource || governedFallback,
            resources: answerResources,
            endedAt: rowAt,
          });
          addTurnResources([toolStep.resource].concat(toolStep.resources || []));
          if (activity) {
            upsertActivityStep(activity, toolStep);
            if (receipt.job_id && CHILD_JOB_SUBMISSION_CODES.has(String(receipt.code || ''))) {
              activity.childJobHandoff = String(receipt.job_id);
            }
          }
        });
        if (text && row.role !== 'user') {
          const message = {
            id: 'history-' + index, role: row.role || 'assistant', text, complete: true,
            entryId: String(row.entry_id || ''),
            stopReason: row.stop_reason || '',
            errorCode: row.error_code || '',
            hasCompletedAction: Boolean(row.error_code && activityHasCompletedAction(activity)),
            hasSideEffectAttempt: Boolean(row.error_code && activityHasSideEffectAttempt(activity)),
            resources: row.role === 'assistant' ? turnResources.slice(0, 24) : [],
            afterSteps: toolsBeforeRow,
            timelineAt: rowAt, timelineOrder: index * 10 + 2,
          };
          messages.push(message);
          if (row.role === 'assistant' && activity) {
            assistantByActivity.set(activity, message);
            if (activity.childJobHandoff) childJobHandoffReplies.add(message.id);
          }
          if (row.role === 'assistant' && activity && !parts.some(p => p && p.type === 'tool_call')) {
            closeHistoryActivity(rowAt);
          }
        } else if (row.role === 'assistant' && row.error_code) {
          const failedMessage = {
            id: 'history-' + index, role: 'assistant',
            text: modelErrorText(row.error_code, activityHasCompletedAction(activity)),
            complete: true, errorCode: row.error_code,
            entryId: String(row.entry_id || ''),
            hasCompletedAction: activityHasCompletedAction(activity),
            hasSideEffectAttempt: activityHasSideEffectAttempt(activity),
            resources: turnResources.slice(0, 24),
            afterSteps: toolsBeforeRow,
            timelineAt: rowAt, timelineOrder: index * 10 + 2,
          };
          messages.push(failedMessage);
          if (activity) assistantByActivity.set(activity, failedMessage);
          closeHistoryActivity(rowAt);
        }
      });
      closeHistoryActivity(lastTimestamp);
      const replayOwner = window.EasyICU.guidedPi.require('replay');
      const lifecycleTurns = replayOwner && typeof replayOwner.lifecycleTurns === 'function'
        ? replayOwner.lifecycleTurns(session) : [];
      const replayTurns = lifecycleTurns.filter(turn => turn && turn.kind !== 'host_action');
      if (session && session.agent_mode === 'workspace') {
        const seenJobs = new Set(replayTurns.map(turn => String(turn.job_id || '')));
        (Array.isArray(session.prior_failed_attempts) ? session.prior_failed_attempts : []).slice(0, 20).forEach(turn => {
          if (!turn || !turn.job_id || seenJobs.has(String(turn.job_id))
              || !['failed', 'cancelled', 'interrupted'].includes(turn.status)) return;
          seenJobs.add(String(turn.job_id));
          replayTurns.push({ ...turn, supersededAttempt: true });
        });
        replayTurns.sort((left, right) => timeMs(left.started_at || left.events?.[0]?.at)
          - timeMs(right.started_at || right.events?.[0]?.at));
      }
      const hostTurns = lifecycleTurns.filter(turn => turn && turn.kind === 'host_action');
      markReplyContinuations(messages, lifecycleTurns, timeMs);
      const historyActivities = messages.filter(row => row.role === 'activity' && !row.childJobId);
      // A lifecycle turn belongs to the user message it answered: the job
      // starts within moments of that message. Host-advanced model turns
      // have no user row and must not take the next user's trace, so turns
      // are matched by time rather than by position in the list.
      const REPLAY_MATCH_WINDOW_MS = 15000;
      const claimedActivities = new Set();
      function historyActivityFor(replayStarted, replayEnded, turn) {
        let best = null;
        let bestDistance = Number.POSITIVE_INFINITY;
        historyActivities.forEach(candidate => {
          if (claimedActivities.has(candidate)) return;
          const answer = assistantByActivity.get(candidate);
          const exactEntry = turn.assistant_entry_id && answer
            && String(answer.entryId || '') === String(turn.assistant_entry_id);
          // Regeneration may retain the user's earlier timestamp. Its actual
          // assistant phase, rather than that user row, identifies this job.
          const anchor = Number(answer && answer.timelineAt || candidate.startedAt || 0);
          const withinJob = anchor >= replayStarted && anchor <= replayEnded;
          const distance = exactEntry ? -1 : withinJob ? 0 : answer ? Infinity : Math.abs(anchor - replayStarted);
          if (distance <= REPLAY_MATCH_WINDOW_MS && distance < bestDistance) { best = candidate; bestDistance = distance; }
        });
        if (best) claimedActivities.add(best);
        return best;
      }
      replayTurns.forEach((turn, turnIndex) => {
        const replay = Array.isArray(turn && turn.events) ? turn.events : [];
        if (!replay.length) return;
        // Replay turn timestamps are receipt-level seconds, while lifecycle event
        // timestamps retain milliseconds. Use the event envelope for the visible
        // wall clock so the total reconciles with the exclusive phase durations.
        const firstEvent = timeMs(replay[0] && replay[0].at || turn.started_at);
        const lastEvent = timeMs(replay[replay.length - 1] && replay[replay.length - 1].at || turn.ended_at);
        const jobStarted = Date.parse(String(turn.started_at || ''));
        const jobEnded = Date.parse(String(turn.ended_at || ''));
        const replayStarted = Number.isFinite(jobStarted) ? Math.min(jobStarted, firstEvent) : firstEvent;
        const replayEnded = Number.isFinite(jobEnded) ? Math.max(jobEnded, lastEvent) : lastEvent;
        let replayActivity = historyActivityFor(replayStarted, replayEnded, turn);
        const isNewReplayActivity = !replayActivity;
        if (!replayActivity) replayActivity = { id: 'saved-activity-' + String((turn && turn.job_id) || replayStarted), role: 'activity', steps: [], expanded: false, timelineAt: replayStarted, timelineOrder: turnIndex * 10 + 1 };
        // A replay is the lifecycle of exactly one Host job. SDK marker rows
        // from another branch must not accumulate as extra phases or tools.
        replayActivity.steps = [];
        replayActivity.messageJobId = String(turn.job_id || '');
        replayActivity.supersededAttempt = turn.supersededAttempt === true;
        const associatedAnswer = assistantByActivity.get(replayActivity);
        if (associatedAnswer) associatedAnswer.messageJobId = replayActivity.messageJobId;
        const turnStatus = String((turn && turn.status) || session.last_turn_status || 'done');
        const durablePlanState = typeof workflowActionCode === 'function'
          ? String(workflowActionCode() || '') : '';
        const wrapupRecovered = turnIndex === replayTurns.length - 1
          && ['failed', 'interrupted'].includes(turnStatus)
          && [
            'operator_plan_approval_required',
            'planner_checkpoint_resume_available',
          ].includes(durablePlanState);
        replayActivity.status = wrapupRecovered ? 'complete'
          : turnStatus === 'running' ? 'running'
          : (['failed', 'interrupted'].includes(turnStatus) ? 'error'
            : (turnStatus === 'cancelled' ? 'cancelled' : 'complete'));
        replayActivity.startedAt = replayStarted;
        // A replay's start can be rounded to whole seconds, before the
        // transcript's own user message timestamp. Preserve the matched
        // activity's transcript position so it remains in its user's turn;
        // startedAt still reflects the actual lifecycle for duration display.
        if (isNewReplayActivity) replayActivity.timelineAt = replayStarted;
        replayActivity.endedAt = turnStatus === 'running' ? null : replayEnded;
        replayActivity.allowedActions = Array.isArray(turn && turn.allowed_actions) ? turn.allowed_actions.slice() : [];
        const submittedChildJob = replay.some(event => (
          event && event.type === 'tool_end' && event.job_id
          && CHILD_JOB_SUBMISSION_CODES.has(String(event.code || ''))
        ));
        const handoffReply = assistantByActivity.get(replayActivity);
        if (submittedChildJob && handoffReply) childJobHandoffReplies.add(handoffReply.id);
        replay.forEach(event => {
          const at = timeMs(event && event.at);
          if (event.type === 'run_start') upsertActivityStep(replayActivity, { id: 'agent', kind: 'agent', status: 'complete', at });
          else if (event.type === 'turn_start') ACTIVITY.startTurn(replayActivity, at);
          else if (event.type === 'turn_end') ACTIVITY.finishTurn(replayActivity, at);
          else if (event.type === 'assistant_start') {
            const phase = replayActivity.steps.filter(item => item.kind === 'assistant').length + 1;
            upsertActivityStep(replayActivity, { id: 'assistant-' + phase, kind: 'assistant', phase, status: 'running', at, startedAt: at });
          } else if (event.type === 'thinking_start' || event.type === 'thinking_end') {
            const phase = Math.max(1, replayActivity.steps.filter(item => item.kind === 'assistant').length);
            const id = `thinking-${phase}`;
            const previous = replayActivity.steps.find(item => item.id === id);
            upsertActivityStep(replayActivity, {
              id, kind: 'thinking', phase, at: previous && previous.at || at,
              status: event.type === 'thinking_end' ? 'complete' : 'running',
              ...(event.type === 'thinking_start' ? { startedAt: at, durationKnown: true } : { endedAt: at }),
            });
          } else if (event.type === 'message_end') {
            const phase = replayActivity.steps.slice().reverse().find(item => item.kind === 'assistant' && item.status === 'running');
            if (phase) { phase.status = event.error_code ? 'error' : 'complete'; phase.endedAt = at; phase.stopReason = event.stop_reason || ''; }
          } else if (event.type === 'tool_start') {
            upsertActivityStep(replayActivity, { id: 'tool-' + event.tool_call_id, kind: 'tool', toolName: event.tool_name, status: 'running', at, startedAt: at, resource: event.resource || null });
          } else if (event.type === 'tool_progress') {
            upsertActivityStep(replayActivity, { id: 'tool-' + event.tool_call_id, kind: 'tool', toolName: event.tool_name, status: 'running', at });
          } else if (event.type === 'tool_end') {
            upsertActivityStep(replayActivity, { id: 'tool-' + event.tool_call_id, kind: 'tool', toolName: event.tool_name, status: event.is_error ? 'error' : 'complete', code: event.code || '', owner: event.owner || '', receipt: event.receipt || null, jobId: event.job_id || '', requiredAction: event.required_action || '', grantable: event.grantable_by_turn === true, at, endedAt: at, resource: event.resource || null, resources: Array.isArray(event.resources) ? event.resources : [] });
          } else if (event.type === 'retry') upsertActivityStep(replayActivity, { id: 'retry-' + event.attempt, kind: 'retry', status: 'complete', attempt: event.attempt, maxAttempts: event.max_attempts, at, startedAt: at, endedAt: at });
          else if (event.type === 'compaction_start') upsertActivityStep(replayActivity, { id: 'compaction', kind: 'compaction', status: 'running', at, startedAt: at });
          else if (event.type === 'compaction_end') upsertActivityStep(replayActivity, { id: 'compaction', kind: 'compaction', status: event.aborted ? 'error' : 'complete', at, endedAt: at });
        });
        replayActivity.steps.sort((left, right) => Number(left.at || 0) - Number(right.at || 0));
        replayActivity.steps.forEach(step => {
          if (step.status === 'running' && replayActivity.status !== 'running') {
            step.status = replayActivity.status === 'complete' ? 'complete' : 'error';
            step.endedAt = replayActivity.endedAt;
          }
        });
        if (isNewReplayActivity && replayActivity.steps.length) messages.push(replayActivity);
      });
      const archivedJobRows = Array.isArray(session && session.archived_child_jobs)
        ? session.archived_child_jobs : [];
      const archivedJobs = new Map(archivedJobRows.map(job => [String(job && job.job_id || ''), job]));
      const hostJobIds = new Set(hostTurns.map(turn => String(turn && turn.child_job_id || '')).filter(Boolean));
      const outcomeJobIds = new Set();
      messages.filter(row => row && row.role === 'activity').forEach(activity => {
        const submitted = [String(activity.childJobHandoff || '')].concat((activity.steps || [])
          .filter(step => step && step.kind === 'tool' && step.jobId && CHILD_JOB_SUBMISSION_CODES.has(String(step.code || '')))
          .map(step => String(step.jobId)));
        submitted.filter(Boolean).forEach(jobId => {
          if (hostJobIds.has(jobId) || outcomeJobIds.has(jobId)) return;
          const job = archivedJobs.get(jobId);
          const outcome = submittedJobOutcome(job);
          if (!outcome) return;
          outcomeJobIds.add(jobId);
          const finishedAt = Number(job.finished_at_epoch) * 1000;
          messages.push({
            id: 'submitted-job-' + jobId, role: 'assistant', text: outcome.text, resources: outcome.resources,
            complete: true, hostActionCode: 'submitted_job_outcome',
            timelineAt: Number.isFinite(finishedAt) && finishedAt > 0 ? finishedAt : Number(activity.endedAt || activity.startedAt || 0) + 1,
            timelineOrder: Number(activity.timelineOrder || 0) + 5,
          });
        });
      });
      const planTurnIndexes = [];
      const planRunIds = new Map();
      const latestHostTurnByHistoryKey = new Map();
      hostTurns.forEach((turn, turnIndex) => {
        const historyKey = hostActionHistoryKey(turn);
        if (historyKey) latestHostTurnByHistoryKey.set(historyKey, turnIndex);
        if (!PLAN_HOST_ACTION_CODES.has(String(turn && turn.action_code || ''))) return;
        planTurnIndexes.push(turnIndex);
        const childJobId = String(turn && turn.child_job_id || '');
        const job = archivedJobs.get(childJobId) || null;
        const sourceJob = sourceJobForHostAction(turn, job, session, archivedJobRows);
        const planRunId = String(sourceJob && sourceJob.run_id || '');
        if (planRunId) planRunIds.set(turnIndex, planRunId);
      });
      const supersededPlanTurns = new Set(
        planTurnIndexes.filter(turnIndex => (
          latestHostTurnByHistoryKey.get('plan') !== turnIndex
        )),
      );
      const supersededPlanRunIds = new Set(
        Array.from(supersededPlanTurns).map(turnIndex => planRunIds.get(turnIndex)).filter(Boolean),
      );
      hostTurns.forEach((turn, turnIndex) => {
        const actionCode = String(turn && turn.action_code || '');
        // Navigation receipts remain in the audit store, not the conversation.
        // Real authored messages are projected independently above.
        if (PASSIVE_HOST_ACTION_CODES.has(actionCode)) return;
        // The replay store keeps every immutable attempt. The main conversation
        // projects only the latest attempt for each user-visible workflow
        // action, so one natural-language question does not turn into dozens of
        // repeated "prepare" or "retry" exchanges after a repair session.
        const historyKey = hostActionHistoryKey(turn);
        if (historyKey && latestHostTurnByHistoryKey.get(historyKey) !== turnIndex) return;
        const childJobId = String(turn && turn.child_job_id || '');
        const job = archivedJobs.get(childJobId) || null;
        const sourceJob = sourceJobForHostAction(turn, job, session, archivedJobRows);
        const actionRunId = runIdFromActionKey(turn && turn.action_key);
        if (
          !PLAN_HOST_ACTION_CODES.has(actionCode)
          && actionRunId && supersededPlanRunIds.has(actionRunId)
          && !(sourceJob && sourceJob.analysis_results_available)
        ) return;
        const status = String((job && job.status) || (turn && turn.status) || 'done');
        const copy = hostActionCopy(
          actionCode,
          sourceJob || job,
          status,
          turn,
        );
        if (!copy) return;
        const startedAt = timeMs(turn.started_at);
        const endedAt = timeMs(turn.ended_at || turn.started_at);
        const actionId = String(turn.job_id || `${actionCode}-${startedAt}`);
        // A job receipt cannot prove who clicked or approved. Never synthesize
        // an editable user quotation from a completed host action.
        if (childJobId) {
          const activityStatus = status === 'running' ? 'running'
            : hostActionFailed(actionCode, job || sourceJob, status) ? 'error'
            : (status === 'done' ? 'complete' : (status === 'cancelled' ? 'cancelled' : 'error'));
          const hostActivity = {
            id: 'easyicu-job-' + childJobId, role: 'activity', status: activityStatus,
            startedAt, endedAt: status === 'running' ? null : endedAt,
            childJobId, runningTitle: copy.running, steps: [], expanded: status === 'running',
            timelineAt: startedAt, timelineOrder: turnIndex * 10 + 1,
            // The action that started the job keys its opening sentence; a
            // failed job's own code gives its failed row a cause.
            jobCode: actionCode,
            failureCode: ['failed', 'cancelled', 'interrupted'].includes(status) ? String((job && job.error_code) || '') : '',
          };
          hostJobProgressSteps(
            actionCode,
            job || sourceJob,
            copy,
            startedAt,
          ).forEach(step => upsertActivityStep(hostActivity, step));
          messages.push(hostActivity);
        }
        if (status !== 'running') {
          messages.push({
            id: 'host-assistant-' + actionId, role: 'assistant', text: copy.assistant,
            resources: hostActionResources(actionCode, sourceJob),
            hostActionCode: actionCode,
            preparedDataAvailable: preparedDataAvailable(sourceJob || job, status),
            complete: true, timelineAt: endedAt, timelineOrder: turnIndex * 10 + 2,
          });
        }
      });
      messages.sort((left, right) => {
        const at = Number(left.timelineAt || left.startedAt || 0) - Number(right.timelineAt || right.startedAt || 0);
        return at || Number(left.timelineOrder || 0) - Number(right.timelineOrder || 0);
      });
      return ACTIVITY.focusLatest(messages.filter(row => (
        (row.text || row.role === 'activity') && !childJobHandoffReplies.has(row.id)
      )));
    }

    return { transcriptMessages, latestTurnCompletedIdeaExploration, markSupersededPlanAttempts };
  }

  window.EasyICU.guidedPi.declare('transcript', {
    create, latestTurnCompletedIdeaExploration, markReplyContinuations,
  });
})();
