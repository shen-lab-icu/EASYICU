/* Guided Copilot workflow-confirmation owner.
   Owner: which confirmation one workflow state requires, and how that card
   renders. Split out of screens-guided-pi.js, which was 620 lines past its
   size ratchet and mixed this catalogue with session lifecycle, transcript
   projection and event wiring.

   This owner is read-only by contract: it never mutates host state, never
   sends a message, and never grants an action. It returns the confirmation
   descriptor -- including the grants the host should attach if the user
   approves -- and the host remains the only place a turn is actually sent. */
(function () {
  'use strict';

  // Stop-action copy is owned with the other confirmation copy tables.
  const stopActionCopy = (action, tr) => window.EasyICU.guidedPi.require('confirmationData').stopActionCopy(action, tr);

  function opensNewProject(action) {
    return action?.kind === 'edit_study' && action.params?.field === 'source';
  }

  function studyStopEdits(workflow) {
    return (workflow.next_actions || []).filter(action =>
      ['edit_study', 'use_alternative_concept', 'rephrase_in_scope'].includes(action.kind)
      || (action.kind === 'edit_plan' && action.params?.change_question === true));
  }

  function offersPlanRecovery(actions) {
    return !Array.isArray(actions) || actions.some(({ kind, params }) =>
      ['rerun_without_element', 'drop_variable'].includes(kind)
      || (kind === 'retry' && params?.stage === 'planning')
      || (kind === 'edit_plan' && params?.change_question !== true));
  }

  function create(host) {
    const tr = host.tr;
    const esc = host.esc;
    const iconHtml = host.iconHtml;
    const resourceButton = host.resourceButton;
    const sessionIsStale = host.sessionIsStale;
    const {
      preparedDataStatus, validDeferredInputScope, deferredInputScopeHtml,
      reviewedPopulationSpecHtml, hostStatedPopulationHtml, populationPreparationHtml, populationAcceptanceHtml,
      localizedAuthorizationQuestion, localizedDecisionEvidence, survivalLandmarkDecisionCopy,
      staleConfirmationHtml, latestAttemptFailureHtml, planConversationHtml,
      runnableTimingCard, timingAlternativesHtml, firstStaySettingHtml, unlistedPopulationHtml,
    } = window.EasyICU.guidedPi.require('confirmationData').create(host);
    const cohortEligibilityDecisionHtml = typeof host.cohortEligibilityDecisionHtml === 'function'
      ? host.cohortEligibilityDecisionHtml : () => '';
    // These are implementation choices the Agent plan must make.  Keep the
    // guard here as well as in the server projection so archived review
    // artifacts cannot turn them back into user-facing method questions.
    // The endpoint is not one of them: it belongs to the estimand, the server
    // already migrates a legacy endpoint finding to the Planner, and a review
    // that routes it to the user blocks the revision until it is answered.
    const systemOwnedPlanFindingCodes = new Set([
      'POST_BASELINE_EXPOSURE_TIMING_NOT_CLOSED',
      'REPEATED_STAY_IDENTITY_UNAVAILABLE',
      'REPEATED_STAY_METHOD_NOT_DECLARED',
      'ROBUSTNESS_AUTHORITY_NOT_PRESPECIFIED',
      'REQUIRED_SENSITIVITY_IS_PROTOCOL_ONLY',
    ]);

    // The cards that move a plan towards its run name a system-default
    // repeated-stay route (plan_decisions.repeated_stays_system_default_route).
    const SYSTEM_DEFAULT_CARDS = new Set(['operator_plan_approval_required', 'plan_execution_upgrade_required']);

    function deferredScopeRejected(review) {
      return Boolean(review?.deferred_input_scope && !validDeferredInputScope(review.deferred_input_scope));
    }

    function asksForExposureChoice(review) {
      const notes = review?.question_requirements;
      const uncovered = notes?.items?.filter?.(item => item?.disposition === 'not_covered') || [];
      return notes?.status === 'shown' && notes.judged_on_plan_under_review !== false
        && uncovered.length === 1 && Boolean(uncovered[0].exposure_choice?.additional_exposures?.length);
    }

    function workflowConfirmation() {
      const confirmation = currentWorkflowConfirmation();
      if (!confirmation) return null;
      const rawReadiness = host.runReadiness?.(confirmation.code);
      const readiness = confirmation.primaryEdit && !rawReadiness?.connect ? null : rawReadiness;
      if (readiness) return { ...confirmation, readiness, approveDisabled: true,
        nonApprovable: readiness.connect || confirmation.nonApprovable };
      if (!confirmation.retryPlanRevision && deferredScopeRejected(host.workflow()?.plan_review_summary)) {
        return { ...confirmation, approveDisabled: true };
      }
      return confirmation;
    }

    function studyStopConfirmation(workflow, code) {
      const edits = studyStopEdits(workflow);
      const copy = edits.length && stopActionCopy(edits[0], tr);
      if (!copy) return null;
      return {
        code, grants: [], nonApprovable: true, editLabel: copy.label, newProject: opensNewProject(edits[0]),
        stopEdits: edits.length > 1 || edits[0].kind === 'use_alternative_concept' ? edits : [],
        title: code === 'bound_export_cohort_invalid'
          ? tr('The cohort settings or bound data need review', '请核对人群设置或绑定的数据')
          : host.runFailureText?.(code) || copy.label,
      };
    }

    function currentWorkflowConfirmation() {
      const workflow = host.workflow() || {};
      // The reviewed plan may predate a failed child run. Resource authority
      // belongs to that exact plan, not the session's latest run binding.
      const reviewedPlanRunId = String(workflow.plan_review_summary && workflow.plan_review_summary.run_id || '');
      const code = String(workflow.next_action_code || '');
      // The same official Demo's raw data, chosen first or confirmed again
      // after a change to the study settings ended the earlier choice.
      if (code === 'bound_export_cohort_mismatch' || code === 'demo_planning_source_reconfirm_required') {
        const again = code === 'demo_planning_source_reconfirm_required';
        const offer = (workflow.bound_export_cohort_refusal || {}).planning_source;
        const available = Boolean(offer && offer.action === 'use_official_demo_raw_for_plan'
          && offer.offer_sha256 && offer.expected_revision);
        return {
          code, grants: [], nonApprovable: !available,
          title: again ? tr('Confirm the data source again', '再确认一次数据源')
            : tr('Plan from the same official Demo source', '使用同一官方 Demo 的原始数据规划'),
          note: available && again ? tr(
            'The study settings were updated. Confirm the data source once more to continue.',
            '研究设置已更新，请再确认一次数据源后继续。',
          ) : available ? tr(
            'The current export uses a different population. Its verified original Demo data are available. Choose them to generate a candidate plan for this study; data preparation and analysis remain subject to their separate reviews.',
            '现有导出的人群与本研究不同。已找到并核验同一官方 Demo 的原始数据；选择后可按本研究生成候选计划，数据准备和分析仍需随后分别审阅。',
          ) : again ? tr(
            'The earlier data source choice cannot be offered again for the current study settings. Check the study’s cohort, prepare data for this study, or choose another validated source.',
            '当前研究设置下无法再次提供之前的数据源选择。请核对研究人群，按本研究条件准备数据，或选择其他已验证的数据源。',
          ) : tr(
            'This export does not match the study population. Request extraction for this study or choose another validated source.',
            '当前导出不符合本研究的人群条件。请按本研究条件请求提取，或选择其他已验证的数据源。',
          ),
          approve: again ? tr('Confirm the data source and continue', '确认数据源并继续')
            : tr('Use the original Demo data for planning', '使用同源原始数据规划'),
          editLabel: tr('Prepare data for this cohort', '按本研究人群准备数据'),
        };
      }
      // A causal study's target trial (owner: screens-guided-pi-target-trial.js).
      const trial = window.EasyICU.guidedPi.optional('targetTrial');
      const trialConfirmation = trial ? trial.confirmation(workflow, tr) : null;
      if (trialConfirmation) return trialConfirmation;
      // A family v1 does not offer on the bound database: the plan step says
      // so instead of offering a plan (host: study_family_scope).
      if ((code === 'study_family_database_out_of_scope' || code === 'study_family_reading_disagreement')
        && typeof host.studyFamilyGapText === 'function') {
        const gap = host.studyFamilyGapText(workflow.study_family_gap);
        return {
          code, grants: [], nonApprovable: true,
          title: gap.refusal, note: gap.instead,
          editLabel: tr('Revise in the conversation', '在对话里修改'),
        };
      }
      const archivedJobs = Array.isArray(host.session() && host.session().archived_child_jobs)
        ? host.session().archived_child_jobs : [];
      const latestFailedAgentJob = archivedJobs.slice().reverse().find(job => (
        job && job.kind === 'agent-run' && job.status === 'failed'
      ));
      const latestReviewableAgentJob = archivedJobs.slice().reverse().find(job => (
        job && job.kind === 'agent-run' && job.status === 'done'
        && Array.isArray(job.artifact_refs)
        && job.artifact_refs.some(ref => ref && ref.artifact === 'agent_plan.json')
        && job.artifact_refs.some(ref => ref && ref.artifact === 'literature_evidence.json')
      ));
      const historicalRunId = String(
        latestReviewableAgentJob && latestReviewableAgentJob.run_id
        || latestReviewableAgentJob && latestReviewableAgentJob.artifact_refs
          && latestReviewableAgentJob.artifact_refs.find(ref => ref && ref.run_id)?.run_id
        || ''
      );
      const planContractExhausted = Boolean(
        latestFailedAgentJob
        && latestFailedAgentJob.error_code === 'research_pipeline_plan_contract_exhausted'
      );
      // The card used to say only "the previous task did not complete". Say
      // what stopped the run and what to change, so regeneration is a
      // decision rather than a guess. The failed run this action comes from
      // records the cause with its typed detail; a job keeps only its bare
      // code, which names the generic cause of a typed stop.
      const failedRun = (Array.isArray(workflow.runs) ? workflow.runs : []).find(run => (
        run && run.authoritative && (run.gate_status === 'blocked' || ['failed', 'blocked'].includes(run.run_status))
        && /^research_pipeline_|^data_foundation_blocked$|^research_agent_pipeline_failed_closed$/.test(
          String(run.gate_reason_code || run.gate_reason || ''))
      ));
      // The failed run may require a changed question or source, or have no
      // authorized remedy. Its typed choices also govern this review card.
      const planRecoveryOffered = offersPlanRecovery(workflow.next_actions);
      const executionRetryOffered = code === 'failed_pipeline_execution_retry_available'
        && (!Array.isArray(workflow.next_actions)
          || workflow.next_actions.some(action => action.kind === 'retry' && action.params?.stage === 'execution'));
      if ((failedRun || workflow.next_actions?.length) && !planRecoveryOffered && !executionRetryOffered
        && ['failed_pipeline_requires_fresh_plan', 'failed_pipeline_execution_retry_futile',
          'failed_pipeline_execution_retry_available'].includes(code)) {
        return studyStopConfirmation(workflow, code);
      }
      const failureReason = typeof host.runFailureText !== 'function'
        ? ''
        : failedRun
          ? String(host.runFailureText(failedRun.gate_reason_code, { code: failedRun.gate_detail_code, missing: failedRun.gate_missing_concepts, cause: failedRun.gate_detail_cause_code, statedVariable: failedRun.gate_detail && failedRun.gate_detail.stated_variable }) || '')
          : latestFailedAgentJob ? String(host.runFailureText(latestFailedAgentJob.error_code) || '') : '';
      const providerFailure = ['research_pipeline_provider_timeout', 'research_pipeline_planner_provider_unavailable']
        .includes(String(failedRun && failedRun.gate_reason_code || latestFailedAgentJob && latestFailedAgentJob.error_code || ''));
      // The host is starting the job of a decision already taken on this
      // study (its start checks run before the job exists): nothing to act on.
      if (code === 'starting') return {
        code, grants: [], nonApprovable: true, hideEdit: true,
        title: tr('Preparing to start…', '正在准备…'),
        note: tr(
          'EasyICU is checking the data and the plan before the task starts. This page follows it; closing the page does not cancel it.',
          'EasyICU 正在启动前核对数据和计划，任务开始后这里会自动更新；关闭页面不会取消它。',
        ),
      };
      if (code === 'extraction_ready') return {
        code, grants: ['extract'],
        message: tr('I confirm the current study setup. Start data extraction and quality review.', '我确认当前研究配置，请开始数据提取和质量审阅。'),
        title: tr('Study setup is complete. Start data extraction and quality review?', '研究配置已完成，开始数据提取和质量审阅吗？'),
        note: tr('This creates a governed export with denominator, missingness, provenance, and extraction receipts.', '这会生成带分母、缺失率、来源和提取回执的受治理数据包。'),
        approve: tr('Confirm extraction', '确认提取'),
      };
      if (code === 'plan_ready') return {
        code, grants: ['run'],
        message: tr('Run the local executability preflight for the approved research brief. Do not generate or claim a formal plan yet.', '请对已确认的研究简报运行本地可执行性预检；此时不要生成或声称已有正式计划。'),
        title: tr('Study setup is ready. Run the executability preflight?', '研究设定已就绪，是否运行可执行性预检？'),
        note: tr('This is a deterministic check. Only after it passes will you be asked, separately, whether to generate a candidate research plan.', '这是确定性检查；预检通过后，才会另行请你确认是否生成候选研究计划。'),
        approve: tr('Run preflight', '运行预检'),
      };
      if (code === 'provider_ready_to_generate_plan') return {
        code, grants: ['provider_run', 'literature'],
        message: tr(
          'Start generating the candidate research plan.',
          '开始生成候选研究计划。',
        ),
        title: tr('Generate a candidate research plan now?', '现在生成候选研究计划吗？'),
        note: tr(
          'The plan first decides which data are needed without reading patient rows. EasyICU then prepares or reuses those data, lets you review the analysis package, and asks you to approve the package-bound executable plan before analysis.',
          '计划会先决定需要哪些数据，不读取患者行；随后 EasyICU 按计划准备或复用数据，让你审阅分析数据包，并在分析前再次审核与数据包绑定的可执行计划。',
        ),
        flowSteps: [
          tr('Generate candidate plan', '生成候选计划'),
          tr('Prepare or reuse data', '按计划准备或复用数据'),
          tr('Review data readiness', '审阅数据准备情况'),
          tr('Approve executable plan and analyse', '审核可执行计划并开始分析'),
        ],
        flowTitle: tr('What happens next', '接下来会发生什么'),
        flowHint: tr('Process preview · no action needed yet', '流程预览 · 现在无需操作'),
        flowCurrent: tr('Current: waiting to generate the candidate plan', '当前：等待生成候选计划'),
        approve: tr('Generate candidate plan', '生成候选计划'),
      };
      // The conversation proposed an outcome it may not save on its own: the
      // researcher confirms that exact label (the message designates it, which
      // study_context_update accepts) or names another in the conversation.
      // The click is the one-time grant to save it to the study.
      if (code === 'study_primary_outcome_confirmation_required') {
        const label = String(workflow.unconfirmed_outcome || '').trim();
        return {
          code, grants: label ? ['configure'] : [], nonApprovable: !label, clarification: !label,
          message: label ? tr(`Primary outcome: ${label}`, `主要结局：${label}`) : '',
          title: label
            ? tr(`Use “${label}” as the primary outcome?`, `将“${label}”作为主要结局？`)
            : tr('Confirm the primary outcome first', '先确认主要结局'),
          note: !label ? tr('Which outcome should be the primary outcome of this study?', '这项研究应把哪个结局作为主要结局？') : tr(
            'Your question mentions this outcome. Once confirmed, it is saved as the study outcome and the candidate plan can be generated; nothing has been analysed.',
            '你的问题提到了这个结局。确认后它会保存为本研究的主要结局，随后即可生成候选计划；尚未分析任何数据。',
          ),
          approve: tr('Confirm outcome', '确认结局'),
          editLabel: label ? tr('Use another outcome', '改用其他结局') : tr('Answer this question', '回答这个问题'),
        };
      }
      if (code === 'plan_icd_source_unverified') return {
        code, grants: [], nonApprovable: true, showPlanPreview: true,
        title: tr('Configured diagnosis-code population cannot be verified', '已配置的诊断编码人群无法核验'),
        note: tr(
          'This version cannot verify that the diagnosis-code inclusion or exclusion was applied to the source. The saved review remains unchanged, other plan issues may also remain, and analysis cannot proceed with this condition. You may change the cohort in the conversation, update the question if needed, and review the complete revised plan.',
          '当前版本无法核验数据来源是否实际施加了已配置的诊断编码纳排条件，原审阅记录保持不变，其他计划问题也可能仍需解决，不能按该条件开始分析。你可以在对话中修改人群，并在需要时同步修改研究问题，再审核完整的修订计划。',
        ),
      };
      if (code === 'plan_configuration_superseded' || code === 'plan_review_not_resumable' || code === 'scientific_plan_review_policy_stale') return {
        code, grants: ['provider_run', 'literature'],
        message: tr(
          'I confirm that the old plan must not be reused. Start a fresh Research Agent planning run from the current study configuration, and pause again for my review before analysis.',
          '我确认旧计划不能复用。请按当前研究配置启动一次全新的 Research Agent 规划，并在分析前再次停下让我审核。',
        ),
        // Only a superseded plan comes from a changed study; a plan whose
        // review authority is gone was approved or paused on the same one.
        title: code === 'scientific_plan_review_policy_stale'
          ? tr('The scientific review policy was updated. Regenerate the plan?', '科学审阅规则已更新，是否重新生成计划？')
          : code === 'plan_review_not_resumable'
            ? tr('This plan can no longer be approved or resumed. Generate a fresh analysis plan?', '这份计划已不能再批准或恢复执行，是否重新生成分析计划？')
            : tr('The study changed. Generate a fresh analysis plan?', '研究配置已更新，是否重新生成分析计划？'),
        note: code === 'scientific_plan_review_policy_stale'
          ? tr('The prepared data remain available. Only the old review and plan execution authority are stale; no extraction or analysis will be repeated automatically.', '已准备的数据仍可继续使用；只有旧审阅和计划执行权限已过期，不会自动重复提取或开始分析。')
          : tr('The previous plan is saved as history. The new plan will use the current study settings and pause for your review before analysis.', '旧计划已保留。新计划将使用当前研究设置，分析前仍需你审阅。'),
        approve: tr('Generate fresh plan', '重新生成计划'),
      };
      if (code === 'failed_pipeline_execution_retry_available') return {
        code, grants: ['provider_run'], hideEdit: !planRecoveryOffered,
        nonApprovable: !executionRetryOffered,
        message: tr(
          'Retry analysis from the failed step using the exact approved plan and unchanged study configuration. Reuse completed steps and do not run the Planner again.',
          '研究配置未改变。请复用精确批准的计划和已完成步骤，从失败步骤重新执行分析；不要再次运行 Planner。',
        ),
        title: tr('The approved analysis stopped during execution', '已批准的分析在执行阶段停止'),
        note: tr(
          'The failed attempt remains in the audit history. This retry does not regenerate or silently change the approved plan.',
          '失败尝试仍保留在审计历史中；本次重试不会重新生成或暗中修改已批准计划。',
        ),
        approve: tr('Retry analysis from failed step', '从失败步骤重试分析'),
      };
      if (code === 'failed_pipeline_execution_retry_futile') {
        // The server found nothing the failed step runs on changed, and either
        // its repair budget spent or a stop its executor named that repeats on
        // the same plan and data, so a retry could only replay the failure.
        const retry = workflow.execution_retry || {};
        const typedStop = retry.reason_code === 'execution_retry_repeats_typed_stop';
        const used = Number(retry.repair_attempts);
        const limit = Number(retry.repair_limit);
        const counted = Number.isInteger(used) && Number.isInteger(limit) && limit > 0;
        return {
          code, grants: ['provider_run', 'literature'], hideEdit: true,
          message: tr(
            'Keep the failed run as history. Start a fresh Research Agent planning run from the current study configuration, and pause for my review before analysis.',
            '保留失败的运行作为历史。请按当前研究配置启动一次新的 Research Agent 规划，并在分析前停下让我审核。',
          ),
          title: tr('Retrying the failed step would repeat the same failure', '从失败步骤重试只会重复同样的失败'),
          note: typedStop
            ? tr(
              'The analysis stopped for a reason its data and the approved plan determine, and neither EasyICU nor the runner image has changed since, so a retry would stop the same way. Generate a fresh plan with the change the stop names, or update EasyICU and return to retry.',
              '分析因数据和已批准计划本身决定的原因停止，且此后 EasyICU 与运行镜像都没有变化，重试只会以同样的方式停止。请按停止原因所指的修改重新生成计划，或更新 EasyICU 后再回来重试。',
            )
            : counted
            ? tr(
              `The failed step's automatic repair budget is spent (${used} of ${limit} code repairs), and neither EasyICU nor the runner image has changed since. Generate a fresh plan, or update EasyICU and return to retry.`,
              `失败步骤的自动修复预算已用尽（代码修复 ${used}/${limit} 次），且此后 EasyICU 与运行镜像都没有变化。请重新生成计划，或更新 EasyICU 后再回来重试。`,
            )
            : tr(
              'The failed step\'s automatic repair budget is spent, and neither EasyICU nor the runner image has changed since. Generate a fresh plan, or update EasyICU and return to retry.',
              '失败步骤的自动修复预算已用尽，且此后 EasyICU 与运行镜像都没有变化。请重新生成计划，或更新 EasyICU 后再回来重试。',
            ),
          approve: tr('Generate a fresh research plan', '重新生成研究计划'),
        };
      }
      const repairStopText = window.EasyICU.guidedPi.optional('runStop')?.repairStopText;
      const repairStop = !providerFailure && failedRun?.run_id && repairStopText?.(failedRun.plan_repair, tr);
      const failedReceipt = repairStop && failedRun.artifact_names?.includes('source_run_manifest.json');
      if (code === 'failed_pipeline_requires_fresh_plan') return {
        code, grants: ['provider_run', 'literature'], hideEdit: true,
        message: tr(
          'Keep the failed planning attempt and the previous candidate plan as history. Start a fresh Research Agent planning run from the current study configuration, and pause for my review before analysis.',
          '保留失败的规划尝试和上一版候选计划作为历史。请按当前研究配置启动一次新的 Research Agent 规划，并在分析前停下让我审核。',
        ),
        title: providerFailure ? tr('Plan generation paused because the model service did not respond', '模型服务暂时未响应，计划生成已暂停') : repairStop || planContractExhausted
          ? tr('Plan generation did not finish', '计划生成未完成')
          : tr('The previous research task did not complete', '上次科研任务未完成'),
        note: repairStop || (providerFailure ? tr(
          'Transient timeouts are retried once automatically. If the service remains unavailable, use the action below to generate a new plan later. Analysis has not started.',
          '短暂超时会自动重试一次。服务仍未恢复时，请稍后使用下方操作重新生成计划。分析尚未开始。',
        ) : planContractExhausted
          ? tr(
            'Planning exhausted its allowed attempts before producing a valid plan. No analysis started. The failed attempt remains in the run history; generate a fresh plan for review.',
            '规划在允许的尝试次数内未能生成有效计划，分析尚未开始。失败尝试保留在运行记录中；需要重新生成计划并审阅。',
          )
          : ''),
        approve: tr('Generate a fresh plan', '重新生成新计划'),
        // A stopped run's cause is said once, by its run-stop block in the
        // conversation right above this card; a job that failed before any
        // run existed has no such block, so the card says it.
        reason: failedRun && !repairStop ? '' : failureReason,
        reviewMaterialsTitle: tr('Read-only outputs from the failed-closed run', '失败关闭运行的只读产物'),
        reviewResources: failedReceipt ? [
          { kind: 'research_artifact', run_id: failedRun.run_id, artifact: 'source_run_manifest.json', label: window.EU_PRODUCT_LABELS?.stopAction?.('receipt', tr) || tr('Open failure receipt', '打开失败回执'), media_type: 'application/json' },
        ] : historicalRunId ? [
          { kind: 'research_report', run_id: historicalRunId, artifact: 'full_analysis_report.json', label: tr('Preview complete analysis report', '预览完整分析报告'), media_type: 'application/json' },
          { kind: 'research_report', run_id: historicalRunId, artifact: 'article_report.json', label: tr('Preview article report with figures', '预览含图文章报告'), media_type: 'application/json' },
          { kind: 'research_report', run_id: historicalRunId, artifact: 'technical_report.json', label: tr('Preview technical analysis report', '预览技术分析报告'), media_type: 'application/json' },
          { kind: 'research_artifact', run_id: historicalRunId, artifact: 'agent_plan.json', label: tr('Preview the previous candidate plan', '预览上一版候选计划'), media_type: 'application/json' },
          { kind: 'research_artifact', run_id: historicalRunId, artifact: 'literature_evidence.json', label: tr('View the previous literature snapshot', '查看上一版文献快照'), media_type: 'application/json' },
          { kind: 'research_artifact', run_id: historicalRunId, artifact: 'result_tables.json', label: tr('Preview unvalidated result tables', '预览未验证结果表'), media_type: 'application/json' },
          { kind: 'research_artifact', run_id: historicalRunId, artifact: 'figure_gallery.json', label: tr('Preview unvalidated figures', '预览未验证图件'), media_type: 'application/json' },
          { kind: 'research_artifact', run_id: historicalRunId, artifact: 'manuscript_provenance.json', label: tr('Preview evidence-bound article', '预览证据绑定文章'), media_type: 'application/json' },
          { kind: 'research_artifact', run_id: historicalRunId, artifact: 'quality_gate.json', label: tr('Review validation gate', '查看验证闸门'), media_type: 'application/json' },
        ] : [],
      };
      if (code === 'planner_checkpoint_resume_available') return {
        code, grants: ['provider_run', 'literature'], hideEdit: true,
        message: tr(
          'Keep the failed Planner attempt as immutable history. Continue plan generation from its validated checkpoint for the unchanged study configuration, reuse its verified input, and pause for my review before analysis.',
          '保留失败的 Planner 尝试作为不可变历史。请基于未改变研究配置的已验证检查点继续生成计划，复用已校验输入，并在分析前停下让我审核。',
        ),
        title: tr('Plan progress is saved. Continue?', '计划生成进度已保存，继续生成？'),
        note: tr('Continue from the saved progress using the same study settings. Review the completed plan before analysis.', '使用原研究设置，从已保存的进度继续生成。分析前仍需核对完整计划。'),
        approve: tr('Continue plan generation', '继续生成计划'),
        reviewMaterialsTitle: tr('Preserved candidate plan · read only', '保留的候选方案 · 只读'),
        reviewResources: workflow.latest_attempt_failure && reviewedPlanRunId ? [
          { kind: 'research_artifact', run_id: reviewedPlanRunId, artifact: 'agent_plan.json', label: tr('Preview the current candidate', '预览保留的候选方案'), media_type: 'application/json' },
          { kind: 'research_artifact', run_id: reviewedPlanRunId, artifact: 'literature_evidence.json', label: tr('View its literature evidence', '查看对应文献依据'), media_type: 'application/json' },
        ] : [],
      };
      if (code === 'operator_plan_approval_required') return {
        code, grants: ['provider_run'],
        message: tr(
          'I approve this exact evidence-bound plan without changing the study configuration. Decline optional study-authority additions for this run, preserve every open scientific finding as a limitation, and resume the current plan.',
          '我批准当前这份证据绑定的计划，不修改研究配置。本轮不新增可选的科学设定；请把所有未闭合的科学问题保留为局限，并继续执行当前计划。',
        ),
        title: tr('The plan and pre-analysis data check are ready', '计划与分析前数据检查已准备好'),
        note: tr('Review the plan, data readiness, and references. Approval then builds the final cohort, preprocesses the data, and runs the analysis.', '请查看计划、数据准备情况和文献依据；批准后才会生成最终分析队列、完成预处理并运行分析。'),
        approve: tr('Approve and start analysis', '批准并开始分析'),
        approveDisabled: !workflow.plan_review_summary,
        compactApproval: true,
        dataStatus: preparedDataStatus(),
        reject: tr('Reject this plan', '拒绝当前计划'),
        rejectMessage: tr(
          'I reject this exact current plan and keep it as immutable history. Do not execute it and do not change the study configuration. Submit only the rejected review decision; a replacement plan must be started as a separate governed action.',
          '我拒绝当前这份计划，并将其保留为不可变历史。不要执行该计划，也不要修改研究配置。本次只提交“拒绝”审核决定；新的替代计划必须作为下一次独立受治理操作启动。',
        ),
        reviewMaterialsTitle: tr('Quick review', '快速审阅'),
        reviewResources: [
          { kind: 'research_artifact', run_id: reviewedPlanRunId, artifact: 'agent_plan.json', label: tr('Research plan', '研究计划'), media_type: 'application/json' },
          { kind: 'research_artifact', run_id: reviewedPlanRunId, artifact: 'literature_evidence.json', label: tr('Literature evidence', '文献依据'), media_type: 'application/json' },
        ],
      };
      // S1574/S1577: an ended preparation no run reports (run-stop owner): never the same card again.
      const endedJob = window.EasyICU.guidedPi.optional('runStop')?.endedPreparation(host.session(), workflow, reviewedPlanRunId);
      const endedReason = endedJob?.errorCode && String(host.runFailureText?.(endedJob.errorCode) || '');
      const preparedNothing = Boolean(workflow.preparation_read_no_data || endedJob);
      // B18: a raw source has no package to prepare from; extract it first.
      if (code === 'plan_execution_upgrade_required' && workflow.execution_input_available === false) return {
        code, grants: [], nonApprovable: true, primaryEdit: true, showPlanPreview: true,
        editLabel: tr('Ask to extract this study’s data', '在对话中请求提取本研究数据'),
        title: preparedNothing ? tr('The last data preparation read no data; extract this study’s data first', '上次数据准备没有读到数据，需先提取本研究数据')
          : tr('Candidate plan ready; this study’s data must be extracted first', '候选研究计划已生成，需先提取本研究数据'),
        note: tr(
          'This study’s data source is raw database files with no extracted analysis package, so no data can be prepared from it and the plan would only be made on metadata again. Extract the data for this study’s population in the conversation; the plan is then made again on that package.',
          '本研究的数据源是原始数据库文件，还没有提取好的分析数据包，无法从中准备数据，继续只会再次仅凭元数据规划。请在对话中按本研究人群提取数据；数据包就绪后会据此重新生成计划。',
        ),
        reviewMaterialsTitle: tr('View the plan and review evidence', '查看计划与审阅依据'),
        reviewResources: reviewedPlanRunId ? [{ kind: 'research_artifact', run_id: reviewedPlanRunId, artifact: 'agent_plan.json', label: tr('Open the complete plan', '打开完整计划'), media_type: 'application/json' }] : [],
      };
      if (code === 'plan_execution_upgrade_required') {
        const retryPreparation = preparedNothing || (workflow.latest_attempt_failure
          && workflow.latest_attempt_failure.candidate_run_id === reviewedPlanRunId
          && workflow.latest_attempt_failure.checkpoint_resume_available === false);
        return {
        // One visible confirmation owns the whole bounded upgrade: persist the
        // accepted candidate, prepare its exact data package, and let the
        // Research Agent generate the package-bound plan. Splitting the
        // provider grant into a hidden second interaction made a valid click
        // fail with an authorization error.
        code, grants: ['configure', 'extract', 'provider_run', 'literature'],
        hideEdit: Boolean(retryPreparation),
        message: tr(
          'I confirm this candidate plan as the basis for data preparation. Keep the plan, prepare only the cohort, variables, and time windows it requires, then generate a package-bound execution plan and pause again for my review before analysis.',
          '我确认以这份候选计划作为数据准备依据。请保留计划，只准备计划所需的队列、变量和时间窗；数据包就绪后再生成与数据包绑定的可执行计划，并在分析前再次停下让我审核。',
        ),
        title: retryPreparation ? tr('Prepare data again for the retained candidate', '按保留的候选方案重新准备数据') : tr(
          'Candidate plan ready; confirm data preparation next',
          '候选研究计划已生成，请确认数据准备',
        ),
        note: workflow.preparation_read_no_data ? tr(
          'The last preparation read no data: it ran on metadata only, so no cohort was built. The study’s source now has an extracted package; prepare the data again from it.',
          '上次数据准备没有读到数据：它只用了元数据，没有生成队列。本研究的数据源现在已有提取好的数据包，请据此重新准备数据。',
        ) : endedJob ? tr(`The last data preparation did not finish.${endedReason ? ` ${endedReason}` : ''} Your candidate is saved; preparing the data again is safe.`,
          `上次数据准备未完成。${endedReason || ''}候选方案已保留，可以放心重新准备数据。`) : retryPreparation ? tr(
          'Plan generation did not finish. Your candidate is saved. Prepare the data again, then review the new plan.',
          '这次计划生成未完成。候选方案已保留，请重新准备数据，再核对新计划。',
        ) : tr(
          'This plan used metadata only; it does not mean a prepared package already exists. EasyICU will prepare the required data first and will not start analysis yet.',
          '这份计划只使用了能力目录，并不代表数据包已经准备好。EasyICU 将先按计划准备所需数据，此时不会开始分析。',
        ),
        approve: retryPreparation ? tr('Prepare data again', '重新准备数据') : tr('Confirm plan and prepare data', '确认方案并准备数据'),
        // The researcher confirms this plan, so its core settings are shown
        // with the card instead of behind a preview link.
        showPlanPreview: true,
        reviewMaterialsTitle: tr('The complete plan and its literature', '完整计划与文献依据'),
        reviewResources: [
          { kind: 'research_artifact', run_id: reviewedPlanRunId, artifact: 'agent_plan.json', label: tr('Preview the current plan', '预览当前计划'), media_type: 'application/json' },
          { kind: 'research_artifact', run_id: reviewedPlanRunId, artifact: 'literature_evidence.json', label: tr('View its literature evidence', '查看当前文献依据'), media_type: 'application/json' },
        ],
      };
      }
      if (code === 'agent_plan_revision_nonconvergent') return {
        code,
        nonApprovable: true,
        hideEdit: true,
        retryPlanRevision: Boolean(
          window.EasyICU.guidedPi.optional('planActions')
          && window.EasyICU.guidedPi.require('planActions').canRetryStoppedPlan(workflow)
        ),
        retryLabel: tr('Replan once after repair', '修复后重新规划一次'),
        title: tr(
          'EasyICU stopped a non-improving plan revision',
          'EasyICU 已停止没有改进的计划修订',
        ),
        note: tr(
          'Automatic revisions stopped because the same system-owned defects remained. After the defect is repaired, an explicit retry can generate one new plan using the original data and requirements. This does not approve or start analysis; you do not need to rewrite the research question.',
          '修订后仍有相同的系统问题，自动修订已停止。修复问题后，可明确发起一次重新规划，保留原数据和研究要求；这不会批准或开始分析，也不需要改写研究问题。',
        ),
        reviewMaterialsTitle: tr('Stopped plan and review evidence', '保留的计划与审阅依据'),
        reviewResources: reviewedPlanRunId ? [
          { kind: 'research_artifact', run_id: reviewedPlanRunId, artifact: 'agent_plan.json', label: tr('Open the complete plan', '打开完整计划'), media_type: 'application/json' },
          { kind: 'research_artifact', run_id: reviewedPlanRunId, artifact: 'scientific_plan_review.json', label: tr('View review details', '查看审阅详情'), media_type: 'application/json' },
        ] : [],
      };
      // The host compiler refused the automatic configuration. The plan is
      // saved and reviewed; the researcher decides the cohort rule or asks for
      // a change, and sees the plan while deciding.
      const configurationError = typeof host.planConfigurationError === 'function'
        ? String(host.planConfigurationError() || '') : '';
      if (code === 'agent_plan_configuration_required' && !configurationError) return {
        code, grants: [], showPlanPreview: true,
        message: '',
        title: tr('The candidate plan is ready and reviewed; apply its execution settings?', '候选研究计划已生成并完成审阅，是否应用执行设置？'),
        note: tr(
          'EasyICU applies the reviewer-attributed runtime settings from the plan itself; no provider call is made and analysis does not start. Request changes first if the plan below is not what you intended.',
          'EasyICU 会直接套用计划中由审阅归属给运行时的设置；这一步不调用模型，也不会开始分析。如果下方的计划不是你想要的，请先提出修改。',
        ),
        approve: tr('Apply execution settings', '应用执行设置'),
        reviewMaterialsTitle: tr('View the plan and review evidence', '查看计划与审阅依据'),
        reviewResources: reviewedPlanRunId ? [
          { kind: 'research_artifact', run_id: reviewedPlanRunId, artifact: 'agent_plan.json', label: tr('Open the complete plan', '打开完整计划'), media_type: 'application/json' },
          { kind: 'research_artifact', run_id: reviewedPlanRunId, artifact: 'scientific_plan_review.json', label: tr('View review details', '查看审阅详情'), media_type: 'application/json' },
        ] : [],
      };
      if (code === 'agent_plan_configuration_required' && configurationError) return {
        code, grants: [], nonApprovable: true, showPlanPreview: true,
        message: '',
        title: tr('The candidate plan is ready; one execution setting needs your decision', '候选研究计划已生成，执行前还需要你确认一项设置'),
        reason: typeof host.runFailureText === 'function'
          ? String(host.runFailureText(configurationError) || '') : configurationError,
        // B9: a first-stay rule the source cannot order offers no choice below.
        note: ['agent_plan_first_stay_coordinate_unavailable', 'agent_plan_one_stay_coordinate_unavailable'].includes(configurationError) ? tr(
          'The plan and its scientific review are saved; analysis has not started.',
          '计划及其科学审阅已保存，分析尚未开始。',
        ) : tr(
          'The plan and its scientific review are saved; analysis has not started. Your choice below updates the study and EasyICU revises the plan accordingly.',
          '计划及其科学审阅已保存，分析尚未开始。下方的选择会更新研究配置，EasyICU 会据此修订计划。',
        ),
        reviewMaterialsTitle: tr('View the plan and review evidence', '查看计划与审阅依据'),
        reviewResources: reviewedPlanRunId ? [
          { kind: 'research_artifact', run_id: reviewedPlanRunId, artifact: 'agent_plan.json', label: tr('Open the complete plan', '打开完整计划'), media_type: 'application/json' },
          { kind: 'research_artifact', run_id: reviewedPlanRunId, artifact: 'scientific_plan_review.json', label: tr('View review details', '查看审阅详情'), media_type: 'application/json' },
          { kind: 'research_artifact', run_id: reviewedPlanRunId, artifact: 'literature_evidence.json', label: tr('View literature evidence', '查看文献依据'), media_type: 'application/json' },
        ] : [],
      };
      // A reviewed plan whose cohort leaves out a stated inclusion cannot be
      // approved (population_compile.POPULATION_APPROVAL_STOPS). Nothing applies
      // the criterion as written: a fresh plan, whose kind routes/agent.py
      // chooses for the study, so the card promises none. An extraction of the
      // study's own population applies it:
      // the conversation asks for that extraction, and binding it supersedes
      // this plan, so the card offers no plan action.
      const planStopResources = reviewedPlanRunId ? [
        { kind: 'research_artifact', run_id: reviewedPlanRunId, artifact: 'agent_plan.json', label: tr('Open the complete plan', '打开完整计划'), media_type: 'application/json' },
        { kind: 'research_artifact', run_id: reviewedPlanRunId, artifact: 'scientific_plan_review.json', label: tr('View review details', '查看审阅详情'), media_type: 'application/json' },
      ] : [];
      const editPlanOffered = Array.isArray(workflow.next_actions) && workflow.next_actions.some(action =>
        action?.kind === 'edit_plan' && action.label_key === 'stop_next_actions.edit_plan');
      const populationAcceptance = (workflow.plan_review_summary || {}).population_acceptance;
      if (code === 'population_criterion_decision_unconfirmed') return {
        code, grants: [], nonApprovable: true, primaryEdit: editPlanOffered,
        title: tr('Decide how to apply the population criteria', '请明确人群条件的判定方式'),
        note: tr(
          'The plan needs an explicit choice for missing or unmeasurable values, and the unit for any measurement threshold that needs one. Open the complete plan to review the criteria, then request a revised plan; analysis has not started.',
          '计划需要明确数值缺失或无法判定时如何处理，并为需要单位的阈值注明单位。如果问题里已经说明，请让 EasyICU 按原话修订；分析尚未开始。',
        ),
        reviewMaterialsTitle: tr('View the plan and review evidence', '查看计划与审阅依据'),
        reviewResources: planStopResources,
      };
      if (code === 'population_inclusion_not_applied' && populationAcceptance) return {
        code, grants: [], nonApprovable: !populationAcceptance.available,
        title: tr('Review the population criteria this plan cannot apply', '逐条审阅本计划无法施加的人群条件'),
        note: populationAcceptance.record_invalid ? tr(
          'The saved choices could not be verified. This plan remains blocked; no analysis has started.',
          '已保存的选择无法核验，当前计划继续阻断，分析尚未开始。',
        ) : tr(
          'Accept each omission only if you agree to analyse the actual population below. This records your choice; the complete plan still needs separate approval before analysis.',
          '请核对下方实际分析人群，逐条决定是否接受不施加这些条件。此按钮只保存当前一条选择；开始分析前仍须单独审阅并批准完整计划。',
        ),
        approve: tr('Accept this omission', '接受当前这条局限'),
        reviewMaterialsTitle: tr('View the plan and review evidence', '查看计划与审阅依据'),
        reviewResources: planStopResources,
      };
      if (code === 'population_inclusion_not_applied') return {
        code, grants: ['provider_run', 'literature'],
        message: tr(
          'Keep the current candidate plan as review evidence. Generate a fresh candidate plan from the current study configuration, and pause again for my review before analysis.',
          '保留当前候选计划作为审阅记录。请按当前研究配置重新生成候选计划，并在分析前再次停下让我审核。',
        ),
        title: tr('A stated population criterion cannot be applied as written', '研究写明的人群条件按原文无法施加'),
        note: tr(
          'This plan cannot be approved, and no analysis has started. Revise the criterion in the conversation, or generate the plan again.',
          '这份计划不能批准，分析尚未开始。可以在对话中修改这个条件，或重新生成计划。',
        ),
        approve: tr('Generate fresh plan', '重新生成计划'),
        reviewMaterialsTitle: tr('View the plan and review evidence', '查看计划与审阅依据'),
        reviewResources: planStopResources,
      };
      if (code === 'population_inclusion_requires_extraction') {
        const preparation = (workflow.plan_review_summary || {}).population_preparation;
        const available = Boolean(preparation && preparation.available === true);
        return {
          code, grants: [], nonApprovable: !available,
          populationPreparation: preparation,
          approve: tr('Apply these population settings', '应用这些人群条件'),
          title: tr('A stated population criterion needs data extracted for this study’s population', '研究写明的人群条件需要按本研究人群重新提取数据'),
          note: available ? tr(
            'Review the criteria and settings below. Applying them saves this population for data preparation. Request extraction in the conversation next; analysis still requires a new plan and review.',
            '请核对下方条件及设置变化。应用后，这组人群条件会写入数据准备设置；随后可在对话中请求提取。分析仍需重新生成计划并审核。',
          ) : preparation && preparation.status === 'blocked' ? tr(
            'Some criteria cannot be transferred exactly to extraction. Review each reason below before revising the population. This plan remains unapprovable.',
            '部分条件无法完整转换为提取设置，请根据下方逐项原因修订人群。这份计划仍不能批准。',
          ) : tr(
            'The bound data package cannot apply it, so this plan cannot be approved, and no analysis has started. Ask in the conversation to extract the data for this study’s population; once the study binds that package, this plan is superseded and EasyICU plans again from the new data.',
            '当前数据包无法施加这个条件，这份计划不能批准，分析尚未开始。请在对话中要求按本研究人群提取数据；研究绑定新数据包后，这份计划会失效，EasyICU 会按新数据重新生成计划。',
          ),
          reviewMaterialsTitle: tr('View the plan and review evidence', '查看计划与审阅依据'),
          reviewResources: planStopResources,
        };
      }
      // A reviewed plan that leaves an analysis the question asks for
      // unanswered, or cannot answer it, cannot be approved; nor can one the
      // host could not check, because the record of what the question asks for
      // could not be read or did not validate when the plan was submitted
      // (question_requirements.QUESTION_REQUIREMENT_APPROVAL_STOPS).
      // Each card offers a fresh plan, whose kind routes/agent.py chooses for
      // the study; the gap card says a plan may stop again unless the
      // question changes. The first two link the judgment of the plan under
      // review first: it says which analysis stopped the plan.
      const questionStopResources = reviewedPlanRunId ? [
        { kind: 'research_artifact', run_id: reviewedPlanRunId, artifact: 'question_requirements_review.json', label: tr('View the question requirements', '查看题面要求'), media_type: 'application/json' },
        ...planStopResources,
      ] : [];
      const reviewedRun = reviewedPlanRunId
        && (workflow.runs || []).find(run => run?.run_id === reviewedPlanRunId);
      const reviewedRepairStop = repairStopText?.(reviewedRun?.plan_repair, tr);
      const exposureClarification = asksForExposureChoice(workflow.plan_review_summary);
      const questionOwner = window.EasyICU.guidedPi.optional('questionRequirements');
      const arrangement = code === 'question_requirement_not_covered'
        ? questionOwner?.exposureArrangement(workflow, tr) : null;
      if (arrangement) return {
        code, grants: ['provider_run', 'literature'], exposureArrangement: arrangement, hideEdit: true,
        title: tr('Confirm the exposure arrangement', '确认暴露安排'),
        note: [reviewedRepairStop, arrangement.note].filter(Boolean).join(' '),
        approve: tr('Continue', '继续'),
        reviewResources: questionStopResources,
      };
      // A fresh plan stays the forward action beside 提出修改 (S1757).
      if (code === 'question_requirement_not_covered') return {
        code, grants: exposureClarification ? [] : ['provider_run', 'literature'],
        nonApprovable: exposureClarification,
        clarification: exposureClarification,
        editLabel: exposureClarification ? tr('Answer this question', '回答这个问题') : undefined,
        message: tr(
          'Keep the current candidate plan as review evidence. Generate a fresh candidate plan from the current study configuration, and pause again for my review before analysis.',
          '保留当前候选计划作为审阅记录。请按当前研究配置重新生成候选计划，并在分析前再次停下让我审核。',
        ),
        title: tr('This plan does not answer an analysis the question asks for', '题面要求的一项分析，这份计划没有回答'),
        note: [reviewedRepairStop, exposureClarification ? tr(
          'This plan cannot be approved. Answer the exposure question below before generating a revised plan.',
          '这份计划不能批准。请先回答下方的暴露问题，再生成修订计划。',
        ) : tr(
          'This plan cannot be approved, and no analysis has started. Generate the plan again. To change what the question asks, say so in the conversation first.',
          '这份计划不能批准，分析尚未开始。请重新生成计划。如果要改题面的要求，请先在对话中说明。',
        )].filter(Boolean).join(' '),
        approve: tr('Generate fresh plan', '重新生成计划'),
        reviewMaterialsTitle: tr('View the plan and review evidence', '查看计划与审阅依据'),
        reviewResources: questionStopResources,
      };
      if (code === 'first_result_delivery_requires_article' || code === 'host_delivery_request_ambiguous') {
        const selection = workflow.plan_review_summary?.deliverables;
        const inlineChoice = code === 'host_delivery_request_ambiguous'
          ? Boolean(selection?.check?.length) : Boolean(selection?.article_required);
        return {
          code, grants: [], nonApprovable: true, clarification: true,
          hideEdit: inlineChoice,
          editLabel: tr('Revise in the conversation', '在对话里修改'),
          title: code === 'host_delivery_request_ambiguous'
            ? tr('Clarify the requested deliverables', '请明确交付要求')
            : tr('The requested deliverables require an article run', '所请求的交付物需要在论文任务中生成'),
          note: inlineChoice ? '' : code === 'host_delivery_request_ambiguous' ? tr(
            'This plan cannot be approved until you clarify which deliverables to include. Specify your choices in the conversation.',
            '请在对话中说明需要哪些交付物，以及应省略哪些。明确交付要求后才能继续，这份计划目前不能批准。',
          ) : tr(
            'This plan cannot be approved: a paper with its PDF and references needs the container runtime: start Docker (for example Docker Desktop or Colima), make sure the EasyICU runner image is available, then run again. Without it this computer can only give first-round tables and figures.',
            '这份计划不能批准：需要论文、PDF 和参考文献时，请先启动 Docker（例如 Docker Desktop 或 Colima）并确保 EasyICU 运行镜像可用，再重新运行；当前只能给出表格和图形的首轮结果。',
          ),
          reviewMaterialsTitle: tr('View the plan and review evidence', '查看计划与审阅依据'),
          reviewResources: planStopResources.slice(0, 1),
        };
      }
      // S1542 backstop: the plan's settings were applied twice with no new
      // plan in between; a third apply would loop (B13 was the second such).
      if (code === 'agent_plan_configuration_loop_stopped') return {
        code, grants: ['provider_run', 'literature'], showPlanPreview: true,
        message: tr(
          'Keep the current candidate plan as review evidence. Generate a fresh candidate plan from the current study configuration, and pause again for my review before analysis.',
          '保留当前候选计划作为审阅记录。请按当前研究配置重新生成候选计划，并在分析前再次停下让我审核。',
        ),
        title: tr('EasyICU stopped applying this plan\'s execution settings', 'EasyICU 已停止再次应用这份计划的执行设置'),
        note: tr(
          'These settings were already applied twice without a new plan, so applying them again would repeat the same step. No analysis has started. Generate a fresh plan from the current study settings, or request changes.',
          '这些设置在没有新计划的情况下已应用过两次，再次应用只会重复同一步骤，分析尚未开始。请按当前研究设置重新生成计划，或提出修改。',
        ),
        approve: tr('Generate fresh plan', '重新生成计划'),
        reviewMaterialsTitle: tr('View the plan and review evidence', '查看计划与审阅依据'),
        reviewResources: planStopResources,
      };
      if (code === 'question_requirement_capability_gap') return {
        code, grants: ['provider_run', 'literature'],
        message: tr(
          'Keep the current candidate plan as review evidence. Generate a fresh candidate plan from the current study configuration, and pause again for my review before analysis.',
          '保留当前候选计划作为审阅记录。请按当前研究配置重新生成候选计划，并在分析前再次停下让我审核。',
        ),
        title: tr('Planning found an analysis the question asks for that this plan cannot do', '规划发现：题面要求的一项分析，这份计划做不到'),
        note: [reviewedRepairStop, tr(
          'This plan cannot be approved, and no analysis has started. Revise or drop that requirement in the conversation, or generate the plan again; unless the question changes, a new plan may stop here again.',
          '这份计划不能批准，分析尚未开始。可以在对话中修改或去掉这项要求，或重新生成计划；题面不改的话，新计划可能还会停在这里。',
        )].filter(Boolean).join(' '),
        approve: tr('Generate fresh plan', '重新生成计划'),
        reviewMaterialsTitle: tr('View the plan and review evidence', '查看计划与审阅依据'),
        reviewResources: questionStopResources,
      };
      if (code === 'question_requirements_unreadable') return {
        code, grants: ['provider_run', 'literature'],
        message: tr(
          'Keep the current candidate plan as review evidence. Generate a fresh candidate plan from the current study configuration, and pause again for my review before analysis.',
          '保留当前候选计划作为审阅记录。请按当前研究配置重新生成候选计划，并在分析前再次停下让我审核。',
        ),
        title: tr('This plan was not checked against what the question asks for', '这份计划没有按题面要求核对'),
        note: tr(
          'This plan cannot be approved, and no analysis has started. When the plan was submitted for review, the record of what the question asks for could not be read or did not validate, so the plan was not checked against it. Generate the plan again; the new plan is checked.',
          '这份计划不能批准，分析尚未开始。提交审阅时，题面要求的核对记录读取或校验失败，所以没有按题面要求核对这份计划。请重新生成计划，新计划会重新核对。',
        ),
        approve: tr('Generate fresh plan', '重新生成计划'),
        reviewMaterialsTitle: tr('View the plan and review evidence', '查看计划与审阅依据'),
        reviewResources: planStopResources,
      };
      if (code === 'plan_scientific_changes_required') return {
        code, grants: ['provider_run', 'literature'],
        // A revision is refused while the review holds a blocker no plan can
        // close (plan_revision_owner_resolution_required): the card offers
        // none rather than a click that silently fails.
        nonApprovable: !(
          workflow.plan_review_summary
          && workflow.plan_review_summary.remediation_buckets
          && Array.isArray(workflow.plan_review_summary.remediation_buckets.agent_plan_revision)
          && workflow.plan_review_summary.remediation_buckets.agent_plan_revision.length
        ) || Boolean(
          workflow.plan_review_summary
          && Array.isArray(workflow.plan_review_summary.authorization_questions)
          && workflow.plan_review_summary.authorization_questions.length
        ) || Boolean(
          workflow.plan_review_summary
          && Array.isArray(workflow.plan_review_summary.automatic_revision_blockers)
          && workflow.plan_review_summary.automatic_revision_blockers.length
        ),
        message: workflow.raw_preparation && workflow.raw_preparation.scope
          && workflow.raw_preparation.scope.adapter_id === 'eicu-demo-first-observed-single-hospital-adult/1'
          && workflow.host_decisions && workflow.host_decisions.raw_preparation_review ? tr(
          'Keep the candidate as immutable review evidence and address the review findings before analysis. The separately reviewed first-ICU preparation only creates a private coordinate.',
          '保留当前候选计划作为不可变审阅证据，在分析前处理审阅项。单独审阅的首次 ICU 准备仅生成私有坐标。',
        ) : tr(
          'Keep the current candidate plan as immutable review evidence. Let EasyICU apply the Planner-owned review findings and generate a revised candidate plan before any extraction or analysis.',
          '保留当前候选计划作为不可变审阅证据。请由 EasyICU 处理 Planner 负责的审阅项，并在任何数据提取或分析前生成修订版候选计划。',
        ),
        title: tr('The candidate plan needs one revision before it can run', '候选计划还需要修订，暂不能执行'),
        note: tr(
          'The candidate is saved; analysis has not started. Resolve the issues below first.',
          '候选计划已保存，分析尚未开始。请先处理下列问题。',
        ),
        approve: tr('Generate revised candidate plan', '生成修订版候选计划'),
        reviewMaterialsTitle: tr('View the plan and review evidence', '查看计划与审阅依据'),
        reviewResources: [
          { kind: 'research_artifact', run_id: reviewedPlanRunId, artifact: 'agent_plan.json', label: tr('Open the complete plan', '打开完整计划'), media_type: 'application/json' },
          { kind: 'research_artifact', run_id: reviewedPlanRunId, artifact: 'literature_evidence.json', label: tr('View literature evidence', '查看文献依据'), media_type: 'application/json' },
          { kind: 'research_artifact', run_id: reviewedPlanRunId, artifact: 'scientific_plan_review.json', label: tr('View review details', '查看审阅详情'), media_type: 'application/json' },
        ],
      };
      return studyStopConfirmation(workflow, code);
    }

    function workflowConfirmationHtml() {
      const confirmation = workflowConfirmation();
      if (host.busy() || !confirmation) return '';
      // A held quick-answer card carries its own full-study button.
      const quick = window.EasyICU.guidedPi.optional('quickAnswers');
      if (confirmation.code === 'provider_ready_to_generate_plan' && quick
        && quick.holdsAutomaticPlan(host.session(), host.workflow())) return '';
      if (sessionIsStale()) return staleConfirmationHtml(confirmation);
      const reviewResourceButtons = (confirmation.reviewResources || [])
        .filter(resource => resource.run_id)
        .map(resource => resourceButton(resource, resource.label));
      const reviewResources = reviewResourceButtons.join('');
      const review = host.workflow() && host.workflow().plan_review_summary;
      const scopeRejected = deferredScopeRejected(review);
      const planPreview = host.workflow() && host.workflow().plan_conversation_preview;
      const decisionItems = confirmation.code === 'plan_scientific_changes_required'
        && review && Array.isArray(review.authorization_questions)
        ? review.authorization_questions
          // The host marks the one timing choice no landmark can close (B2).
          .filter(item => !systemOwnedPlanFindingCodes.has(String(item && item.code || ''))
            || (item.code === 'POST_BASELINE_EXPOSURE_TIMING_NOT_CLOSED' && item.researcher_choice === 'landmark_unavailable'))
          .slice(0, 4)
        : [];
      const remediationCounts = confirmation.code === 'plan_scientific_changes_required'
        && review && review.remediation_buckets && typeof review.remediation_buckets === 'object'
          ? {
            automatic: (Array.isArray(review.remediation_buckets.agent_plan_revision) ? review.remediation_buckets.agent_plan_revision.length : 0),
            evidence: (Array.isArray(review.remediation_buckets.external_evidence) ? review.remediation_buckets.external_evidence.length : 0)
              + (Array.isArray(review.remediation_buckets.independent_review) ? review.remediation_buckets.independent_review.length : 0),
            runtime: (Array.isArray(review.remediation_buckets.runtime_capability) ? review.remediation_buckets.runtime_capability.length : 0),
          }
        : { automatic: 0, evidence: 0, runtime: 0 };
      const decisionCount = decisionItems.length;
      const revisionBlocked = confirmation.code === 'plan_scientific_changes_required'
        && confirmation.nonApprovable && !decisionCount;
      const firstDecisionItem = decisionCount ? decisionItems[0] : null;
      const firstDecisionCopy = firstDecisionItem
        ? localizedAuthorizationDecisionCopy(firstDecisionItem)
        : null;
      const reviewFindings = confirmation.code === 'plan_scientific_changes_required'
        && review && window.AGENT_RENDER && window.AGENT_RENDER.scientificFindingCopy
        ? [...new Set([
          ...(Array.isArray(review.finding_codes) ? review.finding_codes : []),
          ...Object.values(review.remediation_buckets || {}).flatMap(codes => Array.isArray(codes) ? codes : []),
        ])].slice(0, 40).map(code => {
          const route = Object.entries(review.remediation_buckets || {})
            .find(([, codes]) => Array.isArray(codes) && codes.includes(code));
          const copy = window.AGENT_RENDER.scientificFindingCopy({ code, remediation_route: route && route[0] });
          return `<li data-gpi-review-finding="${esc(code)}"><strong>${esc(copy.title)}</strong><span>${esc(copy.detail)}</span></li>`;
        }).join('') : '';
      const icdSourceFinding = review && Array.isArray(review.finding_codes)
        && review.finding_codes.includes('HOST_ICD_SOURCE_UNVERIFIED');
      const icdSourceNotice = icdSourceFinding && window.AGENT_RENDER && window.AGENT_RENDER.scientificFindingCopy
        ? (() => { const copy = window.AGENT_RENDER.scientificFindingCopy({ code: 'HOST_ICD_SOURCE_UNVERIFIED' });
          return `<div class="gpi-confirmation-review-status"><strong>${esc(copy.title)}</strong><p>${esc(copy.detail)}</p></div>`; })() : '';
      const reviewStatus = confirmation.code === 'plan_scientific_changes_required'
        ? firstDecisionCopy
          ? `<div class="gpi-decision-evidence"><span>${esc(firstDecisionCopy.evidenceLabel)}</span><strong>${esc(firstDecisionCopy.evidenceStatus)}</strong><small>${esc(firstDecisionCopy.evidenceDetail)}</small></div><p class="gpi-decision-guidance">${esc(firstDecisionCopy.guidance)}</p>`
          : `<div class="gpi-confirmation-review-status"><strong>${esc(revisionBlocked
            ? tr('Candidate plan revision is blocked', '候选计划修订已暂停')
            : tr('EasyICU will revise the candidate plan before analysis', 'EasyICU 将在分析前修订候选计划'))}</strong><span>${esc(tr(
            `System plan repairs: ${remediationCounts.automatic}; independent evidence or review: ${remediationCounts.evidence}; unresolved analysis or data requirements: ${remediationCounts.runtime}.`,
            `${remediationCounts.automatic} 项属于系统计划修订；${remediationCounts.evidence} 项需要补充独立证据或人工审阅；${remediationCounts.runtime} 项分析或数据条件尚未落实。`,
          ))}</span>${reviewFindings ? `<ul>${reviewFindings}</ul>` : ''}${revisionBlocked ? `<p>${esc(tr(
            'Open the review details below to check the unresolved requirements. Generating the same plan again cannot supply missing data or independent evidence. Analysis stays paused.',
            '请先打开下方审阅详情，核对未解决的要求。重复生成计划不能补足数据或独立证据，分析保持暂停。',
          ))}</p>` : ''}</div>`
        : '';
      const preparation = (host.workflow() || {}).raw_preparation;
      const preparationOffer = ((host.workflow() || {}).host_decisions || {}).raw_preparation_review;
      const preparationReviewBusy = Boolean((host.workflow() || {}).raw_preparation_review_loading);
      const preparationScope = preparation && preparation.scope || {};
      const firstObservedStatusText = preparation && ({
        first_observed_preparing: tr('Preparing the private first-ICU coordinate. Research analysis has not started.', '正在准备私有首次 ICU 坐标，科研分析尚未开始。'),
        first_observed_complete: tr('The private first-ICU coordinate is ready. Research-data binding is not yet available; analysis has not started.', '私有首次 ICU 坐标已准备完成。科研数据绑定尚未接通，分析尚未开始。'),
        first_observed_stopped: tr('First-ICU coordinate preparation stopped; inspect the original task before retrying.', '首次 ICU 坐标准备已停止，请先检查原任务。'),
        first_observed_unavailable: tr('The original preparation status cannot be verified. Do not start a second task until it is resolved.', '无法核验原准备任务的状态；问题解决前请勿启动第二个任务。'),
      })[preparation.status];
      const firstObservedCanResume = Boolean(preparation && preparation.status === 'first_observed_unavailable'
        && preparation.recovery_session_id && preparationOffer
        && String((host.session() || {}).session_id || '') === String(preparation.recovery_session_id));
      const partialCsv = preparationScope.adapter_id === 'registered-csv-projection/1'
        && preparationScope.purpose === 'prepare_single_table_only'
        && preparationScope.source_identity && typeof preparationScope.source_identity.database === 'string'
        && typeof preparationScope.source_identity.registration_id === 'string'
        && typeof preparationScope.relative_file === 'string' && Array.isArray(preparationScope.columns)
        && preparationScope.columns.length > 0 && preparationScope.columns.every(column => typeof column === 'string' && column);
      const preparationFiles = preparation && preparation.scope && preparation.scope.dependencies
        && Array.isArray(preparation.scope.dependencies.files) ? preparation.scope.dependencies.files : [];
      const preparationRows = preparationFiles.map(file => `<li>${esc(String(file.table || ''))} · ${esc(String(file.path || ''))} · ${esc((Array.isArray(file.columns) ? file.columns : []).join(', '))} · ${esc(String(file.window || ''))}</li>`).join('');
      const partialCsvDetails = partialCsv ? `<p>${esc(tr('Registered source', '登记来源'))}: ${esc(preparationScope.source_identity.database)} / ${esc(preparationScope.source_identity.registration_id)}</p><p>${esc(tr('File', '文件'))}: ${esc(preparationScope.relative_file)}</p><p>${esc(tr('Output columns', '输出字段'))}: ${esc(preparationScope.columns.join(', '))}</p><p>${esc(tr('Preparation reads every row and every field of this file; only the listed columns are output. This is a single-table step, not a cohort or analysis.', '准备时会读取此文件的全部行和全部字段，仅输出上述字段。这只是单表步骤，不构成队列或研究分析。'))}</p>` : '';
      const firstObservedScope = preparationScope.adapter_id === 'eicu-demo-first-observed-single-hospital-adult/1'
        && preparationScope.purpose === 'prepare_only' && preparationScope.analysis_authorized === false
        && preparationScope.not_lifetime_first_icu === true && preparationScope.read_outcome_columns === false
        && preparationScope.population_definition === 'adult_first_observed_icu_in_single_visible_hospitalization'
        && Array.isArray(preparationScope.source_columns)
        && JSON.stringify(preparationScope.source_columns) === JSON.stringify(['patientunitstayid', 'uniquepid', 'patienthealthsystemstayid', 'unitvisitnumber', 'unittype', 'age']);
      const planScope = preparation && preparation.candidate_preparation_preview;
      const planScopeValid = firstObservedScope && planScope
        && planScope.schema_version === 'easyicu.candidate-preparation-preview/1'
        && planScope.complete === false && planScope.preparation_authorized === false
        && planScope.analysis_authorized === false && Array.isArray(planScope.step_inputs)
        && Array.isArray(planScope.population_needs) && Array.isArray(planScope.context_windows);
      const planInputRows = planScopeValid ? planScope.step_inputs.map(item =>
        `<li>${esc(item.step_id)} · ${esc(item.input_name)}${item.source_concept ? ` → ${esc(item.source_concept)}` : ` · ${esc(tr('source not verified', '来源未核实'))}`}${item.context_window ? ` · ${esc(item.context_window)}` : ''}</li>`).join('') : '';
      const planPopulationKinds = {
        first_observed_icu_single_hospital_adult: tr('First observable ICU in one hospitalization, adults', '一次可见住院中的成年患者首次可核实 ICU'),
        first_icu_stay: tr('First ICU stay per patient', '每位患者首次 ICU 入住'),
        first_icu_stay_per_hospitalization: tr('First ICU stay per hospitalization', '每次住院首次 ICU 入住'),
        age_years: tr('Age', '年龄'), icu_stay_hours: tr('ICU stay duration', 'ICU 住院时长'),
        measurement: tr('Measurement threshold', '测量值阈值'),
        diagnosis_codes: tr('Diagnosis codes', '诊断编码'),
        condition_present: tr('Condition present', '存在指定状态'),
        event_absent: tr('Event absent', '未发生指定事件'),
        alive_at: tr('Alive at the specified time', '指定时间仍存活'),
        not_typed: tr('Condition needs clarification', '条件尚待明确'),
      };
      const planPopulationRoles = { include: tr('Include', '纳入'), exclude: tr('Exclude', '排除') };
      const planPopulationRows = planScopeValid ? planScope.population_needs.map(item =>
        `<li>${esc(item.criterion_id)} · ${esc(planPopulationRoles[item.role] || item.role)} · ${esc(planPopulationKinds[item.kind] || item.kind)}${item.concepts && item.concepts.length ? ` · ${esc(item.concepts.join(', '))}` : ''}${item.measurement_summary ? ` · ${esc(item.measurement_summary)} ${esc(item.operator)} ${esc(item.value)} ${esc(item.unit || '')}` : ''}${item.diagnosis_system ? ` · ${esc(item.diagnosis_system)}: ${esc((item.diagnosis_codes || []).join(', '))}` : ''}${item.min_years != null ? ` · ${esc(tr('minimum age', '最小年龄'))} ${esc(item.min_years)}` : ''}${item.max_years != null ? ` · ${esc(tr('maximum age', '最大年龄'))} ${esc(item.max_years)}` : ''}${item.min_hours != null ? ` · ${esc(tr('minimum hours', '最短小时数'))} ${esc(item.min_hours)}` : ''}${item.max_hours != null ? ` · ${esc(tr('maximum hours', '最长小时数'))} ${esc(item.max_hours)}` : ''}${item.hours != null ? ` · ${esc(item.hours)} h` : ''}${item.window ? ` · ${esc(item.window.anchor)} [${esc(item.window.start_hours)}, ${esc(item.window.end_hours)}) h` : ''}${item.missing_policy ? ` · ${esc(tr('missing:', '缺失:'))} ${esc(item.missing_policy)}` : ''}</li>`).join('') : '';
      const planWindowRows = planScopeValid ? planScope.context_windows.map(item =>
        `<li>${esc(item.name)} · ${esc(item.anchor)} [${esc(item.start_hours)}, ${esc(item.end_hours)}) h</li>`).join('') : '';
      const planScopeBlockers = {
        candidate_dependency_closure_unverified: tr('All plan dependencies have not been established.', '尚未完整确认计划的全部依赖。'),
        candidate_source_read_closure_unverified: tr('The complete source tables and fields have not been verified.', '尚未核实全部来源表和读取字段。'),
        candidate_extraction_window_unverified: tr('The extraction windows have not been verified.', '尚未核实提取时间窗。'),
        candidate_coordinate_export_binding_unavailable: tr('The first-ICU coordinate is not yet bound to the new data package.', '首次 ICU 坐标尚未绑定到新数据包。'),
        candidate_step_input_binding_unverified: tr('At least one step input lacks a verified source binding.', '至少一个步骤输入尚未核实来源绑定。'),
      };
      const planBlockerRows = planScopeValid && Array.isArray(planScope.blockers) ? planScope.blockers.map(code =>
        `<li>${esc(planScopeBlockers[code] || tr('Another dependency remains unverified.', '还有依赖尚未核实。'))}</li>`).join('') : '';
      const exportInventory = planScopeValid && planScope.declared_export_inventory;
      const exportInventoryValid = exportInventory
        && exportInventory.schema_version === 'easyicu.declared-export-read-inventory/1'
        && exportInventory.all_manifest_files_will_be_snapshotted === true
        && exportInventory.file_contents_verified === false
        && exportInventory.preparation_authorized === false && exportInventory.analysis_authorized === false
        && Array.isArray(exportInventory.files) && Array.isArray(exportInventory.metadata_files);
      const exportInventoryRows = exportInventoryValid ? exportInventory.files.map(file =>
        `<li>${esc(file.module)} · ${esc(file.file)}</li>`).join('') : '';
      const exportInventoryDetails = exportInventoryValid ? `<details><summary>${esc(tr('Export files potentially read in full', '后续准备可能完整读取的导出文件'))}</summary><p>${esc(tr('If preparation is later authorized and the package passes validation, the native reader snapshots every file listed below, even when only selected columns are decoded. File contents, decoded columns, dependencies and storage costs remain unverified. No outcome data preparation is authorized.', '如果后续准备获授权且数据包通过校验，原生读取器会为下列全部文件建立完整快照，即使只提取其中部分列。文件内容、实际提取列、依赖和存储成本尚未核实，也尚未授权结局数据准备。'))}</p><ul>${exportInventoryRows}</ul><p>${esc(tr('Manifest-declared metadata files', '清单声明的元数据文件'))}: ${esc(exportInventory.metadata_files.join(', '))}</p></details>` : '';
      const readScope = planScopeValid && planScope.candidate_read_scope;
      const readScopeValid = readScope && readScope.schema_version === 'easyicu.candidate-research-read-scope/1'
        && readScope.complete === false && readScope.preparation_authorized === false && readScope.analysis_authorized === false
        && readScope.plan_dependencies && Array.isArray(readScope.plan_dependencies.required_source_concepts)
        && Array.isArray(readScope.undeclared_source_concepts) && readScope.typed_columns && Array.isArray(readScope.typed_columns.files)
        && /^[0-9a-f]{64}$/.test(String(planScope.candidate_read_scope_sha256 || ''));
      const readScopeRows = readScopeValid ? readScope.typed_columns.files.map(file => {
        const columns = Array.isArray(file.declared_columns) ? file.declared_columns.filter(item => readScope.plan_dependencies.required_source_concepts.includes(item.source_concept)) : [];
        return columns.length ? `<li>${esc(file.file)} · ${esc(columns.map(item => `${item.source_concept}: ${item.column}`).join(', '))} · ${esc(tr('identity', '身份字段'))}: ${esc(file.identity_column)} · ${esc(tr('time fields', '时间字段'))}: ${esc((file.time_columns || []).join(', ') || tr('none declared', '未声明'))}</li>` : '';
      }).join('') : '';
      const readScopeDetails = readScopeValid ? `<details><summary>${esc(tr('Declared candidate fields', '已声明的候选字段'))}</summary><p>${esc(tr('These metadata declarations do not prove data availability, complete reads, or authorization. Preparation remains blocked.', '这些元数据声明不能证明数据可用、读取范围完整或已有授权；数据准备仍被阻断。'))}</p><p>${esc(tr('Required source concepts', '所需来源概念'))}: ${esc(readScope.plan_dependencies.required_source_concepts.join(', '))}</p><ul>${readScopeRows}</ul><p>${esc(tr('Concepts not declared in metadata', '元数据未声明的概念'))}: ${esc(readScope.undeclared_source_concepts.join(', ') || tr('none', '无'))}</p><p>${esc(tr('Candidate scope digest', '候选范围摘要'))}: ${esc(planScope.candidate_read_scope_sha256)}</p></details>` : '';
      const planScopeDetails = planScopeValid ? `<details class="gpi-confirmation-data-status"><summary>${esc(tr('Candidate research inputs and windows', '候选研究计划的输入与时间窗'))}</summary><p>${esc(tr('These coordinates come from the reviewed plan and context. Source verification hashes the raw table without decoding patient rows. This preview cannot authorize research data preparation or analysis.', '以下坐标来自已核验的候选计划和研究上下文。核验来源时会计算原始表摘要，但不解析患者记录。此预览不能授权科研数据准备或分析。'))}</p><p>${esc(tr('Plan step inputs', '计划步骤输入'))}</p><ul>${planInputRows || `<li>${esc(tr('None recorded', '未记录'))}</li>`}</ul><p>${esc(tr('Population requirements', '人群条件'))}</p><ul>${planPopulationRows || `<li>${esc(tr('None recorded', '未记录'))}</li>`}</ul><p>${esc(tr('Context windows', '上下文时间窗'))}</p><ul>${planWindowRows || `<li>${esc(tr('None recorded', '未记录'))}</li>`}</ul>${exportInventoryDetails}${readScopeDetails}<p>${esc(tr('Still unverified', '尚未核实'))}</p><ul>${planBlockerRows}</ul></details>` : '';
      const firstObservedDetails = firstObservedScope ? `<p>${esc(tr('Source', '来源'))}: ${esc(preparationScope.source_id || preparationScope.database)} · ${esc(preparationScope.source_version || '')}</p><p>${esc(tr('The first verifiable ICU stay is retained only for adults with one visible hospitalization. Other hospitalizations and unverifiable identity, order, or age are excluded. This does not establish lifetime first ICU.', '仅保留一次可见住院且首次 ICU 可核实的成年患者；多次可见住院或身份、顺序、年龄无法核实的患者将被排除。这不能证明是终生首次 ICU。'))}</p><p>${esc(tr('Patient-table source fields', '患者表读取字段'))}: ${esc(preparationScope.source_columns.join(', '))}</p><p>${esc(tr('Only the six listed fields are selected, retained and used for comparison and cohort calculation; outcome columns are not analyzed. After approval, integrity checks may repeatedly read and hash the entire official archive and patient Parquet, and stream and parse the decompressed patient CSV; those files can contain other information including outcomes. This prepares a private coordinate and does not authorize outcome analysis. Research-data binding is not yet available.', '仅选择、保留并使用所列六个字段进行比较和人群计算，不分析结局列。批准后完整性核验可能多次读取并计算整个官方压缩包和患者 Parquet 文件的摘要，并流式解压和解析患者 CSV；这些文件可能包含结局等其他信息。本步骤只准备私有坐标，不授权结局分析；科研数据绑定尚未接通。'))}</p>` : '';
      const preparationCanReview = Boolean(preparationOffer && (partialCsv || preparationRows || firstObservedScope));
      const preparationRun = String((host.workflow() || {}).raw_preparation_candidate_run_id || '');
      const preparationAttempt = (host.workflow() || {}).raw_preparation_candidate_result;
      const firstObserved = preparationAttempt && preparationAttempt.first_observed_preparation_preview;
      const firstObservedPreview = firstObserved && firstObserved.population_definition === 'adult_first_observed_icu_in_single_visible_hospitalization'
        && firstObserved.preparation_authorized === false && firstObserved.analysis_authorized === false
        && Array.isArray(firstObserved.source_columns)
        ? `<details class="gpi-confirmation-data-status"><summary>${esc(tr('First observed ICU preparation preview', '首次可观察 ICU 数据准备预览'))}</summary><p>${esc(tr('The proposed adult subset retains the first verifiable ICU stay for patients with one visible hospitalization; patients with multiple visible hospitalizations or unverifiable identity, order or age are excluded. This does not establish a lifetime first ICU admission.', '拟纳入仅有一次可见住院且首次 ICU 可核实的成年患者；多次可见住院或身份、顺序、年龄无法核实的患者将被排除。这不能证明是终生首次 ICU。'))}</p><p>${esc(tr('Source fields', '来源字段'))}: ${esc(firstObserved.source_columns.join(', '))}</p><small>${esc(tr('Preparation and analysis are unavailable until the authorization, recovery and research delivery are connected. This preview reads no patient rows.', '准备授权、中断恢复和科研交付尚未接通，暂不能准备或分析；此预览不读取患者记录。'))}</small></details>` : '';
      const preparationBlockers = Array.isArray(preparationAttempt && preparationAttempt.blocker_codes) ? preparationAttempt.blocker_codes : [];
      const preparationReasons = {
        dependency_cohort_inputs_unknown: tr('The tables used to select patients have not been fully identified.', '尚未完整识别筛选患者所需的来源表。'),
        dependency_cohort_filters_unknown: tr('The inputs used by cohort filters have not been fully identified.', '尚未完整识别队列筛选所需的输入。'),
        dependency_partition_roster_unknown: tr('The complete set of source partitions is not known.', '尚未确认全部来源分区文件。'),
        dependency_schema_unavailable: tr('A declared source file or its schema could not be read.', '无法读取声明的来源文件或其字段结构。'),
        dependency_columns_missing: tr('A declared source file lacks required fields.', '声明的来源文件缺少所需字段。'),
        dependency_columns_unknown: tr('The required fields for a source table are not known.', '尚未确认来源表需要哪些字段。'),
        dependency_source_table_unknown: tr('A concept does not identify a configured source table.', '有概念尚未对应到配置中的来源表。'),
        dependency_partition_assigned_twice: tr('A source partition was declared more than once.', '同一来源分区被重复声明，需要先核对。'),
        dependency_source_callback_unknown: tr('A source callback may read additional inputs.', '来源回调可能还需要其他输入。'),
        dependency_derivation_callback_unknown: tr('A derived feature may read additional inputs.', '派生特征可能还需要其他输入。'),
        dependency_concept_unrecorded: tr('A requested concept has no recorded source mapping.', '有请求的概念缺少已记录的来源映射。'),
        dependency_context_concepts_unrecorded: tr('The source mapping does not cover every variable in the research context.', '来源映射尚未覆盖研究上下文中的全部变量。'),
        dependency_cohort_concepts_unrecorded: tr('The source mapping does not cover every concept used by the reviewed cohort criteria.', '来源映射尚未覆盖已审阅人群条件使用的全部概念。'),
        dependency_reviewed_window_missing: tr('The reviewed observation window is missing.', '科学审阅中缺少可核对的观察时间窗口。'),
        dependency_reviewed_window_too_large: tr('The reviewed observation window cannot yet be represented for this check.', '这次审阅的时间窗口暂无法用于准备范围检查。'),
      };
      const preparationReasonRows = [...new Set(preparationBlockers.map(code => Object.prototype.hasOwnProperty.call(preparationReasons, code) ? preparationReasons[code] : '').filter(Boolean))]
        .map(reason => `<li>${esc(reason)}</li>`).join('');
      const sourceCandidate = preparationAttempt && preparationAttempt.source_partition_candidate;
      const sourceFiles = sourceCandidate && Array.isArray(sourceCandidate.files) ? sourceCandidate.files : [];
      const candidateRows = sourceFiles.map(file => `<li>${esc(String(file.table || ''))} · ${esc(String(file.path || ''))} · ${esc((Array.isArray(file.columns) ? file.columns : []).join(', '))}</li>`).join('');
      const candidateMissing = sourceCandidate && Array.isArray(sourceCandidate.unmapped_variables)
        ? sourceCandidate.unmapped_variables.map(String).join(', ') : '';
      const identifiers = sourceCandidate && Array.isArray(sourceCandidate.identifier_candidates) ? sourceCandidate.identifier_candidates : [];
      const identifierRows = identifiers.map(item => `<li>${esc(String(item.variable || tr('No research variable bound', '未绑定研究变量')))} · ${esc(String(item.table || ''))} · ${esc(String(item.column || ''))}</li>`).join('');
      const partialProjection = preparationAttempt && preparationAttempt.partial_multitable_projection;
      const partialProjectionNote = partialProjection && partialProjection.partial_projection_only === true
        ? `<p>${esc(tr('Partial multi-table projection candidate only. The proposed operation stages entire input files and projects the listed fields for every row. It does not select a cohort, join tables, or calculate derived features. Its roster digest does not prove complete dependencies. Not available for approval or execution.', '仅为多表部分投影候选：拟暂存完整输入文件，并对全部行投影所列字段；不筛选队列、不关联表、不计算派生特征。清单摘要不能证明依赖完整，暂不可审批或执行。'))}</p>` : '';
      const candidatePreview = sourceCandidate && candidateRows
        ? `<details><summary>${esc(tr('Source file candidates', '来源文件候选'))}</summary><p>${esc(tr(
          'These are dictionary and local conversion-manifest candidates. File contents, source completeness, cohort, outcome and feature calculations are not verified; this does not authorize preparation or analysis. Source identity checks may hash files, without decoding patient rows.',
          '这些是字典和本地转换清单候选，文件内容、来源完整性、人群、结局及特征计算尚未核验；不授权数据准备或分析。核验来源可能计算文件摘要，但不解码患者行。',
        ))}</p>${partialProjectionNote}${candidateMissing ? `<p>${esc(tr('Variables without concept or identifier candidates', '未找到概念或标识列候选的变量'))}: ${esc(candidateMissing)}</p>` : ''}${identifierRows ? `<p>${esc(tr('Source-table identifier candidates match configuration and file schemas only; they do not establish research variable bindings, records, joins or derived identifiers.', '来源表标识列候选仅匹配配置和文件字段结构；不代表研究变量已绑定，未验证实际记录、表间关联或派生标识。'))}</p><ul>${identifierRows}</ul>` : ''}<ul>${candidateRows}</ul></details>` : '';
      const preparationBlockedText = preparationAttempt && preparationAttempt.status === 'error'
        ? tr('The check could not complete. Please retry.', '检查未能完成，请重试。')
        : preparationBlockers.includes('raw_preparation_source_unavailable') || preparationBlockers.includes('dependency_source_provenance_mismatch')
          ? tr('The registered source could not be confirmed for this review.', '无法确认这次审阅绑定的登记数据源。')
          : preparationBlockers.includes('dependency_scientific_review_missing') || preparationBlockers.includes('dependency_scientific_review_mismatch')
            ? tr('The current plan and its scientific review no longer match.', '当前计划与科学审阅记录不一致。')
            : firstObservedPreview ? tr('This population is not yet available for execution.', '该人群目前尚不能执行。')
            : tr('The complete source files or their dependencies could not be verified yet. Preparation remains unavailable.', '尚无法核验完整来源文件或读取依赖，暂时不能开始准备。');
      // A candidate check is independent of the host's in-flight job. Do not
      // show its stale blocked preview as the result of that starting job.
      const pendingPreparation = review && review.deferred_input_scope ? '' : firstObservedStatusText
        ? `<div class="gpi-confirmation-data-status"><strong>${esc(tr('First-ICU preparation', '首次 ICU 数据准备'))}</strong><small>${esc(firstObservedCanResume ? tr('The original approved preparation can be resumed. This reuses the same decision and task; it does not approve analysis.', '可继续原来已批准的准备任务，将沿用原决定和任务，不会批准科研分析。') : firstObservedStatusText)}</small>${firstObservedCanResume ? `<button type="button" class="btn sm" data-gpi-preparation-review="approved"${preparationReviewBusy ? ' disabled' : ''}>${esc(tr('Resume original preparation', '继续原准备任务'))}</button>` : ''}<button type="button" class="btn sm" data-gpi-preparation-status-refresh>${esc(tr('Refresh preparation status', '刷新准备状态'))}</button>${planScopeDetails}</div>`
        : confirmation.code === 'starting' && firstObservedPreview ? '' : preparation && preparation.status === 'awaiting_consumption_closure'
        ? `<details class="gpi-confirmation-data-status"><summary>${esc(tr('Proposed data preparation', '拟准备的数据范围'))}</summary><p>${esc(String(preparation.summary || ''))}</p>${partialCsvDetails}${firstObservedDetails}${planScopeDetails}${preparationRows ? `<ul>${preparationRows}</ul>` : ''}<small>${esc(preparationCanReview ? firstObservedScope ? tr(
          'Approval starts only this private coordinate preparation; research execution requires a separate reviewed plan and is not available from this step.',
          '批准后仅开始此私有坐标准备；科研执行需要另行审阅完整计划，当前不能从此步骤直接执行。',
        ) : partialCsv ? tr(
          'Approval starts this single-table preparation. Research analysis still requires separate approval.',
          '批准后将开始这项单表数据准备，研究分析仍需另行批准。',
        ) : tr(
          'Reviewing records this preparation scope only; analysis still requires separate approval.',
          '审阅只记录这份数据准备范围，研究分析仍需另行批准。',
        ) : partialCsv ? tr(
          'This single-table preparation is unavailable until interruption recovery and delivery are connected. Viewing the scope does not read data.',
          '单表准备的中断恢复和结果交付尚未接通，暂不能开始；查看范围不会读取数据。',
        ) : firstObservedScope ? tr(
          'This preparation is not available yet. Source verification hashes the raw table without decoding patient rows.',
          '这项准备目前不可用。核验来源会计算原始表摘要，但不解析患者记录。',
        ) : tr(
          'This proposal still needs its actual data reads verified. Preparation is not available yet; no data is read by viewing this proposal.',
          '这份提议还需要核验实际读取的数据范围，暂时不能开始准备；查看提议不会读取数据。',
        ))}</small>${preparationCanReview ? `<button type="button" class="btn sm" data-gpi-preparation-review="approved"${preparationReviewBusy ? ' disabled' : ''}>${esc(firstObservedScope ? tr('Approve private coordinate preparation', '批准私有坐标准备') : tr('Approve preparation scope', '批准准备范围'))}</button><button type="button" class="btn sm" data-gpi-preparation-review="rejected"${preparationReviewBusy ? ' disabled' : ''}>${esc(firstObservedScope ? tr('Reject private coordinate preparation', '拒绝私有坐标准备') : tr('Reject preparation scope', '拒绝准备范围'))}</button>` : ''}</details>`
        : preparationRun ? `<div class="gpi-confirmation-data-status"><strong>${esc(tr('Data preparation', '数据准备'))}</strong><small>${esc(preparationAttempt && ['blocked', 'error'].includes(preparationAttempt.status)
          ? preparationBlockedText
          : tr('Check proposed source files and fields without extracting patient records; source identity verification may hash files.', '检查拟用的来源文件和字段，不提取患者记录；核验来源时可能计算文件摘要。'))}</small>${preparationReasonRows ? `<ul>${preparationReasonRows}</ul>` : ''}${firstObservedPreview}${candidatePreview}<button type="button" class="btn sm" data-gpi-preparation-preview="${esc(preparationRun)}"${preparationAttempt && preparationAttempt.status === 'loading' ? ' disabled' : ''}>${esc(preparationAttempt && preparationAttempt.status === 'loading' ? tr('Checking…', '正在检查…') : tr('Check preparation scope', '检查准备范围'))}</button></div>` : '';
      const trialOwner = confirmation.trialCard ? window.EasyICU.guidedPi.optional('targetTrial') : null;
      const trialBody = trialOwner ? trialOwner.bodyHtml(host.workflow(), { tr, esc }) : '';
      const studyReadingsOwner = window.EasyICU.guidedPi.optional('studyReadings');
      const studyReadings = studyReadingsOwner ? studyReadingsOwner.notesHtml(host.workflow(), { tr, esc }) : '';
      // What the question asks of the plan under review, from its judgment or
      // the planning record (owner: screens-guided-pi-question-requirements.js).
      const questionOwner = window.EasyICU.guidedPi.optional('questionRequirements');
      const reviewedRecordRunId = String(review && review.run_id || '');
      const recordLabel = tr('View the question requirements', '查看题面要求');
      const questionNotes = questionOwner
        ? questionOwner.notesHtml(review, {
          tr,
          esc,
          // The record the block read, unless the card already links it.
          recordLink: artifact => reviewedRecordRunId
            && !(confirmation.reviewResources || []).some(resource => resource && resource.artifact === artifact)
            ? resourceButton({ kind: 'research_artifact', run_id: reviewedRecordRunId, artifact, label: recordLabel, media_type: 'application/json' }, recordLabel)
            : '',
        })
        : '';
      // The plan's exposure groupings in the study's words
      // (owner: screens-guided-pi-exposure-groups.js).
      const groupOwner = window.EasyICU.guidedPi.optional('exposureGroups');
      const groupNotes = groupOwner ? groupOwner.notesHtml(review, { tr, esc }) : '';
      const dataStatus = confirmation.dataStatus && !(review && review.deferred_input_scope)
        ? confirmation.compactApproval
          ? `<div class="gpi-confirmation-data-status is-compact"><strong>${esc(confirmation.dataStatus.title)}${confirmation.dataStatus.sourceLabel ? ` · ${esc(confirmation.dataStatus.sourceLabel)}` : ''}</strong><small>${esc(confirmation.dataStatus.detail)}</small></div>`
          : `<div class="gpi-confirmation-data-status"><strong>${esc(confirmation.dataStatus.title)}</strong>${confirmation.dataStatus.sourceLabel ? `<span>${esc(confirmation.dataStatus.sourceLabel)}</span>` : ''}<small>${esc(confirmation.dataStatus.detail)}</small></div>`
        : '';
      // The repeated-stay route the system chose on its own, as the host
      // states it for the plan under review; the card does not infer it.
      const repeatedStaysRoute = SYSTEM_DEFAULT_CARDS.has(confirmation.code) && review
        ? {
          patient_clustered: tr(
            'Every ICU stay is kept and uncertainty is clustered by patient. To study each patient’s first ICU stay instead, say so in the conversation.',
            '保留每次 ICU 入住，并按患者聚类计算不确定性。如果只想研究每位患者的首次 ICU 入住，请在对话里说明。',
          ),
          patient_clustered_per_hospitalization: tr(
            'Each hospitalization keeps its first ICU stay; one patient’s hospitalizations are clustered by patient for uncertainty.',
            '每次住院只保留首次 ICU 入住；同一患者的多次住院按患者聚类计算不确定性。',
          ),
        }[review.repeated_stays_system_default]
        : '';
      const repeatedStaysDefault = (repeatedStaysRoute
        ? `<div class="gpi-confirmation-data-status is-compact is-system-default"><strong>${esc(tr('Repeat ICU stays · system default', '重复 ICU 入住 · 系统默认'))}</strong><small>${esc(repeatedStaysRoute)}</small></div>`
        : SYSTEM_DEFAULT_CARDS.has(confirmation.code) ? firstStaySettingHtml(review) : '') + (SYSTEM_DEFAULT_CARDS.has(confirmation.code) || confirmation.code === 'question_requirement_not_covered' ? unlistedPopulationHtml(review) : '');
      const flowSteps = Array.isArray(confirmation.flowSteps) && confirmation.flowSteps.length
        ? `<div class="gpi-confirmation-flow-overview">
            <div class="gpi-confirmation-flow-heading"><strong>${esc(confirmation.flowTitle || tr('What happens next', '接下来会发生什么'))}</strong><span>${esc(confirmation.flowHint || tr('Process preview · no action needed yet', '流程预览 · 现在无需操作'))}</span></div>
            <ol class="gpi-confirmation-flow">${confirmation.flowSteps.map((step, index) => `<li${index === 0 ? ' class="is-current"' : ''}><span>${index + 1}</span><div><b>${esc(step)}</b>${index === 0 && confirmation.flowCurrent ? `<em>${esc(confirmation.flowCurrent)}</em>` : ''}</div></li>`).join('')}</ol>
          </div>`
        : '';
      const decisionRationale = firstDecisionCopy
        ? `<p class="gpi-decision-rationale"><strong>${esc(tr('Why this decision is required', '为什么现在需要选择'))}</strong><span>${esc(firstDecisionCopy.technicalEvidence || (firstDecisionItem && firstDecisionItem.evidence) || '')}</span><span>${esc(firstDecisionCopy.technicalRemediation || (firstDecisionItem && firstDecisionItem.remediation) || '')}</span></p>`
        : '';
      const reviewMaterials = reviewResources
        ? confirmation.code === 'plan_scientific_changes_required'
          ? `<details class="gpi-confirmation-resources"><summary>${esc(tr('View rationale and complete evidence', '查看理由与完整证据'))}</summary>${decisionRationale}<div>${reviewResources}</div></details>`
          : confirmation.code === 'failed_pipeline_requires_fresh_plan'
            ? `<details class="gpi-confirmation-resources is-historical"><summary>${esc(confirmation.reviewMaterialsTitle)} · ${reviewResourceButtons.length}</summary><div>${reviewResources}</div></details>`
          : `<div class="gpi-confirmation-resources is-expanded"><strong>${esc(confirmation.reviewMaterialsTitle || (confirmation.compactApproval ? tr('Quick review', '快速审阅') : tr('View the plan and references', '查看计划与依据')))}</strong><div>${reviewResourceButtons[0] || ''}${confirmation.compactApproval ? `<button class="gpi-resource-link" type="button" data-gpi-confirm-preview-data>${esc(tr('Data readiness check', '数据准备检查'))}</button>` : ''}${reviewResourceButtons.slice(1).join('')}</div></div>`
        : '';
      const compactOtherAction = confirmation.compactApproval && confirmation.rejectMessage
        ? `<details class="gpi-confirmation-more"><summary>${esc(tr('Other actions', '其他操作'))}</summary><button type="button" data-gpi-confirm-reject>${esc(confirmation.reject)}</button></details>`
        : '';
      const planConversation = planPreview && (
        confirmation.compactApproval
        || confirmation.showPlanPreview
        || confirmation.code === 'plan_scientific_changes_required'
      )
        ? planConversationHtml(planPreview)
        : '';
      const deliveryConflict = ['first_result_delivery_requires_article', 'host_delivery_request_ambiguous'].includes(confirmation.code);
      const displayedTitle = !deliveryConflict && review && review.deferred_input_scope
        ? scopeRejected ? tr('The plan’s data-read scope is not verified', '计划的数据读取范围尚未核验')
          : tr('Review the complete plan and data-read scope', '审阅完整计划与数据读取范围')
        : firstDecisionCopy ? firstDecisionCopy.cardTitle : confirmation.title;
      const displayedNote = !deliveryConflict && review && review.deferred_input_scope ? ''
        : firstDecisionCopy ? firstDecisionCopy.context : confirmation.note;
      const profileName = String(review && review.submission_profile_ref || '').split('/')[0];
      const desktopProfile = ['desktop_first_result_dev', 'desktop_first_result_live_pubmed_dev'].includes(profileName)
        ? `<p class="gpi-confirmation-profile">${esc(tr('This run produces analysis tables and figures, not a manuscript.', '本次只生成分析表格和图形，不写论文。'))}</p>`
        : '';
      const populationPreparation = populationPreparationHtml(confirmation.populationPreparation);
      const populationAcceptance = populationAcceptanceHtml(((host.workflow() || {}).plan_review_summary || {}).population_acceptance);
      const reviewedPopulation = hostStatedPopulationHtml(review && review.host_stated_population, review && review.population_first_stay_dropped) + reviewedPopulationSpecHtml(review && review.reviewed_population_spec);
      const deferredInputScope = deferredInputScopeHtml(review && review.deferred_input_scope);
      // index.html always loads this owner (static contract); harnesses that
      // load the confirmation alone simply show no database card.
      const adjustmentOwner = window.EasyICU.guidedPi.optional('sourceAdjustments');
      const sourceAdjustments = adjustmentOwner
        ? adjustmentOwner.render(((host.workflow() || {}).plan_review_summary || {}).source_adjustments) : '';
      const planActions = window.EasyICU.guidedPi.optional('planActions');
      const deliverables = planActions?.deliverablesField?.(review && review.deliverables, {
        tr, esc, disabled: host.busy(),
      }) || '';
      const failureNotice = latestAttemptFailureHtml();
      // Host-resolved covariate columns stay visible (and marked unreviewed) until the researcher checks them.
      const hostBindingsOwner = window.EasyICU.guidedPi.optional('planDecisions');
      const hostBindings = hostBindingsOwner && typeof hostBindingsOwner.hostDerivedBindingsHtml === 'function'
        ? hostBindingsOwner.hostDerivedBindingsHtml(review, { tr, esc })
        : '';
      const decisionActions = firstDecisionCopy && Array.isArray(firstDecisionCopy.options)
        ? firstDecisionCopy.options.map(option => `<button class="gpi-decision-option" type="button" data-gpi-plan-decision-code="${esc(String(firstDecisionItem && firstDecisionItem.code || ''))}" data-gpi-plan-decision-option="${esc(option.optionId)}"${firstDecisionCopy.cardSha256 ? ` data-gpi-plan-decision-card="${esc(firstDecisionCopy.cardSha256)}"` : ''}><strong>${esc(option.label)}</strong><span>${esc(option.effect)}</span>${option.requirement ? `<small>${esc(option.requirement)}</small>` : ''}</button>`).join('')
        : '';
      const timingAlternatives = timingAlternativesHtml(firstDecisionCopy);
      // Forward actions of the review (typed options for further findings, and the
      // blockers a revision cannot close) so a stopped plan card never ends without a way on.
      const planDecisionsOwner = window.EasyICU.guidedPi.optional('planDecisions');
      const forwardActions = !timingAlternatives && planDecisionsOwner && typeof planDecisionsOwner.forwardActionsHtml === 'function'
        && ['plan_scientific_changes_required', 'agent_plan_revision_nonconvergent', 'question_requirement_not_covered'].includes(confirmation.code)
        ? planDecisionsOwner.forwardActionsHtml(review, { tr, esc, disabled: host.busy() })
        : '';
      const { readiness, retryPlanRevision } = confirmation;
      const stopEdits = (confirmation.stopEdits || []).map(action => {
        const copy = stopActionCopy(action, tr);
        const shellOwned = opensNewProject(action) ? ' data-project-new' : '';
        return copy ? `<button class="btn sm" type="button" data-gpi-stop-review data-gpi-stop-action="${esc(action.action_id)}" data-gpi-stop-workflow="${esc(confirmation.code)}"${shellOwned}>${esc(copy.label)}</button>` : '';
      }).join('');
      const showPrimaryAction = !readiness?.connect && (retryPlanRevision || !confirmation.nonApprovable);
      const editPrimary = !readiness?.connect && !showPrimaryAction
        && (confirmation.primaryEdit || confirmation.clarification || confirmation.code === 'plan_scientific_changes_required');
      const primaryLabel = retryPlanRevision ? confirmation.retryLabel : confirmation.approve;
      const primaryDisabled = confirmation.approveDisabled ? ' disabled' : '';
      // A review no automatic revision can close still returns to the conversation (S1572).
      const conversationOnly = confirmation.nonApprovable && !decisionCount && !icdSourceFinding && !retryPlanRevision
        && ['plan_scientific_changes_required', 'agent_plan_revision_nonconvergent'].includes(confirmation.code);
      const showEdit = !decisionActions && (!confirmation.hideEdit || conversationOnly)
        && (confirmation.code !== 'plan_scientific_changes_required' || decisionCount || icdSourceFinding || conversationOnly);
      const conversationOnlyNote = conversationOnly ? `<p class="gpi-confirmation-reason">${esc(confirmation.code === 'agent_plan_revision_nonconvergent'
        ? tr('Automatic revision has stopped and cannot run again from here; describe the change you want in the conversation.', '自动修订已停止，这里无法再次发起；请在对话中说明你要做的修改。')
        : tr('No automatic plan revision can resolve these review findings; describe the change you want in the conversation.', '这些审阅问题无法通过自动修订计划解决，请在对话中说明你要做的修改。'))}</p>` : '';
      const hasRecovery = showEdit || stopEdits || decisionActions || forwardActions || readiness?.connect || (showPrimaryAction && !primaryDisabled);
      return `${planConversation}<section class="gpi-confirmation${confirmation.code === 'plan_scientific_changes_required' ? ' is-science-review' : ''}${confirmation.compactApproval ? ' is-plan-approval' : ''}"${hasRecovery ? ' data-gpi-review-recovery' : ''}${confirmation.clarification ? ' data-gpi-clarification' : ''} aria-label="${tr('Workflow confirmation required', '需要确认科研流程')}">
        <span class="gpi-confirmation-icon" aria-hidden="true">${iconHtml('shield', 17)}</span>
        <div class="gpi-confirmation-body">${failureNotice}<strong>${esc(displayedTitle)}</strong>${confirmation.reason && !firstDecisionCopy ? `<p class="gpi-confirmation-reason">${esc(confirmation.reason)}</p>` : ''}${displayedNote ? `<small>${esc(displayedNote)}</small>` : ''}${conversationOnlyNote}${desktopProfile}${reviewedPopulation}${deferredInputScope}${populationPreparation}${populationAcceptance}${sourceAdjustments}${deliverables}${hostBindings}${flowSteps}${dataStatus}${pendingPreparation}${repeatedStaysDefault}${icdSourceNotice}${reviewStatus}${studyReadings}${trialBody}${groupNotes}${questionNotes}${reviewMaterials}${compactOtherAction}</div>
        <div class="gpi-confirmation-actions${decisionActions ? ' has-decision-options' : ''}">
          ${confirmation.dataStatus && !confirmation.compactApproval ? `<button class="btn sm" type="button" data-gpi-confirm-preview-data>${esc(tr('Preview analysis data', '先预览分析数据'))}</button>` : ''}
          ${decisionActions || timingAlternatives || forwardActions || stopEdits || (confirmation.newProject ? `<button class="btn primary sm" type="button" data-project-new>${esc(confirmation.editLabel)}</button>` : showEdit ? `<button class="btn ${editPrimary ? 'primary ' : ''}sm" type="button" data-gpi-confirm-edit>${conversationOnly ? esc(tr('Request changes (back to the conversation)', '提出修改（回到对话）')) : confirmation.editLabel ? esc(confirmation.editLabel) : icdSourceFinding && !decisionCount ? tr('Change cohort', '修改人群') : confirmation.code === 'plan_scientific_changes_required' ? tr('Answer this question', '回答这个问题') : confirmation.code === 'provider_ready_to_generate_plan' ? tr('Add research requirements', '我想先补充研究要求') : confirmation.code === 'failed_pipeline_execution_retry_available' ? tr('Generate a fresh research plan', '重新生成研究计划') : confirmation.compactApproval ? tr('Change plan', '修改计划') : tr('Request changes', '提出修改')}</button>` : '')}
          ${decisionActions ? timingAlternatives : ''}
          ${!decisionActions && forwardActions ? `<button class="btn sm" type="button" data-gpi-confirm-edit>${esc(tr('Request changes (back to the conversation)', '提出修改（回到对话）'))}</button>` : ''}
          ${decisionActions && icdSourceFinding ? `<button class="btn sm" type="button" data-gpi-confirm-edit>${esc(tr('Change cohort', '修改人群'))}</button>` : ''}
          ${decisionActions && !icdSourceFinding && firstDecisionCopy && firstDecisionCopy.allowEdit ? `<button class="btn sm" type="button" data-gpi-confirm-edit>${esc(String(firstDecisionItem && firstDecisionItem.code || '') === 'ADJUSTMENT_SET_NOT_USER_CONFIRMED' ? tr('Request plan changes', '提出计划修改') : tr('Choose another approach', '选择其他方案'))}</button>` : ''}
          ${confirmation.exposureArrangement ? confirmation.exposureArrangement.alternatives.map(option => `<button class="btn sm" type="button" data-gpi-exposure-arrangement="${esc(option.id)}"${primaryDisabled}>${esc(option.label)}</button>`).join('') : ''}
          ${confirmation.rejectMessage && !confirmation.compactApproval ? `<button class="btn sm" type="button" data-gpi-confirm-reject>${esc(confirmation.reject)}</button>` : ''}
          ${readiness ? `<small role="status" data-gpi-run-readiness>${esc(readiness.reason)}</small>${readiness.connect ? `<button class="btn primary sm" type="button" data-gpi-config>${esc(tr('Check connection', '检查连接'))}</button>` : ''}` : ''}
          ${showPrimaryAction ? `<button class="btn primary sm" type="button" data-gpi-confirm-action${primaryDisabled}>${esc(primaryLabel)}</button>` : ''}
        </div>
      </section>`;
    }

    function localizedAuthorizationDecisionCopy(item) {
      const code = String((item && item.code) || '');
      if (code === 'SURVIVAL_LANDMARK_OWNER_NOT_SEALED' && item.decision_context && item.decision_context.card_sha256) {
        return survivalLandmarkDecisionCopy(item);
      }
      if (code === 'POST_BASELINE_EXPOSURE_TIMING_NOT_CLOSED') {
        const context = item && item.decision_context && typeof item.decision_context === 'object'
          ? item.decision_context : {};
        const isFixed24hLandmark = String(context.timing_profile || '') === 'fixed_24h_landmark';
        if (!isFixed24hLandmark) {
          const exposureLabel = String(
            window.EU_LANG === 'zh'
              ? context.exposure_label_zh || context.primary_exposure_materialized || tr('the exposure', '当前暴露')
              : context.exposure_label_en || context.primary_exposure_materialized || tr('the exposure', '当前暴露')
          );
          const selectedTimeZero = String(context.time_zero || '').trim();
          return runnableTimingCard(context, exposureLabel, {
            cardTitle: tr(
              `Choose how ${exposureLabel} should align with mortality follow-up`,
              `请选择 ${exposureLabel} 与死亡随访的时间对齐方式`,
            ),
            context: tr(
              `The reviewed plan classifies ${exposureLabel} after ICU admission but does not bind an executable fixed landmark. Analysis remains paused.`,
              `当前计划在入 ICU 后判定 ${exposureLabel}，但尚未绑定可执行的固定 landmark；分析仍处于暂停状态。`,
            ),
            evidenceLabel: tr('Current plan evidence', '当前计划证据'),
            evidenceStatus: selectedTimeZero || tr(
              'Post-admission exposure classification',
              '暴露在入 ICU 后完成判定',
            ),
            evidenceDetail: tr(
              'Starting mortality follow-up at ICU admission would give patients unequal opportunity to be classified as exposed.',
              '若死亡随访从入 ICU 当刻开始，不同患者获得暴露判定的机会并不相同。',
            ),
            guidance: tr(
              'Recommended for the current package: keep the analysis descriptive. This preserves prevalence and absolute mortality-risk results without claiming a time-aligned adjusted association. A time-varying analysis requires a newly governed timestamped extraction.',
              '对当前数据包，建议先保留描述性分析：仍可报告患病率和分组后的绝对死亡风险，但不声称已完成时间对齐的调整关联。若采用时变分析，需要重新准备受治理的带时间戳数据。',
            ),
            technicalEvidence: String((item && item.evidence) || ''),
            technicalRemediation: String((item && item.remediation) || ''),
            allowEdit: true,
            options: [
              {
                optionId: 'descriptive_only',
                label: tr('Keep this version descriptive (recommended)', '当前版本仅保留描述性分析（推荐）'),
                effect: tr(
                  `Report ${exposureLabel} prevalence and mortality risk by exposure group.`,
                  `报告 ${exposureLabel} 的比例及按暴露分组的死亡绝对风险。`,
                ),
                requirement: tr(
                  'Does not claim a time-aligned adjusted association.',
                  '不声称已得到时间对齐后的调整关联。',
                ),
              },
              {
                optionId: 'time_varying_reextract',
                label: tr('Re-extract for a time-varying analysis', '重新提取并采用时变分析'),
                effect: tr(
                  `Update ${exposureLabel} status over time and retain early events.`,
                  `随时间更新 ${exposureLabel}，并保留早期事件。`,
                ),
                requirement: tr(
                  'Requires a new governed extraction with verified timestamps.',
                  '需要重新提取并核验带时间戳的数据。',
                ),
              },
            ],
          });
        }
        const exposureLabel = String(
          window.EU_LANG === 'zh'
            ? context.exposure_label_zh || tr('the exposure', '当前暴露')
            : context.exposure_label_en || tr('the exposure', '当前暴露')
        );
        return {
          cardTitle: tr(
            `Choose how the first-24-hour ${exposureLabel} window should align with mortality follow-up`,
            `请选择首 24 小时${exposureLabel}窗口如何与死亡随访对齐`,
          ),
          context: tr(
            `${exposureLabel} is classified from ICU hours 0–24, so adjusted mortality follow-up needs an explicit time design.`,
            `${exposureLabel}由入 ICU 后 0–24 小时的信息判定，因此调整后死亡关联必须明确时间设计。`,
          ),
          evidenceLabel: tr('Current plan evidence', '当前计划证据'),
          evidenceStatus: String(context.time_zero || '').trim() || tr(
            'Exposure window: ICU admission to 24 hours',
            '暴露窗：入 ICU 后 0–24 小时',
          ),
          evidenceDetail: tr(
            'Patients with an event before hour 24 cannot contribute a complete fixed-window exposure, while survivors have the full classification opportunity.',
            '24 小时前发生结局的患者无法贡献完整的固定窗口暴露，而存活者拥有完整的分级机会。',
          ),
          guidance: tr(
            'Recommended for the current fixed-window plan: use a 24-hour landmark. It preserves the selected exposure definition and starts outcome follow-up only after exposure classification is complete.',
            '当前固定窗口计划推荐采用 24 小时 landmark：保留既定暴露定义，并在暴露分级完成后才开始结局随访。',
          ),
          technicalEvidence: String((item && item.evidence) || ''),
          technicalRemediation: String((item && item.remediation) || ''),
          options: [
            {
              optionId: 'landmark_24h',
              label: tr('Use a 24-hour landmark (recommended)', '采用 24 小时 landmark（推荐）'),
              effect: tr('Estimate the association from hour 24 among patients alive then.', '仅在 24 小时仍存活者中，从第 24 小时开始估计关联。'),
              requirement: tr('Uses the current fixed-window exposure and excludes events before the landmark.', '使用当前固定窗口暴露；排除 landmark 前发生的结局。'),
            },
            {
              optionId: 'descriptive_only',
              label: tr('Keep this version descriptive', '当前版本仅保留描述性分析'),
              effect: tr(`Show ${exposureLabel} and outcome distributions without a time-aligned adjusted claim.`, `展示${exposureLabel}和结局分布，不提出时间对齐后的调整关联。`),
              requirement: tr('Keeps early events but does not answer the adjusted association question.', '保留早期结局，但不能回答调整后的关联问题。'),
            },
            {
              optionId: 'time_varying_reextract',
              label: tr('Re-extract for a time-varying model', '重新提取并采用时变模型'),
              effect: tr(`Retain early events and update ${exposureLabel} over time.`, `保留早期结局，并随时间更新${exposureLabel}。`),
              requirement: tr('Requires a new governed extraction with verified timestamps.', '需要重新提取并核验带时间戳的数据。'),
            },
          ],
        };
      }
      if (code === 'ADJUSTMENT_SET_NOT_USER_CONFIRMED') {
        const rawCovariates = Array.isArray(item && item.proposed_covariates)
          ? item.proposed_covariates.map(value => String(value || '').trim()).filter(Boolean)
          : [];
        const labels = { age: tr('age', '年龄'), sex: tr('sex', '性别') };
        const roster = rawCovariates.map(value => labels[value] || value).join(' + ');
        return {
          cardTitle: tr('Review and confirm the candidate plan', '审阅并确认候选研究计划'),
          context: tr(
            'Review this plan as a whole. Confirming it accepts the proposed baseline set; request changes if any part of the plan needs revision. Analysis remains paused.',
            '请整体审阅这份计划。确认后会一并采用建议的基线调整变量；若计划任一部分需要调整，请提出修改。当前尚未开始分析。',
          ),
          evidenceLabel: tr('Baseline adjustment proposed in this plan', '本计划建议的基线调整变量'),
          evidenceStatus: roster || tr('No executable roster was found', '未找到可执行的调整变量清单'),
          evidenceDetail: tr(
            'These variables are available at ICU admission and were proposed to reduce baseline confounding; they do not remove unmeasured confounding.',
            '这些变量在入 ICU 时已可获得，用于减少基线混杂；仍不能消除未测量混杂。',
          ),
          guidance: tr(
            'You do not need to configure model inputs one by one. Confirm the whole plan when it answers your question; request a plan revision if its population, exposure, outcome, or adjustment approach is unsuitable.',
            '无需逐项配置模型输入。若这份计划能回答你的问题，请整体确认；如研究人群、暴露、结局或调整思路不合适，再提出计划修改。',
          ),
          technicalEvidence: tr(
            'The plan selected an exact adjustment set from candidate variables, but that set was not yet confirmed as the prespecified model input.',
            '计划已从候选变量中选出明确的调整集，但这组变量尚未被确认为预设模型输入。',
          ),
          technicalRemediation: tr(
            'Confirming the candidate plan saves its proposed baseline set in a new StudyContext revision before analysis. A requested change returns the plan to EasyICU for revision.',
            '确认候选计划会先将其建议的基线变量保存到新的 StudyContext 修订版；如提出修改，则由 EasyICU 修订计划。',
          ),
          allowEdit: true,
          options: rawCovariates.length ? [{
            optionId: 'accept_proposed_adjustment',
            label: tr('Confirm this candidate plan (recommended)', '确认这份候选计划（推荐）'),
            effect: roster,
            requirement: tr(
              'The displayed baseline set is saved as the exact adjustment set for the revised plan.',
              '计划中显示的基线变量将作为修订计划的确定调整变量保存。',
            ),
          }] : [],
        };
      }
      if (code === 'REPEATED_STAY_IDENTITY_UNAVAILABLE') return {
        cardTitle: tr(
          'Choose the study target for repeated ICU stays',
          '请选择重复 ICU 入住的研究目标',
        ),
        context: tr(
          'This choice changes the study population and statistical model. Analysis remains paused.',
          '这个选择会改变研究人群与统计模型；目前尚未开始分析。',
        ),
        evidenceLabel: tr('Current data evidence', '当前数据证据'),
        evidenceStatus: tr(
          'Repeated-patient frequency is unknown',
          '重复患者比例未知',
        ),
        evidenceDetail: tr(
          'The candidate plan has an ICU-stay identifier but no authorized patient identifier, so it cannot count repeated patients yet.',
          '候选计划只有 ICU stay 标识，尚无获授权的患者标识，因此现在不能计算重复患者数量。',
        ),
        guidance: tr(
          'There is no unconditional default. A first-stay study needs a newly prepared package with verified patient or first-stay coordinates. To continue with every ICU stay, switch the cohort and use patient-clustered uncertainty.',
          '这里没有无条件默认答案。若研究首次 ICU 入住，需要重新准备带有已核验患者／首次入住坐标的数据包；若研究每次 ICU 入住，则切换队列并按患者聚类。',
        ),
        technicalEvidence: tr(
          'Research Agent blocked the plan because repeated ICU stays cannot be ruled out or handled from the current stay-only identity.',
          'Research Agent 已阻断计划：当前只有 stay 级身份，无法排除或处理同一患者的多次 ICU 入住。',
        ),
        technicalRemediation: tr(
          'Execution must first obtain an authorized patient mapping or a trusted first-stay/readmission indicator.',
          '执行前必须先取得获授权的患者映射，或可信的首次入住／再入院标记。',
        ),
        allowEdit: true,
        options: [
          {
            optionId: 'all_icu_stays_clustered',
            label: tr('Use every ICU stay with patient clustering', '采用每次 ICU 入住并按患者聚类'),
            effect: tr('Retains later stays; the model must address within-patient dependence.', '保留后续入住；模型必须处理患者内相关性。'),
            requirement: tr('EasyICU will materialize verified patient grouping and use patient-clustered uncertainty.', 'EasyICU 将核验患者分组，并采用按患者聚类的稳健方差。'),
          },
        ],
      };
      if (code === 'REQUIRED_SENSITIVITY_IS_PROTOCOL_ONLY') return {
        cardTitle: tr(
          'Choose whether to keep the confirmed robustness analyses',
          '是否保留已确认的稳健性分析？',
        ),
        context: tr(
          'The current study configuration already requests these analyses. Analysis remains paused until the revised plan can execute them.',
          '当前研究配置已经要求这些分析；修订后的计划能执行它们之前，分析保持暂停。',
        ),
        evidenceLabel: tr('Current study evidence', '当前研究依据'),
        evidenceStatus: tr(
          'Confirmed analyses are not all executable in this candidate plan',
          '候选计划尚未完整执行已确认分析',
        ),
        evidenceDetail: localizedDecisionEvidence(item),
        guidance: tr(
          'Keeping them is recommended because it preserves the question and the outputs already confirmed by the researcher.',
          '建议保留：这样不会改变研究问题，也不会删减研究者已经确认的输出。',
        ),
        technicalEvidence: String((item && item.evidence) || ''),
        technicalRemediation: String((item && item.remediation) || ''),
        allowEdit: true,
        options: [
          {
            optionId: 'keep_executable_sensitivities',
            label: tr('Keep and execute them (recommended)', '保留并执行（推荐）'),
            effect: tr(
              'EasyICU revises the plan to execute every confirmed analysis.',
              'EasyICU 修订计划并执行全部已确认分析。',
            ),
            requirement: tr(
              'The revised plan will pause again for review before analysis.',
              '修订完成后会再次停下审核，不会直接开始分析。',
            ),
          },
        ],
      };
      // The host lists only the outcomes this source can bind as a typed
      // endpoint; a free-text answer stays available through "choose another".
      const endpointOptions = code === 'OUTCOME_DEFINITION_UNRESOLVED'
        && item && item.decision_context && Array.isArray(item.decision_context.endpoint_options)
        ? item.decision_context.endpoint_options.filter(row => row && row.concept)
        : [];
      if (code === 'OUTCOME_DEFINITION_UNRESOLVED' && item && item.decision_context
          && item.decision_context.endpoint_definition_unavailable) {
        const finding = window.AGENT_READER_VOCAB && window.AGENT_READER_VOCAB.finding(code);
        return {
          cardTitle: finding ? finding.title : tr('The primary outcome is not fully defined', '主要结局的定义不完整'),
          context: tr(
            'The outcome this question asks about cannot be analysed until its definition is complete; no other outcome stands in for it.',
            '所问结局的定义补全前无法分析，不会用其他结局代替。',
          ),
          evidenceDetail: localizedDecisionEvidence(item),
          options: [],
        };
      }
      if (endpointOptions.length) return {
        cardTitle: tr('Choose the primary endpoint', '请选择本研究的主要结局'),
        context: localizedAuthorizationQuestion(item),
        evidenceLabel: tr('Current review evidence', '当前审阅证据'),
        evidenceStatus: tr('The plan has no bound endpoint yet', '计划尚未绑定主要结局'),
        evidenceDetail: localizedDecisionEvidence(item),
        guidance: tr(
          'Only endpoints this data source can bind are listed. Your choice is saved to the study and a revised candidate plan is generated; analysis stays paused for review.',
          '这里只列出当前数据源能绑定的结局。选择后写入研究配置并重新生成候选计划；分析仍会停下供你审核。',
        ),
        technicalEvidence: String((item && item.evidence) || ''),
        technicalRemediation: String((item && item.remediation) || ''),
        allowEdit: true,
        options: endpointOptions.map(row => ({
          optionId: String(row.concept),
          label: tr(String(row.label_en || row.concept), String(row.label_zh || row.label_en || row.concept)),
          effect: tr('Use as the primary outcome', '设为主要结局'),
          requirement: '',
        })),
      };
      const itemOptions = item && item.decision_context && Array.isArray(item.decision_context.options)
        ? item.decision_context.options : [];
      // Every option only starts a revised study version: nothing here is answered yet.
      const revisionOnly = itemOptions.length > 0 && itemOptions.every(option => option && option.kind === 'prefill');
      return {
        cardTitle: revisionOnly
          ? tr('This plan needs a change to the study before it can run', '这份计划需要先调整研究设置才能运行')
          : tr('The plan needs one answer before it can be revised', '计划还需回答 1 个问题才能修订'),
        context: localizedAuthorizationQuestion(item),
        evidenceLabel: tr('Current review evidence', '当前审阅证据'),
        evidenceStatus: revisionOnly
          ? tr('Choose how to proceed', '请选择处理方式')
          : tr('One user decision remains', '还需 1 项用户决定'),
        evidenceDetail: localizedDecisionEvidence(item),
        guidance: revisionOnly
          ? tr('Pick a way forward; analysis stays paused until the plan is revised.', '请选择一种处理方式；计划修订前分析保持暂停。')
          : tr('Your answer will be saved in a revised plan; analysis remains paused.', '你的回答会写入修订后的计划；分析仍保持暂停。'),
        technicalRemediation: String((item && item.remediation) || ''),
      };
    }


    function planChangeDraft() {
      const workflow = host.workflow() || {};
      if (workflow.next_action_code === 'study_primary_outcome_confirmation_required') return tr(
        'Primary outcome: ', '主要结局：',
      );
      if (['first_result_delivery_requires_article', 'host_delivery_request_ambiguous'].includes(workflow.next_action_code)) return tr(
        'I want to revise the requested deliverables for this run: ', '我想修改本次任务的交付要求：',
      );
      const findingCodes = (workflow.plan_review_summary || {}).finding_codes;
      if (workflow.next_action_code === 'plan_icd_source_unverified'
          || (Array.isArray(findingCodes) && findingCodes.includes('HOST_ICD_SOURCE_UNVERIFIED'))) return stopActionCopy({ kind: 'edit_study', params: { field: 'cohort' } }, tr).draft;
      if (['study_family_database_out_of_scope', 'study_family_reading_disagreement'].includes(workflow.next_action_code)) {
        return stopActionCopy({ kind: 'rephrase_in_scope' }, tr).draft;
      }
      if (['bound_export_cohort_mismatch', 'demo_planning_source_reconfirm_required'].includes(workflow.next_action_code)
        || (workflow.next_action_code === 'plan_execution_upgrade_required' && workflow.execution_input_available === false)) return tr(
        'I confirm data extraction for this study’s current cohort to build this study’s data package.',
        '我确认：按本研究现有的人群条件进行数据提取，生成本研究的数据包。',
      );
      const trial = window.EasyICU.guidedPi.optional('targetTrial');
      const trialDraft = trial ? trial.changeDraft(workflow, tr) : '';
      if (trialDraft) return trialDraft;
      const [stopEdit] = studyStopEdits(workflow);
      const copy = stopEdit && stopActionCopy(stopEdit, tr);
      if (copy) return copy.draft;
      if (workflow.next_action_code === 'question_requirement_not_covered'
        && asksForExposureChoice(workflow.plan_review_summary)) return tr(
        'For this study, analyse these exposures as follows: ',
        '本研究请按以下方式分析这些暴露：',
      );
      const review = workflow.plan_review_summary || {};
      const questions = Array.isArray(review.authorization_questions)
        ? review.authorization_questions.filter(item => item && (item.question || item.code))
        : [];
      return (questions.length ? localizedAuthorizationQuestion(questions[0]) : '') || tr(
        'Please revise the complete research plan using the following review comments, preserve the original question and data source, and explain the changes. Do not start analysis: ',
        '请根据以下审阅意见修订整份研究计划，保留原始问题与数据来源，并说明修改依据。不要开始分析：',
      );
    }

    return {
      workflowConfirmation,
      workflowConfirmationHtml,
      localizedAuthorizationQuestion,
      planChangeDraft,
    };
  }

  window.EasyICU.guidedPi.declare('confirmation', { create, stopActionCopy, studyStopEdits });
})();
