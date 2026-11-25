/* Read-only confirmation rendering for data scope, plan population and review evidence, and stop-action copy. */
(function () {
  'use strict';
  function stopActionCopy(action, tr) {
    const { concept, alternative_concept: alternative, element, step_id: step, field } = action.params || {};
    const target = concept || element || step || '';
    let pair;
    if (action.kind === 'rephrase_in_scope') pair = [
      tr('Change study design or source', '修改研究设计或数据源'),
      tr('I want to change the study design or data source: ', '我想修改研究设计或数据来源：'),
    ];
    if (action.kind === 'edit_study') pair = {
      cohort: [
        tr('Change cohort', '修改人群'),
        tr('I want to change the cohort and, if needed, the research question as follows: ', '我想按以下内容修改研究人群，并在需要时修改研究问题：'),
      ],
      outcome: [
        tr('Specify the primary outcome', '明确主要结局'),
        tr('The primary outcome of this study is: ', '本研究的主要结局是：'),
      ],
      // The confirmed Demo choice changed with its source; this conversation
      // cannot choose again, so the action opens a new project.
      source: [
        tr('New project for the Demo', '新建项目重新选择 Demo'),
        '',
      ],
      source_or_question: [
        target ? tr(`Change source or question for ${target}`, `为 ${target} 修改数据源或研究问题`)
          : tr('Change data source or question', '修改数据源或研究问题'),
        target ? tr(
          `The current source cannot provide ${target}. I want to change the data source or research question as follows: `,
          `当前数据源无法提供 ${target}。我想按以下内容修改数据源或研究问题：`,
        ) : tr('I want to change the data source or research question as follows: ', '我想按以下内容修改数据源或研究问题：'),
      ],
    }[field];
    if (action.kind === 'retry') pair = action.params && action.params.operation === 'prepare_data' ? [
      tr('Prepare the data again', '重新准备数据'),
      tr('Please prepare the data for this study again, then generate the candidate plan for my review. ', '请为这项研究重新准备数据，然后生成候选计划供我审阅。'),
    ] : [
      tr('Discuss retrying the stopped task', '讨论如何重试已停止的任务'),
      tr('I want to retry the stopped task. Help me review what is needed to run it again. ', '我想重试已停止的任务。请帮我检查需要满足哪些条件。'),
    ];
    if (action.kind === 'edit_plan' && action.params?.change_question === true && element === 'exposure_grouping') pair = [
      concept ? tr(`Change how ${concept} is grouped`, `修改 ${concept} 的暴露分组`)
        : tr('Change the exposure grouping', '修改暴露分组'),
      concept ? tr(
        `Change how this study groups ${concept} (for example its thresholds, units, or time window), then generate a fresh plan: `,
        `请按以下方式修改本研究对 ${concept} 的暴露分组（例如阈值、单位或时间窗），然后重新生成计划：`,
      ) : tr(
        'Change how this study groups the exposure (for example its thresholds, units, or time window), then generate a fresh plan: ',
        '请按以下方式修改本研究的暴露分组（例如阈值、单位或时间窗），然后重新生成计划：',
      ),
    ];
    else if (action.kind === 'edit_plan' && action.params?.change_question === true && element === 'ungrouped_exposure') pair = [
      concept ? tr(`Analyse ${concept} ungrouped`, `不分组，直接分析 ${concept}`)
        : tr('Analyse the exposure ungrouped', '不分组，直接分析该暴露'),
      concept ? tr(
        `Do not group ${concept} into exposure categories; analyse ${concept} ungrouped instead, then generate a fresh plan.`,
        `不要把 ${concept} 划分为暴露分组，改为直接分析未分组的 ${concept}，然后重新生成计划。`,
      ) : tr(
        'Do not group the exposure into categories; analyse the exposure ungrouped instead, then generate a fresh plan.',
        '不要对暴露进行分组，改为直接分析未分组的暴露，然后重新生成计划。',
      ),
    ];
    else if (action.kind === 'edit_plan' && action.params?.change_question === true) pair = [
      tr('Revise the research question', '修改研究问题'),
      tr('To address the issue above, I want to revise the research question as follows: ', '为解决上述问题，我想按以下内容修改研究问题：'),
    ];
    else if (action.kind === 'edit_plan' && target) pair = [
      tr(`Revise ${target} in the plan`, `修改计划中的 ${target}`),
      tr(`I want to revise ${target} as follows: `, `我想按以下内容修改 ${target}：`),
    ];
    else if (action.kind === 'edit_plan') pair = [
      tr('Revise the plan', '修改计划'),
      tr('I want to revise the plan for the stopped task as follows: ', '我想按以下内容修改已停止任务的计划：'),
    ];
    if (action.kind === 'rerun_without_element' && target) pair = [
      tr(`Plan without ${target}`, `制定不含 ${target} 的计划`),
      tr(`I want to omit the optional ${target} from the next plan. `, `我想在下一版计划中省略可选的 ${target}。`),
    ];
    if (action.kind === 'drop_variable' && concept) pair = [
      tr(`Plan without ${concept}`, `制定不含 ${concept} 的计划`),
      tr(`I want to omit ${concept} from the next plan. `, `我想在下一版计划中省略 ${concept}。`),
    ];
    if (action.kind === 'use_alternative_concept' && concept && alternative) pair = [
      tr(`Consider ${alternative}`, `考虑使用 ${alternative}`),
      tr(`I want to consider ${alternative} in place of ${concept} in the next plan. `, `我想在下一版计划中考虑用 ${alternative} 替代 ${concept}。`),
    ];
    return pair ? { label: pair[0], draft: pair[1] } : null;
  }

  function create(host) {
    const tr = host.tr;
    const esc = host.esc;
    const iconHtml = host.iconHtml;
    const resourceButton = host.resourceButton;
    function preparedDataStatus() {
      const authorization = (host.session() && host.session().data_source_authorization) || {};
      const scope = String(authorization.extraction_scope || '');
      const source = authorization.source || {};
      const sourceLabel = String(source.label || source.reference_release || source.database || '').trim();
      const titles = {
        reuse_prepared_full: tr('Prepared source data and planned variables are available', '已复用现有数据源，计划变量可用'),
        all_supported: tr('Source data and planned variables are available', '数据源与计划变量可用'),
        study_required: tr('Study data source and planned variables are available', '本研究数据源与计划变量可用'),
      };
      return {
        title: titles[scope] || tr('The source data and planned variables are available', '数据源与计划变量可用'),
        sourceLabel,
        detail: tr(
          'Approval reuses this source. The final analytic cohort, preprocessing, and models are still pending and run only after approval.',
          '批准后复用该数据源；最终分析队列、数据预处理和模型仍待执行，不会重复提取已有数据。',
        ),
      };
    }

    function validDeferredInputScope(scope) {
      if (!scope) return false;
      const digest = value => typeof value === 'string' && /^[a-f0-9]{64}$/.test(value);
      return scope.schema_version === 'easyicu.first-observed-review-scope/1'
        && scope.verified === true && digest(scope.recipe_sha256) && digest(scope.plan_sha256)
        && scope.pending_materialization === true && scope.actual_cohort_exists === false
        && scope.analysis_authorized === false
        && ['question', 'source_label', 'population_summary', 'interval_summary'].every(key => typeof scope[key] === 'string' && scope[key])
        && Array.isArray(scope.snapshot_files) && scope.snapshot_files.length > 0
        && scope.snapshot_files.every(file => file && typeof file.file === 'string'
          && (digest(file.sha256) || (file.sha256 == null && file.hash_status === 'computed_after_authorization')))
        && Array.isArray(scope.decoded_files) && scope.decoded_files.length > 0
        && scope.decoded_files.every(file => file && typeof file.file === 'string'
          && Array.isArray(file.columns) && file.columns.length > 0
          && file.columns.every(column => typeof column === 'string' && column));
    }

    function deferredInputScopeHtml(scope) {
      if (!scope) return '';
      if (!validDeferredInputScope(scope)) return `<div class="gpi-confirmation-data-status" role="status"><strong>${esc(tr('Data-read scope could not be verified', '无法核验本计划的数据读取范围'))}</strong><small>${esc(tr('Refresh the reviewed plan before approving. Analysis has not been authorized.', '请刷新并核验完整计划后再批准；科研分析尚未获授权。'))}</small></div>`;
      const budget = scope.budget || {};
      const number = key => Number.isFinite(budget[key]) && budget[key] >= 0 ? String(budget[key]) : tr('unavailable', '未核实');
      const files = scope.snapshot_files.map(file => `<li>${esc(file.file)} · ${esc(file.sha256 || tr('SHA-256 will be computed after approval', '批准后计算 SHA-256'))}</li>`).join('');
      const columns = scope.decoded_files.map(file => `<li>${esc(file.file)}: ${esc(file.columns.join(', '))}</li>`).join('');
      return `<div class="gpi-confirmation-data-status" data-gpi-deferred-input-scope>
        <strong>${esc(tr('Data preparation and analysis covered by this plan', '本次完整计划包含的数据准备与分析'))}</strong>
        <p>${esc(scope.question)}</p><p>${esc(tr('Source', '来源'))}: ${esc(scope.source_label)}</p>
        <p>${esc(scope.population_summary)}</p><p>${esc(scope.interval_summary)}</p>
        <p>${esc(tr('The private first-ICU coordinate is prepared. The analytic cohort has not been materialized and outcome analysis has not started. Approval authorizes the declared preparation followed by this same analysis plan.', '私有首次 ICU 坐标已准备；分析队列尚未物化，结局分析尚未开始。本次批准将授权下列数据准备，并按同一完整计划继续分析。'))}</p>
        <p>${esc(tr('Files are hashed in full. Decoding may read every listed column, including outcomes; this scope is broader than the earlier six-field preparation.', '将对文件完整字节计算摘要；解码可能读取下列全部字段，包括结局字段。此范围超过先前的六字段准备。'))}</p>
        <p>${esc(tr('Cumulative budget', '累计预算'))}: ${esc(number('used_calls'))}/${esc(number('max_calls'))} ${esc(tr('calls', '次调用'))} · ${esc(number('used_tokens'))}/${esc(number('max_tokens'))} tokens · $${esc(number('used_cost_usd'))}/$${esc(number('max_cost_usd'))} · ${esc(number('max_wall_time_seconds'))} s ${esc(tr('time limit; previous usage remains counted', '时限；先前用量继续计入'))}</p>
        <details><summary>${esc(tr('Exact files, decoded fields and plan identity', '完整文件、解码字段与计划身份'))}</summary>
          <strong>${esc(tr('Whole-file hashes', '完整文件摘要'))}</strong><ul>${files}</ul>
          <strong>${esc(tr('Maximum decoded fields', '最大解码字段范围'))}</strong><ul>${columns}</ul>
          ${/^[a-f0-9]{64}$/.test(scope.source_manifest_sha256 || '') ? `<p>${esc(tr('Source manifest', '来源清单'))}: ${esc(scope.source_manifest_sha256)}</p>` : ''}
          <p>${esc(tr('Plan', '计划'))}: ${esc(scope.plan_sha256)}</p><p>${esc(tr('Preparation recipe', '准备方案'))}: ${esc(scope.recipe_sha256)}</p>
        </details>
      </div>`;
    }

    // Conditions the system stated from the question after the planner left
    // them out (S1757), and a first-stay restriction it took off because no
    // researcher wording states it and the data cannot verify it (S1782);
    // 修改人群 on this card changes them.
    function hostStatedPopulationHtml(items, firstStayDropped) {
      const rows = (Array.isArray(items) ? items : []).filter(item => item && item.quote && item.concept).map(item => {
        const hours = `${tr('ICU admission', '入科')} ${item.start_hours}–${item.end_hours} h`;
        return `<li>${esc(tr('Population condition added by the system from the question', '人群条件由系统按题面补入'))}${esc(tr(': ', '：'))}${esc(item.quote)}${esc(tr(` (${item.concept}, ${hours})`, `（${item.concept}，${hours}）`))}</li>`;
      }).join('') + (firstStayDropped === true ? `<li data-first-stay-dropped>${esc(tr(
        'Removed by the system: the restriction to the first ICU stay of each hospitalization. Neither the question nor your own wording asks for it, and the data cannot verify it.',
        '系统已去掉「每次住院的首次 ICU 入住」限制：题面和你的表述都没有要求，当前数据也无法核实。',
      ))}</li>` : '');
      return rows ? `<ul class="gpi-host-stated-population" data-host-stated-population>${rows}</ul>` : '';
    }

    function reviewedPopulationSpecHtml(projection) {
      if (!projection || projection.schema_version !== 'easyicu.reviewed_population_spec_projection/1' || !Array.isArray(projection.criteria)) return '';
      const missingLabels = {
        exclude: tr('exclude patients with unknown values', '排除无法判定的患者'),
        retain: tr('retain patients with unknown values', '保留无法判定的患者'),
        stop: tr('stop if any value is unknown', '存在无法判定的值时停止'),
      };
      const disposition = {
        applied_by_plan: tr('applied by the plan', '计划中已施加'),
        applied_by_source: tr('applied by the source', '来源已施加'),
        requires_extraction: tr('needs data preparation', '需要数据准备'),
        not_applied: tr('not applied', '尚未施加'),
      };
      const shownSourceQuotes = new Set();
      const rows = projection.criteria.map(item => {
        const c = item && item.criterion || {};
        const fields = [];
        const concept = Array.isArray(c.concepts_all_of) ? c.concepts_all_of.join(', ') : c.concept;
        if (concept) fields.push(`${tr('Concept', '概念')}: ${concept}`);
        if (c.kind === 'diagnosis_codes' && Array.isArray(c.codes)) fields.push(`${tr('Diagnosis code prefixes', '诊断编码前缀')} (${String(c.system || '').toUpperCase()}): ${c.codes.join(', ')}`);
        if (c.op && typeof c.value === 'number') fields.push(`${tr('Threshold', '阈值')}: ${c.op} ${c.value} ${c.unit || tr('(unit not stated)', '（单位未注明）')}`);
        if (c.summary) fields.push(`${tr('Summary', '汇总方式')}: ${c.summary}`);
        if (Object.prototype.hasOwnProperty.call(c, 'window')) {
          const w = c.window;
          fields.push(w ? `${tr('Window', '时间窗')}: [${w.start_hours}, ${w.end_hours}) ${tr('hours from ICU admission', '小时，以 ICU 入住为起点')}` : tr('Window: whole ICU stay', '时间窗：整个 ICU 入住期间'));
        }
        if (['measurement', 'condition_present', 'event_absent'].includes(c.kind)) fields.push(`${tr('Unknown values', '无法判定时')}: ${missingLabels[c.missing_policy] || tr('not specified', '未注明')}`);
        if (c.kind === 'event_absent') fields.push(tr('Event must be absent', '要求事件未发生'));
        const role = c.role === 'exclude' ? tr('Exclude', '排除') : tr('Include', '纳入');
        const ageBounds = [];
        if (typeof c.min_years === 'number') ageBounds.push(`≥ ${c.min_years}`);
        if (typeof c.max_years === 'number') ageBounds.push(`≤ ${c.max_years}`);
        const title = c.kind === 'age_years' && ageBounds.length
          ? `${tr('Age', '年龄')} ${ageBounds.join(' · ')} ${tr('years', '岁')}`
          : c.kind === 'first_observed_icu_single_hospital_adult'
            ? tr('Adult, one visible hospitalization and first verifiable ICU stay', '成年患者、仅一次可见住院且首次 ICU 可核实')
            : String(c.quote || '');
        const quote = String(c.quote || '');
        const sourceQuote = title !== quote && quote && !shownSourceQuotes.has(quote)
          ? `<small>${esc(tr('Source wording', '来源原文'))}: ${esc(quote)}</small>` : '';
        if (title !== quote && quote) shownSourceQuotes.add(quote);
        return `<li><strong>${esc(role)} · ${esc(title)}</strong>${sourceQuote}<small>${esc(fields.join(' · '))}</small><small>${esc(disposition[item.disposition] || tr('status unverified', '状态未核验'))}</small></li>`;
      }).join('');
      if (!rows) return '';
      return `<details class="gpi-confirmation-data-status" open><summary>${esc(tr('Population conditions in the reviewed plan', '待审计划中的人群条件'))}</summary><small>${esc(tr('These are the plan’s proposed conditions and decisions; review them before approval.', '这些是计划提出的条件和处理方式，请在批准前逐条审阅。'))}</small><ul>${rows}</ul></details>`;
    }

    function populationPreparationHtml(preparation) {
      if (!preparation) return '';
      const reasons = {
        population_preparation_all_stays_conflict: tr('Conflicts with your choice to retain all stays.', '与已选择的保留全部入住冲突。'),
        population_preparation_first_stay_scope_conflict: tr('Conflicts with the study’s first ICU stay setting (each patient’s first stay or the first stay per hospitalization). Request changes to keep one scope.', '与研究已设定的首次 ICU 入住范围（每位患者首次或每次住院首次）冲突。请通过“提出修改”只保留一种范围。'),
        population_preparation_patient_hospitalization_scope_mismatch: tr('The question asks for each patient’s first ICU stay; the first ICU stay per hospitalization is different. Revise the plan and verify patient ordering before preparation.', '原问题要求每位患者首次 ICU 入住；每次住院首次 ICU 不是同一人群。请先修订计划并核实患者入住顺序。'),
        population_preparation_eicu_demo_first_observed_unavailable: tr('The requested eICU Demo subset needs a verified complete-source selection and exclusion record; this preparation is not available yet.', '所需的 eICU Demo 子人群需要完整来源核验与排除记录；该数据准备方式尚不可用。'),
        population_preparation_bound_unrepresentable: tr('Extraction cannot preserve these exact bounds.', '提取无法保留这组精确界限。'),
        population_preparation_empty_age_range: tr('Conflicts with the current age range.', '与当前年龄范围冲突。'),
        population_determined_after_time_zero: tr('This condition is determined after time zero.', '该条件在研究起点之后才能确定。'),
        population_preparation_kind_unsupported: tr('Extraction settings cannot express this complete condition.', '当前提取设置不能完整表达该条件。'),
        population_inclusion_not_applied: tr('This population criterion remains unapplied.', '这条人群条件仍无法施加。'),
        population_kind_not_typed: tr('No supported condition kind expresses it.', '目前没有可准确表达该条件的类型。'),
        population_concept_unavailable: tr('The required concept is unavailable.', '所需临床概念不可用。'),
        population_identifier_column: tr('An identifier cannot define this clinical condition.', '标识列不能判定该临床条件。'),
        population_column_unresolved: tr('The required data column cannot be resolved.', '无法定位所需数据列。'),
        population_condition_column_not_status: tr('This column does not establish whether the condition occurred.', '该列不能判定条件是否发生。'),
        population_unit_mismatch: tr('The units do not match.', '单位不匹配。'),
        population_unit_unrecorded: tr('The required unit is not recorded.', '所需单位没有记录。'),
        population_window_unreadable: tr('The required time window is unavailable.', '无法读取所需时间窗。'),
        population_whole_stay_in_finite_window: tr('A limited window cannot establish whole-stay status.', '有限时间窗不能判定整次住院的状态。'),
        population_event_time_not_hours: tr('The event time cannot be read on the required hour scale.', '事件时间不能按所需小时尺度读取。'),
        population_threshold_outside_domain: tr('The threshold cannot distinguish values in this column.', '该阈值无法区分该列的实际取值。'),
        population_concept_without_values: tr('The concept has no measured values here.', '该概念在此处没有实际测量值。'),
      };
      const rows = (preparation.criteria || []).map(row => {
        let source = row.proposed_by_system ? tr('System proposal', '系统建议') : tr('Stated by the study', '研究原文');
        if (row.proposed_by_system && row.quote_found_in_question) {
          source += ` · ${tr('Words from the question, system interpretation', '题目用语，系统解读')}`;
        }
        if (row.attribution === 'typed_study_setting' && row.typed_study_setting) {
          const fields = Object.entries(row.typed_study_setting).map(([field, value]) => `${field} = ${value}`).join(', ');
          source += ` · ${tr('Study setting', '研究设置')}: ${fields}`;
        }
        const state = reasons[row.reason] || (row.disposition === 'requires_extraction'
          ? tr('Needs extraction with these settings.', '需按这些设置提取。')
          : row.disposition === 'not_applied' ? tr('Not applied.', '未施加。')
            : tr('Already applied by the source or plan.', '已由数据来源或计划施加。'));
        return `<li>${esc(row.quote)} <small>${esc(source)} · ${esc(state)}${row.accepted ? ` · ${esc(tr('Omission accepted', '已接受此条局限'))}` : ''}</small></li>`;
      }).join('');
      const labels = {
        age_min: tr('Minimum age', '最低年龄'), age_max: tr('Maximum age', '最高年龄'),
        min_icu_los_hours: tr('Minimum ICU stay (hours)', '最短 ICU 时长（小时）'),
        exclude_readmissions: tr('Keep each patient’s first ICU stay only', '仅保留每位患者的首次 ICU 入住'),
        first_icu_stay_per_hospitalization: tr('Keep the first ICU stay within each hospitalization', '仅保留每次住院的首次 ICU 入住'),
      };
      const value = item => typeof item === 'boolean' ? (item ? tr('Yes', '是') : tr('No', '否')) : String(item);
      const changes = (preparation.changes || []).map(row =>
        `<li>${esc(labels[row.field] || row.field)}：${esc(value(row.before))} → ${esc(value(row.after))}</li>`).join('');
      // The source cannot order one patient's stays across hospitalizations
      // (workflow.patient_first_stay_substitutes): say why the scope is the
      // hospitalization, not the patient.
      const substitutes = (host.workflow() || {}).patient_first_stay_substitutes;
      const perHospitalization = (preparation.changes || []).some(row => row.field === 'first_icu_stay_per_hospitalization' && row.after === true);
      const scopeNote = perHospitalization && Array.isArray(substitutes) && substitutes.length ? `<p>${esc(tr(
        'This database cannot tell which ICU stay was a patient’s first across separate hospitalizations, so the first ICU stay within each hospitalization is used; one patient can contribute several hospitalizations.',
        '这个数据库无法确定同一患者跨不同住院的首次 ICU 入住，因此按每次住院的首次 ICU 入住；同一患者可能贡献多次住院。',
      ))}</p>` : '';
      return `<div class="gpi-population-preparation"><ul>${rows}</ul>${changes ? `<strong>${esc(tr('Settings to apply', '将应用的设置'))}</strong><ul>${changes}</ul>${scopeNote}` : ''}</div>`;
    }

    function populationAcceptanceHtml(proposal) {
      if (!proposal) return '';
      const applied = (proposal.applied_criteria || []).map(quote => `<li>${esc(quote)}</li>`).join('');
      const pending = (proposal.criteria || []).find(row => !row.accepted);
      return `<div class="gpi-population-acceptance"><strong>${esc(tr('Population selected by the plan', '计划实际筛选的人群'))}</strong>
        ${applied ? `<ul>${applied}</ul>` : `<p>${esc(tr('All input records in the bound data package; none of the omitted conditions below filter those records.', '绑定数据包的全部输入记录；下列未施加条件均不参与筛选。'))}</p>`}
        <small>${esc(tr('Step-specific time-zero, outcome and missing-data rules still follow the complete plan.', '各步骤的研究起点、结局与缺失处理仍以完整计划为准。'))}</small>
        ${populationPreparationHtml(proposal)}
        ${pending ? `<p><strong>${esc(tr('Current decision', '当前待确认'))}：</strong>${esc(pending.quote)}</p>` : `<p>${esc(tr('All listed omissions are recorded. Review the complete plan before approving execution.', '所列局限已逐条记录，请继续审阅完整计划后再决定是否批准执行。'))}</p>`}</div>`;
    }

    let lastAuthorizationItem = null;

    // The requirement(s) a capability-gap or uncovered-requirement card is
    // about, each in its own words (typed `requirements` from the host).
    function namedRequirements(item) {
      const rows = item && Array.isArray(item.requirements) ? item.requirements : [];
      const names = rows.map(row => {
        if (!row || typeof row !== 'object') return '';
        const label = row.quote || tr(String(row.label_en || ''), String(row.label_zh || row.label_en || ''));
        return String(label || '').trim();
      }).filter(Boolean);
      return names.length ? names.map(name => `「${name}」`).join(tr('; ', '；')) : '';
    }

    function localizedAuthorizationQuestion(item) {
      if (item && typeof item === 'object' && item.code) lastAuthorizationItem = item;
      const code = String((item && item.code) || '');
      const named = namedRequirements(item);
      const known = {
        OUTCOME_DEFINITION_UNRESOLVED: tr(
          'Which available clinical endpoint and time horizon should this study use?',
          '这项研究应使用哪个当前数据可支持的临床结局及时间范围？',
        ),
        POST_BASELINE_EXPOSURE_TIMING_NOT_CLOSED: tr(
          'Should the revised study use a prespecified landmark/time-varying design, or remain descriptive?',
          '修订后的研究应采用预先设定的 landmark／时变设计，还是仅保留描述性分析？',
        ),
        ADJUSTMENT_SET_NOT_USER_CONFIRMED: tr(
          'Do you confirm this candidate plan, including its proposed baseline adjustment set and pre-time-zero rationale?',
          '你是否确认这份候选计划，包括建议的基线调整变量及其时间零点前的选择依据？',
        ),
        REPEATED_STAY_IDENTITY_UNAVAILABLE: tr(
          'The same patient may have more than one ICU stay. Choose by study target: A. study each patient\'s first ICU stay, or B. study every ICU stay and account for repeated records in the model.',
          '同一患者可能有多次 ICU 入院。请按研究目标选择：A. 研究每位患者首次 ICU 入住；B. 研究每次 ICU 入住，并在模型中处理同一患者的重复记录。',
        ),
        ROBUSTNESS_AUTHORITY_NOT_PRESPECIFIED: tr(
          'Which executable sensitivity analyses should be prespecified for this study?',
          '这项研究需要预先设定哪些可执行的敏感性分析？',
        ),
        CAPABILITY_GAP_CONFIRMATION_REQUIRED: tr(
          `Planning reported an analysis requirement that EasyICU cannot verify automatically${named ? `: ${named}` : ''}. Confirm how you would like to proceed.`,
          `规划报告了一项 EasyICU 无法自动核实的分析要求${named ? `：${named}` : ''}。请选择接下来的处理方式。`,
        ),
      };
      const vocab = window.AGENT_READER_VOCAB;
      const zhQuestion = item && typeof item.question_zh === 'string' ? item.question_zh.trim() : '';
      return known[code] || (vocab ? vocab.question(code) : '') || (zhQuestion ? tr(String((item && item.question) || ''), zhQuestion) : '') || String((item && (item.question || item.code)) || '');
    }

    // The review's evidence for a decision reads in the reader vocabulary's
    // words when it has them; English readers keep the host's evidence.
    function localizedDecisionEvidence(item) {
      const vocab = window.AGENT_READER_VOCAB;
      const finding = vocab ? vocab.finding(String((item && item.code) || '')) : null;
      return (finding && finding.detail) || String((item && item.evidence) || localizedAuthorizationQuestion(item));
    }

    function catalogName(concept) {
      const row = (window.EU_CATALOG && window.EU_CATALOG.dict || {})[concept];
      return row ? tr(row[0], row[1]) : String(concept || '');
    }
    // A survival question stopped before planning because follow-up has no start
    // after the exposure window. The host offers one landmark design; it is used
    // only when the researcher picks it.
    function survivalLandmarkDecisionCopy(item) {
      const card = item && item.decision_context && typeof item.decision_context === 'object' ? item.decision_context : {};
      const hours = Number(card.landmark_hours), days = Number(card.horizon_days);
      const exposure = catalogName(card.exposure);
      const covariates = (Array.isArray(card.covariates) ? card.covariates : []).map(catalogName).join(tr(', ', '、'));
      const rmst = card.rmst_alternative && Number(card.rmst_alternative.tau) > 0 ? card.rmst_alternative : null;
      const tau = rmst ? `${Number(rmst.tau)} ${rmst.time_unit === 'hours' ? tr('hours', '小时') : tr('days', '天')}` : '';
      return {
        cardTitle: tr('Choose when survival follow-up starts', '请确定生存随访从何时开始'),
        evidenceLabel: tr('Design to adopt', '将采用的设计'),
        evidenceStatus: tr(`${hours}-hour landmark · ${days}-day survival`, `第 ${hours} 小时 landmark · ${days} 天生存`),
        evidenceDetail: [
          covariates && tr(`Adjusted for ${covariates}.`, `调整：${covariates}。`),
          rmst && tr(`Sensitivity: restricted mean survival time over the ${tau} from the landmark to day ${days}.`,
            `敏感性分析：landmark 起至第 ${days} 天（${tau}）的限制性平均生存时间。`),
        ].filter(Boolean).join(' '),
        guidance: tr(
          `${exposure} is known only at hour ${hours}; following from admission would count the time before it as exposed survival. The landmark follows patients alive at hour ${hours} to day ${days}.`,
          `${exposure}要到第 ${hours} 小时才能判定；若从入 ICU 开始随访，判定前的存活时间会被算给暴露组。采用 landmark 后，只纳入第 ${hours} 小时仍存活者，从这一刻随访到第 ${days} 天。`,
        ),
        technicalEvidence: String((item && item.evidence) || ''),
        technicalRemediation: String((item && item.remediation) || ''),
        allowEdit: true,
        cardSha256: String(card.card_sha256 || ''),
        options: [{
          optionId: String(card.option_id || 'fixed_landmark_survival'),
          label: tr(`Use the ${hours}-hour landmark`, `采用第 ${hours} 小时 landmark`),
          effect: tr('EasyICU then generates the plan again with this design.', '确认后按此设计重新生成研究计划。'),
          requirement: tr(`Deaths before hour ${hours} are not part of the comparison.`, `第 ${hours} 小时前的死亡不进入比较。`),
        }],
      };
    }

    // A gate offered against state that has since changed says so in place
    // instead of offering its buttons (the strip above offers the rebind).
    function staleConfirmationHtml(confirmation) {
      return `<section class="gpi-confirmation is-stale" data-gpi-stale-gate aria-label="${tr('Workflow confirmation required', '需要确认科研流程')}">
        <span class="gpi-confirmation-icon" aria-hidden="true">${iconHtml('shield', 17)}</span>
        <div class="gpi-confirmation-body"><strong>${esc(confirmation.title)}</strong><small>${esc(tr(
          'This decision was for an earlier state of the study and can no longer be answered here. Rebind the current state above first.',
          '这项确认针对研究之前的状态，已不能在这里作答。请先在上方重新绑定当前状态。',
        ))}</small></div>
      </section>`;
    }

    // The run's typed reason in plain words, not only in its receipt (UX leg
    // 3, S1457); a stop the same plan meets again says that retrying does not help.
    const SAME_PLAN_STOPS = new Set(['research_pipeline_plan_step_needs_sandbox']);
    function typedStopText(code) {
      const value = String(code || '');
      if (!value || typeof host.runFailureText !== 'function') return '';
      const text = String(host.runFailureText(value) || '');
      if (!text || text === String(host.runFailureText('easyicu_unlisted_stop') || '')) return '';
      return SAME_PLAN_STOPS.has(value)
        ? `${text}${tr(' Preparing the data again with this plan gives the same result unless EasyICU has been updated since.', '除非 EasyICU 此后已更新，否则用这份计划重新准备数据会得到同样的结果。')}`
        : text;
    }

    function latestAttemptFailureHtml() {
      const workflow = host.workflow() || {};
      const failure = workflow.latest_attempt_failure;
      const reviewedId = workflow.plan_review_summary && workflow.plan_review_summary.run_id;
      if (!failure || !failure.run_id || failure.run_id === reviewedId
        || !reviewedId || failure.candidate_run_id !== reviewedId) return '';
      const attempt = (workflow.runs || []).find(run => run && run.run_id === failure.run_id) || {};
      const providerFailure = failure.reason === 'provider_unavailable'
        || ['research_pipeline_provider_timeout', 'research_pipeline_planner_provider_unavailable'].includes(attempt.gate_reason_code);
      const title = providerFailure
        ? tr('The model service did not respond; plan generation is paused', '模型服务暂时未响应，计划生成已暂停')
        : failure.reason === 'planner_budget_exhausted'
          ? tr('Plan generation reached its attempt limit', '计划生成已达到本次尝试上限')
          : failure.reason === 'plan_bindings_invalid' || attempt.gate_reason_code === 'research_pipeline_plan_contract_exhausted'
          ? tr('Plan generation did not finish', '计划生成未完成')
          : tr('Data preparation did not finish', '数据准备未完成');
      const detail = providerFailure ? tr(
        'Transient timeouts are retried once automatically. If the service remains unavailable, planning pauses. Use the next action below when ready.',
        '短暂超时会自动重试一次。服务仍未恢复时，计划生成会暂停；请按下方提示处理。',
      ) : typedStopText(attempt.gate_reason_code)
        || tr('This attempt stopped before analysis. Follow the next action below.', '本次尝试已停止，分析尚未开始。请按下方提示处理。');
      const receipt = resourceButton({
        kind: 'research_artifact', run_id: failure.run_id, artifact: 'source_run_manifest.json',
        media_type: 'application/json', label: tr('View failure receipt', '查看失败回执'),
      }, tr('View failure receipt', '查看失败回执'));
      return `<div class="gpi-confirmation-failure" role="status"><strong>${esc(title)}</strong><small>${esc(detail)}</small>${receipt}</div>`;
    }

    function planConversationHtml(preview) {
      const labels = window.EU_PRODUCT_LABELS;
      if (!labels || typeof labels.clinicalPlan !== 'function') return '';
      const summary = labels.clinicalPlan(preview && preview.clinical_summary, tr);
      const rows = summary.lines;
      const design = preview && preview.design && typeof preview.design === 'object' ? preview.design : {};
      // The planner's sentences quote column ids (「按sex分层」); the prose
      // owner names them for a Chinese reader.
      const prose = window.AGENT_PLAN_PROSE;
      const named = text => (prose ? prose.namedZh(String(text || ''), {}) : String(text || ''));
      const variableName = id => (prose && prose.chineseName({}, id)) || id;
      const designRows = [
        [tr('Estimand', '要估计什么'), design.estimand],
        [tr('Analysis time zero', '分析时间零点'), design.time_zero],
        [tr('Follow-up', '随访范围'), design.observation_window],
        [tr('Primary method', '主要方法'), design.primary_method],
      ].filter(row => String(row[1] || '').trim());
      const designHtml = designRows.length
        ? `<section class="gpi-plan-exact-settings"><strong>${esc(tr('Exact settings proposed by the plan', '计划建议的具体设定'))}</strong>${designRows.map(row => `<div><b>${esc(row[0])}</b><span>${esc(named(row[1]))}</span></div>`).join('')}${Array.isArray(design.required_variables) && design.required_variables.length ? `<small>${esc(tr('Required variables: ', '需要的变量：'))}${esc(design.required_variables.map(variableName).join('、'))}</small>` : ''}</section>`
        : '';
      const designDisclosure = designHtml
        ? `<details class="gpi-plan-design-disclosure"><summary>${esc(tr('View exact model and variable settings', '查看精确模型与变量设置'))}</summary>${designHtml}</details>`
        : '';
      const rowHtml = row => `<li><b>${esc(row.label)}</b><em>${esc(row.text)}</em></li>`;
      const append = preview && preview.append;
      const addition = append ? `<section class="gpi-plan-addition"><strong>${esc(tr(append.label_en, append.label_zh))}</strong><p>${esc(tr(append.source_notice, append.source_notice_zh))}</p><ul>${(append.steps || []).map(step => `<li>${esc(tr(step.intent, step.intent_zh))}</li>`).join('')}</ul><small>${esc(tr('Approve this addition to run it in the same study.', '确认后，这项追加分析会在同一研究里运行。'))}</small></section>` : '';
      return `<article class="gpi-plan-conversation" aria-label="${esc(tr('Candidate research plan summary', '候选研究计划摘要'))}">
        <details class="gpi-plan-conversation-summary" open><summary>${esc(append ? tr('Existing study plan', '已有研究计划') : tr('Candidate plan summary', '候选计划摘要'))}</summary><ol class="gpi-clinical-lines">${rows.map(rowHtml).join('')}</ol>${summary.timing ? `<p class="gpi-plan-timing">${esc(summary.timing)}</p>` : ''}${designDisclosure}</details>${addition}
      </article>`;
    }

    /* A′ (S1437/S1441): the host's landmark-unavailable timing card offers
       only choices that run (context.available_options). When none runs, it
       says why and offers what does, as requests put in the message box for
       the researcher to send; nothing is sent from here. */
    function timingAlternatives(context, exposureLabel) {
      const ids = Array.isArray(context.alternatives) ? context.alternatives : [];
      const unit = String(context.exposure_unit || '').trim();
      // The cut-off example is lactate's own clinical threshold; other
      // exposures name no cut-off the plan did not state.
      const lactate = String(context.exposure || '') === 'lact' && unit === 'mmol/L';
      return ids.map(id => (id === 'use_in_hospital_death' ? {
        id,
        label: tr('Use in-hospital death instead (24-hour landmark)', '改用院内死亡结局（自动采用 24 小时 landmark）'),
        draft: tr(
          `Change the outcome to in-hospital death, keep ${exposureLabel} as it is, and generate the research plan again.`,
          `把结局改为院内死亡，${exposureLabel}保持不变，然后重新生成研究计划。`,
        ),
      } : id === 'group_exposure' ? {
        id,
        label: lactate
          ? tr(`Group ${exposureLabel} (e.g. ≤2 / >2 ${unit})`, `把${exposureLabel}分组（如 ≤2 / >2 ${unit}）`)
          : tr(`Group ${exposureLabel}`, `把${exposureLabel}分组`),
        draft: lactate
          ? tr(
            `Group ${exposureLabel} as ≤2 / >2 ${unit} and generate the research plan again.`,
            `把${exposureLabel}分为 ≤2 / >2 ${unit} 两组，然后重新生成研究计划。`,
          )
          : tr(`Group ${exposureLabel}${unit ? ` (${unit})` : ''} as: `, `把${exposureLabel}${unit ? `（${unit}）` : ''}分组为：`),
      } : null)).filter(Boolean);
    }

    function runnableTimingCard(context, exposureLabel, copy) {
      const available = Array.isArray(context.available_options) ? context.available_options : null;
      if (!available) return copy;  // a decision projected before the host named its runnable options
      const options = copy.options.filter(option => available.includes(option.optionId));
      const alternatives = timingAlternatives(context, exposureLabel);
      if (options.length) return { ...copy, options, alternatives };
      const outcomeLabel = String(window.EU_LANG === 'zh'
        ? context.outcome_label_zh || tr('this outcome', '该结局')
        : context.outcome_label_en || tr('this outcome', '该结局'));
      return {
        ...copy, options: [], alternatives, allowEdit: false,
        context: tr(
          `No time-aligned analysis of ${exposureLabel} can run for ${outcomeLabel} in this version: this outcome has no follow-up time to start from hour 24, and a descriptive result needs ${exposureLabel} groups.`,
          `当前版本无法对${outcomeLabel}运行时间对齐的${exposureLabel}分析：该结局没有可从第 24 小时起算的随访时间，而描述性结果需要${exposureLabel}分组。`,
        ),
        guidance: tr(
          'Choose a version that can run. EasyICU puts the request in the message box; review it and send it.',
          '请选择一个可以运行的版本。EasyICU 会把请求放入输入框，请核对后发送。',
        ),
      };
    }

    function blockedApprovalActionHtml(confirmation) {
      if (!confirmation.approveDisabled || confirmation.readiness?.connect) return '';
      return `<button type="button" class="btn sm" data-gpi-preparation-status-refresh>${esc(tr('Refresh plan review', '刷新方案审阅'))}</button>`;
    }

    function timingAlternativesHtml(copy, hasDecisionActions = false) {
      const rows = copy && Array.isArray(copy.alternatives) ? copy.alternatives : [];
      if (rows.length) {
        return rows.map(row => `<button class="btn sm" type="button" data-gpi-composer-prefill="${esc(row.draft)}" data-gpi-timing-alternative="${esc(row.id)}">${esc(row.label)}</button>`).join('');
      }
      if (hasDecisionActions || !copy || (Array.isArray(copy.options) && copy.options.length)) return '';
      const review = (host.workflow() || {}).plan_review_summary || {};
      const questions = Array.isArray(review.authorization_questions) ? review.authorization_questions : [];
      const activeItem = (
        lastAuthorizationItem
        && lastAuthorizationItem.decision_context
        && Array.isArray(lastAuthorizationItem.decision_context.options)
        && lastAuthorizationItem.decision_context.options.length
        && (!questions.length || questions.some(q => q && q.code === lastAuthorizationItem.code))
      )
        ? lastAuthorizationItem
        : questions.find(q => q && q.decision_context && Array.isArray(q.decision_context.options) && q.decision_context.options.length) || null;
      if (!activeItem) return '';
      const owner = window.EasyICU && window.EasyICU.guidedPi && typeof window.EasyICU.guidedPi.optional === 'function'
        ? window.EasyICU.guidedPi.optional('planDecisions')
        : null;
      if (!owner || typeof owner.optionsHtml !== 'function') return '';
      const helpers = { tr, esc, disabled: Boolean(host.busy && host.busy()) };
      // The main card already displays preferred options for this decision.
      if (activeItem === lastAuthorizationItem && owner.preferredOptionsHtml?.(activeItem, copy, helpers)) return '';
      return owner.optionsHtml(activeItem, helpers);
    }

    // The study's first-stay setting the reviewed population does not list
    // (plan_decisions.unlisted_first_stay_setting): named so it is never a
    // silent restriction, with a request to change it the researcher sends.
    function firstStaySettingHtml(review) {
      const scope = review && review.first_stay_setting_unlisted;
      const recordScope = Boolean(review && review.first_stay_within_database_record);
      const copy = {
        first_icu_stay: [recordScope
          ? tr('Keep each patient’s first ICU stay within this database’s record (MIMIC has no outside or earlier stay history)', '仅保留每位患者在数据库记录中的首次 ICU 入住（MIMIC 无院外/更早入住史）')
          : tr('Keep each patient’s first ICU stay only', '仅保留每位患者的首次 ICU 入住'),
          tr('Keep every ICU stay instead of only each patient’s first ICU stay.', '不只保留每位患者的首次 ICU 入住，改为保留所有 ICU 入住。')],
        first_icu_stay_per_hospitalization: [tr('Keep the first ICU stay within each hospitalization', '仅保留每次住院的首次 ICU 入住'),
          tr('Keep every ICU stay instead of only the first ICU stay within each hospitalization.', '不只保留每次住院的首次 ICU 入住，改为保留所有 ICU 入住。')],
      }[scope];
      if (!copy) return '';
      return `<div class="gpi-confirmation-data-status is-compact is-system-default" data-gpi-first-stay-setting="${esc(scope)}"><strong>${esc(copy[0])} · ${esc(tr('Study setting (system default)', '研究设置（系统默认）'))}</strong><small>${esc(tr('The plan’s population conditions do not list this setting, but the data are extracted with it.', '计划的人群条件中没有列出这一项，但数据会按这项设置提取。'))}</small><button class="btn sm" type="button" data-gpi-composer-prefill="${esc(copy[1])}">${esc(tr('Change in the conversation', '在对话中修改'))}</button></div>`;
    }

    // A population the question restricts to that the plan's population does
    // not list (plan_decisions.unlisted_question_population, S1737): named,
    // with a request to add it the researcher reviews and sends.
    function unlistedPopulationHtml(review) {
      const rows = Array.isArray(review?.question_population_unlisted)
        ? review.question_population_unlisted.filter(row => typeof row === 'string' && row.trim()).slice(0, 4) : [];
      return rows.map(words => `<div class="gpi-confirmation-data-status is-compact is-system-default" data-gpi-population-unlisted="${esc(words)}"><strong>${esc(tr(
        `The question restricts the population to “${words}”, but the plan lists no matching population condition. Please confirm.`,
        `问题限定了人群“${words}”，方案未包含对应的人群条件，请确认。`,
      ))}</strong><button class="btn sm" type="button" data-gpi-composer-prefill="${esc(tr(
        `Add the population restriction “${words}” from my question as a population condition of the plan.`,
        `请把问题中的人群限定“${words}”作为方案的人群条件加入。`,
      ))}">${esc(tr('Change in the conversation', '在对话中修改'))}</button></div>`).join('');
    }

    // The decision copy's own options: the plan card's buttons when no typed option applies.
    function decisionCopyOptionsHtml(item, copy) {
      if (!copy || !Array.isArray(copy.options)) return '';
      const card = copy.cardSha256 ? ` data-gpi-plan-decision-card="${esc(copy.cardSha256)}"` : '';
      return copy.options.map(option => `<button class="gpi-decision-option" type="button" data-gpi-plan-decision-code="${esc(String(item && item.code || ''))}" data-gpi-plan-decision-option="${esc(option.optionId)}"${card}><strong>${esc(option.label)}</strong><span>${esc(option.effect)}</span>${option.requirement ? `<small>${esc(option.requirement)}</small>` : ''}</button>`).join('');
    }

    return Object.freeze({
      runnableTimingCard, decisionCopyOptionsHtml, timingAlternativesHtml, firstStaySettingHtml, unlistedPopulationHtml,
      preparedDataStatus, validDeferredInputScope, deferredInputScopeHtml,
      reviewedPopulationSpecHtml, hostStatedPopulationHtml, populationPreparationHtml, populationAcceptanceHtml,
      localizedAuthorizationQuestion, localizedDecisionEvidence, survivalLandmarkDecisionCopy,
      staleConfirmationHtml, latestAttemptFailureHtml, planConversationHtml, blockedApprovalActionHtml,
    });
  }
  window.EasyICU.guidedPi.declare('confirmationData', { create, stopActionCopy });
})();
