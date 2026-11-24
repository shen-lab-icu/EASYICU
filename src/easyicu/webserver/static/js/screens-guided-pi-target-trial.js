/* Owner: a causal study's target trial card in the conversation.

   The host computes the card (workflow projection target_trial_card, owned by
   webserver/target_trial_card.py) and names the study's step as the
   workflow's next action: target_trial_statement_needed (no trial stated),
   target_trial_review (compiling, stopped, blocked or approvable) or
   target_trial_plan_ready (approved, so the plan reads this study's data).
   This owner turns them into the plan card's confirmation and its body, keeps
   the researcher's line-by-line confirmations, and builds the approval
   request.  The host decides every state; only card.approvable lets the card
   approve, and only once every line is ticked.  The protocol, confirmations
   and limitations are English and inside the record's digest, so they are
   shown as written; every value is escaped.  Wording:
   screens-guided-pi-target-trial-copy.js. */
(function () {
  'use strict';

  const CODES = new Set([
    'target_trial_statement_needed',
    'target_trial_review',
    'target_trial_plan_ready',
  ]);
  const DIGEST = /^[0-9a-f]{64}$/;
  const TREATMENT_FIELDS = new Set(['treatment', 'treatment_capture']);
  // The lines the researcher has ticked, per compiled record.  Kept in this
  // page only: a click approves what the card shows, and a reload asks again.
  const ticked = new Map();
  // A replaced proposal must not inherit a selection from the previous card.
  const treatmentSelectors = new WeakMap();
  let treatmentSelectorCount = 0;

  function copyLine(code, tr, fallback) {
    const copy = window.EasyICU.guidedPi.optional('targetTrialCopy');
    return (copy && code && copy.line(code, tr)) || String(fallback || '');
  }

  function label(kind, value, tr) {
    const copy = window.EasyICU.guidedPi.optional('targetTrialCopy');
    if (!copy) return String(value || '');
    return kind === 'item' ? copy.itemLabel(value, tr) : copy.limitationLabel(value, tr);
  }

  function cardOf(workflow) {
    const card = workflow && workflow.target_trial_card;
    return card && typeof card === 'object' ? card : null;
  }

  function rows(value) {
    return Array.isArray(value) ? value.filter(row => row && typeof row === 'object') : [];
  }

  function digestOf(card) {
    const digest = String((card && card.compile_sha256) || '');
    return DIGEST.test(digest) ? digest : '';
  }

  // The record's count of lines to confirm, when the card lists exactly that many.
  function lineCount(card) {
    const count = Number(card && card.confirmation_lines);
    return Number.isInteger(count) && count >= 0 && count === rows(card && card.confirmations).length
      ? count : -1;
  }

  function tickedLines(card) {
    return ticked.get(digestOf(card)) || new Set();
  }

  function allTicked(card) {
    const count = lineCount(card);
    return Boolean(digestOf(card)) && count >= 0 && tickedLines(card).size === count;
  }

  function approvable(card) {
    return Boolean(card) && card.state === 'approvable' && card.approvable === true && card.stale !== true;
  }

  function confirmationComplete(card) {
    return card?.confirm_all_on_approval === true
      ? Boolean(digestOf(card)) && lineCount(card) > 0
      : allTicked(card);
  }

  function stopReason(card) {
    const latest = (card && card.latest_compile) || {};
    return String((card && card.reason_code) || latest.reason_code || '');
  }

  const PROPOSAL_FIELDS = {
    treatment: ['Treatment', '治疗'],
    treatment_capture: ['Treatment records', '治疗记录'],
    strategies: ['Strategies', '治疗策略'],
    strategy_window: ['Strategy rules', '策略规则'],
    time_zero: ['Time zero', '时间零点'],
    grace_period: ['Grace period', '宽限期'],
    outcome: ['Outcome', '结局'],
    outcome_origin: ['Outcome time origin', '结局的计时起点'],
    follow_up: ['Follow-up', '随访'],
    adult_minimum_age: ['Minimum age in years', '最低年龄（岁）'],
    eligibility: ['Eligibility and clinical indication', '纳入条件和临床适应证'],
    eligibility_at_zero: ['Eligibility at time zero', '时间零点的纳入条件'],
    adjustment: ['Baseline adjustment set', '基线调整变量'],
    method: ['Estimation method', '估计方法'],
    requested_method: ['Requested estimation method', '请求的估计方法'],
    diagnostics: ['Diagnostics and interpretation', '诊断和结果解释'],
    protocol: ['Protocol details', '试验方案细节'],
  };
  const CLARIFICATION_PROMPTS = {
    treatment: ['Which treatment should be studied?', '你要研究哪种治疗？'],
    treatment_capture: ['The selected source has no exact registered capture for this treatment. Which treatment definition or source should the trial use?', '所选数据源没有与该治疗完全对应的登记记录。试验应采用哪种治疗定义或数据源？'],
    strategies: ['Which treatment-start strategies should be compared?', '你想比较哪些治疗启动策略？'],
    time_zero: ['At what hour after ICU admission should follow-up start?', '应在入住 ICU 后第几小时开始随访？'],
    grace_period: ['How many hours should the initiation window last?', '治疗启动的宽限期为几小时？'],
    outcome: ['At what fixed horizon should mortality be measured?', '应在哪个固定时间点衡量死亡结局？'],
    eligibility: ['Which clinical indication and eligibility criteria define this population?', '哪些临床适应证和纳入条件定义本研究人群？'],
    adjustment: ['Which factors recorded by time zero should the analysis adjust for?', '分析应调整哪些在时间零点前记录的因素？'],
    protocol: ['Which protocol details should EasyICU use?', 'EasyICU 应采用哪些试验方案细节？'],
    controls: ['Which control outcomes or exposures should be used, and what should their results show?', '应采用哪些对照结局或暴露？预期对照结果是什么？'],
    unread_words: ['Additional protocol requirements to resolve in the conversation', '在对话中明确其他试验方案要求'],
    source_capability: ['The proposed values still need to be checked against a prepared data package.', '建议值仍需使用已准备的数据包核验。'],
  };
  const PROPOSAL_BASES = {
    trial_timing: ['Proposed within the supported ICU timing limits', '建议值符合所支持的 ICU 计时范围'],
    prepared_export: ['Proposed using the prepared package and concept dictionary', '基于已准备的数据包和概念字典提出'],
    database_capability: ['Proposed from the database catalog. Check against the prepared package.', '基于数据库目录提出，仍需用已准备的数据包核验。'],
    trial_method: ['Supported grace-period estimator', '所支持的宽限期估计方法'],
    changed_method: ['Proposed change to the requested method', '建议变更原请求的估计方法'],
    changed_outcome: ['Proposed change to a supported fixed-horizon outcome', '建议改用所支持的固定时点结局'],
  };

  function proposalConfirmation(base, card, tr) {
    const clarification = card.state === 'clarification';
    const switchMethod = card.proposal.method_choice?.confirm_action === 'clone_censor_weight';
    const compileTrialProposal = (card.state === 'proposal' || switchMethod) && DIGEST.test(card.proposal.digest || '');
    const continueInConversation = clarification && card.proposal.continue_in_conversation === true;
    const hasAction = compileTrialProposal || continueInConversation;
    return {
      ...base, compileTrialProposal, clarification, nonApprovable: !hasAction,
      title: clarification
        ? tr('Target trial draft and open decisions', '目标试验草案和待定事项')
        : tr('Proposed target trial', '目标试验草案'),
      note: continueInConversation
        ? rows(card.proposal.treatment_choices).length
          ? tr('Select a treatment supported by this package, or discuss the requested treatment in the conversation.', '可选择此数据包支持的治疗，或在对话中讨论原先请求的治疗。')
          : tr('Continue in the conversation to resolve the open decisions below.', '在对话中继续处理下列待定事项。')
        : clarification
          ? tr('Review the draft below and answer the remaining questions in the conversation.', '核对以下草案，并在对话里回答尚待明确的问题。')
        : tr('Continue to check this specification against the selected data. You can review and approve the compiled trial before planning.', '继续后将用所选数据核验此方案。生成计划前，你可以审阅并批准编译完成的试验。'),
      approve: switchMethod
        ? tr('Confirm switch to clone, censor and weight', '确认改用克隆、删失和加权')
        : continueInConversation && !proposalElements(card.proposal).length
        ? tr('Continue with open decisions', '继续处理待定事项')
        : tr('Use the proposed values and continue', '采用建议值并继续'),
      editLabel: clarification ? tr('Answer in the conversation', '在对话中回答') : tr('Revise in the conversation', '在对话里修改'),
      message: continueInConversation ? proposalMessage(card.proposal, tr) : undefined,
    };
  }

  function confirmation(workflow, tr) {
    const code = String((workflow && workflow.next_action_code) || '');
    if (!CODES.has(code)) return null;
    const card = cardOf(workflow);
    const base = { code, grants: [], trialCard: true, editLabel: tr('Revise in the conversation', '在对话里修改') };
    if (code === 'target_trial_statement_needed' && card?.proposal) return proposalConfirmation(base, card, tr);
    if (code === 'target_trial_statement_needed') return {
      ...base, nonApprovable: true, clarification: true,
      title: tr('State the target trial this study emulates', '说明本研究模拟的目标试验'),
      note: copyLine(code, tr),
      editLabel: tr('State it in the conversation', '在对话里说明'),
    };
    if (code === 'target_trial_plan_ready' && card?.propensity_plan) {
      const matching = card.propensity_plan.estimator === 'psm';
      return {
        ...base, grants: ['provider_run', 'literature'], hideEdit: true,
        title: matching ? tr('Propensity-score matching', '倾向评分匹配')
          : tr('Inverse probability of treatment weighting', '逆概率治疗加权'),
        note: tr('The plan will use the requested estimator and show covariate balance before and after adjustment.',
          '方案将使用所请求的估计方法，并展示调整前后的协变量平衡。'),
        approve: tr('Generate the analysis plan', '生成分析方案'),
      };
    }
    if (code === 'target_trial_plan_ready') return {
      ...base, grants: ['provider_run', 'literature'], hideEdit: true,
      title: tr('The target trial is approved', '目标试验已批准'),
      note: tr('Generating the plan reads this study’s data package; it pauses for your review before any analysis.', '生成计划会读取本研究的数据包，分析前仍会停下等你审核。'),
      approve: tr('Generate the plan on this study’s data', '按本研究数据生成计划'),
    };
    if (approvable(card)) return {
      ...base, approveTrial: true, approveDisabled: !confirmationComplete(card),
      title: tr('Check and approve the target trial', '核对并批准目标试验'),
      note: card.confirm_all_on_approval === true ? tr(
        'Review all the lines below. Approving confirms them and records this version of the trial.',
        '请核对下列各行。批准即确认全部内容并记录这一版试验。',
      ) : tr(
        'Tick each line to confirm it, then approve. Approving records this version of the trial; no analysis starts.',
        '请逐行勾选确认，再批准。批准只记录这一版试验，不会开始分析。',
      ),
      approve: tr('Approve the target trial', '批准目标试验'),
    };
    const state = String((card && card.state) || '');
    if (state === 'blocked') return {
      ...base, nonApprovable: true,
      title: tr('The target trial cannot be approved yet', '目标试验还不能批准'),
      note: tr('Each item below holds the approval. Revise the trial in the conversation.', '下列各项挡住了批准，请在对话里修改试验。'),
    };
    if (state === 'stopped') {
      const latest = (card && card.latest_compile) || {};
      const reason = stopReason(card);
      return {
        ...base, nonApprovable: true,
        // Before any trial is stated, a database v1 emulates no trial in.
        title: reason === 'target_trial_database_out_of_scope'
          ? tr('This database does not support causal analysis in this version', '这个数据库在本版本中不支持因果分析')
          : tr('The target trial was not compiled', '目标试验没有编成'),
        note: copyLine(reason, tr, latest.detail) || copyLine('target_trial_review', tr),
      };
    }
    if (state === 'compiling') return {
      ...base, nonApprovable: true, hideEdit: true,
      title: tr('Compiling the target trial', '正在编译目标试验'),
      note: copyLine('easyicu_target_trial_compile_submitted', tr),
    };
    return { ...base, nonApprovable: true, title: tr('The target trial is not approved', '目标试验尚未批准'), note: copyLine(code, tr) };
  }

  function reasonHtml(card, { tr, esc }) {
    // The card's own reason (a record it cannot find) is not the compile's.
    if (!card || card.state !== 'stopped' || card.reason_code) return '';
    const latest = card.latest_compile || {};
    const missing = Array.isArray(latest.missing_concepts) ? latest.missing_concepts.slice(0, 16) : [];
    const cause = String(latest.cause_code || '');
    const detail = String(latest.detail || '');
    const parts = [
      detail && copyLine(stopReason(card), tr) ? `<p class="gpi-trial-detail" lang="en">${esc(detail)}</p>` : '',
      missing.length ? `<p class="gpi-trial-detail"><span>${esc(tr('Concepts the package lacks:', '数据包缺少的概念：'))}</span> <code>${missing.map(esc).join('</code> <code>')}</code></p>` : '',
      cause ? `<p class="gpi-trial-detail"><span>${esc(tr('Cause code:', '原因码：'))}</span> <code>${esc(cause)}</code></p>` : '',
    ];
    return parts.join('');
  }

  function blockingHtml(card, { tr, esc }) {
    const blocking = rows(card && card.blocking).slice(0, 24);
    if (!blocking.length) return '';
    return `<ul class="gpi-trial-blocking">${blocking.map(row => {
      const line = copyLine(String(row.reason || ''), tr, row.detail);
      return `<li><strong>${esc(String(row.name || row.source || ''))}</strong><span>${esc(line)}</span>${row.detail && line !== row.detail ? `<small lang="en">${esc(String(row.detail))}</small>` : ''}</li>`;
    }).join('')}</ul>`;
  }

  function protocolHtml(card, { tr, esc }, open) {
    const protocol = rows(card && card.protocol);
    if (!protocol.length) return '';
    const items = protocol.map(row => `<div><dt>${esc(label('item', row.item, tr))}</dt><dd lang="en">${esc(String(row.text || ''))}</dd></div>`).join('');
    return `<details class="gpi-trial-section"${open ? ' open' : ''}><summary>${esc(tr('Protocol', '试验规程'))}</summary><dl class="gpi-trial-protocol">${items}</dl></details>`;
  }

  function confirmationsHtml(card, { tr, esc }, editable) {
    const lines = rows(card && card.confirmations);
    if (!lines.length) return '';
    const digest = digestOf(card);
    const chosen = tickedLines(card);
    const heading = tr(`Lines to confirm (${lines.length})`, `需要确认的 ${lines.length} 行`);
    const items = lines.map((row, index) => editable && digest && card.confirm_all_on_approval !== true
      ? `<li><label><input type="checkbox" data-gpi-trial-line="${index}" data-gpi-trial-digest="${esc(digest)}"${chosen.has(index) ? ' checked' : ''}><span lang="en">${esc(String(row.text || ''))}</span></label></li>`
      : `<li><span lang="en">${esc(String(row.text || ''))}</span></li>`).join('');
    return `<details class="gpi-trial-section"${editable ? ' open' : ''}><summary>${esc(heading)}</summary><ul class="gpi-trial-confirmations" data-gpi-trial-lines="${lines.length}">${items}</ul></details>`;
  }

  function limitationsHtml(card, { tr, esc }) {
    const limitations = rows(card && card.limitations).slice(0, 16);
    const ceiling = String((card && card.evidence_ceiling) || '');
    if (!limitations.length && !ceiling) return '';
    const items = limitations.map(row => {
      const name = row.code === 'ancillary_treatment_unavailable'
        ? tr('Ancillary treatment unavailable', '辅助治疗不可用') : label('limitation', row.code, tr);
      const detail = String(row.text || '');
      return `<li>${name ? `<strong>${esc(name)}</strong>` : ''}<span${row.text_zh ? '' : ' lang="en"'}>${esc(tr(detail, row.text_zh || detail))}</span></li>`;
    }).join('');
    // The compiled record lists its evidence ceiling among its limitations;
    // only a card whose limitations do not carry it states it in one line.
    const listed = limitations.some(row => row.code === 'evidence_ceiling');
    const ceilingLine = ceiling === 'analysis_only' && !listed
      ? `<p class="gpi-trial-ceiling">${esc(label('limitation', 'evidence_ceiling', tr) || tr('Evidence ceiling: analysis only', '证据上限：仅为分析'))}</p>` : '';
    return `<details class="gpi-trial-section"><summary>${esc(tr(`Limitations (${limitations.length})`, `局限（${limitations.length}）`))}</summary>${ceilingLine}<ul class="gpi-trial-limitations">${items}</ul></details>`;
  }

  function approvalHtml(card, { tr, esc }) {
    const approval = card && card.approval;
    if (!approval || card.state !== 'approved') return '';
    const count = Number(approval.n_lines_confirmed);
    return `<p class="gpi-trial-approved">${esc(tr(
      `Approved with ${Number.isInteger(count) ? count : 0} lines confirmed.`,
      `已批准，确认了 ${Number.isInteger(count) ? count : 0} 行。`,
    ))}</p>`;
  }

  function readingHtml(workflow, { tr, esc }) {
    const card = cardOf(workflow);
    const receipt = workflow && workflow.study_setup_receipt;
    const reading = card && card.causal_trial_reading || receipt && receipt.configuration && receipt.configuration.causal_trial_reading;
    if (!reading || !['question_trial_shape', 'question_causal_method'].includes(reading.source)) return '';
    const labels = {
      time_zero: ['Time zero', '时间零点'], initiate_strategy: ['Initiation strategy', '开始策略'],
      defer_strategy: ['Deferral strategy', '不开始或推迟策略'],
      fixed_horizon_outcome: ['Outcome horizon', '结局时点'], causal_method: ['Named causal method', '点名的因果方法'],
    };
    const items = rows(reading.elements).slice(0, 5).filter(row => Object.prototype.hasOwnProperty.call(labels, row.element) && row.evidence);
    if (!items.length) return '';
    return `<details class="gpi-question-requirements gpi-trial-reading"><summary>${esc(tr('Target-trial reading details', '目标试验判断依据'))}</summary><ul>${items.map(row => `<li>${esc(tr(...labels[row.element]))}：${esc(String(row.evidence).slice(0, 300))}</li>`).join('')}</ul></details>`;
  }

  function proposalValue(row, tr) {
    if (row.key === 'outcome_origin' && row.value === 'icu_admission') return tr('ICU admission', '入住 ICU');
    if (row.key === 'eligibility_at_zero') return tr(
        'The indication must be recorded before time zero. At time zero, the patient is alive and in ICU with no prior recorded start of the treatment.',
        '适应证须在时间零点前有记录。患者在时间零点仍存活且在 ICU，此前无该治疗的启动记录。',
    );
    if (row.key === 'strategy_window') return tr(
        'The grace period starts at time zero. The deferral strategy leaves treatment unrestricted after the grace period.',
        '宽限期从时间零点开始。推迟治疗组在宽限期结束后可接受治疗。',
    );
    return row.value;
  }

  function proposalElements(proposal) {
    return rows(proposal.elements).filter(row =>
      Object.hasOwn(PROPOSAL_FIELDS, row.key) && row.basis !== 'method_alternative');
  }

  function proposalPrompts(proposal) {
    return (Array.isArray(proposal.missing) ? proposal.missing : [])
      .filter(key => Object.hasOwn(CLARIFICATION_PROMPTS, key));
  }

  function treatmentLabel(choice, tr) {
    return tr(choice.label_en, choice.label_zh);
  }

  function proposalMessage(proposal, tr) {
    const selector = treatmentSelectors.get(proposal);
    const selected = selector && typeof document !== 'undefined'
      ? document.querySelector(`[data-gpi-trial-treatment-choice="${selector}"]`)?.value
      : undefined;
    const choice = rows(proposal.treatment_choices).find(row => row.id === selected);
    const values = proposalElements(proposal)
      .filter(row => !choice || !TREATMENT_FIELDS.has(row.key))
      .map(row => `- ${tr(...PROPOSAL_FIELDS[row.key])} — ${proposalValue(row, tr)}`);
    if (choice) {
      values.unshift(tr(
        `- Use ${treatmentLabel(choice, tr)} as the treatment for this draft.`,
        `- 本草案采用${treatmentLabel(choice, tr)}作为治疗。`,
      ));
    }
    const open = proposalPrompts(proposal)
      .filter(key => !choice || !TREATMENT_FIELDS.has(key))
      .map(key => `- ${tr(...CLARIFICATION_PROMPTS[key])}`);
    return [
      values.length
        ? tr('I confirm these values for the target trial draft.', '我确认目标试验草案采用以下值。')
        : tr('I want to continue the target trial draft using this data package.', '我想使用此数据包继续拟定目标试验。'),
      ...values,
      values.length
        ? tr('Please carry these values forward, address the remaining requirements in my original question, and ask me about the open decisions below before compiling.', '请保留这些值，处理我原问题中的其余要求，并在编译前与我讨论下列待定事项。')
        : tr('Please address the requirements in my original question and ask me about the open decisions below.', '请处理我原问题中的要求，并与我讨论下列待定事项。'),
      ...open,
    ].join('\n');
  }

  function treatmentChoicesHtml(proposal, { tr, esc }) {
    const choices = rows(proposal.treatment_choices);
    if (!choices.length || proposal.continue_in_conversation !== true) return '';
    if (!treatmentSelectors.has(proposal)) {
      treatmentSelectors.set(proposal, ++treatmentSelectorCount);
    }
    const options = choices.map(choice =>
      `<option value="${esc(choice.id)}">${esc(treatmentLabel(choice, tr))}</option>`).join('');
    return `<label>${esc(tr('Treatments supported by this package', '此数据包支持的治疗'))}
      <select data-gpi-trial-treatment-choice="${treatmentSelectors.get(proposal)}"><option value="">${esc(tr('Discuss the requested treatment', '讨论原先请求的治疗'))}</option>${options}</select>
    </label>`;
  }

  function proposalHtml(proposal, { tr, esc }) {
    const details = proposalElements(proposal).map(row => {
      const name = tr(...PROPOSAL_FIELDS[row.key]);
      const basis = Object.hasOwn(PROPOSAL_BASES, row.basis)
        ? tr(...PROPOSAL_BASES[row.basis])
        : row.source === 'question' ? tr('From your question', '来自你的问题') : tr('EasyICU default', 'EasyICU 默认');
      return `<dt>${esc(name)}</dt><dd>${esc(proposalValue(row, tr))} <small>${esc(basis)}</small></dd>`;
    }).join('');
    const prompts = proposalPrompts(proposal)
      .map(key => {
        const freeTextWithoutDraft = key === 'unread_words' && proposal.continue_in_conversation !== true;
        const prompt = esc(freeTextWithoutDraft
          ? tr('What do the following words mean for your trial?', '请说明以下措辞的含义，以及它们如何影响你的试验。')
          : tr(...CLARIFICATION_PROMPTS[key]));
        const quotes = key === 'unread_words' && Array.isArray(proposal.unread_words)
          ? proposal.unread_words.map(words => `<li><q style="white-space: pre-wrap">${esc(words)}</q></li>`).join('')
          : '';
        return quotes
          ? `<li><details><summary>${prompt}</summary><ul>${quotes}</ul></details></li>`
          : `<li>${prompt}</li>`;
      }).join('');
    const choice = proposal.method_choice;
    const reason = choice?.recommendation_reason
      ? tr(choice.recommendation_reason.en, choice.recommendation_reason.zh) : '';
    const alternateActions = rows(choice?.options).filter(option => option.kind === 'prefill').map(option =>
      `<button class="btn sm" type="button" data-gpi-composer-prefill="${esc(tr(option.draft_en, option.draft_zh))}">${esc(tr(option.label_en, option.label_zh))}</button>`).join('');
    const limitations = rows(proposal.limitations).map(row =>
      `<li>${esc(tr(row.text, row.text_zh || row.text))}</li>`).join('');
    return `<div class="gpi-trial">${reason ? `<p>${esc(reason)}</p>` : ''}${alternateActions}${limitations ? `<ul>${limitations}</ul>` : ''}${treatmentChoicesHtml(proposal, { tr, esc })}${details ? `<dl class="gpi-trial-protocol">${details}</dl>` : ''}${prompts ? `<ul>${prompts}</ul>` : ''}</div>`;
  }

  // The card's body under the confirmation's title and note.
  function bodyHtml(workflow, helpers) {
    const card = cardOf(workflow);
    const reading = readingHtml(workflow, helpers);
    if (!card) return reading;
    if (card.proposal) return proposalHtml(card.proposal, helpers);
    const { tr, esc } = helpers;
    const editable = approvable(card);
    const previous = card.stale === true && (card.protocol || []).length
      ? `<p class="gpi-trial-stale">${esc(tr('Below is the previous version of the trial; it cannot be approved until the new statement compiles.', '下面是上一版试验；新的陈述编好之前不能批准。'))}</p>`
      : '';
    const switchBasis = card.method_switch?.basis;
    const methodSwitch = switchBasis ? `<p>${esc(tr(
      'You confirmed clone, censor and weight.', '你已确认采用克隆、删失和加权。',
    ))} ${esc(switchBasis)}</p>` : '';
    return `<div class="gpi-trial">${reading}${previous}${methodSwitch}${reasonHtml(card, helpers)}${blockingHtml(card, helpers)}${approvalHtml(card, helpers)}${protocolHtml(card, helpers, editable)}${confirmationsHtml(card, helpers, editable)}${limitationsHtml(card, helpers)}</div>`;
  }

  function proposalRequest(workflow, session, projectId) {
    const card = cardOf(workflow);
    const binding = session?.binding || {};
    const proposal = card?.proposal;
    if (workflow?.next_action_code !== 'target_trial_statement_needed'
      || (card?.state !== 'proposal' && proposal?.method_choice?.confirm_action !== 'clone_censor_weight')
      || !DIGEST.test(proposal?.digest || '')
      || !binding.study_context_id || Number(binding.study_revision) !== proposal.expected_revision) return null;
    return {
      project_id: projectId, study_context_id: binding.study_context_id,
      expected_revision: proposal.expected_revision, proposal_sha256: proposal.digest,
    };
  }

  // The approval the card's click sends: the record it shows, every line ticked.
  function approvalRequest(workflow, session, projectId) {
    const card = cardOf(workflow);
    const binding = (session && session.binding) || {};
    const studyId = String(binding.study_context_id || '').trim();
    const revision = Number(binding.study_revision || 0);
    if (!approvable(card) || !confirmationComplete(card) || !studyId || !revision) return null;
    return {
      project_id: String(projectId || ''),
      study_context_id: studyId,
      expected_revision: revision,
      compile_sha256: digestOf(card),
      n_lines_confirmed: lineCount(card),
    };
  }

  function refusalText(error, tr) {
    return copyLine(String((error && error.code) || ''), tr);
  }

  function changeDraft(workflow, tr) {
    const code = String((workflow && workflow.next_action_code) || '');
    if (!CODES.has(code)) return '';
    const card = cardOf(workflow);
    if (stopReason(card) === 'target_trial_database_out_of_scope') return tr(
      'I want to change the study design or data source: ', '我想修改研究设计或数据来源：',
    );
    if (card?.proposal?.continue_in_conversation === true) return tr(
      'For the open target trial decisions: ', '关于目标试验的待定事项：',
    );
    return code === 'target_trial_statement_needed'
      ? tr('The target trial I want to emulate: ', '我要模拟的目标试验：')
      : tr('I want to change the target trial: ', '我想修改目标试验：');
  }

  // One line of one record ticked or cleared; the page keeps the ticks across
  // repaints. Returns how many lines of that record are ticked.
  function noteTick(digest, index, checked) {
    if (!DIGEST.test(String(digest || '')) || !Number.isInteger(index) || index < 0) return 0;
    const chosen = ticked.get(digest) || new Set();
    if (checked) chosen.add(index); else chosen.delete(index);
    ticked.set(digest, chosen);
    return chosen.size;
  }

  // A ticked line enables the card's approval once every line is ticked.
  function onChange(event) {
    const box = event.target && event.target.closest ? event.target.closest('[data-gpi-trial-line]') : null;
    if (!box) return;
    const count = noteTick(String(box.dataset.gpiTrialDigest || ''), Number(box.dataset.gpiTrialLine), box.checked);
    const list = box.closest('[data-gpi-trial-lines]');
    const total = Number(list && list.dataset.gpiTrialLines);
    const card = box.closest('.gpi-confirmation');
    const approve = card && card.querySelector('[data-gpi-confirm-action]');
    if (approve) approve.disabled = !(Number.isInteger(total) && count === total);
  }
  if (typeof document !== 'undefined' && document.addEventListener) document.addEventListener('change', onChange);

  window.EasyICU.guidedPi.declare('targetTrial', Object.freeze({
    CODES,
    confirmation,
    bodyHtml,
    approvalRequest,
    proposalRequest,
    refusalText,
    changeDraft,
    noteTick,
  }));
})();
