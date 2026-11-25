/* Owner: server-projected typed option buttons for plan-review authorization questions. */
/* Renders typed clickable decision options (`kind === 'decision'`, wired to
   confirmPlanDecision via data-gpi-plan-decision-option) and forward prefill
   options (`kind === 'prefill'`, wired to composer prefill via
   data-gpi-composer-prefill). Read-only by contract: never mutates host state
   or sends a message. */
(function () {
  'use strict';

  function optionsHtml(item, { tr, esc, disabled = false }, copy) {
    const code = String((item && item.code) || '').trim();
    const context = item && item.decision_context && typeof item.decision_context === 'object'
      ? item.decision_context
      : null;
    const rawOptions = context && Array.isArray(context.options) ? context.options : [];
    if (!code || !rawOptions.length) return '';
    const cardSha = String(context.card_sha256 || '').trim();
    const revisionAttr = Number.isInteger(context.study_revision)
      ? ` data-gpi-plan-decision-revision="${context.study_revision}"` : '';
    const pattern = String(context.action_pattern || item.forward_action_pattern || '').trim();
    const patternAttr = pattern ? ` data-gpi-forward-pattern="${esc(pattern)}"` : '';
    const disabledAttr = disabled ? ' disabled' : '';
    const preferred = context.confirm_action || context.forward_action;
    const options = [
      ...rawOptions.filter(option => option?.option_id === preferred),
      ...rawOptions.filter(option => option?.option_id !== preferred),
    ];
    return options.map(option => {
      if (!option || typeof option !== 'object') return '';
      const optionId = String(option.option_id || '').trim();
      const kind = String(option.kind || '').trim();
      if (!optionId || (kind !== 'decision' && kind !== 'prefill')) return '';
      const local = copy?.options?.find(row => row.optionId === optionId);
      const label = local?.label || tr(String(option.label_en || optionId), String(option.label_zh || option.label_en || optionId));
      const effect = local?.effect || tr(String(option.effect_en || ''), String(option.effect_zh || option.effect_en || ''));
      const requirement = local?.requirement || tr(
        String(option.requirement_en || ''),
        String(option.requirement_zh || option.requirement_en || ''),
      );
      const recommended = kind === 'decision'
        && context.recommended_option_id === optionId && context.confirm_action === optionId;
      const reason = recommended && context.recommendation_reason
        ? tr(context.recommendation_reason.en, context.recommendation_reason.zh) : '';
      const title = recommended ? tr(`Confirm: ${label}`, `确认：${label}`) : label;
      const body = `<strong>${esc(title)}</strong>${reason ? `<span>${esc(reason)}</span>` : ''}${effect ? `<span>${esc(effect)}</span>` : ''}${requirement ? `<small>${esc(requirement)}</small>` : ''}`;
      if (kind === 'decision') {
        const action = String(option.action || '').trim();
        const systemAttr = recommended && option.recommended === true && context.confirmation_source === 'system'
          ? ' data-gpi-system-confirmation' : '';
        const targetTier = String(option.target_execution_tier || '').trim();
        const tierAttr = targetTier ? ` data-gpi-target-execution-tier="${esc(targetTier)}"` : '';
        return `<button class="gpi-decision-option${recommended ? ' btn primary' : ''}" type="button"${recommended ? ' data-gpi-recommended-choice' : ''}${systemAttr} data-gpi-plan-decision-code="${esc(code)}" data-gpi-plan-decision-option="${esc(optionId)}"${cardSha ? ` data-gpi-plan-decision-card="${esc(cardSha)}"` : ''}${revisionAttr}${action ? ` data-gpi-plan-decision-action="${esc(action)}"` : ''}${tierAttr}${patternAttr}${disabledAttr}>${body}</button>`;
      }
      const draft = tr(String(option.draft_en || ''), String(option.draft_zh || option.draft_en || ''));
      if (!draft) return '';
      return `<button class="gpi-decision-option" type="button" data-gpi-composer-prefill="${esc(draft)}" data-gpi-plan-decision-code="${esc(code)}" data-gpi-plan-decision-prefill="${esc(optionId)}"${patternAttr}${disabledAttr}>${body}</button>`;
    }).filter(Boolean).join('');
  }

  function preferredOptionsHtml(item, copy, helpers) {
    const context = item?.decision_context;
    if (!context && item?.code === 'OUTCOME_DEFINITION_UNRESOLVED') {
      return optionsHtml({ ...item, decision_context: { options: [{
        kind: 'prefill', option_id: 'bind_outcome_source',
        label_en: 'Choose data and define the outcome', label_zh: '选择数据并定义结局',
        draft_en: 'Select a data source that can support this primary outcome definition: ',
        draft_zh: '请选择支持以下主要结局定义的数据源：',
      }] } }, helpers);
    }
    if (!context?.confirm_action && !context?.forward_action) return '';
    return optionsHtml(item, helpers, copy);
  }

  function forwardActionsHtml(review, helpers) {
    if (!review || typeof review !== 'object') return '';
    const seen = new Set();
    const sources = [
      ...(Array.isArray(review.authorization_questions) ? review.authorization_questions : []),
      ...(Array.isArray(review.forward_actions) ? review.forward_actions : []),
    ];
    return sources.map(item => {
      const code = String((item && item.code) || '').trim();
      if (!code || seen.has(code)) return '';
      const html = optionsHtml(item, helpers);
      if (html) seen.add(code);
      return html;
    }).filter(Boolean).join('');
  }

  function hostDerivedBindingsHtml(summary, { tr, esc }) {
    const raw = Array.isArray(summary)
      ? summary
      : (summary && Array.isArray(summary.host_derived_covariate_bindings)
          ? summary.host_derived_covariate_bindings
          : []);
    const rows = raw.filter(item => item && typeof item === 'object' && item.declared && item.materialized);
    if (!rows.length) return '';
    const heading = tr(
      'Host-derived covariate bindings (review before approval)',
      '主机自动解析的协变量列绑定（批准前请核对）',
    );
    const items = rows.map(item => {
      const declared = String(item.declared || '').trim();
      const materialized = String(item.materialized || '').trim();
      const basis = String(item.resolution_basis || 'host_derived').trim();
      const reviewed = item.user_reviewed === true;
      const badge = reviewed
        ? tr('Reviewed', '已确认')
        : tr('Unreviewed — not yet reviewed by user', '尚未确认 — 待研究者核对');
      return `<li class="gpi-host-derived-binding-row" data-gpi-binding-reviewed="${reviewed ? 'true' : 'false'}"><code>${esc(declared)}</code> → <code>${esc(materialized)}</code> <span class="gpi-binding-basis">(${esc(basis)})</span> <em class="gpi-binding-status">${esc(badge)}</em></li>`;
    }).join('');
    return `<section class="gpi-host-derived-bindings" data-gpi-host-derived-bindings="true"><strong>${esc(heading)}</strong><ul>${items}</ul></section>`;
  }

  const FORWARD_CARD_CODES = ['plan_scientific_changes_required', 'agent_plan_revision_nonconvergent', 'question_requirement_not_covered'];

  /* A review whose every option only starts a revised study version has nothing answered yet. */
  function isRevisionOnly(item) {
    const options = item && item.decision_context && Array.isArray(item.decision_context.options)
      ? item.decision_context.options : [];
    return options.length > 0 && options.every(option => option && option.kind === 'prefill');
  }

  /* What a stopped plan card adds: the review's forward actions (so it never ends without a way on)
     and the host-derived covariate bindings kept visible until the researcher reviews them. */
  function cardExtras(review, code, helpers) {
    const { skipForward = false } = helpers || {};
    const fallback = code === 'operator_plan_approval_required'
      ? exhaustedPlanReviewHtml(review?.exhausted_plan_review, helpers) : '';
    return {
      forwardActions: !skipForward && FORWARD_CARD_CODES.includes(code) ? forwardActionsHtml(review, helpers) : '',
      bindings: fallback + hostDerivedBindingsHtml(review, helpers)
        + (review?.deliverables_recommendation ? '' : pendingChecksHtml(review, helpers)),
    };
  }

  function pendingChecksHtml(review, helpers) {
    if (!Array.isArray(review?.pending_plan_checks)) return '';
    const { tr, esc } = helpers;
    const rows = review.pending_plan_checks.map(item => {
      const actions = optionsHtml(item, helpers);
      return actions ? `<li><span>${esc(tr(item.question, item.question_zh || item.question))}</span>${actions}</li>` : '';
    }).filter(Boolean).join('');
    return rows ? `<ul class="gpi-decision-options" data-gpi-pending-plan-checks>${rows}</ul>` : '';
  }

  function exhaustedPlanReviewHtml(card, { tr, esc }) {
    if (card?.confirm_action !== 'confirm_plan_review' || !Array.isArray(card.open_items)) return '';
    const items = card.open_items.map(item => `<li><strong>${esc(item.clause)}</strong><br>${esc(item.reason)}</li>`).join('');
    return `<section class="gpi-confirmation-data-status" data-gpi-exhausted-plan-review><strong>${esc(tr(
      'Recommended: proceed with the covered plan',
      '建议按已覆盖的方案继续',
    ))}</strong><p>${esc(tr(
      'Approve the plan to run the covered analyses. These unanswered items will remain open in the draft.',
      '批准方案后将执行已覆盖的分析。以下未回答的事项将保留在草稿的待办列表中。',
    ))}</p><ul>${items}</ul></section>`;
  }

  function covariateOperationalizationStopHtml(stopDetails, { tr, esc, disabled = false }) {
    const card = stopDetails && stopDetails.decision_card && typeof stopDetails.decision_card === 'object'
      ? stopDetails.decision_card
      : (stopDetails && typeof stopDetails === 'object' ? stopDetails : null);
    if (!card) return '';
    const code = String(card.decision_code || 'COVARIATE_OPERATIONALIZATION_REQUIRED').trim();
    const options = Array.isArray(card.options) ? card.options : [];
    if (!code || !options.length) return '';
    const target = String(card.target_covariate || '').trim();
    const heading = tr(
      target ? `Covariate binding needed: ${target}` : 'Covariate binding needed',
      target ? `需要确认协变量列绑定：${target}` : '需要确认协变量列绑定',
    );
    const prompt = String(card.question || '').trim();
    const buttons = optionsHtml(
      { code, decision_context: card },
      { tr, esc, disabled },
    );
    if (!buttons) return '';
    return `<section class="gpi-covariate-operationalization-card" data-gpi-covariate-operationalization-card="true" data-gpi-target-covariate="${esc(target)}"><strong>${esc(heading)}</strong>${prompt ? `<p>${esc(prompt)}</p>` : ''}<div class="gpi-decision-options">${buttons}</div></section>`;
  }

  function arrangementQuestionFromSummary(summary, tr) {
    if (!summary || typeof summary !== 'object') return null;
    const translate = typeof tr === 'function' ? tr : (en => en);
    const existing = Array.isArray(summary.authorization_questions)
      ? summary.authorization_questions.find(
          item => item && typeof item === 'object' && item.code === 'ROSTER_ARRANGEMENT_CHOICE',
        )
      : null;
    if (existing) return existing;

    let primary = '';
    let additional = [];
    let cardSha = '';
    let questionText = '';
    const arrangement = summary.exposure_arrangement;
    if (arrangement && typeof arrangement === 'object') {
      primary = String(arrangement.primary || arrangement.primary_exposure || '').trim();
      additional = (Array.isArray(arrangement.additional) ? arrangement.additional : (Array.isArray(arrangement.additional_exposures) ? arrangement.additional_exposures : []))
        .map(v => String(v || '').trim())
        .filter(Boolean);
      cardSha = String(arrangement.card_sha256 || '').trim();
      questionText = String(arrangement.question || '').trim();
    } else if (Array.isArray(summary.question_requirements)) {
      const match = summary.question_requirements.find(
        row => row && typeof row === 'object' && row.exposure_choice && typeof row.exposure_choice === 'object',
      );
      if (match) {
        const choice = match.exposure_choice;
        primary = String(choice.primary_exposure || choice.primary || '').trim();
        additional = (Array.isArray(choice.additional_exposures) ? choice.additional_exposures : (Array.isArray(choice.additional) ? choice.additional : []))
          .map(v => String(v || '').trim())
          .filter(Boolean);
        questionText = String(choice.question || '').trim();
      }
    }
    if (!primary || !additional.length) return null;
    const second = additional[0];
    const othersEn = additional.join(', ');
    const othersZh = additional.join('、');
    const options = [
      {
        option_id: 'analyse_both',
        kind: 'decision',
        label_en: `Analyse both (${primary} and ${othersEn})`,
        label_zh: `两者都分别分析（${primary} 与 ${othersZh}）`,
        effect_en: `Run parallel analyses for ${primary} and ${othersEn}.`,
        effect_zh: `对 ${primary} 与 ${othersZh} 分别进行平行分析。`,
      },
      {
        option_id: 'primary_and_secondary',
        kind: 'decision',
        label_en: `Keep ${primary} primary and ${othersEn} secondary`,
        label_zh: `保留 ${primary} 为主要、${othersZh} 为次要`,
        effect_en: `Keep ${primary} as primary and analyse ${othersEn} as secondary.`,
        effect_zh: `保留 ${primary} 为主分析，将 ${othersZh} 作为次要分析。`,
      },
      {
        option_id: 'use_first_only',
        kind: 'decision',
        label_en: `Use ${primary} only`,
        label_zh: `仅分析 ${primary}`,
        effect_en: `Analyse ${primary} only and omit ${othersEn}.`,
        effect_zh: `仅分析 ${primary}，不纳入 ${othersZh}。`,
      },
      {
        option_id: 'use_second_only',
        kind: 'decision',
        label_en: `Use ${second} only`,
        label_zh: `仅分析 ${second}`,
        effect_en: `Switch to analysing ${second} only.`,
        effect_zh: `改为仅分析 ${second}。`,
      },
    ];
    return {
      code: 'ROSTER_ARRANGEMENT_CHOICE',
      question: questionText || translate(
        `How should ${primary} and ${othersEn} be arranged in the plan?`,
        `计划中应如何安排 ${primary} 与 ${othersZh}？`,
      ),
      decision_context: {
        primary_column: primary,
        additional_columns: additional,
        card_sha256: cardSha,
        options,
      },
    };
  }

  window.EasyICU.guidedPi.declare('planDecisions', {
    optionsHtml,
    preferredOptionsHtml,
    forwardActionsHtml,
    hostDerivedBindingsHtml,
    cardExtras,
    isRevisionOnly,
    covariateOperationalizationStopHtml,
    arrangementQuestionFromSummary,
  });
})();
