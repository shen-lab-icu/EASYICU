/* Owner: server-projected typed option buttons for plan-review authorization questions. */
/* Renders typed clickable decision options (`kind === 'decision'`, wired to
   confirmPlanDecision via data-gpi-plan-decision-option) and forward prefill
   options (`kind === 'prefill'`, wired to composer prefill via
   data-gpi-composer-prefill). Read-only by contract: never mutates host state
   or sends a message. */
(function () {
  'use strict';

  function optionsHtml(item, { tr, esc, disabled = false }) {
    const code = String((item && item.code) || '').trim();
    const context = item && item.decision_context && typeof item.decision_context === 'object'
      ? item.decision_context
      : null;
    const rawOptions = context && Array.isArray(context.options) ? context.options : [];
    if (!code || !rawOptions.length) return '';
    const cardSha = String(context.card_sha256 || '').trim();
    const pattern = String(context.action_pattern || item.forward_action_pattern || '').trim();
    const patternAttr = pattern ? ` data-gpi-forward-pattern="${esc(pattern)}"` : '';
    const disabledAttr = disabled ? ' disabled' : '';
    return rawOptions.map(option => {
      if (!option || typeof option !== 'object') return '';
      const optionId = String(option.option_id || '').trim();
      const kind = String(option.kind || '').trim();
      if (!optionId || (kind !== 'decision' && kind !== 'prefill')) return '';
      const label = tr(String(option.label_en || optionId), String(option.label_zh || option.label_en || optionId));
      const effect = tr(String(option.effect_en || ''), String(option.effect_zh || option.effect_en || ''));
      const requirement = tr(
        String(option.requirement_en || ''),
        String(option.requirement_zh || option.requirement_en || ''),
      );
      const body = `<strong>${esc(label)}</strong>${effect ? `<span>${esc(effect)}</span>` : ''}${requirement ? `<small>${esc(requirement)}</small>` : ''}`;
      if (kind === 'decision') {
        const targetTier = String(option.target_execution_tier || '').trim();
        const tierAttr = targetTier ? ` data-gpi-target-execution-tier="${esc(targetTier)}"` : '';
        return `<button class="gpi-decision-option" type="button" data-gpi-plan-decision-code="${esc(code)}" data-gpi-plan-decision-option="${esc(optionId)}"${cardSha ? ` data-gpi-plan-decision-card="${esc(cardSha)}"` : ''}${tierAttr}${patternAttr}${disabledAttr}>${body}</button>`;
      }
      const draft = tr(String(option.draft_en || ''), String(option.draft_zh || option.draft_en || ''));
      if (!draft) return '';
      return `<button class="gpi-decision-option" type="button" data-gpi-composer-prefill="${esc(draft)}" data-gpi-plan-decision-code="${esc(code)}" data-gpi-plan-decision-prefill="${esc(optionId)}"${patternAttr}${disabledAttr}>${body}</button>`;
    }).filter(Boolean).join('');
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

  window.EasyICU.guidedPi.declare('planDecisions', { optionsHtml, forwardActionsHtml });
})();
