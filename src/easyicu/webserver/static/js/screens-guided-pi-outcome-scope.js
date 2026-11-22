/* Owner: the "state the primary outcome's scope" decision card.
   A bare outcome label such as "death" carries no setting or horizon. The server
   projects the database-supported definitions as `workflow.outcome_confirmation`
   (code `study_primary_outcome_scope_required`, `scope_options`); this owner only
   renders them as typed buttons. The click is routed by screens-guided-pi-plan-actions.js
   to POST /api/copilot/pi/sessions/{id}/outcome-confirmation. Read-only: never sends. */
(function () {
  'use strict';

  const SCOPE_CODE = 'study_primary_outcome_scope_required';

  function pending(workflow) {
    const item = workflow && workflow.outcome_confirmation;
    return item && item.code === SCOPE_CODE ? item : null;
  }

  function descriptor(workflow, tr) {
    const item = pending(workflow);
    if (!item) return null;
    const label = String(item.outcome || '').trim();
    return {
      code: SCOPE_CODE, grants: [], nonApprovable: true, clarification: true,
      message: label ? tr(`Primary outcome: ${label}`, `主要结局：${label}`) : '',
      title: tr('Which death outcome should be the primary outcome?', '明确主要死亡结局的范围'),
      note: tr(
        'The question names mortality without a setting or time horizon. Choose a definition the bound data support; nothing has been analysed.',
        '问题只提到死亡，没有说明场景或时间范围。请从已绑定数据支持的定义里选择一个；尚未分析任何数据。',
      ),
      editLabel: tr('Enter another definition', '输入其他定义'),
    };
  }

  function optionsHtml(workflow, { tr, esc, disabled = false }) {
    const item = pending(workflow);
    if (!item || !Array.isArray(item.scope_options)) return '';
    const disabledAttr = disabled ? ' disabled' : '';
    return item.scope_options.map(option => {
      const concept = String((option && option.concept) || '').trim();
      if (!concept) return '';
      const label = tr(String(option.label_en || concept), String(option.label_zh || option.label_en || concept));
      const days = Number(option.horizon_days);
      const horizon = Number.isFinite(days) && days > 0 ? tr(`${days}-day horizon`, `${days} 天时限`) : '';
      const origin = String(option.time_origin || '').trim();
      const detail = [horizon, origin].filter(Boolean).join(' · ');
      return `<button class="gpi-decision-option" type="button" data-gpi-plan-decision-code="${esc(SCOPE_CODE)}" data-gpi-plan-decision-option="${esc(concept)}"${disabledAttr}><strong>${esc(label)}</strong>${detail ? `<small>${esc(detail)}</small>` : ''}</button>`;
    }).filter(Boolean).join('');
  }

  window.EasyICU.guidedPi.declare('outcomeScope', { SCOPE_CODE, descriptor, optionsHtml });
})();
