/* Owner: the "state the primary outcome's scope" decision card.
   A bare outcome label such as "death" carries no setting or horizon. The server
   projects the database-supported definitions as `workflow.outcome_confirmation`
   through `workflow.outcome_confirmation`. The plan-action and data-consent
   owners route the rendered buttons. */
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
    const reason = item.recommendation_reason;
    const noDefinitions = item.forward_action === 'begin_local_selection' && !item.scope_options?.length;
    return {
      code: SCOPE_CODE, grants: [], nonApprovable: true, clarification: true,
      message: label ? tr(`Primary outcome: ${label}`, `主要结局：${label}`) : '',
      title: tr('Which death outcome should be the primary outcome?', '明确主要死亡结局的范围'),
      note: reason ? tr(reason.en, reason.zh) : noDefinitions ? tr(
        'The selected data does not record a supported mortality definition. Choose another data source to continue.',
        '所选数据没有记录受支持的死亡结局定义。请选择其他数据源以继续。',
      ) : tr(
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
    const recommended = item.forward_action === 'confirm_recommended_outcome'
      ? item.scope_options.find(option => option?.concept === item.recommended_concept) : null;
    const primary = recommended
      ? `<button class="btn primary sm" type="button" data-gpi-plan-decision-code="${SCOPE_CODE}" data-gpi-plan-decision-option="${esc(`${item.forward_action}:${recommended.concept}`)}"${disabledAttr}>${esc(tr(`Confirm ${recommended.label_en} and continue to planning`, `确认${recommended.label_zh}并继续规划`))}</button>`
      : item.forward_action === 'begin_local_selection'
        ? `<button class="btn primary sm" type="button" data-gpi-data-source-action="begin_local_selection"${disabledAttr}>${esc(tr('Choose another data source', '选择其他数据源'))}</button>`
        : '';
    const alternatives = item.scope_options.map(option => {
      const concept = String((option && option.concept) || '').trim();
      if (!concept || concept === recommended?.concept) return '';
      const label = tr(String(option.label_en || concept), String(option.label_zh || option.label_en || concept));
      const days = Number(option.horizon_days);
      const horizon = Number.isFinite(days) && days > 0 ? tr(`${days}-day horizon`, `${days} 天时限`) : '';
      const origin = String(option.time_origin || '').trim();
      const detail = [horizon, origin].filter(Boolean).join(' · ');
      return `<button class="gpi-decision-option" type="button" data-gpi-plan-decision-code="${esc(SCOPE_CODE)}" data-gpi-plan-decision-option="${esc(concept)}"${disabledAttr}><strong>${esc(label)}</strong>${detail ? `<small>${esc(detail)}</small>` : ''}</button>`;
    }).filter(Boolean).join('');
    return primary + alternatives;
  }

  window.EasyICU.guidedPi.declare('outcomeScope', { SCOPE_CODE, descriptor, optionsHtml });
})();
