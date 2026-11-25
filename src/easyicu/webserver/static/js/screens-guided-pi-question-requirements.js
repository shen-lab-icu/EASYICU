/* Owner: the plan review card's question-requirement block.

   The host projects the record of what the question asks of the plan
   (workflow.plan_review_summary.question_requirements, owned by
   pi_copilot/question_requirement_notes.py): the judgment of the plan under
   review, or the planning record when there is none, which may not hold for
   the plan.  This owner renders only what a reviewer must look at, and every
   line names its source: a requirement the plan does not answer or cannot
   carry out, a claim the plan made that EasyICU did not verify, and, on a
   route that lists no requirements, each concept the question names.  Quotes
   and notes come from the question or a model, so each is truncated here and
   the whole line is escaped. */
(function () {
  'use strict';

  const QUOTE_LIMIT = 240;
  const NOTE_LIMIT = 300;
  // The run files the block may link: the record it read.
  const RECORD_FILES = new Set(['question_requirements_review.json', 'question_requirements.json']);

  function clip(value, limit) {
    const text = String(value == null ? '' : value).replace(/\s+/g, ' ').trim();
    return text.length > limit ? `${text.slice(0, limit - 1)}…` : text;
  }

  function itemLine(item, tr) {
    const line = itemLineText(item, tr);
    return item.restored_by_host === true
      ? line + tr(' (the revised plan left this out; EasyICU restored it from the previous draft)', '（修订后的计划漏掉了这一项，EasyICU 按上一稿补回）')
      : line;
  }

  function itemLineText(item, tr) {
    const quote = clip(item.quote, QUOTE_LIMIT);
    if (item.disposition === 'not_covered') {
      if (item.open_item?.reason) {
        const { covered_part: covered, reason } = item.open_item;
        const part = covered ? tr(covered.en, covered.zh) + ' ' : '';
        return part + tr(`Open item “${quote}”. ${reason.en}`, `待解决事项「${quote}」。${reason.zh}`);
      }
      const choice = item.exposure_choice;
      if (choice && Array.isArray(choice.additional_exposures) && choice.additional_exposures.length) {
        const primary = clip(choice.primary_exposure, 128);
        const others = clip(choice.additional_exposures.join(', '), 200);
        return tr(
          `The question asks to analyse ${primary} and ${others}. Which should the revised plan carry: analyse both; keep ${primary} primary and ${others} secondary; or analyse only ${primary}? Reply in the conversation before approval.`,
          `题面要求分析 ${primary} 及 ${others}。修改后的计划应如何安排：两者都分析；保留 ${primary} 为主要暴露、${others} 为次要暴露；还是只分析 ${primary}？请在对话中选择后再批准。`,
        );
      }
      if (item.missing_exposure_owners?.length) {
        const missing = clip(item.missing_exposure_owners.join(', '), NOTE_LIMIT);
        return tr(
          `Exposure arrangement recorded. The plan still needs a separate outcome analysis for ${missing}: “${quote}”`,
          `已记录暴露安排。计划仍需对 ${missing} 单独开展结局分析：「${quote}」`,
        );
      }
      const gap = item.design_gap && typeof item.design_gap === 'object' ? item.design_gap : null;
      if (gap) {
        const why = clip(gap.explanation, NOTE_LIMIT);
        return tr(
          `This design cannot meet the requirement “${quote}”${why ? `: ${why}` : ''} Revise the study design with an offered alternative, or confirm a partial answer.`,
          `当前设计无法满足这一要求「${quote}」（地标设计会保留排除截止点到地标之间发生的暴露）。可改用所列替代设计，或确认作为部分回答。`,
        );
      }
      return tr(`Not answered by this plan: “${quote}”`, `这份计划没有回答：「${quote}」`);
    }
    if (item.disposition === 'covered_by_default_section') {
      const section = clip(item.default_section, NOTE_LIMIT);
      return section
        ? tr(
          `Covered by default report section (${section}): “${quote}”`,
          `由默认报告章节覆盖（${section}）：「${quote}」`,
        )
        : tr(
          `Covered by default report section: “${quote}”`,
          `由默认报告章节覆盖：「${quote}」`,
        );
    }
    if (item.disposition === 'adopted_default_with_limitation') {
      const limitation = clip(item.limitation, NOTE_LIMIT);
      return limitation
        ? tr(
          `Default handling adopted with recorded limitation: “${quote}” — ${limitation}`,
          `已采用默认处理并记录局限：「${quote}」——${limitation}`,
        )
        : tr(
          `Default handling adopted with recorded limitation: “${quote}”`,
          `已采用默认处理并记录局限：「${quote}」`,
        );
    }
    if (item.disposition === 'capability_gap') {
      return item.source === 'host_verified'
        ? tr(`This plan cannot carry out: “${quote}”`, `这份计划做不到：「${quote}」`)
        : tr(
          `Planning states this plan cannot carry out (not verified by EasyICU): “${quote}”`,
          `规划声明这份计划做不到（EasyICU 未核实）：「${quote}」`,
        );
    }
    // A quoted sentence keeps its words, not its full stop: the line adds its own.
    const said = quote.replace(/[。．.；;]+$/u, '');
    const stated = tr(`The plan states: ${said}. Verification is still needed.`, `计划中写明：${said}。尚需核对。`);
    const note = item.disposition === 'definition_only' ? clip(item.note, NOTE_LIMIT) : '';
    return note
      ? stated + tr(` (the plan says it only defines: ${note})`, `（计划说它只用于定义：${note}）`)
      : stated;
  }

  function unstatedLine(row, tr) {
    const evidence = clip(row.evidence, QUOTE_LIMIT);
    return row.read
      ? tr(
        `Planning did not list the question's requirements; the plan reads “${evidence}”, which the question names — check that the plan answers it`,
        `规划时没有逐项列出题面要求；计划读取了题面提到的「${evidence}」，请核对计划是否回答了它`,
      )
      : tr(
        `Planning did not list the question's requirements; no step reads “${evidence}”, which the question names — check whether the plan leaves it out`,
        `规划时没有逐项列出题面要求；题面提到的「${evidence}」没有被任何步骤读取，请核对计划是否遗漏了它`,
      );
  }

  function exposureArrangement(workflow, tr) {
    if (workflow?.next_action_code !== 'question_requirement_not_covered') return null;
    const summary = workflow.plan_review_summary;
    const questions = Array.isArray(summary?.authorization_questions) ? summary.authorization_questions : [];
    const typed = questions.some(item =>
      item?.code === 'ROSTER_ARRANGEMENT_CHOICE'
      && (item.decision_context?.confirm_action || item.decision_context?.forward_action));
    if (typed) return null;
    const offer = summary?.exposure_arrangement;
    if (!offer?.primary || !Array.isArray(offer.additional) || !offer.additional.length) return null;
    const labels = {
      primary_and_secondary: tr('Use primary and secondary exposures', '区分主要和次要暴露'),
      analyse_both: tr('Analyse all exposures', '分析所有暴露'),
      only_primary: tr('Analyse only the primary exposure', '仅分析主要暴露'),
    };
    const options = Object.fromEntries(Object.keys(labels).map(id => [
      id, tr(offer.options?.[id]?.en, offer.options?.[id]?.zh),
    ]).filter(([, message]) => message));
    const defaultOption = offer.default_option;
    if (!Object.hasOwn(options, defaultOption)) return null;
    const conceptName = concept => {
      const row = window.EU_CATALOG?.dict?.[concept];
      return row ? tr(row[0], row[1]) || concept : concept;
    };
    const primary = clip(conceptName(offer.primary), 128);
    const additional = offer.additional.map(concept => clip(conceptName(concept), 128)).join(tr(', ', '、'));
    return {
      defaultOption, options,
      note: defaultOption === 'analyse_both'
        ? tr(`EasyICU proposes separate analyses for ${primary} and ${additional}.`, `EasyICU 建议分别分析 ${primary} 和 ${additional}。`)
        : tr(`EasyICU proposes ${primary} as the primary exposure and ${additional} as secondary exposures.`, `EasyICU 建议将 ${primary} 作为主要暴露，将 ${additional} 作为次要暴露。`),
      alternatives: Object.keys(options).filter(id => id !== defaultOption).map(id => ({ id, label: labels[id] })),
    };
  }

  function offeredExposureChoice(item, offer) {
    const choice = item.exposure_choice;
    return offer && choice && item.disposition === 'not_covered' && item.source === 'host_verified'
      && choice.primary_exposure === offer.primary && Array.isArray(choice.additional_exposures)
      && Array.isArray(offer.additional) && choice.additional_exposures.length === offer.additional.length
      && choice.additional_exposures.every((concept, index) => concept === offer.additional[index]);
  }

  function notesHtml(summary, { tr, esc, recordLink = () => '' }) {
    const notes = summary && summary.question_requirements;
    const lines = [];
    // The study's recorded all-rows decision against the question's population.
    const conflict = summary && Array.isArray(summary.question_population_conflict)
      ? summary.question_population_conflict.filter(Boolean).map(words => clip(words, 80)) : [];
    if (conflict.length) {
      const words = conflict.join(tr(', ', '、'));
      lines.push(tr(
        `The study settings record that the study takes every patient, but the question restricts it to “${words}” patients. They disagree: say in the conversation which one the study uses, then generate the plan again.`,
        `研究设置中记录了不限定人群（纳入全部患者），而题面限定为「${words}」患者，两者不一致。请在对话中说明以哪一个为准，再重新生成计划。`,
      ));
    }
    const readings = summary && summary.coordinate_readings;
    if (readings && readings.status === 'unavailable') lines.push(tr(
      'The source record for the plan’s automatically selected outcome and exposure could not be verified. Check these coordinates in the complete plan.',
      '计划自动选择暴露与结局的来源记录无法核验，请直接核对完整计划中的指标。',
    ));
    else if (readings && readings.status === 'shown') {
      // The exposure the plan is built on is the coordinate the host read;
      // a grouping of another concept compares something else (hosted pilot:
      // "65 岁…请调整性别" read sex while the plan grouped age). Say so first.
      const items = Array.isArray(readings.items) ? readings.items : [];
      const exposure = items.find(row => row && row.role === 'exposure' && row.basis === 'keyword' && row.concept);
      const groups = summary.exposure_groups && summary.exposure_groups.status === 'shown'
        && Array.isArray(summary.exposure_groups.groupings) ? summary.exposure_groups.groupings.filter(Boolean) : [];
      if (exposure && groups.length && !groups.some(group => group.concept === exposure.concept)) {
        const grouped = clip(tr(groups[0].concept_label_en, groups[0].concept_label_zh) || groups[0].concept_label_en || groups[0].concept, 80);
        const read = clip(tr(exposure.label_en, exposure.label_zh) || exposure.label_en || exposure.concept, 80);
        lines.push(tr(
          `This plan groups by ${grouped}, but the exposure EasyICU read from the question is ${read}. They disagree: before approving, say in the conversation which one the study compares.`,
          `这份计划按「${grouped}」分组比较，但 EasyICU 从题面读到的暴露是「${read}」，两者不一致。批准前请在对话里说明要比较的是哪一个。`,
        ));
      }
      items.slice(0, 2)
        .filter(row => row && row.basis === 'keyword' && ['exposure', 'outcome'].includes(row.role))
        .forEach(row => {
          const role = row.role === 'exposure' ? tr('Exposure', '暴露') : tr('Outcome', '结局');
          const name = clip(tr(row.label_en, row.label_zh) || row.label_en || row.label_zh || tr('Unlabelled measure', '未命名指标'), 80);
          const vocab = window.AGENT_READER_VOCAB;
          const category = vocab && typeof vocab.category === 'function' ? vocab.category(row.category) : '';
          const evidence = clip(row.evidence, QUOTE_LIMIT);
          lines.push(tr(
            // The measure is EasyICU's pick for the words; the words may be
            // the researcher's confirmed label, the measure is not.
            `${role}: ${name}${category ? ` (${category})` : ''} — the measure EasyICU chose for${evidence ? ` “${evidence}”` : ' the question'}. Check it is the definition you mean before approving the plan; request changes in the conversation if not.`,
            `${role}：${name}${category ? `（${category}）` : ''}——EasyICU 为题面${evidence ? `“${evidence}”` : ''}选定的指标。批准计划前请核对这是否是你要的定义；不是的话在对话里说明。`,
          ));
        });
    }
    if (notes && notes.status === 'unavailable') {
      lines.push(tr('The question-requirements record could not be read, so it is not shown', '题面要求记录无法读取，未显示'));
    } else if (notes && notes.status === 'shown') {
      if (notes.partial_answer === true) lines.push(tr(
        'Review this candidate as a partial answer. Requirements recorded as limitations remain unanswered.',
        '此方案仅回答部分研究问题。记录为局限的要求仍未得到回答。',
      ));
      if (notes.preparation_required === true) lines.push(tr(
        'A plan bound to prepared study data is needed before approval. You can also revise this candidate to address the unanswered requirements.',
        '批准前需要一份绑定已准备研究数据的方案。也可先修订候选方案，回答尚未覆盖的要求。',
      ));
      (Array.isArray(notes.items) ? notes.items : [])
        .filter(item => item && typeof item === 'object')
        .forEach(item => lines.push(itemLine(offeredExposureChoice(item, summary.exposure_arrangement)
          ? { ...item, exposure_choice: null } : item, tr)));
      (Array.isArray(notes.unstated) ? notes.unstated : [])
        .filter(row => row && typeof row === 'object')
        .forEach(row => lines.push(unstatedLine(row, tr)));
      if (lines.length && notes.judged_on_plan_under_review === false) {
        lines.push(tr(
          'These judgments refer to an earlier version of the plan and may not hold for it',
          '这些判定针对改动前的计划，对当前计划可能已不成立',
        ));
      }
      const covered = Math.max(0, Math.floor(Number(notes.covered_count) || 0));
      if (lines.length && covered) {
        lines.push(tr(
          `${covered} more ${covered === 1 ? 'is' : 'are'} covered by the plan or host delivery (verified by EasyICU)`,
          `另有 ${covered} 项已由计划或宿主交付覆盖（EasyICU 已核实）`,
        ));
      }
    }
    if (!lines.length) return '';
    // recordLink(file) returns the confirmation owner's own resource button
    // (trusted HTML) for the record the block read; an unreadable record has
    // nothing to open.
    const linked = notes && notes.status === 'shown' && RECORD_FILES.has(notes.record) ? recordLink(notes.record) : '';
    const link = linked ? `<div class="gpi-question-requirements-link">${linked}</div>` : '';
    const planDecisions = window.EasyICU && window.EasyICU.guidedPi && typeof window.EasyICU.guidedPi.optional === 'function'
      ? window.EasyICU.guidedPi.optional('planDecisions')
      : null;
    const forwardDecision = notes && notes.status === 'shown' && notes.judged_on_plan_under_review !== false
      && !(summary && summary.exposure_arrangement)
      && notes.forward_decision && typeof notes.forward_decision === 'object'
      ? notes.forward_decision
      : null;
    const forwardButtons = forwardDecision && planDecisions && typeof planDecisions.optionsHtml === 'function'
      ? planDecisions.optionsHtml(forwardDecision, { tr, esc })
      : '';
    const forwardBlock = forwardButtons
      ? `<div class="gpi-decision-options gpi-question-requirements-actions">${forwardButtons}</div>`
      : '';
    const heading = readings ? tr('Question and plan', '题目与计划') : tr('Question requirements', '题面要求');
    return `<div class="gpi-question-requirements"><strong>${esc(heading)}</strong><ul>${lines.map(line => `<li>${esc(line)}</li>`).join('')}</ul>${forwardBlock}${link}</div>`;
  }

  window.EasyICU.guidedPi.declare('questionRequirements', { exposureArrangement, notesHtml });
})();
