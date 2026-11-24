'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const modules = {};
const window = { EasyICU: { guidedPi: {
  declare: (name, value) => { modules[name] = value; },
  optional: name => modules[name],
  require: name => modules[name],
} } };
for (const path of process.argv.slice(2)) {
  vm.runInNewContext(fs.readFileSync(path, 'utf8'), { window });
}

const tr = en => en;
const esc = value => String(value).replaceAll('<', '&lt;');
const decision = {
  code: 'ADJUSTMENT_SET_NOT_USER_CONFIRMED',
  proposed_covariates: ['example_adjustment'],
  decision_context: {
    options: [{
      option_id: 'accept_proposed_adjustment', kind: 'decision',
      label_en: 'Confirm the proposed set', effect_en: 'Regenerate for review',
    }],
    recommended_option_id: 'accept_proposed_adjustment',
    confirm_action: 'accept_proposed_adjustment',
    recommendation_reason: { en: 'The verified roster uses <baseline> variables.' },
    card_sha256: 'a'.repeat(64),
  },
};
const workflow = {
  next_action_code: 'plan_scientific_changes_required',
  plan_review_summary: { authorization_questions: [decision] },
};
const rendered = modules.confirmation.create({
  tr, esc, iconHtml: () => '', resourceButton: () => '',
  sessionIsStale: () => false, busy: () => false, session: () => ({}), workflow: () => workflow,
}).workflowConfirmationHtml();
assert.match(rendered, /data-gpi-recommended-choice[^>]*data-gpi-plan-decision-option="accept_proposed_adjustment"/);
assert.match(rendered, /The verified roster uses &lt;baseline> variables/);
assert.match(rendered, /data-gpi-plan-decision-card="a{64}"/);

const proposal = {
  expected_revision: 1, digest: 'b'.repeat(64), elements: [], missing: [],
  method_choice: {
    confirm_action: 'clone_censor_weight',
    recommendation_reason: { en: 'The trial assigns treatment during the grace period.' },
    options: [{ option_id: 'iptw', kind: 'prefill', label_en: 'Keep IPTW', draft_en: 'Keep IPTW: ' }],
  },
};
const trial = {
  next_action_code: 'target_trial_statement_needed',
  target_trial_card: { state: 'clarification', proposal },
};
const confirmation = modules.targetTrial.confirmation(trial, tr);
assert.equal(confirmation.approve, 'Confirm switch to clone, censor and weight');
assert.equal(confirmation.compileTrialProposal, true);
assert.equal(modules.targetTrial.proposalRequest(trial, {
  binding: { study_context_id: 'example_study', study_revision: 1 },
}, 'example_project').proposal_sha256, proposal.digest);
const trialHtml = modules.targetTrial.bodyHtml(trial, { tr, esc });
assert.match(trialHtml, /assigns treatment during the grace period/);
assert.match(trialHtml, /data-gpi-composer-prefill="Keep IPTW: "/);

const arrangement = {
  next_action_code: 'question_requirement_not_covered',
  plan_review_summary: {
    exposure_arrangement: {
      primary: 'example_first', additional: ['example_second'], default_option: 'primary_and_secondary',
      options: { primary_and_secondary: { en: 'Confirm the exposure arrangement' } },
    },
  },
};
assert.ok(modules.questionRequirements.exposureArrangement(arrangement, tr));
arrangement.plan_review_summary.authorization_questions = [{
  code: 'ROSTER_ARRANGEMENT_CHOICE', decision_context: { confirm_action: 'primary_and_secondary' },
}];
assert.equal(modules.questionRequirements.exposureArrangement(arrangement, tr), null);
