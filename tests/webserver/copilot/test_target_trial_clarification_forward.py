"""A researcher can accept a typed trial draft before resolving scientific choices."""

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from easyicu.webserver import study_contexts, target_trial_card, target_trial_setup
from easyicu.webserver import target_trial_proposal as owner


@pytest.fixture
def study(monkeypatch, tmp_path):
    registry = SimpleNamespace(
        treatment_classes=("sample_class",),
        class_agents=lambda _: frozenset({"sample_agent"}),
        entries=[SimpleNamespace(
            database="miiv", concept="sample_event", agents=("sample_agent",),
            absent_in_capture="absent_row_is_no_event",
        )],
    )
    monkeypatch.setattr(owner, "packaged_treatment_capture_registry", lambda: SimpleNamespace(registry=registry))
    monkeypatch.setattr(owner, "supported_treatment_classes", lambda: [
        {"id": "sample_class", "label_en": "sample therapy", "label_zh": "示例治疗"},
    ])
    monkeypatch.setattr("easyicu.webserver.catalog._registered_source_concepts", lambda _: frozenset({
        "sample_event", "example_condition", "example_baseline", "mort_28d", "followup_days_28d",
    }))
    monkeypatch.setattr(
        "easyicu.research_agent.planning.confounder_menu.load_confounder_dictionary",
        lambda: {"example_baseline": SimpleNamespace(category="demographics", target="id_tbl")},
    )
    monkeypatch.setattr(owner, "_indication_concept", lambda _: "example_condition")
    return {
        "id": "synthetic", "revision": 1,
        "data_source": {"database": "miiv", "path": str(tmp_path / "export")},
        "analysis_design": {"analysis_family": "causal_inference", "cluster_unit": "patient"},
    }


def test_partial_draft_names_estimand_change_and_remaining_choices(study):
    study["question"] = (
        "Compare early sample therapy strategies for in-hospital death using target trial emulation. "
        "Use PSM or IPTW."
    )
    card = target_trial_card.target_trial_card(study, None)
    assert card["state"] == "clarification"
    draft = card["proposal"]
    assert draft.get("continue_in_conversation") is True, "A typed partial proposal must offer a user action"
    assert draft["digest"] is None
    fields = {field["key"]: field for field in draft["elements"]}
    assert fields["time_zero"]["typed_value"] == {"hours_after_icu_admission": 1}
    assert fields["grace_period"]["typed_value"] == {"hours": 6}
    assert fields["outcome"]["typed_value"]["endpoint"] == "mort_28d"
    assert fields["outcome"]["basis"] == "changed_outcome"
    assert "in-hospital death" in fields["outcome"]["value"]
    assert fields["adjustment"]["typed_value"] == ["example_baseline"]
    assert fields["method"]["typed_value"] == "clone_censor_weight"
    assert "IPTW" in fields["method"]["value"]
    assert set(draft["missing"]) == {"strategies", "eligibility"}
    assert card["approval"] is None
    owner.packaged_treatment_capture_registry().registry.entries.clear()
    unresolved_capture = target_trial_card.target_trial_card(study, None)["proposal"]
    assert "treatment_capture" in unresolved_capture["missing"]
    assert unresolved_capture["continue_in_conversation"] is True
    assert unresolved_capture["digest"] is None


def test_compilation_records_confirmation_for_the_selected_statement(study, monkeypatch):
    study["question"] = (
        "In patients with example condition, start sample therapy versus deferring it "
        "for 28-day mortality. Use target trial emulation."
    )
    card = target_trial_card.target_trial_card(study, None)
    assert card["state"] == "proposal", "Resolved coordinates must be selectable for compilation"
    draft = card["proposal"]
    monkeypatch.setattr(study_contexts, "get_context", lambda _: study)
    monkeypatch.setattr(study_contexts, "handoff_context", lambda *args, **kwargs: study)
    monkeypatch.setattr(target_trial_card, "latest_target_trial_compile", lambda _: None)
    monkeypatch.setattr(target_trial_setup, "_startable", lambda _: ("unused", "miiv"))
    monkeypatch.setattr(target_trial_setup, "_COMPILE_GATE", SimpleNamespace(acquire=lambda **_: True))
    monkeypatch.setattr(target_trial_setup.jobs, "MANAGER", SimpleNamespace(
        submit=lambda *args: SimpleNamespace(id="synthetic"),
    ))
    records = []
    monkeypatch.setattr(target_trial_setup, "_write_job_record", lambda _, record: records.append(record))
    assert not records
    with pytest.raises(target_trial_setup.TargetTrialSetupError):
        target_trial_card.compile_target_trial_proposal(
            study["id"], expected_revision=study["revision"], proposal_sha256="a" * 64,
        )
    assert not records
    target_trial_card.compile_target_trial_proposal(
        study["id"], expected_revision=study["revision"], proposal_sha256=draft["digest"],
    )
    request = records[0]["request"]
    assert request["spec"]["time_zero"]["hours_after_icu_admission"] == 1
    assert request["spec"]["grace_period"]["hours"] == 6
    assert records[0].get("proposal_confirmation") == {
        "actor": "user", "study_revision": study["revision"], "request_sha256": draft["digest"],
    }, "Only the selected proposal should acquire a user confirmation record"
    assert card["approval"] is None


@pytest.mark.requires_node
def test_clarification_button_uses_the_existing_user_action():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is unavailable")
    static = Path(__file__).resolve().parents[3] / "src/easyicu/webserver/static/js"
    subprocess.run([node, "-", str(static)], check=True, text=True, input=r"""
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const path = require('node:path');
const files = process.argv[2];
const modules = {};
const sandbox = { window: { EasyICU: { guidedPi: {
  declare: (name, value) => { modules[name] = value; },
  optional: name => modules[name],
  require: name => modules[name],
} } } };
for (const file of ['target-trial', 'plan-actions', 'confirmation-data', 'confirmation']) {
  vm.runInNewContext(fs.readFileSync(path.join(files, `screens-guided-pi-${file}.js`), 'utf8'), sandbox);
}
const tr = (en, zh) => en;
const workflow = {
  next_action_code: 'target_trial_statement_needed',
  target_trial_card: { state: 'clarification', proposal: {
    continue_in_conversation: true,
    elements: [{ key: 'outcome', value: '28-day all-cause mortality', basis: 'changed_outcome' }],
    missing: ['eligibility'],
  } },
};
const card = modules.targetTrial.confirmation(workflow, tr);
assert.equal(card.nonApprovable, false, 'The clarification primary action must be enabled');
assert.equal(card.approve, 'Use the proposed values and continue');
assert.equal(card.editLabel, 'Answer in the conversation');
assert.equal(modules.targetTrial.confirmation(workflow, (en, zh) => zh).approve, '采用建议值并继续');
assert.match(modules.targetTrial.bodyHtml(workflow, { tr, esc: String }), /28-day all-cause mortality/);
assert.equal(modules.targetTrial.proposalRequest(workflow, { binding: {} }, 'synthetic'), null);
const rendered = modules.confirmation.create({
  tr, esc: String, iconHtml: () => '', resourceButton: () => '',
  sessionIsStale: () => false, busy: () => false, session: () => ({}), workflow: () => workflow,
}).workflowConfirmationHtml();
assert.match(rendered, /data-gpi-confirm-action>Use the proposed values and continue<\/button>/);
assert.match(rendered, /data-gpi-confirm-edit>Answer in the conversation<\/button>/);
const sent = [];
const plan = modules.planActions.create({ tr, sendText: (...args) => sent.push(args) });
(async () => {
  assert.equal(sent.length, 0);
  await plan.confirmWorkflow(card);
  assert.equal(sent.length, 1);
  assert.match(sent[0][0], /28-day all-cause mortality/);
  assert.match(sent[0][0], /clinical indication/);
  assert.equal(sent[0][1].length, 0, 'The conversation confirmation grants no compile authority');
  assert.equal(sent[0][3], true, 'The confirmation is a visible user message');
  workflow.target_trial_card.proposal.continue_in_conversation = false;
  assert.equal(modules.targetTrial.confirmation(workflow, tr).nonApprovable, true);
})().catch(error => { console.error(error); process.exitCode = 1; });
""")
