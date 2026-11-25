"""Label ownership and targeted repair for derived reader coordinates."""

from types import SimpleNamespace

from easyicu.concept import catalog
from easyicu.research_agent.reporting.manuscript_audit_repair import (
    _text_integrity_targets, integrity_diagnostics, reader_label_excerpts,
)
from easyicu.research_agent.reporting.manuscript_labels import (
    RAW_READER_LABEL, UNREGISTERED_READER_CODE, audit_reader_display_labels, paper_display_text_projector,
    paper_language_display_labels, replace_registered_reader_codes,
)
from easyicu.research_agent.schema import ConceptDescriptor, ObservationSemantics


def test_registered_event_group_expression_uses_short_label(monkeypatch):
    monkeypatch.setitem(catalog.CONCEPT_DICTIONARY, "ward_alert", ("Ward alert", "病房警报", "boolean"))
    context = SimpleNamespace(variables=[ConceptDescriptor(
        name="ward_alert_max", dtype="int64", source_concept="ward_alert",
        observed_domain={"is_binary": True, "levels": [0, 1]},
        observation_semantics=ObservationSemantics(
            kind="positive_only_event", representative_column="ward_alert_max",
            event_count_column="ward_alert_count", measured_column="ward_alert_measured",
        ),
    )])
    supplied = {"ward_alert_max=0": "ward_alert_max=0", "ward_alert_max=1": "ward_alert_max=1"}
    labels = paper_language_display_labels(context, supplied, include_unlabeled=True)
    assert [labels[key] for key in supplied] == ["No recorded Ward alert event", "Recorded Ward alert event"]
    text = "Groups were ward_alert_max=0 and ward_alert_max=1."
    findings = audit_reader_display_labels(text, labels, context=context, language="en")
    assert replace_registered_reader_codes(text, findings, labels, language="en") == (
        "Groups were No recorded Ward alert event and Recorded Ward alert event."
    )


def test_registered_threshold_expression_uses_its_group_rule(monkeypatch):
    monkeypatch.setitem(catalog.CONCEPT_DICTIONARY, "bed_signal", ("Bed signal", "床位信号", "score"))
    context = SimpleNamespace(variables=[ConceptDescriptor(
        name="bed_signal_max", dtype="float64", source_concept="bed_signal",
    )])
    supplied = {"bed_signal_max>=12": "bed_signal_max>=12", "bed_signal_max>=12.5": "bed_signal_max>=12.5"}
    labels = paper_language_display_labels(context, supplied, include_unlabeled=True)
    assert labels["bed_signal_max>=12.5"] == "Bed signal at least 12.5"
    project = paper_display_text_projector(context, supplied, language="en", registered_codes=True)
    assert project("The cutoff group was bed_signal_max >= 12.5.") == "The cutoff group was bed signal at least 12.5."
    assert "at least 12" not in project("The cutoff group was bed_signal_max >= 12.55.")
    assert "12.55" in project("The cutoff group was bed_signal_max >= 12.55.")


def test_catalog_concept_without_short_label_uses_registered_key(monkeypatch):
    description = "Some extended definition of the signal and how it was measured."
    monkeypatch.setitem(catalog.CONCEPT_DESCRIPTIONS, "ward_observation", (description, ""))
    context = SimpleNamespace(variables=[ConceptDescriptor(
        name="ward_observation_first", source_concept="ward_observation", description=description, dtype="float64",
    )])
    supplied = {"ward_observation_first": description}
    labels = paper_language_display_labels(context, supplied, include_unlabeled=True, allow_code_fallback=False)
    assert labels["ward_observation_first"] == "Ward observation"
    project = paper_display_text_projector(context, supplied, language="en", registered_codes=True)
    assert project("The ward_observation coordinate was reviewed.") == "The ward observation coordinate was reviewed."


def test_label_findings_carry_whole_sentences_into_targeted_repair():
    context = SimpleNamespace(variables=[ConceptDescriptor(name="private_marker", dtype="float64")])
    labels = {"referral_path": "Referral pathway", "referral_path=0": "Direct pathway"}
    registered = 'The Referral pathway category "0" was listed.'
    unregistered = "The private_marker was listed."
    draft = f"## Methods\n\n{registered} The setting was described.\n\n## Results\n\n{unregistered}\n"
    findings = audit_reader_display_labels(draft, labels, context=context, language="en")
    assert [(item.code, item.key, item.section, item.excerpt) for item in findings] == [
        (RAW_READER_LABEL, "referral_path=0", "methods", registered),
        (UNREGISTERED_READER_CODE, "private_marker", "results", unregistered),
    ]
    detail = {"reason_codes": [item.code for item in findings], "text_integrity_sentences": reader_label_excerpts(draft, findings)}
    assert [draft[span.start:span.end] for span, _ in _text_integrity_targets(draft, detail, None)] == [
        registered, unregistered,
    ]
    diagnostics = integrity_diagnostics(draft, detail, label_findings=findings)
    assert [(item.section, item.sentence) for item in diagnostics] == [("methods", registered), ("results", unregistered)]


def test_registered_methods_render_group_and_unit_rules(monkeypatch):
    from easyicu.research_agent.reporting import manuscript_method_facts as facts

    monkeypatch.setitem(catalog.CONCEPT_DICTIONARY, "ward_alert", ("Ward alert", "病房警报", "boolean"))
    receipt = SimpleNamespace(sha256="synthetic", evidence_id="source")
    context = SimpleNamespace(
        primary_exposure="ward_alert_max", target_outcome=None,
        user_preferences=None,
        variables=[ConceptDescriptor(
            name="ward_alert_max", dtype="int64", source_concept="ward_alert",
            unit_normalization="window_presence_max",
        )],
    )
    supplied = {
        "ward_alert_max": "Ward alert",
        "ward_alert_max=0": "No recorded Ward alert event",
        "ward_alert_max=1": "Recorded Ward alert event",
    }
    value = "Ward alert (levels 0, 1; reference 0, primary contrast 1) classified in the window"
    study = {
        "display_labels": supplied,
        "design_selection": {"candidates": [{"disposition": "selected", "estimand": value}]},
    }
    monkeypatch.setattr(facts, "_registered_context", lambda *args: (receipt, context))
    monkeypatch.setattr(facts, "_registered_plan", lambda *args: (receipt, study, ""))
    monkeypatch.setattr(facts, "_run_reproducibility_facts", lambda *args: ())
    evidence = SimpleNamespace(records=lambda: (receipt,), current_verified_records=lambda steps: ())
    rendered, _ = facts.registered_study_facts(evidence, ())
    by_field = {item.source_field.rsplit(".", 1)[-1]: item.text for item in rendered}
    assert "groups No recorded Ward alert event, Recorded Ward alert event" in by_field["estimand"]
    assert "reference No recorded Ward alert event, primary contrast Recorded Ward alert event" in by_field["estimand"]
    assert "any positive observation in the window" in by_field["unit_normalization"]


def test_saved_unit_rule_is_audited_and_deterministically_repaired():
    sentence = "The registered unit rule for Ward alert was “window_presence_max”."
    text = f"## Methods\n\n{sentence}\n"
    findings = audit_reader_display_labels(text, {}, language="en")
    assert [(item.code, item.key, item.excerpt) for item in findings] == [
        (UNREGISTERED_READER_CODE, "window_presence_max", sentence),
    ]
    projected = replace_registered_reader_codes(text, findings, {}, language="en")
    assert "any positive observation in the window" in projected
    assert not audit_reader_display_labels(projected, {}, language="en")


def test_legacy_registered_event_labels_still_project_as_short_names(monkeypatch):
    from easyicu.research_agent.reporting.manuscript_tables import (
        ManuscriptTableProjectionError, _registered_event_group_labels,
    )

    monkeypatch.setitem(catalog.CONCEPT_DICTIONARY, "ward_alert", ("Ward alert", "病房警报", "boolean"))
    name = "ward_alert_max"
    description = "Ward alert: a signal registered under the operational definition"
    term = "ward alert confirmed by the registered procedure"
    context = SimpleNamespace(variables=[ConceptDescriptor.model_validate({
        "name": name, "dtype": "int64", "source_concept": "ward_alert", "description": description,
        "observation_semantics": {
            "kind": "positive_only_event", "representative_column": name,
            "event_count_column": "ward_alert_count", "measured_column": "ward_alert_measured",
        },
        "clinical_definition": {
            "contract_id": "ward_alert", "definition": term, "version": "synthetic",
            "source_id": "synthetic_registry", "status": "registered",
            "validation_status": "synthetic", "canonical_definition": True,
        },
    })])
    prior_labels = {name: description, f"{name}=0": f"No recorded {term} event"}
    try:
        projected = _registered_event_group_labels(context, prior_labels, name)
    except ManuscriptTableProjectionError:
        projected = {}
    assert (projected.get(name), projected.get(f"{name}=0")) == ("Ward alert", "No recorded Ward alert event")
