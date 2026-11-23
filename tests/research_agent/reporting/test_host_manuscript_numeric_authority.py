"""Host labels and availability sentences keep their own numeric authority."""

import json
from types import SimpleNamespace

import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceEnforcementMode, EvidenceStore
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.reporting.manuscript_audit_repair import integrity_diagnostics
from easyicu.research_agent.reporting.manuscript_draft_delivery import stop_for_integrity_codes
from easyicu.research_agent.reporting.manuscript_finding_classes import UNVERIFIED_EVIDENCE
from easyicu.research_agent.reporting.manuscript_labels import paper_display_text_projector
from easyicu.research_agent.reporting.manuscript_provenance import build_manuscript_provenance
from easyicu.research_agent.reporting.manuscript_state import BlockedBody
from easyicu.research_agent.schema import AnalysisPlan, CritiqueReport


def _bind(store, scaffold, *, labels, records=(), monkeypatch):
    monkeypatch.setattr(write_phase, "compile_primary_counts_only_report_facts", lambda *args, **kwargs: ())
    plan = AnalysisPlan(research_question="Describe the synthetic cohort.", steps=[], display_labels=labels)
    return write_phase._bind_and_review_manuscript(
        SimpleNamespace(_evidence_enforcement_mode=EvidenceEnforcementMode.STRICT),
        critic=SimpleNamespace(review_manuscript=lambda **_: CritiqueReport(reviewer="test", status="pass")),
        evidence=store, findings=[], literature=None, per_step_records=records,
        current_evidence_names=store.current_resolvable_names(records), scaffold=scaffold,
        writer_error_message=None, writer_probe_mode=False, writer_probe_failed_steps=(),
        run_dir=store.root, reader_display_labels=labels, manuscript_language="en", plan=plan,
    )


# Supervisor S2168: digits inside registered labels (stage, criteria version, time window)
# are never numeric claims.
@pytest.mark.parametrize("label", [
    "Day-7 creatinine",
    "Sepsis-3 status",
    "Highest lactate in the first 24 hours",
    "KDIGO stage 2 acute kidney injury",
])
def test_host_projected_label_digits_are_opaque_to_numeric_binding(tmp_path, monkeypatch, label):
    store = EvidenceStore(tmp_path, enforcement_mode="strict")
    summary = {"n_records": 70}
    store.register_json(kind="statistic", filename="summary.json", evidence_id="syn_summary",
                        description="Synthetic count", payload=summary, produced_by_step="syn")
    store.register_step_summary_numerics(step_id="syn", evidence_id="syn_summary", summary=summary)
    records = [{"step_id": "syn", "status": "ok", "evidence_ids": ["syn_summary"],
                "step_summary_evidence_id": "syn_summary", "step_summary": summary}]
    labels = {"day_marker": label}
    store.register_json(
        kind="log", filename="analysis_plan.json", evidence_id="analysis_plan",
        description="Synthetic label registration", producer="planner", generation_mode="llm",
        payload={"research_question": "Describe the synthetic cohort.", "steps": [], "display_labels": labels},
    )
    def insert_host_prose(scaffold, **_):
        return scaffold + "\nThere were 70 records {evidence:syn_summary}.\n", (), ()

    monkeypatch.setattr(write_phase, "_project_registered_report_content", insert_host_prose)
    draft = (
        "# Synthetic study\n\n## Methods\n\n"
        "The analysis recorded day_marker for the cohort {evidence:syn_summary}.\n"
    )
    binding = _bind(store, draft, labels=labels, records=records, monkeypatch=monkeypatch)
    assert f"recorded {label.casefold()} for the cohort" in binding.bound.casefold()
    assert {claim.source_field for claim in binding.numeric_binding_map.values()} == {"n_records"}


def test_reader_label_projection_preserves_bound_source_coordinates():
    project = paper_display_text_projector(
        None, {"local_marker": "Synthetic marker"}, language="en", registered_codes=True,
    )
    footnote = ("[^claim_1]: value=70; step=syn; field=display_labels.local_marker; "
                "evidence=syn; authority=definition")
    assert project(f"Recorded local_marker.\n\n{footnote}") == f"Recorded synthetic marker.\n\n{footnote}"


def _baseline_table(store):
    store.register_text(
        kind="table", filename="table_one.csv", evidence_id="syn_baseline_table",
        description="Synthetic aggregate baseline", produced_by_step="syn_baseline",
        generation_mode="deterministic_standard",
        text=("variable,group,denominator_n,nonmissing_n,missing_n\n"
              "day_marker,Overall,80,70,10\n"
              "opaque_marker,Overall,80,60,20\n"),
    )
    summary = {"status": "ok", "analysis_family": "grouped_table_one",
               "output_files": {"table:table_one": "table_one.csv"}}
    store.register_json(kind="statistic", filename="step_summary.json", evidence_id="syn_baseline_summary",
                        description="Synthetic baseline summary", payload=summary, produced_by_step="syn_baseline")
    return [{"step_id": "syn_baseline", "status": "ok", "step_summary": summary,
             "evidence_ids": ["syn_baseline_table", "syn_baseline_summary"],
             "step_summary_evidence_id": "syn_baseline_summary"}]


def _baseline_binding(tmp_path, monkeypatch):
    store = EvidenceStore(tmp_path, enforcement_mode="strict")
    records = _baseline_table(store)
    labels = {"day_marker": "Day-7 creatinine"}
    draft = "## Methods\n\n### Variables\n\nBaseline measurements were described.\n"
    draft, _ = write_phase.project_source_method_facts(draft, evidence=store, per_step_records=records)
    return store, _bind(store, draft, labels=labels, records=records, monkeypatch=monkeypatch)


def test_baseline_availability_registers_both_claims_before_binding(tmp_path, monkeypatch):
    store, binding = _baseline_binding(tmp_path, monkeypatch)
    assert "Recorded baseline availability for “Day-7 creatinine”" in binding.bound
    assert {row.source_field for row in store.numeric_claims()} == {
        "table_one.rows[0].nonmissing_n", "table_one.rows[0].denominator_n",
    }
    payload = build_manuscript_provenance(manuscript=binding.bound, evidence=store)
    assert {row["source_field"] for row in payload["claims"]} == {
        "table_one.rows[0].nonmissing_n", "table_one.rows[0].denominator_n",
    }
    assert {row["evidence"]["evidence_id"] for row in payload["claims"]} == {"syn_baseline_table"}


def test_baseline_availability_omits_unresolved_label(tmp_path, monkeypatch):
    _, binding = _baseline_binding(tmp_path, monkeypatch)
    assert "opaque marker" not in binding.bound


def test_unresolved_numeric_claim_localizes_the_integrity_receipt(tmp_path):
    store = EvidenceStore(tmp_path, enforcement_mode="strict")
    sentence = f"The observed count was 70[^claim_1] {'in the synthetic cohort ' * 20}."
    bound = (
        f"## Results\n\nThe cohort was described.\n\n{sentence}\n\n"
        "[^claim_1]: value=70; step=syn; field=counts.observed; evidence=syn; authority=definition\n"
    )
    findings = []
    write_phase._persist_manuscript_provenance_artifact(
        bound=bound, numeric_binding_map={}, run_dir=tmp_path, evidence=store, findings=findings,
    )
    diagnostics = integrity_diagnostics(bound, {"reason_codes": [UNVERIFIED_EVIDENCE]}, audit_findings=findings)
    stop_for_integrity_codes(
        [UNVERIFIED_EVIDENCE], diagnostics=diagnostics,
        run_dir=tmp_path, evidence=store, body=BlockedBody(bound, "bound"),
    )
    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text())
    row, = receipt["integrity_stop"]["findings"]
    assert (row["section"], row["sentence_index"]) == ("results", 2)
    assert row["excerpt"].startswith("The observed count was 70") and len(row["excerpt"]) <= 300
    assert (row["claim_id"], row["cited_field"], row["authority"]) == ("claim_1", "counts.observed", "definition")
