import json
from types import SimpleNamespace

import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.reporting.manuscript_audit_repair import NUMERIC_REMOVAL, run_manuscript_audit_repair
from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values
from easyicu.research_agent.reporting.writer_evidence import repair_writer_sensitivity_counts
from easyicu.research_agent.robustness.panel import RobustnessPanel, RobustnessPanelRow


_FIELD = "independent_sensitivity_variant_count"


@pytest.fixture
def registered_grid(tmp_path):
    def register(total):
        evidence = EvidenceStore(tmp_path)
        panel = RobustnessPanel.from_rows([
            RobustnessPanelRow(
                spec_id=f"variant_{index}", axis="primary" if index == 0 else "model",
                independent_variant=True, converged=True, point_estimate=1.4,
                ci_low=1.1, ci_high=1.7, se=None, evidence_id="", n=100,
                effect_scale="OR", estimand_id="synthetic_effect",
                contrast_id="contrast", effect_unit="units",
            )
            for index in range(total + 1)
        ], primary_spec_id="variant_0")
        source = tmp_path / "robustness_panel.json"
        source.write_text(json.dumps(panel.to_dict()), encoding="utf-8")
        evidence.register_file(
            kind="statistic", description="Synthetic sensitivity grid", source_path=source,
            evidence_id="robustness_panel", producer="pipeline", generation_mode="system",
        )
        return evidence

    return register


@pytest.mark.parametrize("sentence", [
    "Two sensitivity analyses showed wider intervals.",
    "In three sensitivity analyses excluding a prespecified group, estimates moved toward the null.",
    "Two robustness specifications yielded wider intervals.",
    "We found that two sensitivity analyses were prespecified for the subgroup.",
])
def test_subset_is_left_unchanged(registered_grid, sentence):
    evidence = registered_grid(5)
    scaffold = f"## Results\n{sentence}\n"
    findings = []

    repaired = repair_writer_sensitivity_counts(scaffold, evidence=evidence, records=[], findings=findings)

    assert (repaired, findings, evidence.authoritative_numeric_claims([])) == (scaffold, [], [])


@pytest.mark.parametrize(("statement", "canonical"), [
    ("We prespecified four sensitivity analyses", "We prespecified 3 independent sensitivity variants"),
    ("THE ANALYSIS PLAN INCLUDED FOUR ROBUSTNESS SPECIFICATIONS",
     "THE ANALYSIS PLAN INCLUDED 3 independent sensitivity variants"),
    ("Four sensitivity analyses were planned", "3 independent sensitivity variants were planned"),
    ("A total of four sensitivity analyses formed the grid",
     "A total of 3 independent sensitivity variants formed the grid"),
    ("The grid contained four sensitivity analyses in total",
     "The grid contained 3 independent sensitivity variants in total"),
    ("All four sensitivity analyses formed the panel", "All 3 independent sensitivity variants formed the panel"),
])
def test_explicit_grid_total_is_repaired_and_binds(registered_grid, statement, canonical):
    evidence = registered_grid(3)
    subset = "Two sensitivity analyses yielded wider intervals."
    scaffold = f"## Methods\n{statement}.\n\n## Results\n{subset}\n"
    findings = []

    repaired = repair_writer_sensitivity_counts(scaffold, evidence=evidence, records=[], findings=findings)
    bound = evidence.bind_manuscript(repaired, per_step_records=[])
    _, bindings, untraced = bind_numeric_values(bound, evidence=evidence, per_step_records=[])

    assert (
        repaired,
        [(item.severity, item.detail) for item in findings],
        {(claim.canonical, claim.source_field) for claim in bindings.values()},
        untraced,
    ) == (
        f"## Methods\n{canonical} {{evidence:robustness_panel}}.\n\n## Results\n{subset}\n",
        [("warning", {"metric": _FIELD, "claimed": 4, "registered": 3})],
        {(3, _FIELD)},
        [],
    )


@pytest.mark.parametrize("subset", [
    "2 sensitivity analyses had wider intervals",
    "2 had wider intervals, whereas two sensitivity analyses had narrower intervals",
    "2 sensitivity analyses were performed on a subgroup",
])
def test_of_clause_only_rewrites_the_denominator(registered_grid, subset):
    evidence = registered_grid(3)
    findings = []
    scaffold = f"## Results\nOf 6 sensitivity analyses, {subset}.\n"

    repaired = repair_writer_sensitivity_counts(scaffold, evidence=evidence, records=[], findings=findings)
    rerun = repair_writer_sensitivity_counts(repaired, evidence=evidence, records=[], findings=findings)

    assert (repaired, rerun, [item.detail["claimed"] for item in findings]) == (
        f"## Results\nOf 3 independent sensitivity variants, {subset} {{evidence:robustness_panel}}.\n",
        repaired,
        [6],
    )


def test_matching_subset_cannot_bind_to_the_registered_denominator(registered_grid):
    evidence = registered_grid(3)
    scaffold = (
        "## Results\nOf 6 sensitivity analyses, 3 independent sensitivity variants had wider intervals.\n"
    )
    repaired = repair_writer_sensitivity_counts(scaffold, evidence=evidence, records=[], findings=[])
    bound = evidence.bind_manuscript(repaired, per_step_records=[])
    marked, bindings, untraced = bind_numeric_values(bound, evidence=evidence, per_step_records=[])

    assert (
        "Of 3[^claim_" in marked,
        {(claim.canonical, claim.source_field) for claim in bindings.values()},
        untraced,
    ) == (True, {(3, _FIELD)}, ["3"])


@pytest.mark.parametrize("sentence", [
    "Seven sensitivity analyses showed wider intervals.",
    "7 sensitivity analyses failed to converge.",
])
def test_oversized_subset_reaches_the_section_repair(registered_grid, tmp_path, sentence):
    evidence = registered_grid(3)
    scaffold = f"## Results\n{sentence}\n"
    corrected = "## Results\nThe variants are described below.\n"
    findings = []
    requests = []

    def draft(request):
        if request is not None:
            requests.append(request)
        return SimpleNamespace(scaffold=corrected if request else scaffold, writer_error_message=None)

    def bind(candidate):
        text, _ = write_phase._adjudicate_writer_scaffold(
            candidate.scaffold, evidence=evidence, per_step_records=[], run_dir=None, findings=findings,
            unregistered_evidence=(), host_model_rosters=True,
        )
        return SimpleNamespace(bound=text)

    unchanged = repair_writer_sensitivity_counts(scaffold, evidence=evidence, records=[], findings=findings)
    mismatch = [(item.validator, item.severity, item.detail) for item in findings]
    findings.clear()
    _, binding = run_manuscript_audit_repair(
        draft=draft, bind=bind, section_errors=lambda *args: {}, findings=findings,
        run_dir=tmp_path, evidence=evidence,
    )
    request = requests[0] if requests else ("", {})
    instructions = " ".join(request[1].get("results", ()))

    assert (
        unchanged, mismatch, request[0], NUMERIC_REMOVAL in instructions,
        sentence in instructions, "registered grid contains 3" in instructions, binding.bound,
    ) == (scaffold, [("manuscript_numeric_auditor", "error", {
        "metric": _FIELD, "claimed": 7, "registered": 3, "section": "results", "sentence": sentence,
    })], scaffold, True, True, True, corrected)


def test_invalid_partitive_survives_draft_preflight_for_repair(registered_grid, tmp_path):
    evidence = registered_grid(0)
    scaffold = "## Results\nOf 6 sensitivity analyses, 2 had wider intervals.\n"

    result = write_phase._repair_robustness_reader_prose(
        scaffold=scaffold, run_dir=tmp_path, findings=[], evidence=evidence, per_step_records=[],
    )

    assert result == (scaffold, True)


def test_chinese_manuscript_keeps_english_technical_gloss(registered_grid, monkeypatch, tmp_path):
    evidence = registered_grid(3)
    scaffold = "## 结果\n我们完成了预设分析（We performed four sensitivity analyses）。\n"
    findings = []

    class ReachedAdjudication(Exception):
        pass

    def check_adjudication(text, **kwargs):
        assert (text, findings, evidence.authoritative_numeric_claims([])) == (scaffold, [], [])
        raise ReachedAdjudication

    monkeypatch.setattr(write_phase, "adjudicate_registered_sentences", check_adjudication)
    with pytest.raises(ReachedAdjudication):
        write_phase._bind_and_review_manuscript(
            SimpleNamespace(), critic=None, evidence=evidence, findings=findings,
            literature=None, per_step_records=[], current_evidence_names=["robustness_panel"],
            scaffold=scaffold, writer_error_message=None, writer_probe_mode=False,
            writer_probe_failed_steps=[], run_dir=tmp_path, reader_display_labels={},
            manuscript_language="zh",
        )
