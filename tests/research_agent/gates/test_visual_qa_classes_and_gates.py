"""Failing-first tests for visual-QA finding classes and gate semantics (U24).

Pins:
- Exhaustive LAYOUT vs DATA classification across visual QA / figure export emitters;
- Unknown codes and mixed/contradictory messages default conservatively to DATA;
- Layout-only failure keeps analysis_validated unaffected, keeps manuscript_ready
  and publication_ready False, and enables draft_with_open_items;
- DATA, mixed (layout + data), and unknown codes still fail closed.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.gates.visual_qa_classes import (
    DATA_VISUAL_QA_CODES,
    LAYOUT_VISUAL_QA_CODES,
    VISUAL_QA_CLASS_BY_CODE,
    classify_visual_qa_code,
    classify_visual_qa_finding,
    is_layout_only_visual_qa_finding,
    summarize_visual_qa_findings,
    visual_qa_layout_open_item_instruction,
)
from easyicu.research_agent.reporting.completion import (
    RunCompletionDecision,
    RunCompletionFacts,
    completion_outcomes,
)
from easyicu.research_agent.reporting.readiness import _compute_readiness_gates
from easyicu.research_agent.schema import (
    AnalysisPlan,
    AnalysisStep,
    CohortDescriptor,
    ResearchContext,
    ValidationFinding,
)


def _synthetic_context() -> ResearchContext:
    return ResearchContext(
        research_question="Describe synthetic biomarker alpha distribution and synthetic event beta.",
        cohort=CohortDescriptor(
            cohort_name="synth_cohort",
            database="synthetic",
            n_stays=200,
            n_patients=180,
        ),
        variables=[],
        target_outcome="synth_event_beta",
    )


def _synthetic_plan() -> AnalysisPlan:
    return AnalysisPlan(
        research_question="Describe synthetic biomarker alpha distribution and synthetic event beta.",
        steps=[
            AnalysisStep(
                step_id="01_synth_summary",
                planned_analysis_role="primary",
                intent="Summarize synthetic cohort characteristics.",
                expected_outputs=["table:synth_summary"],
                method="descriptive_summary",
            ),
            AnalysisStep(
                step_id="02_synth_audit",
                planned_analysis_role="auxiliary",
                intent="Audit synthetic measurement missingness.",
                expected_outputs=["table:missingness_audit"],
                method="missingness_audit",
            ),
        ],
    )


def _register_synthetic_bundle(evidence: EvidenceStore, run_dir: Path) -> None:
    table_path = run_dir / "synth_summary.csv"
    table_path.write_text("group,n,rate\nA,100,0.20\nB,100,0.35\n", encoding="utf-8")
    table_rec = evidence.register_file(
        kind="table",
        description="Synthetic summary table.",
        source_path=table_path,
        evidence_id="synth_summary",
        produced_by_step="01_synth_summary",
    )
    audit_path = run_dir / "missingness_audit.csv"
    audit_path.write_text("variable,missing_pct\nalpha,5.0\n", encoding="utf-8")
    evidence.register_file(
        kind="table",
        description="Synthetic missingness audit.",
        source_path=audit_path,
        evidence_id="missingness_audit",
        produced_by_step="02_synth_audit",
    )
    pub_dir = run_dir / "publication_figures"
    pub_dir.mkdir(parents=True, exist_ok=True)
    contract_path = pub_dir / "easyicu_publication_figure.figure_contract.json"
    contract_path.write_text(
        (
            '{"figure_id":"easyicu_publication_figure",'
            '"core_claim":"Synthetic biomarker alpha prevalence and event rate.",'
            '"panels":['
            '{"panel_id":"A","title":"Prevalence","role":"descriptive_result","claim":"Synthetic prevalence by stratum.","evidence_ids":["synth_summary"]},'
            '{"panel_id":"B","title":"Missingness audit","role":"audit","claim":"Synthetic missingness summary.","evidence_ids":["missingness_audit"]}'
            '],"source_data":["synth_summary.csv"]}'
        ),
        encoding="utf-8",
    )
    contract_rec = evidence.register_file(
        kind="log",
        description="Synthetic publication figure contract.",
        source_path=contract_path,
        evidence_id="publication_figure_contract",
        producer="publication_figure_skill",
        generation_mode="deterministic_figure_skill",
        metadata={
            "artifact_role": "figure_contract",
            "source_evidence_ids": [table_rec.evidence_id],
            "checkpoint_source_evidence_ids": [table_rec.evidence_id],
        },
    )
    for suffix, content in (("svg", "<svg></svg>"), ("png", "PNGDATA")):
        fig_path = pub_dir / f"easyicu_publication_figure.{suffix}"
        fig_path.write_text(content, encoding="utf-8")
        evidence.register_file(
            kind="figure",
            description=f"Synthetic publication figure ({suffix}).",
            source_path=fig_path,
            evidence_id=f"publication_figure_{suffix}",
            producer="publication_figure_skill",
            generation_mode="deterministic_figure_skill",
            metadata={
                "figure_role": "publication_figure",
                "figure_contract": contract_rec.evidence_id,
                "source_evidence_ids": [table_rec.evidence_id],
                "checkpoint_source_evidence_ids": [table_rec.evidence_id],
            },
        )


def _write_bound_manuscript(run_dir: Path) -> Path:
    path = run_dir / "manuscript_scaffold_bound.md"
    path.write_text(
        "# Synthetic Study Draft\n\n"
        "## Results\n\n"
        "Synthetic cohort summary is reported in [summary](evidence/synth_summary) "
        "with audit context in [audit](evidence/missingness_audit).\n",
        encoding="utf-8",
    )
    return path


def _extract_reason_literals_from_module(path: Path) -> set[str]:
    """Collect every string literal assigned to detail['reason'] in ValidationFinding calls."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    reasons: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func_name = (
            node.func.id
            if isinstance(node.func, ast.Name)
            else (node.func.attr if isinstance(node.func, ast.Attribute) else None)
        )
        if func_name != "ValidationFinding":
            continue
        for kw in node.keywords:
            if kw.arg == "detail" and isinstance(kw.value, ast.Dict):
                for key, val in zip(kw.value.keys, kw.value.values):
                    if (
                        isinstance(key, ast.Constant)
                        and key.value == "reason"
                        and isinstance(val, ast.Constant)
                        and isinstance(val.value, str)
                    ):
                        reasons.add(val.value)
    return reasons


def test_classification_table_is_exhaustive_disjoint_and_unknown_defaults_to_data() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    emitter_paths = [
        repo_root / "src/easyicu/research_agent/gates/visual_qa.py",
        repo_root / "src/easyicu/research_agent/figures/publication.py",
        repo_root / "src/easyicu/research_agent/figures/skill.py",
    ]
    emitted_reasons: set[str] = set()
    for path in emitter_paths:
        emitted_reasons.update(_extract_reason_literals_from_module(path))

    assert emitted_reasons, "Expected deterministic visual-QA emitters to declare reason codes"
    assert LAYOUT_VISUAL_QA_CODES.isdisjoint(DATA_VISUAL_QA_CODES)
    assert emitted_reasons <= set(VISUAL_QA_CLASS_BY_CODE), (
        f"Unclassified visual-QA reason codes: {sorted(emitted_reasons - set(VISUAL_QA_CLASS_BY_CODE))}"
    )

    # Every LAYOUT code maps to 'layout' and has a bounded digit-free researcher instruction.
    for code in LAYOUT_VISUAL_QA_CODES:
        assert classify_visual_qa_code(code) == "layout"
        instruction = visual_qa_layout_open_item_instruction(code)
        assert instruction and not any(ch.isdigit() for ch in instruction)

    # Every DATA code maps to 'data'.
    for code in DATA_VISUAL_QA_CODES:
        assert classify_visual_qa_code(code) == "data"

    # Unknown / newly introduced codes ALWAYS default to 'data' (blocking).
    for unknown in ("brand_new_visual_check", "unclassified_qa_error", "", "   "):
        assert classify_visual_qa_code(unknown) == "data"
        finding = ValidationFinding(
            validator="publication_figure_export",
            severity="error",
            message="Unrecognized figure check failed.",
            detail={"reason": unknown} if unknown.strip() else None,
        )
        verdict = classify_visual_qa_finding(finding)
        assert verdict.finding_class == "data"
        assert verdict.blocking is True
        assert is_layout_only_visual_qa_finding(finding) is False


def test_layout_code_with_data_integrity_signal_cannot_be_confused_as_layout() -> None:
    contradictory = ValidationFinding(
        validator="publication_figure_export",
        severity="error",
        message="Overlapping text elements and missing data marks with numeric mismatch.",
        detail={"reason": "svg_text_overlap_spacing"},
    )
    verdict = classify_visual_qa_finding(contradictory)
    assert verdict.finding_class == "data"
    assert verdict.blocking is True
    assert is_layout_only_visual_qa_finding(contradictory) is False

    missing_values = ValidationFinding(
        validator="visual_qa",
        severity="error",
        message="Text overlap spacing issue.",
        detail={
            "reason": "svg_text_overlap_spacing",
            "missing_expected_values": [{"label": "rate", "value": 0.25}],
        },
    )
    assert classify_visual_qa_finding(missing_values).finding_class == "data"
    assert is_layout_only_visual_qa_finding(missing_values) is False


@pytest.mark.parametrize(
    "layout_code,message",
    [
        (
            "svg_text_overlap_spacing",
            "SVG figure 'easyicu_publication_figure.svg' has overlapping text elements; "
            "multi-panel labels, annotations or axis text need more spacing.",
        ),
        (
            "svg_text_outside_canvas",
            "SVG figure 'easyicu_publication_figure.svg' has text outside the canvas; "
            "labels may be cropped or pushed into the export margin.",
        ),
        (
            "svg_panel_label_title_overlap",
            "SVG figure 'easyicu_publication_figure.svg' has a panel label close to a title; "
            "check title spacing before final manuscript export.",
        ),
        (
            "svg_legend_overlap",
            "SVG figure 'easyicu_publication_figure.svg' legend overlaps panel text.",
        ),
        (
            "figure_font_size_below_minimum",
            "Figure 'easyicu_publication_figure.svg' annotation font size is below readability minimum.",
        ),
    ],
)
def test_layout_only_publication_figure_failure_does_not_block_run_but_holds_manuscript_ready_false(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    layout_code: str,
    message: str,
) -> None:
    from easyicu.research_agent.reporting import readiness as readiness_mod

    monkeypatch.setattr(
        readiness_mod,
        "assess_scientific_capability",
        lambda **kwargs: type(
            "Cap",
            (),
            {
                "capability_id": "synthetic_cap",
                "scientific_validator_available": True,
                "claim_ceiling_allows_reportable": True,
                "issue_code": None,
                "reason": "ok",
                "to_dict": lambda self: {"capability_id": "synthetic_cap"},
            },
        )(),
    )
    evidence = EvidenceStore(tmp_path)
    _register_synthetic_bundle(evidence, tmp_path)
    bound_path = _write_bound_manuscript(tmp_path)
    layout_finding = ValidationFinding(
        validator="publication_figure_export",
        severity="error",
        message=message,
        detail={"reason": layout_code, "path": str(tmp_path / "publication_figures/easyicu_publication_figure.svg")},
    )
    gates = _compute_readiness_gates(
        context=_synthetic_context(),
        plan=_synthetic_plan(),
        per_step_records=[
            {"step_id": "01_synth_summary", "status": "ok"},
            {"step_id": "02_synth_audit", "status": "ok"},
        ],
        findings=[layout_finding],
        evidence=evidence,
        run_dir=tmp_path,
        manuscript_path=bound_path,
        stop_after_analysis=False,
    )

    # Layout-only failure does NOT fail-close analysis_validated.
    assert gates["execution_complete"] is True
    assert gates["analysis_validated"] is True
    assert gates["analysis_error_count"] == 0
    assert gates["numeric_verified"] is True

    # QA failure is NOT hidden; manuscript_ready and publication_ready stay False.
    assert gates["publication_figure_visual_qa_passed"] is False
    assert gates["publication_figure_visual_qa_layout_only_failure"] is True
    assert gates["publication_figure_visual_qa_layout_error_count"] == 1
    assert gates["publication_figure_visual_qa_data_error_count"] == 0
    assert gates["publication_figure_bundle_ready"] is False
    assert gates["display_suite_complete"] is False
    assert gates["manuscript_ready"] is False
    assert gates["publication_ready"] is False
    assert gates["paper_authorized"] is False

    # Reuses U17 draft_with_open_items with researcher-to-complete item.
    assert gates["manuscript_draft_with_open_items"] is True
    assert gates["manuscript_open_editorial_item_count"] == 1
    assert gates["manuscript_open_editorial_items"][0]["code"] == layout_code
    assert gates["manuscript_open_editorial_items"][0]["section"] == "Figures"

    outcomes = completion_outcomes(gates)
    assert outcomes["analysis_outcome"] == {"status": "completed", "reason_code": None}
    assert outcomes["manuscript_outcome"] == {"status": "draft_with_open_items", "reason_code": None}


@pytest.mark.parametrize(
    "case_name,findings_list",
    [
        (
            "data_blank_marks",
            [
                ValidationFinding(
                    validator="visual_qa",
                    severity="error",
                    message="Figure 'easyicu_publication_figure.png' appears to be solid-colour (likely empty plot).",
                    detail={"reason": "figure_solid_colour_blank"},
                )
            ],
        ),
        (
            "data_numeric_mismatch",
            [
                ValidationFinding(
                    validator="visual_qa",
                    severity="error",
                    message="SVG figure values do not match registered evidence.",
                    detail={"reason": "svg_numeric_consistency_mismatch"},
                )
            ],
        ),
        (
            "data_missing_export",
            [
                ValidationFinding(
                    validator="publication_figure_export",
                    severity="error",
                    message="Figure export missing: easyicu_publication_figure.svg",
                    detail={"reason": "export_file_missing"},
                )
            ],
        ),
        (
            "mixed_layout_and_data",
            [
                ValidationFinding(
                    validator="publication_figure_export",
                    severity="error",
                    message=(
                        "SVG figure 'easyicu_publication_figure.svg' has overlapping text elements; "
                        "multi-panel labels, annotations or axis text need more spacing."
                    ),
                    detail={"reason": "svg_text_overlap_spacing"},
                ),
                ValidationFinding(
                    validator="visual_qa",
                    severity="error",
                    message="SVG figure axis unit does not match source table.",
                    detail={"reason": "figure_axis_unit_error"},
                ),
            ],
        ),
        (
            "unknown_code",
            [
                ValidationFinding(
                    validator="publication_figure_export",
                    severity="error",
                    message="Novel figure audit condition triggered.",
                    detail={"reason": "future_unclassified_qa_code"},
                )
            ],
        ),
    ],
)
def test_data_mixed_and_unknown_visual_qa_failures_still_block_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case_name: str,
    findings_list: list[ValidationFinding],
) -> None:
    from easyicu.research_agent.reporting import readiness as readiness_mod

    monkeypatch.setattr(
        readiness_mod,
        "assess_scientific_capability",
        lambda **kwargs: type(
            "Cap",
            (),
            {
                "capability_id": "synthetic_cap",
                "scientific_validator_available": True,
                "claim_ceiling_allows_reportable": True,
                "issue_code": None,
                "reason": "ok",
                "to_dict": lambda self: {"capability_id": "synthetic_cap"},
            },
        )(),
    )
    evidence = EvidenceStore(tmp_path)
    _register_synthetic_bundle(evidence, tmp_path)
    bound_path = _write_bound_manuscript(tmp_path)
    gates = _compute_readiness_gates(
        context=_synthetic_context(),
        plan=_synthetic_plan(),
        per_step_records=[
            {"step_id": "01_synth_summary", "status": "ok"},
            {"step_id": "02_synth_audit", "status": "ok"},
        ],
        findings=findings_list,
        evidence=evidence,
        run_dir=tmp_path,
        manuscript_path=bound_path,
        stop_after_analysis=False,
    )

    assert gates["analysis_validated"] is False, case_name
    assert gates["analysis_error_count"] >= 1, case_name
    assert gates["publication_figure_visual_qa_passed"] is False, case_name
    assert gates["publication_figure_visual_qa_layout_only_failure"] is False, case_name
    assert gates["publication_figure_visual_qa_data_error_count"] >= 1, case_name
    assert gates["manuscript_ready"] is False, case_name
    assert gates["publication_ready"] is False, case_name
    assert gates["manuscript_draft_with_open_items"] is False, case_name

    outcomes = completion_outcomes(gates)
    assert outcomes["analysis_outcome"]["status"] == "blocked", case_name
    assert outcomes["manuscript_outcome"]["status"] == "not_passed", case_name


def test_run_completion_decision_holds_manuscript_ready_false_when_layout_qa_open() -> None:
    decision = RunCompletionDecision(
        facts=RunCompletionFacts(
            execution_complete=True,
            evidence_complete=True,
            numeric_verified=True,
            analysis_validated=True,
            publication_figure_bundle_ready=False,
            publication_provenance_ready=True,
            display_suite_complete=False,
            article_contract_complete=True,
            article_figure_strategy_complete=True,
            scientific_maturity_article_grade=False,
            plan_truncated=False,
            replan_budget_exhausted=False,
            administrative_metadata_verified=True,
            publication_figure_layout_qa_open=True,
        ),
        execution_paper_eligible=True,
        plan_authority_verified=True,
        plan_authority_sha256="b" * 64,
    )
    assert decision.manuscript_ready is False
    assert decision.publication_ready is False
    assert decision.paper_authorized is False
    assert decision.status == "analysis_only"


def test_summarize_visual_qa_findings_separates_layout_and_data() -> None:
    layout = ValidationFinding(
        validator="publication_figure_export",
        severity="error",
        message="SVG overlap.",
        detail={"reason": "svg_text_overlap_spacing"},
    )
    data = ValidationFinding(
        validator="visual_qa",
        severity="error",
        message="Corrupt image.",
        detail={"reason": "figure_unreadable_image"},
    )
    assert summarize_visual_qa_findings([layout]).outcome == "layout_failed"
    assert summarize_visual_qa_findings([data]).outcome == "data_failed"
    assert summarize_visual_qa_findings([layout, data]).outcome == "mixed_failed"
    assert summarize_visual_qa_findings([]).outcome == "passed"
