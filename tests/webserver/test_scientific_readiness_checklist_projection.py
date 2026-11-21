"""Failing-first tests for readiness projection reporting of checklist buckets and item IDs."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from easyicu.research_agent.reporting.reporting_checklist import (
    build_strobe_checklist,
)
from easyicu.webserver.scientific_readiness_projection import (
    build_scientific_readiness_projection,
)


def _write(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _ready_non_checklist_inputs(run_dir: Path) -> tuple[dict, dict, dict]:
    _write(
        run_dir / "cohort_provenance.json",
        {
            "database": "synthetic_db",
            "cohort_definition": {"population": "adult synthetic ICU stays"},
            "export_authority": {"authority_sha256": "a" * 64},
        },
    )
    _write(
        run_dir / "reviewer_report.json",
        {
            "summary": {
                "aggregated_recommendation": "accept",
                "counts": {"major": 0, "reject": 0},
            }
        },
    )
    axes = {
        "analysis_validated": True,
        "manuscript_ready": True,
        "publication_ready": True,
        "paper_authorized": True,
        "display_suite_complete": True,
        "display_suite_errors": [],
    }
    literature = {
        "status": "searched",
        "citation_count": 8,
        "mapping_status": "complete",
        "scientific_mapping_status": "complete",
        "search": {
            "search_conducted": True,
            "searched_at": "2026-09-01T00:00:00+00:00",
            "sources_returning": ["pubmed"],
        },
    }
    study = {
        "idea_handoff": {
            "status": "accepted",
            "canonical_handoff_sha256": "b" * 64,
            "prior_art_sha256": "c" * 64,
            "prior_art_status": "complete",
            "prior_art_result_count": 8,
            "prior_art_searched_at": "2026-09-01T00:00:00+00:00",
        }
    }
    return axes, literature, study


def test_projection_reports_addressed_researcher_to_complete_and_open_counts_and_ids(
    tmp_path: Path,
) -> None:
    axes, literature, study = _ready_non_checklist_inputs(tmp_path)
    _write(
        tmp_path / "reporting_checklist_strobe.json",
        {
            "name": "STROBE",
            "version": "2007",
            "items": [
                {"item_id": "1a", "section": "Title & Abstract", "status": "addressed"},
                {"item_id": "1b", "section": "Title & Abstract", "status": "addressed"},
                {"item_id": "19", "section": "Discussion", "status": "addressed"},
                {"item_id": "12d", "section": "Methods", "status": "not_applicable"},
                {"item_id": "12b", "section": "Methods", "status": "open"},
                {"item_id": "17", "section": "Results", "status": "partial"},
                {
                    "item_id": "22",
                    "section": "Other",
                    "statement": "Give the source of funding and the role of the funders.",
                    "status": "researcher_to_complete",
                    "completion_owner": "Corresponding author",
                    "action_required": "Write the funding sources and funder role statement.",
                },
                {
                    "item_id": "ETHICS",
                    "section": "Other",
                    "statement": "State ethics approval and consent waiver.",
                    "status": "researcher_to_complete",
                    "completion_owner": "Principal investigator",
                    "action_required": "Add IRB approval number or de-identified data waiver.",
                },
            ],
        },
    )

    projection = build_scientific_readiness_projection(
        run_id="run-mixed-checklist",
        run_dir=tmp_path,
        axes=axes,
        literature_evidence=literature,
        study=study,
    )

    rc = projection.facts["manuscript"]["reporting_checklist"]
    assert rc["n_addressed"] == 3
    assert rc["n_researcher_to_complete"] == 2
    assert rc["n_open"] == 2
    assert rc["n_not_applicable"] == 1
    assert rc["addressed_item_ids"] == ["1a", "1b", "19"]
    assert rc["researcher_to_complete_item_ids"] == ["22", "ETHICS"]
    assert rc["open_item_ids"] == ["12b", "17"]
    assert rc["not_applicable_item_ids"] == ["12d"]
    assert projection.facts["manuscript"]["open_reporting_items"] == ["12b", "17"]

    # Researcher-to-complete details specify who must complete them and what to write.
    rtc_by_id = {row["item_id"]: row for row in rc["researcher_to_complete_items"]}
    assert rtc_by_id["22"]["completion_owner"] == "Corresponding author"
    assert "funding" in rtc_by_id["22"]["action_required"].lower()
    assert rtc_by_id["ETHICS"]["completion_owner"] == "Principal investigator"
    assert "irb" in rtc_by_id["ETHICS"]["action_required"].lower()

    findings_by_code = {f.code: f for f in projection.findings}
    assert "REPORTING_CHECKLIST_ITEMS_OPEN" in findings_by_code
    assert "REPORTING_CHECKLIST_RESEARCHER_TO_COMPLETE" in findings_by_code
    open_msg = findings_by_code["REPORTING_CHECKLIST_ITEMS_OPEN"].message
    assert "3 addressed" in open_msg
    assert "2 researcher-to-complete" in open_msg
    assert "2 still open" in open_msg
    assert "12b" in open_msg and "17" in open_msg

    rtc_finding = findings_by_code["REPORTING_CHECKLIST_RESEARCHER_TO_COMPLETE"]
    assert "22" in rtc_finding.message and "ETHICS" in rtc_finding.message
    assert "Corresponding author" in rtc_finding.message
    assert "funding" in rtc_finding.remediation.lower()


def test_projection_with_only_researcher_to_complete_separates_from_open_and_never_passes(
    tmp_path: Path,
) -> None:
    axes, literature, study = _ready_non_checklist_inputs(tmp_path)
    _write(
        tmp_path / "reporting_checklist_strobe.json",
        {
            "name": "STROBE",
            "version": "2007",
            "items": [
                {"item_id": "1a", "section": "Title & Abstract", "status": "addressed"},
                {"item_id": "19", "section": "Discussion", "status": "addressed"},
                {"item_id": "12d", "section": "Methods", "status": "not_applicable"},
                {
                    "item_id": "22",
                    "section": "Other",
                    "statement": "Give the source of funding and the role of the funders.",
                    "status": "researcher_to_complete",
                    "completion_owner": "Corresponding author / study investigators",
                    "action_required": "Disclose funding sources and role of funders.",
                },
            ],
        },
    )

    projection = build_scientific_readiness_projection(
        run_id="run-human-disclosures-only",
        run_dir=tmp_path,
        axes=axes,
        literature_evidence=literature,
        study=study,
    )

    codes = {f.code for f in projection.findings}
    assert "REPORTING_CHECKLIST_ITEMS_OPEN" not in codes
    assert "REPORTING_CHECKLIST_RESEARCHER_TO_COMPLETE" in codes
    assert projection.facts["manuscript"]["open_reporting_items"] == []
    rc = projection.facts["manuscript"]["reporting_checklist"]
    assert rc["n_addressed"] == 2
    assert rc["n_researcher_to_complete"] == 1
    assert rc["n_open"] == 0
    assert rc["researcher_to_complete_item_ids"] == ["22"]

    # Researcher-to-complete is never silently dropped or counted as publication_ready.
    assert projection.status == "ready_for_human_review"
    manuscript_domain = next(
        d for d in projection.domains if d.domain == "manuscript"
    )
    assert manuscript_domain.status == "review_required"


def test_projection_reads_strobe_checklist_builder_output_end_to_end(
    tmp_path: Path,
) -> None:
    axes, literature, study = _ready_non_checklist_inputs(tmp_path)
    recs = [
        SimpleNamespace(evidence_id=eid, relative_path=f"evidence/{eid}.json")
        for eid in (
            "research_context",
            "analysis_plan",
            "literature_bundle",
            "manuscript_scaffold_bound",
            "table_cohort_flow_aabbccdd",
            "table_table_one_bbccddee",
            "table_exposure_outcome_distribution_ccddeeff",
            "table_missingness_summary_ddeeff00",
            "table_adjusted_association_estimates_eeff0011",
            "table_robustness_summary_ff001122",
        )
    ]
    manuscript = (
        "# Retrospective Cohort Study\n\n"
        "## Abstract\nA retrospective cohort study.\n\n"
        "## Methods\nStratified subgroup analyses evaluated effect modification. "
        "Missing data and sensitivity analyses were prespecified.\n\n"
        "## Discussion\nKey results should be interpreted cautiously in context. "
        "Generalizability to other centers is not established without external validation.\n\n"
        "## Limitations\nLimitations include residual confounding and imprecision.\n\n"
        "## Funding\nFunding information requires author verification before submission.\n"
    )
    report = build_strobe_checklist(
        evidence_records=recs,
        bound_manuscript=manuscript,
        task_kind="descriptive_association",
    )
    _write(tmp_path / "reporting_checklist_strobe.json", report.to_json())

    projection = build_scientific_readiness_projection(
        run_id="run-end-to-end-strobe",
        run_dir=tmp_path,
        axes=axes,
        literature_evidence=literature,
        study=study,
    )
    rc = projection.facts["manuscript"]["reporting_checklist"]
    assert rc["n_addressed"] == 25
    assert rc["n_researcher_to_complete"] == 1
    assert rc["n_open"] == 0
    assert rc["n_not_applicable"] == 1
    assert rc["researcher_to_complete_item_ids"] == ["22"]
    assert rc["open_item_ids"] == []
    assert {f.code for f in projection.findings} == {
        "REPORTING_CHECKLIST_RESEARCHER_TO_COMPLETE"
    }
    assert projection.status == "ready_for_human_review"
