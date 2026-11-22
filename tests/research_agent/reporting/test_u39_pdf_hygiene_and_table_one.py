"""Failing-first synthetic tests for U39: reader PDF hygiene and Table 1 sample.

Covers:
1. Reader PDF hygiene: zero hits for sha256 / >=40-hex digests, "Audit" /
   "Numeric provenance" headings, and [^claim / [^source_flow / {evidence:...}
   tokens in reader markdown, LaTeX, and rendered PDF; audit/provenance material
   is relocated (never deleted) into a sibling ``manuscript_audit_appendix.md``.
2. Dangling referent repair: orphaned "Those ...", "These ...", "Such ..."
   sentences left after unbound or unknown-citation sentence removal are removed
   without inventing numbers, while self-contained sentences survive.
3. Registered display call-outs: Figure 1, Figure 2, Figure 3, Figure S1, and
   Table 1 are all expected and restored as bound Results call-outs when omitted.
4. Unverified / incomplete literature or plan reference: failing completeness
   verification is dropped from reader prose/bibliography (never appearing in
   the PDF) and recorded as a typed editorial open item when a claim depended on it.
5. Table 1 sample & headers & Methods sync:
   - Table 1 n == primary analysis n enforced via typed blocker (never silent pass).
   - Separate explicitly labelled source-cohort column keeps its own denominator.
   - Binary grouping headers use registered level labels or "Group 0/1 (<label>)",
     never Python booleans "False"/"True".
   - Methods baseline-variable sentence derives from Table 1's variable roster;
     a Methods-named baseline variable absent from Table 1 becomes a typed
     editorial open item.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import struct
import subprocess
import zlib
from pathlib import Path

import pandas as pd
import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.literature import (
    CitationRecord,
    LiteratureBundle,
    LiteratureScreeningDecision,
)
from easyicu.research_agent.methods.table_one import build_grouped_table_one
from easyicu.research_agent.reporting.latex import scaffold_to_latex
from easyicu.research_agent.reporting.manuscript_baseline import (
    fill_missing_baseline_methods_statement,
)
from easyicu.research_agent.reporting.manuscript_figures import (
    build_manuscript_figures,
)
from easyicu.research_agent.reporting.manuscript_finding_classes import (
    EDITORIAL_FINDING_CODES,
    classify_finding,
    editorial_open_item_instruction,
)
from easyicu.research_agent.reporting.manuscript_literature import (
    remove_sentences_with_unknown_literature_keys,
)
from easyicu.research_agent.reporting.manuscript_quality import (
    audit_manuscript_quality,
    expected_manuscript_display_labels,
    render_reader_manuscript,
    repair_registered_display_callouts,
)
from easyicu.research_agent.reporting.manuscript_surface import (
    repair_filtered_section_openers,
)
from easyicu.research_agent.reporting.manuscript_tables import (
    ManuscriptTableProjectionError,
    build_manuscript_tables,
)
from easyicu.research_agent.reporting.pdf_render import render_pdf_for_run
from easyicu.research_agent.schema import (
    AnalysisPlan,
    AnalysisStep,
    CohortDescriptor,
    ConceptDescriptor,
    EvidenceRecord,
    ResearchContext,
    TableOneSpec,
    UserPreferences,
)

_HEX40_RE = re.compile(r"\b[0-9a-fA-F]{40,}\b")
_SHA256_RE = re.compile(r"\bsha-?256\b", re.I)
_AUDIT_HEADING_MD_RE = re.compile(
    r"(?m)^#{1,6}\s+(?:Audit|Numeric provenance)\b", re.I
)
_AUDIT_HEADING_TEX_RE = re.compile(
    r"\\(?:sub)*section\*?\{(?:Audit|Numeric provenance)\}", re.I
)
_CLAIM_OR_EVIDENCE_RE = re.compile(
    r"\[\^[^\]]+\]|\{evidence:[^}]+\}|\{claim:[^}]+\}"
)


def _minimal_png_bytes() -> bytes:
    def chunk(chunk_type: bytes, data: bytes) -> bytes:
        body = chunk_type + data
        return (
            struct.pack(">I", len(data))
            + body
            + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", 2, 2, 8, 6, 0, 0, 0)
    raw = b"\x00" + b"\x40\x80\xc0\xff" * 2 + b"\x00" + b"\x40\x80\xc0\xff" * 2
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def _table_one_fixture(
    tmp_path: Path,
    *,
    group_by: str = "synth_flag",
    group_levels: list | None = None,
    group_values: list | None = None,
    n_rows: int = 8,
    display_labels: dict[str, str] | None = None,
    variables: list[dict] | None = None,
):
    levels = [False, True] if group_levels is None else group_levels
    values = (
        [levels[i % len(levels)] for i in range(n_rows)]
        if group_values is None
        else group_values
    )
    var_specs = variables or [
        {
            "name": "synth_age",
            "variable_kind": "continuous",
            "summary": "median_iqr",
            "test": "none_descriptive_smd_only",
        },
        {
            "name": "synth_sex",
            "variable_kind": "categorical",
            "summary": "count_percent",
            "test": "none_descriptive_smd_only",
            "levels": ["F", "M"],
        },
    ]
    spec = TableOneSpec(
        schema_version="easyicu.table_one/2",
        p_values_required=False,
        p_value_adjustment="not_applicable_repeated_units",
        group_by=group_by,
        group_levels=levels,
        variables=var_specs,
    )
    frame_data: dict[str, list] = {
        group_by: values,
        "synth_age": [50.0 + 3.0 * i for i in range(len(values))],
        "synth_sex": ["F" if i % 2 == 0 else "M" for i in range(len(values))],
    }
    for vs in var_specs:
        if vs["name"] not in frame_data:
            frame_data[vs["name"]] = [1.0 + i for i in range(len(values))]
    frame = pd.DataFrame(frame_data)
    table = build_grouped_table_one(frame, spec)
    ev_dir = tmp_path / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    path = ev_dir / "baseline_table__table_one.csv"
    table.to_csv(path, index=False)
    record = EvidenceRecord(
        evidence_id="baseline_table",
        kind="table",
        description="Table 1",
        relative_path="evidence/" + path.name,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        produced_by_step="baseline",
    )
    plan = AnalysisPlan(
        research_question="Evaluate synthetic landmark association.",
        steps=[
            AnalysisStep(
                step_id="baseline",
                intent="Describe baseline characteristics.",
                inputs=[group_by, *(v["name"] for v in var_specs)],
                expected_outputs=["table:table_one"],
                method="grouped_table_one",
                table_one_spec=spec,
            )
        ],
        display_labels=display_labels or {},
    )
    return plan, record, frame, spec


# ---------------------------------------------------------------------------
# 1. Reader PDF hygiene + sibling manuscript_audit_appendix
# ---------------------------------------------------------------------------


def test_u39_reader_pdf_hygiene_strips_audit_hash_provenance_and_writes_appendix(
    tmp_path: Path,
) -> None:
    from easyicu.research_agent.reporting.manuscript_surface import (
        audit_reader_pdf_hygiene,
        write_manuscript_audit_appendix,
    )

    plan, record, _, _ = _table_one_fixture(
        tmp_path,
        group_by="synth_group",
        group_levels=[0, 1],
        display_labels={"synth_group=0": "Control", "synth_group=1": "Exposed"},
    )
    tables = build_manuscript_tables(
        plan=plan, evidence_records=[record], run_dir=tmp_path, language="en"
    )
    fake_sha = "a" * 64
    bound_md = (
        "# Synthetic Landmark Association Study\n\n"
        "**Keywords:** synthetic marker, landmark cohort\n\n"
        "## Abstract\n\n"
        "**Background:** Synthetic biomarker monitoring informs ICU risk stratification.\n\n"
        "**Methods:** Retrospective analysis of synthetic stays.\n\n"
        f"**Results:** The adjusted odds ratio was 2.45[^claim_1] [primary](evidence/primary.json \"sha256:{fake_sha}\").\n\n"
        "**Conclusions:** Further external validation is warranted.\n\n"
        "## Results\n\n"
        "### Cohort characteristics\n\n"
        "The analysis cohort comprised 8 stays[^source_flow_1] {evidence:table_one}. See Table 1.\n\n"
        "## Audit\n\n"
        "2 sentence(s) were removed for unbindable values.\n\n"
        f"[^claim_1]: value=2.45; step=primary; sha256={fake_sha}\n"
        f"[^source_flow_1]: value=8; step=cohort; sha256={record.sha256}\n"
    )

    reader_md = render_reader_manuscript(bound_md)
    assert not _SHA256_RE.search(reader_md), reader_md
    assert not _HEX40_RE.search(reader_md), reader_md
    assert not _AUDIT_HEADING_MD_RE.search(reader_md), reader_md
    assert not _CLAIM_OR_EVIDENCE_RE.search(reader_md), reader_md
    assert "2.45" in reader_md
    assert "8 stays" in reader_md
    assert audit_reader_pdf_hygiene(reader_md) == ()

    # Reader table notes must never carry a 64-hex SHA-256 string.
    table_notes_text = " ".join(tables[0].notes)
    assert not _SHA256_RE.search(table_notes_text)
    assert not _HEX40_RE.search(table_notes_text)
    assert tables[0].source_sha256 == record.sha256

    tex = scaffold_to_latex(
        markdown=reader_md,
        title="Synthetic Landmark Association Study",
        tables=tables,
        language="en",
    )
    assert not _SHA256_RE.search(tex)
    assert not _HEX40_RE.search(tex)
    assert not _AUDIT_HEADING_TEX_RE.search(tex)
    assert not _CLAIM_OR_EVIDENCE_RE.search(tex)
    assert "Numeric provenance" not in tex
    assert audit_reader_pdf_hygiene(tex) == ()

    # Audit/provenance constructs are relocated into sibling appendix, never deleted.
    appendix_path = write_manuscript_audit_appendix(
        tmp_path,
        bound_text=bound_md,
        tables=tables,
        title="Synthetic Landmark Association Study",
    )
    assert appendix_path == tmp_path / "manuscript_audit_appendix.md"
    assert appendix_path.is_file()
    appendix_text = appendix_path.read_text(encoding="utf-8")
    assert "2 sentence(s) were removed for unbindable values." in appendix_text
    assert record.sha256 in appendix_text
    assert fake_sha in appendix_text
    assert "[^claim_1]:" in appendix_text
    assert "[^source_flow_1]:" in appendix_text

    if shutil.which("xelatex") and shutil.which("pdftotext"):
        tex_path = tmp_path / "manuscript_scaffold.tex"
        tex_path.write_text(tex, encoding="utf-8")
        result = render_pdf_for_run(tex_path=tex_path, output_dir=tmp_path)
        assert result.success and result.pdf_path is not None, result.notes
        pdf_text = subprocess.run(
            ["pdftotext", str(result.pdf_path), "-"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        assert not _SHA256_RE.search(pdf_text), pdf_text
        assert not _HEX40_RE.search(pdf_text), pdf_text
        assert not re.search(r"(?m)^\s*(?:\d+\s+)?Audit\s*$", pdf_text), pdf_text
        assert not _CLAIM_OR_EVIDENCE_RE.search(pdf_text), pdf_text
        assert audit_reader_pdf_hygiene(pdf_text) == ()


# ---------------------------------------------------------------------------
# 2. Dangling referent ("Those studies", "These findings", "Such analyses")
# ---------------------------------------------------------------------------


def test_u39_dangling_referent_removed_after_antecedent_deletion() -> None:
    before = (
        "## Discussion\n\n"
        "The primary model yielded a consistent directional association {evidence:primary}. "
        "Earlier cohorts reported unverified mortality reductions of 42% in similar wards. "
        "Those studies differed in eligibility timing and covariate control. "
        "This study evaluated a prespecified landmark cohort {evidence:primary}.\n\n"
        "Prior multicenter registries suggested a 30% improvement. "
        "Such analyses were not directly comparable. "
        "External validation remains necessary.\n"
    )
    after_filter = (
        before.replace(
            "Earlier cohorts reported unverified mortality reductions of 42% in similar wards. ",
            "",
        ).replace(
            "Prior multicenter registries suggested a 30% improvement. ",
            "",
        )
    )

    repaired = repair_filtered_section_openers(after_filter, before_filter=before)
    assert "Those studies differed" not in repaired
    assert "Such analyses were not directly comparable" not in repaired
    assert "The primary model yielded a consistent directional association" in repaired
    assert "This study evaluated a prespecified landmark cohort" in repaired
    assert "External validation remains necessary." in repaired

    # Also applies when unknown literature citation sentence is removed.
    bundle = LiteratureBundle(
        research_question="Synthetic study",
        citations=[
            CitationRecord(
                key="valid_2025",
                title="Valid ICU reference",
                year="2025",
                venue="Critical Care",
                authors=["A. Author"],
                doi="10.1000/valid.2025",
            )
        ],
        screening_decisions=[
            LiteratureScreeningDecision(
                citation_key="valid_2025",
                source="synthetic",
                disposition="include",
                evidence_role="direct_comparator",
                rationale="Included.",
            )
        ],
    )
    lit_draft = (
        "## Discussion\n\n"
        "Our finding aligns with prior work [@valid_2025]. "
        "An external study claimed a different threshold [@missing_key_2024]. "
        "Those studies relied on heterogeneous discharge definitions. "
        "Prospective validation is required.\n"
    )
    cleaned, unknown, count = remove_sentences_with_unknown_literature_keys(
        lit_draft, bundle
    )
    assert unknown == ["missing_key_2024"]
    assert count >= 1
    assert "missing_key_2024" not in cleaned
    assert "Those studies relied" not in cleaned
    assert "[@valid_2025]" in cleaned
    assert "Prospective validation is required." in cleaned


# ---------------------------------------------------------------------------
# 3. Every registered display called out (Figure 1, Figure 2, Figure 3, Figure S1)
# ---------------------------------------------------------------------------


def test_u39_all_registered_figures_including_fig2_fig3_and_s1_are_called_out(
    tmp_path: Path,
) -> None:
    from easyicu.research_agent.reporting.manuscript_figures import (
        declared_figure_callouts,
    )

    store = EvidenceStore(tmp_path)
    staging = tmp_path / "_staging"
    staging.mkdir()
    png_bytes = _minimal_png_bytes()

    records: list[EvidenceRecord] = []
    fig_specs = (
        ("fig_primary", "main", "primary_result", "Primary adjusted association."),
        ("fig_risk", "main", "descriptive_result", "Absolute risk across strata."),
        ("fig_robust", "main", "robustness", "Sensitivity specifications."),
        ("fig_supp_audit", "supplementary", "data_quality", "Supplementary missingness audit."),
    )
    for fig_id, placement, role, caption in fig_specs:
        contract_path = staging / f"{fig_id}.figure_contract.json"
        contract_path.write_text(
            json.dumps(
                {
                    "figure_id": f"figure:{fig_id}",
                    "core_claim": caption,
                    "reader_caption": caption,
                    "panels": [
                        {
                            "panel_id": "A",
                            "title": caption,
                            "role": role,
                            "claim": caption,
                            "metadata": {"placement": placement},
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        c_rec = store.register_file(
            kind="log",
            description=f"Contract {fig_id}",
            source_path=contract_path,
            evidence_id=f"{fig_id}_contract",
            produced_by_step=f"step_{fig_id}",
            producer="runner",
            generation_mode="deterministic_standard",
        )
        img_path = staging / f"{fig_id}.png"
        img_path.write_bytes(png_bytes)
        f_rec = store.register_file(
            kind="figure",
            description=caption,
            source_path=img_path,
            evidence_id=fig_id,
            produced_by_step=f"step_{fig_id}",
            producer="runner",
            generation_mode="deterministic_standard",
            inputs=[c_rec.evidence_id],
            metadata={"contract_evidence_id": c_rec.evidence_id},
        )
        records.extend([c_rec, f_rec])

    fig_callouts = declared_figure_callouts(
        evidence_records=records, run_dir=tmp_path
    )
    assert [c.label for c in fig_callouts] == [
        "Figure 1",
        "Figure 2",
        "Figure 3",
        "Figure S1",
    ]
    evidence_names = ["table_one", *(r.evidence_id for r in records)]
    expected = expected_manuscript_display_labels(
        evidence_names, (), reader_figures=fig_callouts
    )
    assert expected == ("Table 1", "Figure 1", "Figure 2", "Figure 3", "Figure S1")

    # Writer omits Figure 2, Figure 3, and Figure S1.
    draft = (
        "# Synthetic Study\n\n"
        "**Keywords:** synthetic, cohort\n\n"
        "## Results\n\n"
        "### Cohort characteristics\n\n"
        "Baseline variables are summarized in Table 1 {evidence:table_one}.\n\n"
        "### Primary association\n\n"
        "Primary estimates are shown in Figure 1 {evidence:fig_primary}.\n\n"
        "### Sensitivity and subgroup analyses\n\n"
        "Sensitivity models confirmed directional consistency.\n"
    )
    audit_before = audit_manuscript_quality(
        draft,
        expected_display_labels=expected,
        require_administrative_sections=False,
    )
    missing_before = [
        f.excerpts[0]
        for f in audit_before.findings
        if f.code == "MANUSCRIPT_DISPLAY_NOT_CALLED_OUT"
    ]
    assert missing_before == ["Figure 2", "Figure 3", "Figure S1"]

    repaired, repairs = repair_registered_display_callouts(
        draft,
        expected_display_labels=expected,
        reader_figures=fig_callouts,
    )
    assert [r["label"] for r in repairs] == ["Figure 2", "Figure 3", "Figure S1"]
    assert "See Figure 2 {evidence:fig_risk}." in repaired
    assert "See Figure 3 {evidence:fig_robust}." in repaired
    assert "See Figure S1 {evidence:fig_supp_audit}." in repaired

    audit_after = audit_manuscript_quality(
        repaired,
        expected_display_labels=expected,
        require_administrative_sections=False,
    )
    assert not [
        f
        for f in audit_after.findings
        if f.code == "MANUSCRIPT_DISPLAY_NOT_CALLED_OUT"
    ]


# ---------------------------------------------------------------------------
# 4. Unverified / incomplete literature or plan reference
# ---------------------------------------------------------------------------


def test_u39_incomplete_or_unverified_citation_dropped_from_pdf_with_editorial_open_item() -> None:
    from easyicu.research_agent.reporting.manuscript_literature import (
        MANUSCRIPT_UNVERIFIED_CITATION_DROPPED,
        drop_unverified_literature_citations,
        verified_literature_bundle,
    )

    bundle = LiteratureBundle(
        research_question="Synthetic landmark association",
        citations=[
            CitationRecord(
                key="verified_2025",
                title="Verified observational cohort study of ICU markers",
                authors=["A. Author", "B. Author"],
                year="2025",
                venue="Intensive Care Medicine",
                doi="10.1000/verified.2025",
            ),
            CitationRecord(
                key="incomplete_stub_2024",
                title="TBD",
                authors=[],
                year="n/a",
                venue="",
            ),
            CitationRecord(
                key="retracted_2022",
                title="Retracted prior study",
                authors=["C. Author"],
                year="2022",
                venue="Journal of Example",
                doi="10.1000/retracted.2022",
                bibliographic_notices=["Retracted: data integrity concerns."],
            ),
        ],
        screening_decisions=[
            LiteratureScreeningDecision(
                citation_key=k,
                source="synthetic",
                disposition="include",
                evidence_role="direct_comparator",
                rationale="Included in fixture.",
            )
            for k in ("verified_2025", "incomplete_stub_2024", "retracted_2022")
        ],
    )
    plan = AnalysisPlan(
        research_question="Synthetic landmark association",
        steps=[
            AnalysisStep(
                step_id="01_primary",
                intent="Primary model",
                inputs=["synth_x", "synth_y"],
                expected_outputs=["table:estimates"],
                method="logistic_regression",
                literature_citation_keys=["verified_2025", "incomplete_stub_2024"],
            )
        ],
    )
    draft = (
        "# Synthetic Study\n\n"
        "## Introduction\n\n"
        "Prior verified evidence motivates this analysis [@verified_2025; @incomplete_stub_2024]. "
        "An external claim relied solely on an unverified stub [@incomplete_stub_2024].\n\n"
        "## Discussion\n\n"
        "A retracted study previously suggested a conflicting threshold [@retracted_2022].\n"
    )

    result = drop_unverified_literature_citations(draft, bundle, plan=plan)
    assert set(result.dropped_keys) == {"incomplete_stub_2024", "retracted_2022"}
    assert "[@incomplete_stub_2024]" not in result.manuscript
    assert "incomplete_stub_2024" not in result.manuscript
    assert "retracted_2022" not in result.manuscript
    assert "[@verified_2025]" in result.manuscript

    # Dependent claims produce typed editorial open items (never silent pass).
    assert len(result.editorial_open_items) == 2
    assert MANUSCRIPT_UNVERIFIED_CITATION_DROPPED in EDITORIAL_FINDING_CODES
    classified = classify_finding(MANUSCRIPT_UNVERIFIED_CITATION_DROPPED, {})
    assert classified.finding_class == "editorial"
    assert classified.blocking is False
    instruction = editorial_open_item_instruction(MANUSCRIPT_UNVERIFIED_CITATION_DROPPED)
    assert instruction and not re.search(r"\d", instruction)

    clean_bundle = verified_literature_bundle(bundle, plan=plan)
    tex = scaffold_to_latex(
        markdown=render_reader_manuscript(result.manuscript),
        bibliography=clean_bundle,
        inline_bibliography=True,
    )
    assert "incomplete_stub_2024" not in tex
    assert "retracted_2022" not in tex
    assert r"\cite{verified_2025}" in tex
    assert r"\bibitem{verified_2025}" in tex


# ---------------------------------------------------------------------------
# 5. Table 1 sample n == analysis n, separate source-cohort column, binary headers,
#    and Methods baseline-variable sync
# ---------------------------------------------------------------------------


def test_u39_table_one_n_mismatch_with_primary_analysis_is_typed_blocker(
    tmp_path: Path,
) -> None:
    from easyicu.research_agent.execution.runners.table_one_executor import (
        TableOnePopulationMismatchError,
        verify_table_one_primary_sample_alignment,
    )
    from easyicu.research_agent.reporting.manuscript_tables import (
        ManuscriptTablePopulationMismatchError,
    )

    plan, record, _, _ = _table_one_fixture(
        tmp_path,
        group_by="synth_group",
        group_levels=[0, 1],
        n_rows=12,  # whole source cohort instead of analysis n=8
    )

    with pytest.raises(TableOnePopulationMismatchError) as exec_exc:
        verify_table_one_primary_sample_alignment(
            table_one_n=12, primary_analysis_n=8, step_id="baseline"
        )
    assert exec_exc.value.code == "TABLE_ONE_PRIMARY_SAMPLE_MISMATCH"

    with pytest.raises(ManuscriptTablePopulationMismatchError) as proj_exc:
        build_manuscript_tables(
            plan=plan,
            evidence_records=[record],
            run_dir=tmp_path,
            primary_analysis_n=8,
        )
    assert proj_exc.value.code == "TABLE_ONE_PRIMARY_SAMPLE_MISMATCH"

    # Equal denominators pass cleanly.
    ok_tables = build_manuscript_tables(
        plan=plan,
        evidence_records=[record],
        run_dir=tmp_path,
        primary_analysis_n=12,
    )
    assert ok_tables[0].rows[0][1] == "12"


def test_u39_table_one_separate_source_cohort_column_keeps_distinct_denominators(
    tmp_path: Path,
) -> None:
    from easyicu.research_agent.reporting.manuscript_tables import (
        project_table_one_with_source_cohort_column,
    )

    plan, record, analysis_frame, spec = _table_one_fixture(
        tmp_path,
        group_by="synth_group",
        group_levels=[0, 1],
        n_rows=8,
        display_labels={"synth_group=0": "Reference", "synth_group=1": "Exposed"},
    )
    source_frame = pd.concat(
        [
            analysis_frame,
            pd.DataFrame(
                {
                    "synth_group": [0, 1, 0, 1],
                    "synth_age": [41.0, 42.0, 43.0, 44.0],
                    "synth_sex": ["F", "M", "F", "M"],
                }
            ),
        ],
        ignore_index=True,
    )
    source_csv = tmp_path / "evidence" / "source_table__table_one.csv"
    build_grouped_table_one(source_frame, spec).to_csv(source_csv, index=False)
    source_record = EvidenceRecord(
        evidence_id="source_table",
        kind="table",
        description="Full source cohort baseline",
        relative_path="evidence/" + source_csv.name,
        sha256=hashlib.sha256(source_csv.read_bytes()).hexdigest(),
        produced_by_step="baseline",
    )

    table = project_table_one_with_source_cohort_column(
        plan=plan,
        analysis_record=record,
        source_record=source_record,
        run_dir=tmp_path,
        primary_analysis_n=8,
    )
    assert "Source cohort" in table.columns
    assert "Overall" in table.columns
    n_row = dict(zip(table.columns, table.rows[0]))
    assert n_row["Source cohort"] == "12"
    assert n_row["Overall"] == "8"
    assert n_row["Reference"] == "4"
    assert n_row["Exposed"] == "4"


def test_u39_table_one_binary_boolean_headers_never_print_false_true(
    tmp_path: Path,
) -> None:
    # Case A: registered level labels under numeric 0/1 keys resolve boolean levels.
    plan_labeled, rec_labeled, _, _ = _table_one_fixture(
        tmp_path / "labeled",
        group_by="synth_flag",
        group_levels=[False, True],
        display_labels={
            "synth_flag": "Early marker status",
            "synth_flag=0": "Not elevated",
            "synth_flag=1": "Elevated",
        },
    )
    t_labeled = build_manuscript_tables(
        plan=plan_labeled,
        evidence_records=[rec_labeled],
        run_dir=tmp_path / "labeled",
    )[0]
    assert t_labeled.columns[1:4] == ("Overall", "Not elevated", "Elevated")
    assert "False" not in t_labeled.columns and "True" not in t_labeled.columns
    assert not any("False" in note or "True" in note for note in t_labeled.notes)

    # Case B: no level labels registered -> "Group 0 (<label>)" / "Group 1 (<label>)", never "False"/"True".
    plan_unlabeled, rec_unlabeled, _, _ = _table_one_fixture(
        tmp_path / "unlabeled",
        group_by="synth_flag",
        group_levels=[False, True],
        display_labels={"synth_flag": "Early marker status"},
    )
    t_unlabeled = build_manuscript_tables(
        plan=plan_unlabeled,
        evidence_records=[rec_unlabeled],
        run_dir=tmp_path / "unlabeled",
    )[0]
    assert "False" not in t_unlabeled.columns and "True" not in t_unlabeled.columns
    assert t_unlabeled.columns[2] == "Group 0 (Early marker status)"
    assert t_unlabeled.columns[3] == "Group 1 (Early marker status)"


def test_u39_methods_baseline_sentence_synced_with_table_one_or_editorial_open_item(
    tmp_path: Path,
) -> None:
    plan, _, _, _ = _table_one_fixture(
        tmp_path,
        group_by="synth_group",
        group_levels=[0, 1],
    )
    context = ResearchContext(
        research_question="Evaluate synthetic landmark association.",
        cohort=CohortDescriptor(
            cohort_name="synth_cohort",
            database="synthetic_db",
            n_stays=8,
            id_columns=["stay_id"],
            outcome_columns=["synth_outcome"],
        ),
        variables=[
            ConceptDescriptor(
                name="synth_age",
                dtype="float64",
                role="demographic",
                description="Patient age",
            ),
            ConceptDescriptor(
                name="synth_sex",
                dtype="object",
                role="demographic",
                description="Patient sex",
            ),
            ConceptDescriptor(
                name="synth_comorb",
                dtype="float64",
                role="composite_score",
                description="Synthetic Comorbidity Index",
            ),
            ConceptDescriptor(
                name="synth_outcome",
                dtype="int64",
                role="outcome",
                description="Synthetic endpoint",
            ),
        ],
        target_outcome="synth_outcome",
        user_preferences=UserPreferences(
            data_constraints=json.dumps(
                {
                    "baseline_requirements": {
                        "tables": [
                            {
                                "table": "table_one",
                                "variables": [
                                    {"required": "synth_age", "available_columns": ["synth_age"]},
                                    {"required": "synth_sex", "available_columns": ["synth_sex"]},
                                    {"required": "synth_comorb", "available_columns": ["synth_comorb"]},
                                ],
                            }
                        ]
                    }
                }
            )
        ),
    )
    labels = {
        "synth_age": "Patient age",
        "synth_sex": "Patient sex",
        "synth_comorb": "Synthetic Comorbidity Index",
    }

    # 1. Host fill synced with Table 1 variables must NOT claim synth_comorb (absent from Table 1).
    scaffold_empty_vars = (
        "# Synthetic Study\n\n"
        "**Keywords:** synthetic\n\n"
        "## Methods\n\n"
        "### Variables\n\n"
        "Exposure and outcome were recorded.\n\n"
        "### Statistical analysis\n\n"
        "Models were adjusted.\n"
    )
    filled, receipts = fill_missing_baseline_methods_statement(
        scaffold_empty_vars,
        context=context,
        reader_display_labels=labels,
        allowed_evidence_ids=["table_one"],
        table_one_variables=["synth_age", "synth_sex"],
    )
    assert receipts
    assert "Patient age" in filled and "Patient sex" in filled
    assert "Synthetic Comorbidity Index" not in filled

    # 2. If Methods names a baseline variable absent from Table 1, quality audit emits a typed editorial open item.
    scaffold_extra_var = (
        "# Synthetic Study\n\n"
        "**Keywords:** synthetic\n\n"
        "## Methods\n\n"
        "### Study design and cohort\n\n"
        "Retrospective cohort.\n\n"
        "### Variables\n\n"
        "Baseline variables included Patient age, Patient sex, and Synthetic Comorbidity Index.\n\n"
        "### Statistical analysis\n\n"
        "Models were adjusted.\n\n"
        "### Software and reproducibility\n\n"
        "Deterministic pipeline.\n\n"
        "## Results\n\n"
        "### Cohort characteristics\n\n"
        "See Table 1.\n"
    )
    audit = audit_manuscript_quality(
        scaffold_extra_var,
        analysis_plan=plan,
        reader_display_labels=labels,
        expected_baseline_mentions={
            "synth_age": ("synth_age", "Patient age"),
            "synth_sex": ("synth_sex", "Patient sex"),
            "synth_comorb": ("synth_comorb", "Synthetic Comorbidity Index"),
        },
        require_administrative_sections=False,
    )
    absent = [
        f
        for f in audit.findings
        if f.code == "MANUSCRIPT_BASELINE_VARIABLE_ABSENT_FROM_TABLE_ONE"
    ]
    assert absent
    assert absent[0].severity == "error"
    assert absent[0].section == "Methods"
    assert "MANUSCRIPT_BASELINE_VARIABLE_ABSENT_FROM_TABLE_ONE" in EDITORIAL_FINDING_CODES
    classified = classify_finding("MANUSCRIPT_BASELINE_VARIABLE_ABSENT_FROM_TABLE_ONE", {})
    assert classified.finding_class == "editorial"
    assert classified.blocking is False
    instruction = editorial_open_item_instruction(
        "MANUSCRIPT_BASELINE_VARIABLE_ABSENT_FROM_TABLE_ONE"
    )
    assert instruction and not re.search(r"\d", instruction)
