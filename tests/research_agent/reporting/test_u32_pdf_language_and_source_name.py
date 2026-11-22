"""Regression tests for U32: PDF/table paper language and registered database display name.

Synthetic fixtures and synthetic variable names only.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import re
import shutil
import struct
import subprocess
import zlib
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.authority.manuscript_claim_policy import (
    filter_evidence_bound_scaffold,
)
from easyicu.research_agent.literature import CitationRecord, LiteratureBundle
from easyicu.research_agent.methods.table_one import build_grouped_table_one
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.reporting.latex import scaffold_to_latex
from easyicu.research_agent.reporting.manuscript_figures import build_manuscript_figures
from easyicu.research_agent.reporting.manuscript_quality import audit_manuscript_quality
from easyicu.research_agent.reporting.manuscript_reader import (
    ManuscriptRegisteredLabelLeak,
    build_manuscript_reader,
)
from easyicu.research_agent.reporting.manuscript_tables import build_manuscript_tables
from easyicu.research_agent.reporting.pdf_render import render_pdf_for_run
from easyicu.research_agent.reporting.population_selection import (
    analyzed_population,
    writer_population_block,
)
from easyicu.research_agent.reporting.writer_evidence import _render_writer_evidence_digest
from easyicu.research_agent.research_context.outbound import outbound_safe_context_payload
from easyicu.research_agent.schema import (
    AnalysisPlan,
    AnalysisStep,
    CohortDefinition,
    CohortDescriptor,
    ConceptDescriptor,
    EvidenceRecord,
    ResearchContext,
    TableOneSpec,
)

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def _minimal_png_bytes() -> bytes:
    """Return a valid 2x2 RGBA PNG without relying on external assets."""

    def chunk(chunk_type: bytes, data: bytes) -> bytes:
        body = chunk_type + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", 2, 2, 8, 6, 0, 0, 0)
    raw = b"\x00" + b"\x40\x80\xc0\xff" * 2 + b"\x00" + b"\x40\x80\xc0\xff" * 2
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def _synthetic_context(database: str = "miiv") -> ResearchContext:
    return ResearchContext(
        research_question="Synthetic evaluation of early index values and synthetic endpoint.",
        cohort=CohortDescriptor(
            cohort_name="synth_cohort",
            database=database,
            n_stays=40,
            n_patients=40,
            inclusion_criteria=["adult_stays"],
            exclusion_criteria=[],
            id_columns=["stay_id"],
            time_columns=["charttime"],
            outcome_columns=["synth_outcome"],
        ),
        variables=[
            ConceptDescriptor(
                name="synth_group",
                dtype="int64",
                role="intervention",
                description="Synthetic exposure group",
            ),
            ConceptDescriptor(
                name="synth_var_desc",
                dtype="float64",
                role="lab",
                description="Baseline synthetic index",
            ),
            ConceptDescriptor(
                name="lact",
                dtype="float64",
                role="lab",
                source_concept="lact",
                description="",
            ),
            ConceptDescriptor(
                name="synth_unregistered_var",
                dtype="float64",
                role="other",
                description="",
            ),
            ConceptDescriptor(
                name="synth_outcome",
                dtype="int64",
                role="outcome",
                description="Synthetic binary endpoint",
            ),
        ],
        primary_exposure="synth_group",
        target_outcome="synth_outcome",
    )


def _synthetic_literature() -> LiteratureBundle:
    return LiteratureBundle.model_validate(
        {
            "research_question": "synthetic icu cohort",
            "citations": [
                {
                    "key": "synth2025ref",
                    "doi": "10.1000/synth.2025.001",
                    "title": "Synthetic ICU cohort reporting standards",
                    "authors": ["A. Author", "B. Researcher"],
                    "year": "2025",
                    "venue": "Journal of Synthetic Medicine",
                }
            ],
            "screening_decisions": [
                {
                    "citation_key": "synth2025ref",
                    "source": "synthetic_test",
                    "disposition": "include",
                    "evidence_role": "related_context",
                    "rationale": "Included synthetic fixture citation",
                }
            ],
        }
    )


def _synthetic_table_and_figures(tmp_path: Path):
    spec = TableOneSpec(
        schema_version="easyicu.table_one/2",
        p_values_required=False,
        p_value_adjustment="not_applicable_repeated_units",
        group_by="synth_group",
        group_levels=[0, 1],
        variables=[
            {
                "name": "synth_var_desc",
                "variable_kind": "continuous",
                "summary": "mean_sd",
                "test": "none_descriptive_smd_only",
            },
            {
                "name": "lact",
                "variable_kind": "continuous",
                "summary": "median_iqr",
                "test": "none_descriptive_smd_only",
            },
            {
                "name": "synth_unregistered_var",
                "variable_kind": "continuous",
                "summary": "mean_sd",
                "test": "none_descriptive_smd_only",
            },
        ],
    )
    frame = pd.DataFrame(
        {
            "synth_group": [0, 0, 1, 1],
            "synth_var_desc": [10.0, 14.0, 18.0, 22.0],
            "lact": [1.2, 1.8, 2.4, 3.6],
            "synth_unregistered_var": [5.0, 7.0, 9.0, None],
        }
    )
    store = EvidenceStore(tmp_path)
    staging = tmp_path / "_staging"
    staging.mkdir(exist_ok=True)

    table_path = staging / "table_one.csv"
    build_grouped_table_one(frame, spec).to_csv(table_path, index=False)
    table_rec = store.register_file(
        kind="table",
        description="Baseline Table 1",
        source_path=table_path,
        evidence_id="baseline_table",
        produced_by_step="baseline_step",
        producer="runner",
        generation_mode="deterministic_standard",
    )

    records: list[EvidenceRecord] = [table_rec]
    png_bytes = _minimal_png_bytes()
    for fig_id, placement, caption in (
        ("synth_main_fig", "main", "Synthetic main association figure."),
        ("synth_supp_fig", "supplementary", "Synthetic supplementary diagnostic figure."),
    ):
        contract_payload = {
            "figure_id": fig_id,
            "core_claim": caption,
            "reader_caption": caption,
            "panels": [
                {
                    "panel_id": "A",
                    "title": caption,
                    "role": "primary_result" if placement == "main" else "diagnostic",
                    "claim": caption,
                    "chart_type": "bar",
                    "evidence_ids": [table_rec.evidence_id],
                    "metadata": {"placement": placement},
                }
            ],
            "source_data": [table_path.name],
        }
        contract_path = staging / f"{fig_id}.figure_contract.json"
        contract_path.write_text(json.dumps(contract_payload), encoding="utf-8")
        contract_rec = store.register_file(
            kind="log",
            description=f"Contract for {fig_id}",
            source_path=contract_path,
            evidence_id=f"{fig_id}_contract",
            produced_by_step="plot_step",
            producer="runner",
            generation_mode="deterministic_standard",
        )
        img_path = staging / f"{fig_id}.png"
        img_path.write_bytes(png_bytes)
        fig_rec = store.register_file(
            kind="figure",
            description=caption,
            source_path=img_path,
            evidence_id=fig_id,
            produced_by_step="plot_step",
            producer="runner",
            generation_mode="deterministic_standard",
            inputs=[contract_rec.evidence_id],
            metadata={"contract_evidence_id": contract_rec.evidence_id},
        )
        records.extend([contract_rec, fig_rec])

    plan = AnalysisPlan(
        research_question="Synthetic baseline description with Chinese UI labels.",
        steps=[
            AnalysisStep(
                step_id="baseline_step",
                intent="Summarize baseline variables",
                inputs=["synth_group", "synth_var_desc", "lact", "synth_unregistered_var"],
                expected_outputs=["table:table_one"],
                method="grouped_table_one",
                table_one_spec=spec,
            )
        ],
        display_labels={
            "synth_group": "合成暴露分组",
            "synth_group=0": "合成对照组",
            "synth_group=1": "合成暴露组",
            "synth_var_desc": "基线合成指数",
            "lact": "首24小时最高乳酸",
            "synth_unregistered_var": "未知合成指标",
        },
    )
    return store, plan, records


def test_paper_language_display_labels_fallback_chain_never_leaks_cjk_in_english():
    from easyicu.research_agent.reporting.manuscript_labels import (
        normalize_paper_language,
        paper_language_display_labels,
    )

    assert normalize_paper_language("en") == "en"
    assert normalize_paper_language("English") == "en"
    assert normalize_paper_language("zh") == "zh"
    assert normalize_paper_language("zh-CN") == "zh"

    context = _synthetic_context()
    chinese_ui_labels = {
        "synth_var_desc": "基线合成指数",
        "lact": "首24小时最高乳酸",
        "synth_unregistered_var": "未知合成指标",
        "synth_group=0": "合成对照组",
        "synth_group=1": "合成暴露组",
    }

    en_labels = paper_language_display_labels(
        context, chinese_ui_labels, language="en", include_unlabeled=False
    )
    assert en_labels["synth_var_desc"] == "Baseline synthetic index"
    assert en_labels["lact"] == "Lactate"
    assert en_labels["synth_unregistered_var"] == "synth_unregistered_var"
    assert "synth_group=0" not in en_labels
    assert "synth_group=1" not in en_labels
    assert all(not _CJK_RE.search(val) for val in en_labels.values())

    # Even without ResearchContext, dictionary English label or concept id wins, never CJK.
    en_no_ctx = paper_language_display_labels(
        None,
        {"age": "入院年龄", "sex": "性别", "synth_unknown": "未知指标", "synth_group=0": "对照组"},
        language="en",
    )
    assert en_no_ctx["age"] == "Age"
    assert en_no_ctx["sex"] == "Sex"
    assert en_no_ctx["synth_unknown"] == "synth_unknown"
    assert "synth_group=0" not in en_no_ctx
    assert all(not _CJK_RE.search(val) for val in en_no_ctx.values())

    # Chinese paper preserves Chinese labels.
    zh_labels = paper_language_display_labels(context, chinese_ui_labels, language="zh")
    assert zh_labels["synth_var_desc"] == "基线合成指数"
    assert zh_labels["lact"] == "首24小时最高乳酸"
    assert zh_labels["synth_group=0"] == "合成对照组"


def test_english_manuscript_tables_latex_and_pdf_have_zero_cjk_and_exact_source_name(tmp_path):
    from easyicu.databases.profiles import database_display_name
    from easyicu.research_agent.reporting.manuscript_source_name import (
        ensure_registered_source_database_facts,
    )

    context = _synthetic_context(database="miiv")
    lit = _synthetic_literature()
    store, plan, records = _synthetic_table_and_figures(tmp_path)

    raw_markdown = (
        "# Synthetic Evaluation of Early Index Values\n\n"
        "**Keywords:** synthetic index, intensive care, cohort\n\n"
        "## Abstract\n\n"
        "**Background:** Early physiological trajectories warrant evaluation [@synth2025ref].\n\n"
        "**Methods:** We performed a retrospective cohort study of adult intensive care stays.\n\n"
        "**Results:** See Table 1.\n\n"
        "**Conclusions:** Independent validation is required.\n\n"
        "## Methods\n\n"
        "### Study design and cohort\n\n"
        "We analyzed stays from the MIIV intensive care database.\n\n"
        "### Variables\n\n"
        "Baseline variables were summarized descriptively.\n\n"
        "## Results\n\n"
        "See Table 1, Figure 1, and Figure S1.\n"
    )
    normalized_md, _repairs = ensure_registered_source_database_facts(
        raw_markdown, database=context.cohort.database, language="en"
    )
    assert "MIIV" not in normalized_md
    assert "**Data source:** MIMIC-IV" in normalized_md
    abstract_body = normalized_md.split("## Abstract", 1)[1].split("## Methods", 1)[0]
    methods_body = normalized_md.split("## Methods", 1)[1].split("## Results", 1)[0]
    assert "MIMIC-IV" in abstract_body
    assert "MIMIC-IV" in methods_body

    tables = build_manuscript_tables(
        plan=plan, evidence_records=records, run_dir=tmp_path, context=context, language="en"
    )
    assert len(tables) == 1
    table_text = " ".join(
        [
            tables[0].caption,
            *tables[0].columns,
            *(cell for row in tables[0].rows for cell in row),
            *tables[0].notes,
        ]
    )
    assert not _CJK_RE.search(table_text), f"CJK leaked into English Table 1: {table_text}"
    assert "Baseline synthetic index" in table_text
    assert "Lactate" in table_text
    assert "synth_unregistered_var" in table_text

    with pytest.raises(ManuscriptRegisteredLabelLeak, match="without a registered display label"):
        build_manuscript_reader(
            manuscript=normalized_md, evidence=store, plan=plan, literature=lit,
            evidence_records=records, context=context, language="en",
        )
    plan = plan.model_copy(update={"display_labels": {
        **plan.display_labels, "synth_unregistered_var": "Additional synthetic index",
    }})
    reader = build_manuscript_reader(
        manuscript=normalized_md,
        evidence=store,
        plan=plan,
        literature=lit,
        evidence_records=records,
        context=context,
        language="en",
    )
    reader_table_text = json.dumps(reader["tables"], ensure_ascii=False)
    assert not _CJK_RE.search(reader_table_text)
    assert "Additional synthetic index" in reader_table_text
    assert "synth_unregistered_var" not in reader_table_text

    tables = build_manuscript_tables(
        plan=plan, evidence_records=records, run_dir=tmp_path, context=context, language="en"
    )
    fig_proj = build_manuscript_figures(
        evidence_records=records, run_dir=tmp_path, language="en"
    )
    source_name = database_display_name(context.cohort.database, include_demo_release=False)
    tex = scaffold_to_latex(
        markdown=normalized_md,
        title="Synthetic Evaluation of Early Index Values",
        authors=["EasyICU synthetic test"],
        bibliography=lit,
        inline_bibliography=True,
        figures=fig_proj.figures,
        tables=tables,
        language="en",
        source_database=source_name,
    )
    assert not _CJK_RE.search(tex), "CJK leaked into English LaTeX source"
    assert r"\usepackage[fontset=fandol]{ctex}" not in tex
    assert "MIMIC-IV" in tex
    assert "MIIV" not in tex

    if not (shutil.which("xelatex") and shutil.which("pdftotext")):
        pytest.skip("xelatex or pdftotext not available on this host")

    tex_path = tmp_path / "manuscript_en.tex"
    tex_path.write_text(tex, encoding="utf-8")
    result = render_pdf_for_run(tex_path=tex_path, output_dir=tmp_path)
    assert result.success and result.pdf_path is not None, f"PDF render failed: {result.notes}"

    pdf_text = subprocess.run(
        ["pdftotext", str(result.pdf_path), "-"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert not _CJK_RE.search(pdf_text), f"CJK leaked into rendered English PDF:\n{pdf_text}"
    assert "References" in pdf_text
    assert "参考文献" not in pdf_text
    assert "Table 1" in pdf_text
    assert "Figure 1" in pdf_text
    assert "Figure S1" in pdf_text
    assert "MIMIC-IV" in pdf_text
    assert "MIIV" not in pdf_text


def test_chinese_manuscript_keeps_chinese_in_tables_latex_and_pdf(tmp_path):
    from easyicu.databases.profiles import database_display_name
    from easyicu.research_agent.reporting.manuscript_source_name import (
        ensure_registered_source_database_facts,
    )

    context = _synthetic_context(database="miiv")
    lit = _synthetic_literature()
    store, plan, records = _synthetic_table_and_figures(tmp_path)

    raw_zh = (
        "# 早期合成指标与结局关系的队列研究\n\n"
        "**关键词：** 合成指标，重症监护，队列研究\n\n"
        "## 摘要\n\n"
        "**背景：** 早期生理指标变化具有重要临床意义 [@synth2025ref]。\n\n"
        "**方法：** 本研究纳入重症监护成人住院记录开展回顾性队列分析。\n\n"
        "**结果：** 详见基线表与主图。\n\n"
        "**结论：** 仍需独立外部验证。\n\n"
        "## 方法\n\n"
        "### 研究设计与队列\n\n"
        "本研究基于 MIIV 数据库开展回顾性队列分析。\n\n"
        "## 结果\n\n"
        "基线特征与图形结果见附表和主图。\n"
    )
    normalized_zh, _ = ensure_registered_source_database_facts(
        raw_zh, database=context.cohort.database, language="zh"
    )
    assert "MIIV" not in normalized_zh
    assert "MIMIC-IV" in normalized_zh
    assert "**数据来源：**" in normalized_zh

    tables = build_manuscript_tables(
        plan=plan, evidence_records=records, run_dir=tmp_path, context=context, language="zh"
    )
    assert tables[0].caption == "基线特征"
    assert tables[0].columns[0] == "特征"
    assert "总体" in tables[0].columns
    table_text = " ".join(cell for row in tables[0].rows for cell in row)
    assert "基线合成指数" in table_text
    assert "首24小时最高乳酸" in table_text
    assert "未知合成指标" in table_text

    fig_proj = build_manuscript_figures(
        evidence_records=records, run_dir=tmp_path, language="zh"
    )
    tex = scaffold_to_latex(
        markdown=normalized_zh,
        title="早期合成指标与结局关系的队列研究",
        authors=["EasyICU 合成测试"],
        bibliography=lit,
        inline_bibliography=True,
        figures=fig_proj.figures,
        tables=tables,
        language="zh",
        source_database=database_display_name(context.cohort.database, include_demo_release=False),
    )
    assert r"\usepackage[fontset=fandol]{ctex}" in tex
    assert "基线特征" in tex
    assert "MIMIC-IV" in tex

    if not (shutil.which("xelatex") and shutil.which("pdftotext")):
        pytest.skip("xelatex or pdftotext not available on this host")

    tex_path = tmp_path / "manuscript_zh.tex"
    tex_path.write_text(tex, encoding="utf-8")
    result = render_pdf_for_run(tex_path=tex_path, output_dir=tmp_path)
    assert result.success and result.pdf_path is not None, f"Chinese PDF render failed: {result.notes}"

    pdf_text = subprocess.run(
        ["pdftotext", str(result.pdf_path), "-"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert _CJK_RE.search(pdf_text)
    assert "参考文献" in pdf_text
    assert "基线合成指数" in pdf_text
    assert "MIMIC-IV" in pdf_text
    assert re.search(r"表\s*1", pdf_text)
    assert re.search(r"图\s*1", pdf_text)


def test_registered_database_display_name_owner_and_writer_surfaces():
    from easyicu.databases.profiles import database_display_name
    from easyicu.research_agent.reporting.manuscript_source_name import (
        ensure_registered_source_database_facts,
        normalize_source_database_mentions,
    )

    assert database_display_name("miiv") == "MIMIC-IV"
    assert database_display_name("eicu") == "eICU"
    assert database_display_name("aumc") == "AmsterdamUMCdb"
    assert database_display_name("hirid") == "HiRID"
    assert database_display_name("mimic") == "MIMIC-III"
    assert database_display_name("sic") == "SICdb"
    assert database_display_name("eicu_demo", include_demo_release=True) == "eICU Demo v2.0.1"
    assert database_display_name("eicu_demo", include_demo_release=False) == "eICU Demo"
    assert database_display_name("unknown_synthetic_db") is None

    context = _synthetic_context(database="miiv")
    outbound = outbound_safe_context_payload(context)
    assert outbound["cohort"]["database_display_name"] == "MIMIC-IV"

    digest = _render_writer_evidence_digest(context=context)
    assert '"database_display_name": "MIMIC-IV"' in digest

    # Predicate-selected cohort must still expose Source database in ANALYZED POPULATION
    # without reviving Population name.
    plan = AnalysisPlan.model_validate(
        {
            "research_question": "Synthetic study",
            "cohort": {
                "name": "primary",
                "selection_mode": "predicate_filtered",
                "inclusion": [
                    {
                        "concept_id": "age",
                        "time_window": {
                            "anchor": "icu_admission",
                            "start_offset_hours": 0,
                            "end_offset_hours": 24,
                        },
                        "aggregation": "first",
                        "op": ">=",
                        "value": 18,
                    }
                ],
                "exclusion": [],
            },
            "steps": [],
        }
    )
    population = analyzed_population(plan=plan, context=context)
    assert population is not None
    block = writer_population_block(population)
    assert "- Source database: MIMIC-IV." in block
    assert "- Population name:" not in block

    # Normalization preserves audit tokens, citations, inline code, and Latin [sic].
    prose = (
        "Data from the MIIV intensive care database {evidence:miiv_cohort} "
        "followed published conventions [@miiv2023] using `miiv` tables."
    )
    repaired, repairs = normalize_source_database_mentions(prose, database="miiv")
    assert "MIMIC-IV intensive care database" in repaired
    assert "{evidence:miiv_cohort}" in repaired
    assert "[@miiv2023]" in repaired
    assert "`miiv`" in repaired
    assert repairs

    sic_text = "The quoted note [sic] came from the SIC database."
    sic_repaired, _ = normalize_source_database_mentions(sic_text, database="sic")
    assert "[sic]" in sic_repaired
    assert "SICdb database" in sic_repaired

    # Host-placed Title/Abstract/Methods source facts must pass STRICT policy cleanly.
    draft = (
        "# Synthetic Study of Early Physiology\n\n"
        "**Keywords:** intensive care, cohort\n\n"
        "## Abstract\n\n"
        "**Background:** Physiological trends are clinically relevant.\n\n"
        "**Methods:** Adult stays were evaluated retrospectively.\n\n"
        "**Results:** See Table 1 {evidence:table_one}.\n\n"
        "**Conclusions:** Independent validation is required.\n\n"
        "## Methods\n\n"
        "### Study design and cohort\n\n"
        "We evaluated the MIIV intensive care database cohort.\n\n"
        "### Variables\n\n"
        "Variables were recorded at baseline.\n\n"
        "### Statistical analysis\n\n"
        "Descriptive summaries were prepared.\n\n"
        "### Software and reproducibility\n\n"
        "Analyses used the EasyICU research-agent pipeline.\n\n"
        "## Results\n\n"
        "### Cohort characteristics\n\n"
        "See Table 1 {evidence:table_one}.\n"
    )
    placed, _ = ensure_registered_source_database_facts(
        draft, database="miiv", language="en"
    )
    # Idempotency check.
    placed_again, repairs_again = ensure_registered_source_database_facts(
        placed, database="miiv", language="en"
    )
    assert placed_again == placed
    assert repairs_again == ()

    policy = filter_evidence_bound_scaffold(
        placed,
        resolve_claim=lambda _ref: None,
        resolve_evidence=lambda _ref: True,
    )
    assert policy.filtered_sentences == ()
    assert "MIMIC-IV" in policy.scaffold
    assert "MIIV" not in policy.scaffold

    # When Methods also omits the database completely, host places it and stays STRICT-clean.
    omitted_methods_draft = draft.replace(
        "We evaluated the MIIV intensive care database cohort.",
        "We evaluated adult intensive care stays retrospectively.",
    )
    placed_omitted, _ = ensure_registered_source_database_facts(
        omitted_methods_draft, database="miiv", language="en"
    )
    methods_block = placed_omitted.split("### Study design and cohort", 1)[1].split("### Variables", 1)[0]
    assert "MIMIC-IV" in methods_block
    policy_omitted = filter_evidence_bound_scaffold(
        placed_omitted,
        resolve_claim=lambda _ref: None,
        resolve_evidence=lambda _ref: True,
    )
    assert policy_omitted.filtered_sentences == ()

    # Quality audit should not report repetition or missing abstract prose.
    quality = audit_manuscript_quality(
        placed,
        require_administrative_sections=False,
    )
    assert not any(
        finding.code in {"MANUSCRIPT_ABSTRACT_LABEL_MISSING_OR_EMPTY", "MANUSCRIPT_REPEATED_SENTENCE"}
        for finding in quality.findings
    )


def test_figure_owner_rejects_cjk_display_labels_for_english_figures():
    from easyicu.research_agent.execution.runners import (
        adjusted_association_figure_executor as aafe,
    )
    from easyicu.research_agent.figures.display_labels import (
        figure_language_labels,
        scoped_label_lookup,
    )

    # Verify figure_language_labels filters CJK and falls back to English description.
    filtered = figure_language_labels(
        {"synth_exp": "合成暴露", "synth_exp=0": "对照组", "synth_exp=1": "暴露组"},
        descriptions={"synth_exp": "Synthetic exposure"},
    )
    assert filtered.get("synth_exp") == "Synthetic exposure"
    assert all(not _CJK_RE.search(v) for v in filtered.values())
    assert scoped_label_lookup("synth_exp", "0", {"synth_exp=0": "对照组"}) is None

    # Verify adjusted_association_figure_executor uses language-safe scoped lookup
    # rather than raw display_labels.get(...) for exposure level tick labels.
    assert aafe._exposure_level_tick_label(
        "synth_exp", "0", {"synth_exp=0": "合成对照组"}
    ) == "0"
    assert aafe._exposure_level_tick_label(
        "synth_exp", "1", {"synth_exp=1": "High exposure"}
    ) == "High exposure"
    src = inspect.getsource(aafe.run_association_overview_figure)
    assert "_exposure_level_tick_label" in src
    assert "(display_labels or {}).get(" not in src


def test_write_phase_plumbs_paper_language_and_source_database_to_renderers():
    run_src = inspect.getsource(write_phase.run_write_phase)
    pub_src = inspect.getsource(write_phase._publish_and_audit_manuscript)

    tree = ast.parse(run_src)
    pub_call = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_publish_and_audit_manuscript"
    )
    pub_kw = {item.arg for item in pub_call.keywords}
    assert "run_language" in pub_kw

    pub_tree = ast.parse(pub_src)
    latex_call = next(
        node
        for node in ast.walk(pub_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "scaffold_to_latex"
    )
    latex_kw = {item.arg for item in latex_call.keywords}
    assert "language" in latex_kw
    assert "source_database" in latex_kw

    tables_call = next(
        node
        for node in ast.walk(pub_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "build_manuscript_tables"
    )
    tables_kw = {item.arg for item in tables_call.keywords}
    assert "language" in tables_kw
    assert "context" in tables_kw


def test_default_english_table_and_latex_strip_chinese_ui_labels_without_new_helpers(tmp_path):
    """Pure behavioral regression test using only existing public signatures."""
    store, plan, records = _synthetic_table_and_figures(tmp_path)
    lit = _synthetic_literature()
    tables = build_manuscript_tables(plan=plan, evidence_records=records, run_dir=tmp_path)
    table_text = " ".join(
        [
            tables[0].caption,
            *tables[0].columns,
            *(cell for row in tables[0].rows for cell in row),
            *tables[0].notes,
        ]
    )
    assert not _CJK_RE.search(table_text), f"CJK leaked into default English table: {table_text}"

    tex = scaffold_to_latex(
        markdown=(
            "# Synthetic Study\n\n"
            "## Abstract\n\n"
            "**Background:** Context [@synth2025ref].\n\n"
            "## Results\n\n"
            "See Table 1.\n"
        ),
        title="Synthetic Study",
        bibliography=lit,
        inline_bibliography=True,
        tables=tables,
    )
    assert not _CJK_RE.search(tex), "CJK leaked into default English LaTeX"
    assert r"\usepackage[fontset=fandol]{ctex}" not in tex

    if shutil.which("xelatex") and shutil.which("pdftotext"):
        tex_path = tmp_path / "default_en.tex"
        tex_path.write_text(tex, encoding="utf-8")
        result = render_pdf_for_run(tex_path=tex_path, output_dir=tmp_path)
        assert result.success and result.pdf_path is not None
        pdf_text = subprocess.run(
            ["pdftotext", str(result.pdf_path), "-"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        assert not _CJK_RE.search(pdf_text)
        assert "References" in pdf_text
        assert "参考文献" not in pdf_text
        assert "Table 1" in pdf_text


def test_english_latex_with_incidental_cjk_author_pins_english_headings_and_captions(tmp_path):
    """Even if an external author name contains CJK, English paper headings stay English."""
    lit = _synthetic_literature()
    tex = scaffold_to_latex(
        markdown=(
            "# Synthetic English Study\n\n"
            "## Abstract\n\n"
            "**Background:** Context [@synth2025ref].\n\n"
            "## Methods\n\n"
            "Retrospective evaluation.\n"
        ),
        title="Synthetic English Study",
        authors=["A. Author", "张测试"],
        bibliography=lit,
        inline_bibliography=True,
        language="en",
        source_database="MIMIC-IV",
    )
    assert r"\usepackage[scheme=plain,fontset=fandol]{ctex}" in tex
    assert r"\renewcommand{\refname}{References}" in tex
    assert r"\renewcommand{\figurename}{Figure}" in tex
    assert r"\renewcommand{\tablename}{Table}" in tex
    assert r"\noindent\textbf{Data source:} MIMIC-IV\par" in tex

    if shutil.which("xelatex") and shutil.which("pdftotext"):
        tex_path = tmp_path / "incidental_cjk_en.tex"
        tex_path.write_text(tex, encoding="utf-8")
        result = render_pdf_for_run(tex_path=tex_path, output_dir=tmp_path)
        assert result.success and result.pdf_path is not None
        pdf_text = subprocess.run(
            ["pdftotext", str(result.pdf_path), "-"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        assert "References" in pdf_text
        assert "参考文献" not in pdf_text
        assert "Data source: MIMIC-IV" in pdf_text


