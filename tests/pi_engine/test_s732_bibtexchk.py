from __future__ import annotations

import pytest

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch
from easyicu.pi_engine.tools_results import (
    ManuscriptSections,
    WriteManuscriptParams,
    _literature_bundle,
    _read_results,
)
from easyicu.research_agent.contracts.product_files import EMPTY_BIBTEX

SECTIONS = {
    k: f"Synth {k}."
    for k in (
        "title",
        "abstract",
        "introduction",
        "methods",
        "results",
        "discussion",
        "limitations",
    )
}
ESTIMATE = {
    "id": "primary",
    "label": "Synth OR",
    "measure": "OR",
    "estimate": 1.2,
    "ci_low": 0.9,
    "ci_high": 1.6,
    "p_value": 0.2,
    "n": 40,
    "events": 12,
    "method": "logistic",
}


def _ctx(tmp_path, bib_packet: str | None = None) -> ToolContext:
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    packet = None
    if bib_packet is not None:
        packet = tmp_path / "packet"
        packet.mkdir(exist_ok=True)
        (packet / "references.bib").write_text(bib_packet, encoding="utf-8")
    return ToolContext(
        "synthetic",
        "miiv",
        work,
        {},
        EngineConfig(engine="pi"),
        work / "guard.jsonl",
        literature_packet=packet,
    )


def _export(ctx: ToolContext, bib: str, md: str) -> dict:
    assert (
        dispatch(
            "pe_results_record",
            {"question": "Synth Q", "database": "miiv", "estimates": [ESTIMATE]},
            ctx,
        )["status"]
        == "ok"
    )
    ms = ctx.workspace / "manuscript"
    ms.mkdir(exist_ok=True)
    (ms / "manuscript.md").write_text(md, encoding="utf-8")
    (ms / "manuscript.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
    (ms / "references.bib").write_text(bib, encoding="utf-8")
    return dispatch("pe_export_package", {}, ctx)


@pytest.mark.parametrize(
    ("bib", "key"),
    [
        (
            "@article{nested_ref, title={{A {Sepsis-3} {ICU} Synth Study}}, author={A. Tester}, year={2022}}\n",
            "nested_ref",
        ),
        (
            "@article(paren_ref, title={Parenthesized Synth Entry}, author={B. Tester}, year=2021)\n",
            "paren_ref",
        ),
        (
            "@article{10.1000/synth.2026.01, title={Slash Key Synth Study}, author={C. Tester}, year={2026}}\n",
            "10.1000/synth.2026.01",
        ),
        (
            "@article{esc_ref, title={{Synth \\textasciitilde{}10\\% for \\{drug\\}}}, author={{D. Tester}}, year={2024}}\n",
            "esc_ref",
        ),
    ],
    ids=["nested_braces", "parens", "slash_key", "escaped_braces"],
)
def test_well_formed_bibtex_accepted(tmp_path, bib, key):
    ctx = _ctx(tmp_path, bib)
    found = dispatch("pe_literature_search", {"query": "Synth"}, ctx)
    assert found["status"] == "ok" and key in found["data"]["citations"]
    exported = _export(ctx, bib, "## Introduction\n\nSynth prose.\n")
    assert (
        exported["status"] == "ok"
        and exported["data"].get("reason") != "empty_bibliography"
    )


@pytest.mark.parametrize(
    "bad_bib",
    [
        "@article{ok, title={A}, year={2020}}\n@article{unclosed, title={Oops\n",
        "@article{extra_brace, title={A}, year={2020}}}\n",
        "@article{ok, title={A}, year={2020}}\nTRAILING GARBAGE {{{\n",
        "\ufeff@article{bom_ref, title={BOM}, year={2020}}\n",
        "@misc{empty_fields,}\n",
    ],
    ids=[
        "valid_then_unclosed",
        "extra_close_brace",
        "trailing_garbage_braces",
        "utf8_bom",
        "zero_fields",
    ],
)
def test_malformed_bibtex_rejected_on_export(tmp_path, bad_bib):
    exported = _export(_ctx(tmp_path), bad_bib, "## Results\n\nSynth prose.\n")
    assert (
        exported["status"] == "ok"
        and exported["data"]["analysis_status"] == "not_completed"
    )
    assert exported["data"]["reason"] == "empty_bibliography"


def test_empty_bibtex_under_intro_subheading_rejected(tmp_path):
    exported = _export(
        _ctx(tmp_path),
        EMPTY_BIBTEX,
        "## Introduction\n\n### Background\n\nSynth prose.\n",
    )
    assert (
        exported["status"] == "ok"
        and exported["data"]["analysis_status"] == "not_completed"
    )
    assert exported["data"]["reason"] == "empty_bibliography"


def test_duplicate_doi_between_curated_and_staged_keeps_valid_bibtex(tmp_path):
    staged = "@article{mimic_staged, title={MIMIC-IV Staged}, author={A. Johnson}, year={2023}, journal={Scientific Data}, doi={10.1038/s41597-022-01899-x}}\n"
    ctx = _ctx(tmp_path, staged)
    assert (
        dispatch(
            "pe_results_record",
            {
                "question": "Synth Q",
                "database": "miiv",
                "estimates": [ESTIMATE],
                "citation_keys": ["johnson_mimiciv_2023", "mimic_staged"],
            },
            ctx,
        )["status"]
        == "ok"
    )
    _, bibtex = _literature_bundle(
        WriteManuscriptParams(sections=ManuscriptSections(**SECTIONS)),
        _read_results(ctx),
        ctx,
    )
    assert bibtex != EMPTY_BIBTEX and "@article{johnson_mimiciv_2023," in bibtex
