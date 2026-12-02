import json
from types import SimpleNamespace
from test_c197_sandbox_literature import stub_pdf

import pytest
from test_m1c_results import ctx, record, stub_deliverables

from easyicu.concept.definition_identity import resolve_definition_id
from easyicu.pi_engine import builder_definitions as defs
from easyicu.pi_engine import guard
from easyicu.pi_engine import tools_results as results
from easyicu.pi_engine.registry import _guard_result, dispatch
from tests.support.cohort_membership_support import COMPLETE_MANUSCRIPT, _PROSE
from PIL import Image


def test_dictionary_disclosure_quotes_metadata():
    clip = {"origin": "engine_default", "end": "icu_stay_end"}
    window = {"clip": clip}
    # S2941: default definition is @v2 at the integration tip
    for key, version in (("crea", "v1"), ("other_vaso", "v1"), ("sep3", resolve_definition_id("sep3").split("@", 1)[1])):
        rec = defs.definition_record(key, {}, window=window, aggregation="max")
        codes = rec["rule_elements"]["code_list"]["value"]
        assert codes["definition_id"] == f"{key}@{version}"
        assert not guard._unsafe_text(json.dumps(codes))
        assert rec["terminal_clipping"] == clip
        assert "No producer declaration" not in json.dumps(rec)
    assert rec["clinical_contract"]["id"] == "sepsis3_2016"


@pytest.mark.parametrize(
    "key,version",
    [("kdigo_aki", "mimic_code_v3_0_1"), ("norepi_equiv", "interval_nee")],
)
def test_producer_pin_overrides_default_disclosure(key, version):
    pinned = defs.definition_record(key, {}, owner={"definition_version": version})
    code_list = pinned["rule_elements"]["code_list"]["value"]
    assert pinned["definition_id"] == code_list["definition_id"] == f"{key}@{version}"


def test_code_list_accepts_missing_source_groups():
    definition = SimpleNamespace(
        definition_version="v1", sources=None, clinical_contract_id=None
    )
    codes = defs._concept_code_list({"source_concept": "x"}, definition, {})
    assert codes == {"definition_id": "x@v1"}


@pytest.mark.parametrize(
    "case", "zh empty_label short_conclusion omitted benign".split()
)
def test_export_respects_manuscript_contract(ctx, stub_pdf, case):  # noqa: F811
    assert record(ctx).status == "ok"
    zh = case in {"zh", "empty_label"}
    prose = _PROSE
    labels, colon = "Background Methods Results Conclusions", ":"
    if zh:
        prose = (
            "我们在合成重症监护队列中评估了主要结局与暴露变量之间的关联，并报告了聚合统计结果与敏感性分析。"
            * 3
        )
        labels, colon = "背景 方法 结果 结论", "："
    sections = dict.fromkeys(
        "introduction methods results discussion limitations".split(), prose
    )
    sections["title"] = "合成队列研究" if zh else "Synthetic ICU Study"
    parts = [f"**{label}{colon}** {prose}" for label in labels.split()]
    if case == "empty_label":
        parts[0] = "**背景：**"
    sections["abstract"] = "\n\n".join(parts)
    if case != "omitted":
        sections["conclusion"] = "Too brief." if case == "short_conclusion" else prose
    if case == "benign":
        sections["limitations"] += (
            " Several prior trials used a previously_undisclosed protocol or left_undisclosed covariates."
        )
    request = results.WriteManuscriptParams(
        sections=sections, language="zh" if zh else "en"
    )
    assert results._write_manuscript(request, ctx).status == "ok"
    public = dispatch("pe_export_package", {}, ctx)
    success = case not in {"empty_label", "short_conclusion"}
    assert public["status"] == ("ok" if success else "error")
    assert (ctx.workspace / results._EXPORT_RECEIPT).is_file() == success
    if not success:
        section = "Abstract" if case == "empty_label" else "Conclusion"
        assert public["error_code"] == "disclosure_incomplete"
        locations = {f["location"] for f in public["data"]["findings"]}
        assert f"{results._MARKDOWN}#{section}" in locations


def test_workspace_exhibits(ctx, stub_pdf):  # noqa: F811
    tmp_path = ctx.workspace
    record(ctx)
    (tmp_path / "figures/nested").mkdir(parents=True)
    png = tmp_path / "figures/nested/observed.png"
    Image.new("RGB", (1, 1)).save(png, format="PNG")  # a real image: the figure scan refuses unparsable PNGs
    (tmp_path / "figures/link.png").symlink_to(png)
    table = {
        "id": "table_one",
        "title": "Summary",
        "columns": ["Group", "Blank", "Value"],
    }
    table["rows"] = [["B", None], ["A", None, 1]]
    call = {"tool": "pe_methods_describe", "tables": [table]}
    (tmp_path / "receipts").mkdir(exist_ok=True)
    (tmp_path / "receipts/analysis_calls.json").write_text(
        json.dumps({"analyses": [call]})
    )
    headings = "abstract introduction methods results discussion limitations"
    sections = dict.fromkeys(headings.split(), "Synthetic analysis fixture.")
    sections["title"] = "Synthetic analysis"
    request = results.WriteManuscriptParams(sections=sections)
    assert results._write_manuscript(request, ctx).status == "ok"
    text = (tmp_path / results._MANUSCRIPT[0]).read_text()
    assert "| B | — |" in text and "| Blank |" not in text
    assert "figures/nested/observed.png" in text and "figures/link.png" not in text
    assert dispatch("pe_export_package", {}, ctx)["error_code"] == "disclosure_incomplete"
    (ctx.workspace / results._MANUSCRIPT[0]).write_text(text + "\n\n" + COMPLETE_MANUSCRIPT)
    result = dispatch("pe_export_package", {}, ctx)
    assert result["status"] == "ok" and result["data"]["disclosure_findings"]
    receipt = json.loads((tmp_path / results._EXPORT_RECEIPT).read_text())
    assert "figures/nested/observed.png" in {item["path"] for item in receipt["files"]}
    assert "figures/link.png" not in {item["path"] for item in receipt["files"]}


@pytest.mark.parametrize(
    ("markdown", "code"),
    [
        (None, "export_package_failed"),
        (b"\xff", "export_package_failed"),
        (b"", "manuscript_section_incomplete"),
        (b"# Draft\n\n## Methods\n\n", "manuscript_section_incomplete"),
        ("rule_undisclosed", "definition_disclosure_incomplete"),
        (
            "  - code_list: lab_item_codes_undisclosed\r\n",
            "definition_disclosure_incomplete",
        ),
        ("No producer declaration.", "definition_disclosure_incomplete"),
    ],
)
def test_export_disclosure_errors_leave_package_unwritten(ctx, markdown, code):  # noqa: F811
    record(ctx)
    stub_deliverables(ctx)
    path = ctx.workspace / results._MANUSCRIPT[0]
    if markdown is None:
        path.unlink()
    else:
        path.write_bytes(
            (COMPLETE_MANUSCRIPT + markdown).encode()
            if isinstance(markdown, str)
            else markdown
        )
    public = dispatch("pe_export_package", {}, ctx)
    if code == "export_package_failed":
        assert public["error_code"] == code
    else:
        assert public["error_code"] == "disclosure_incomplete"
        assert code in {
            finding["code"]
            for finding in public["data"]["findings"]
            if finding["severity"] == "error"
        }
    assert not (ctx.workspace / results._EXPORT_RESULTS).exists()
    assert not (ctx.workspace / results._EXPORT_RECEIPT).exists()


def test_export_finding_adapter_preserves_sibling_guard_and_counts(ctx):  # noqa: F811
    finding = dict(
        severity="warning",
        code="checklist_item_open",
        message="Review disclosure.",
        fix_hint="Add source metadata.",
        location="manuscript/manuscript.md",
        finding_class="editorial",
    )
    data = dict(
        analysis_status="completed", disclosure_findings=[finding], n=19, events=3
    )
    public = dict(status="ok", summary="Synthetic result.", data=data, files=[])
    export, status = _guard_result(
        public, ctx, advisory=False, tool_name="pe_export_package"
    )
    assert status == "redacted"
    assert export["data"] == {"n": 20, "events": "<10"}
    rounded = public | {
        "data": {key: value for key, value in data.items() if key != "events"}
    }
    export, status = _guard_result(
        rounded, ctx, advisory=False, tool_name="pe_export_package"
    )
    assert status == "redacted"
    assert export["data"] == rounded["data"] | {"n": 20}
    sibling = _guard_result(
        public, ctx, advisory=False, tool_name="pe_synthetic_sibling"
    )
    assert json.dumps(sibling) == json.dumps(guard.guard_output(public, ctx))
    for invalid in (
        finding | {"n": 3},
        finding | {"message": "patient_id: synthetic"},
        None,
    ):
        malformed = public | {"data": data | {"disclosure_findings": [invalid]}}
        checked = _guard_result(
            malformed, ctx, advisory=False, tool_name="pe_export_package"
        )
        assert json.dumps(checked) == json.dumps(guard.guard_output(malformed, ctx))


@pytest.mark.parametrize("case", ["stub_repeat", "complete", "citation_flip"])
def test_export_rechecks_draft_after_protocol_nudge(ctx, stub_pdf, case):  # noqa: F811
    citations = [] if case == "citation_flip" else ["strobe_2007"]
    assert record(ctx, citation_keys=citations).status == "ok"
    stub_deliverables(ctx)
    markdown = (
        COMPLETE_MANUSCRIPT
        + f"\n\n## Introduction\n{_PROSE}\n\n## Limitations\n{_PROSE}\n"
    )
    if case != "complete":
        markdown = markdown.replace(_PROSE, "TBD.")
    (ctx.workspace / results._MANUSCRIPT[0]).write_text(markdown, encoding="utf-8")
    bibliography = ctx.workspace / "manuscript/references.bib"
    if citations:
        bibliography.write_text(
            "@article{strobe_2007, title={Synthetic}}", encoding="utf-8"
        )
    first = dispatch("pe_export_package", {}, ctx)
    if case == "citation_flip":
        assert first["status"] != "ok"
        assert record(ctx, citation_keys=["strobe_2007"]).status == "ok"
        bibliography.write_text(
            "@article{strobe_2007, title={Synthetic}}", encoding="utf-8"
        )
        first = dispatch("pe_export_package", {}, ctx)
    assert first["data"].get("reason") == "protocol_missing"
    second = dispatch("pe_export_package", {}, ctx)
    if case == "complete":
        assert second["status"] == "ok"
        assert second["data"].get("reason") != "protocol_missing"
    else:
        assert second["status"] == "error"
        assert second["error_code"] == "disclosure_incomplete"
        assert any(
            f["code"] == "manuscript_section_incomplete"
            for f in second["data"]["findings"]
        )
