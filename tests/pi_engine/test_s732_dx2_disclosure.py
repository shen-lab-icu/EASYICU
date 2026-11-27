import json
from types import SimpleNamespace

from easyicu.pi_engine import builder_definitions as defs
from easyicu.pi_engine import guard
from easyicu.pi_engine import tools_results as results
from test_m1c_results import ctx


def test_dictionary_disclosure_quotes_metadata():
    clip = {"origin": "engine_default", "end": "icu_stay_end"}
    window = {"clip": clip}
    for key, version in (("crea", "v1"), ("other_vaso", "v1"), ("sep3", "2016")):
        rec = defs.definition_record(key, {}, window=window, aggregation="max")
        codes = rec["rule_elements"]["code_list"]["value"]
        assert codes["definition_id"] == f"{key}@{version}"
        assert not guard._unsafe_text(json.dumps(codes))
        assert rec["terminal_clipping"] == clip
        assert "No producer declaration" not in json.dumps(rec)
    assert rec["clinical_contract"]["id"] == "sepsis3_2016"


def test_workspace_exhibits(ctx, monkeypatch):  # noqa: F811
    tmp_path = ctx.workspace
    params = results.RecordResultsParams(question="Synthetic analysis", database="miiv")
    assert results._record(params, ctx).status == "ok"
    (tmp_path / "figures/nested").mkdir(parents=True)
    png = tmp_path / "figures/nested/observed.png"
    png.write_bytes(b"synthetic PNG")
    (tmp_path / "figures/link.png").symlink_to(png)
    table = {
        "id": "table_one",
        "title": "Summary",
        "columns": ["Group", "Blank", "Value"],
    }
    table["rows"] = [["A", None, 1], ["B", None, None]]
    call = {"tool": "pe_methods_describe", "tables": [table]}
    (tmp_path / "receipts").mkdir(exist_ok=True)
    (tmp_path / "receipts/analysis_calls.json").write_text(
        json.dumps({"analyses": [call]})
    )

    def render(*, tex_path, **_):
        path = tex_path.with_suffix(".pdf")
        path.write_bytes(b"synthetic PDF")
        return SimpleNamespace(success=True, engine="stub", pdf_path=path)

    monkeypatch.setattr(results, "render_pdf_for_run", render)
    headings = "abstract introduction methods results discussion limitations"
    sections = dict.fromkeys(headings.split(), "Synthetic analysis fixture.")
    sections["title"] = "Synthetic analysis"
    request = results.WriteManuscriptParams(sections=sections)
    assert results._write_manuscript(request, ctx).status == "ok"
    text = (tmp_path / results._MANUSCRIPT[0]).read_text()
    assert "| B | — |" in text and "| Blank |" not in text
    assert "figures/nested/observed.png" in text and "figures/link.png" not in text
    result = results._export(results.ExportPackageParams(), ctx)
    assert result.status == "ok"
    receipt = json.loads((tmp_path / results._EXPORT_RECEIPT).read_text())
    assert "figures/nested/observed.png" in {item["path"] for item in receipt["files"]}
    assert "figures/link.png" not in {item["path"] for item in receipt["files"]}
