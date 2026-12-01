from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from base64 import b64decode
from pathlib import Path

import pymupdf
import pytest
from pydantic import ValidationError

from easyicu.pi_engine.contracts import EngineConfig, ResultsDocument, ToolContext
from easyicu.pi_engine.registry import dispatch


RESULTS = "results/result_tables.json"
MANUSCRIPT = ("manuscript/manuscript.md", "manuscript/manuscript.pdf", "manuscript/references.bib")
RECEIPT = "receipts/deliverables.json"
SECTIONS = {
    "title": "Synthetic aggregate study",
    "abstract": "We summarized a synthetic cohort.",
    "introduction": "Aggregate reporting supports reproducibility.",
    "methods": "We used a descriptive estimator.",
    "results": "The prespecified contrast was estimated.",
    "discussion": "The contrast is descriptive.",
    "limitations": "The generated observations are illustrative.",
}
ESTIMATE = {
    "id": "contrast", "label": "Synthetic contrast", "measure": "mean_difference",
    "method": "sample mean difference", "estimate": 0.5, "ci_low": 0.2, "ci_high": 0.8, "n": 40,
}
_PROSE = "We checked the synthetic results against aggregate estimates. " * 3
COMPLETE_MANUSCRIPT = "## Abstract\n\n" + "".join(
    f"**{label}:** {_PROSE}\n\n" for label in ("Background", "Methods", "Results", "Conclusions")
) + "".join(f"## {section}\n\n{_PROSE}\n\n" for section in ("Methods", "Results", "Discussion", "Conclusion"))


@pytest.fixture
def ctx(tmp_path):
    return ToolContext(
        session_id="synthetic-session", run_id="synthetic-run", workspace=tmp_path,
        source={}, config=EngineConfig(engine="pi"), guard_log=tmp_path / "guard_log.jsonl",
    )


def call(ctx, name, **arguments):
    from easyicu.pi_engine.tools_results import TOOLS

    tool = next(spec for spec in TOOLS if spec.name == name)
    return tool.run(tool.params.model_validate(arguments), ctx)


def record(ctx, **extra):
    return call(ctx, "pe_results_record", question="Describe the synthetic contrast",
                database="synthetic", **extra)


def stub_deliverables(ctx, *, attachment=False):
    for name in MANUSCRIPT:
        path = ctx.workspace / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"% synthetic artifact\n")
    with pymupdf.open() as doc:
        doc.new_page()
        if attachment:
            doc.embfile_add("fixture.txt", b"synthetic")
        doc.save(ctx.workspace / MANUSCRIPT[1])


def test_record_updates_named_items_and_replaces_only_supplied_sections(ctx):
    first = record(ctx, cohort_flow=[{"step": "included", "n": 40}], estimates=[ESTIMATE])
    assert first.status == "ok"
    new_estimate = {**ESTIMATE, "estimate": 0.6}
    for _ in range(2):
        assert call(ctx, "pe_results_record", estimates=[new_estimate]).status == "ok"
    replaced = call(ctx, "pe_results_record", mode="replace", cohort_flow=[])
    assert replaced.status == "ok"
    saved = ResultsDocument.model_validate_json((ctx.workspace / RESULTS).read_bytes())
    assert saved.cohort_flow == []
    assert len(saved.estimates) == 1 and saved.estimates[0].estimate == 0.6
    assert first.files == [RESULTS] and first.data == {}


def test_record_refuses_invalid_prior_document_without_overwriting_it(ctx):
    path = ctx.workspace / RESULTS
    path.parent.mkdir()
    old = b'{"database":"synthetic","cohort_flow":"wrong shape"}'
    path.write_bytes(old)
    result = record(ctx)
    assert result.status == "error"
    assert path.read_bytes() == old
    with pytest.raises(ValidationError):
        record(ctx, estimates=[{"id": "contrast"}])


def test_manuscript_smoke_renders_aggregate_table_pdf_and_bibliography(ctx):
    from easyicu.research_agent.reporting.pdf_render import _which_first

    if not _which_first("tectonic", "latexmk", "xelatex", "pdflatex"):
        pytest.skip("A local TeX engine is required for the PDF smoke test")
    table = {"id": "summary", "title": "Synthetic summary table",
             "columns": ["Label", "Count"], "rows": [["Analyzed sample", 40]]}
    figure = ctx.workspace / "figures" / "synthetic_trace.png"
    figure.parent.mkdir()
    figure.write_bytes(b64decode(  # A blank RGB PNG fixture.
        "iVBORw0KGgoAAAANSUhEUgAAAAwAAAAMCAIAAADZF8uwAAAAF0lEQVR4nGP8//8/AyHARFDFqKIBUAQAP6kDFQZDzEYAAAAASUVORK5CYII="
    ))
    assert record(ctx, estimates=[ESTIMATE], tables=[table], figures=["figures/synthetic_trace.png"]).status == "ok"
    lookup = call(ctx, "pe_literature_search", query="STROBE")
    assert lookup.status == "ok"
    assert lookup.data["citations"]["strobe_2007"]["title"]
    assert "relevance" not in lookup.data["citations"]["strobe_2007"]
    sections = {**SECTIONS, "methods": "Reporting followed STROBE [@strobe_2007]."}
    result = call(ctx, "pe_results_write_manuscript", sections=sections,
                  citation_keys=["strobe_2007"])
    assert result.status == "ok", result.summary
    assert result.files == list(MANUSCRIPT)
    assert result.data["advisory"]["unresolved_literature_references"] == []
    md, pdf, bib = [ctx.workspace / name for name in MANUSCRIPT]
    assert "## Limitations" in md.read_text() and "Synthetic summary table" in md.read_text()
    assert "../figures/synthetic_trace.png" in md.read_text()
    assert pdf.read_bytes().startswith(b"%PDF-")
    assert "{strobe_2007," in bib.read_text()
    if executable := shutil.which("pdftotext"):
        completed = subprocess.run([executable, str(pdf), "-"], check=True, capture_output=True, text=True)
        assert "Synthetic summary table" in completed.stdout
        assert "Reporting followed STROBE" in completed.stdout
        assert "synthetic trace" in completed.stdout


@pytest.mark.parametrize("with_main", [True, False], ids=["mixed", "supplementary_only"])
def test_manuscript_places_supplementary_figures_in_both_formats(ctx, with_main):
    png = b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAwAAAAMCAIAAADZF8uwAAAAF0lEQVR4nGP8//8/"
        "AyHARFDFqKIBUAQAP6kDFQZDzEYAAAAASUVORK5CYII="
    )
    main_figures = ["figures/supplementary_trace.png", "figures/other/supplementary/plot.png"]
    supplementary_figures = [
        "figures/supplementary/diagnostic.png",
        f"figures/sandbox-{'a' * 32}/supplementary/validation.png",
    ]
    for relative in [*(main_figures if with_main else []), *supplementary_figures]:
        figure = ctx.workspace / relative
        figure.parent.mkdir(parents=True, exist_ok=True)
        figure.write_bytes(png)

    assert dispatch("pe_results_record", {
        "question": "Describe the synthetic contrast", "database": "synthetic",
        "figures": [supplementary_figures[1]],
    }, ctx)["status"] == "ok"
    result = dispatch("pe_results_write_manuscript", {
        "sections": {**SECTIONS, "methods": "Reporting followed STROBE [@strobe_2007]."},
        "citation_keys": ["strobe_2007"],
    }, ctx)
    assert (result["status"], result["guard"]) == ("ok", "passed"), result

    markdown, pdf = (ctx.workspace / name for name in MANUSCRIPT[:2])
    main, heading, supplementary = markdown.read_text().partition("## Supplementary figures")
    assert heading and ("## Main figures" in main) is with_main
    for path in supplementary_figures:
        assert f"../{path}" in supplementary and f"../{path}" not in main
    for path in main_figures:
        assert (f"../{path}" in main) is with_main and f"../{path}" not in supplementary

    with pymupdf.open(pdf) as document:
        rendered = "\n".join(page.get_text() for page in document)
    main, heading, supplementary = rendered.partition("Supplementary figures")
    assert heading and ("Main figures" in main) is with_main
    assert "Figure S1: validation" in supplementary
    assert "Figure S2: diagnostic" in supplementary
    assert ("Figure 1: plot" in main) is with_main
    assert ("Figure 2: supplementary trace" in main) is with_main


def test_manuscript_refuses_linked_supplementary_figure_and_preserves_draft(ctx):
    relative = "figures/supplementary/diagnostic.png"
    assert record(ctx, figures=[relative]).status == "ok"
    target = ctx.workspace / "synthetic.png"
    target.write_bytes(b"synthetic fixture")
    link = ctx.workspace / relative
    link.parent.mkdir(parents=True)
    link.symlink_to(target)
    stub_deliverables(ctx)
    original = {name: (ctx.workspace / name).read_bytes() for name in MANUSCRIPT}

    result = dispatch("pe_results_write_manuscript", {"sections": SECTIONS}, ctx)

    assert result["error_code"] == "manuscript_render_failed"
    assert result["files"] == []
    assert all((ctx.workspace / name).read_bytes() == body for name, body in original.items())


def test_render_failure_is_error_and_preserves_previous_files(ctx, monkeypatch):
    from easyicu.pi_engine import tools_results
    from easyicu.research_agent.reporting.pdf_render import PDFRenderResult

    assert record(ctx).status == "ok"
    stub_deliverables(ctx)
    original = {name: (ctx.workspace / name).read_bytes() for name in MANUSCRIPT}

    def fail_render(**kwargs):
        partial = kwargs["tex_path"].with_suffix(".pdf")
        partial.write_bytes(b"synthetic partial PDF\n")
        return PDFRenderResult(partial, None, None, "synthetic", False, ["internal renderer detail"])

    monkeypatch.setattr(tools_results, "render_pdf_for_run", fail_render)
    result = call(ctx, "pe_results_write_manuscript", sections=SECTIONS)
    assert result.status == "error" and result.error_code == "pdf_render_failed"
    assert result.files == [] and "internal renderer detail" not in result.summary
    for name in MANUSCRIPT:
        assert (ctx.workspace / name).read_bytes() == original[name]


def test_export_writes_harness_aggregates_and_hashes_only_deliverable_files(ctx):
    assert record(
        ctx, cohort_flow=[{"step": "eligible", "n": 43}, {"step": "analyzed", "n": 40, "excluded": 3}],
        estimates=[ESTIMATE, {**ESTIMATE, "id": "sparse_contrast", "events": 3}],
        definitions=[{"role": "exposure", "key": "custom:synthetic_marker"}],
    ).status == "ok"
    stub_deliverables(ctx)
    (ctx.workspace / MANUSCRIPT[0]).write_text(COMPLETE_MANUSCRIPT)
    result = call(
        ctx, "pe_export_package",
        exposure_summaries={"marker": {"denominator": 40, "numerator": 23, "units": "observations"}},
        outcomes={"endpoint": {"denominator": 40, "numerator": 3, "statistics": {"rate": 0.075}}},
        interval_metadata={"contrast": {"level": 0.95, "method": "Wald"}},
    )
    assert result.status == "ok", result.summary
    assert {k: v for k, v in result.data.items() if k != "disclosure_findings"} == {
        "analysis_status": "not_completed",
        "protocol": "missing",
        "reason": "protocol_missing",
        "protocol_nudged": True,
    }
    receipt = json.loads((ctx.workspace / RECEIPT).read_text())
    assert {k: v for k, v in receipt.items() if k != "disclosure_findings"} == {
        "files": receipt["files"],
        "analysis_status": "not_completed",
        "protocol": "missing",
        "reason": "protocol_missing",
        "protocol_nudged": True,
    }
    entries = {entry["path"]: entry for entry in receipt["files"]}
    assert set(entries) == {*MANUSCRIPT, "deliverables/result_tables.json"}
    for name, entry in entries.items():
        payload = (ctx.workspace / name).read_bytes()
        assert entry == {"path": name, "size_bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    aggregate = json.loads((ctx.workspace / "deliverables/result_tables.json").read_text())
    assert set(aggregate) == {"cohort_flow", "definition_keys", "exposure_summaries", "outcomes",
                              "estimates", "intervals", "missing_reasons"}
    assert aggregate["cohort_flow"][0]["n"] == 40
    assert aggregate["cohort_flow"][1]["excluded"] is None
    assert aggregate["exposure_summaries"]["marker"]["numerator"] == 20
    assert aggregate["outcomes"]["endpoint"]["statistics"]["rate"] is None
    assert aggregate["estimates"][1]["estimate"] is None
    assert aggregate["intervals"][0]["level"] == 0.95
    assert aggregate["intervals"][1]["ci_low"] is None
    assert aggregate["missing_reasons"]["outcomes.endpoint"]["code"] == "privacy_suppressed"


def test_export_refuses_to_read_a_symlink_as_a_figure(ctx):
    target = ctx.workspace / "unrelated.png"
    target.write_bytes(b"synthetic fixture\n")
    figure = ctx.workspace / "figures" / "summary.png"
    figure.parent.mkdir()
    figure.symlink_to(target)
    assert record(ctx, figures=["figures/summary.png"]).status == "ok"
    stub_deliverables(ctx)
    result = call(ctx, "pe_export_package")
    assert result.status == "error"
    assert not (ctx.workspace / RECEIPT).exists()


UNSUPPORTED = {"id": "contrast", "label": "Synthetic contrast", "measure": "risk_difference",
               "method": "not estimated", "supported": False, "unsupported_reason": "No analysis table."}


def test_export_marks_a_package_without_supported_estimates_not_completed(ctx):
    assert record(ctx, estimates=[UNSUPPORTED]).status == "ok"
    stub_deliverables(ctx)
    (ctx.workspace / MANUSCRIPT[0]).write_text(COMPLETE_MANUSCRIPT)
    result = call(ctx, "pe_export_package")
    assert result.status == "ok", result.summary
    assert {k: v for k, v in result.data.items() if k != "disclosure_findings"} == {
        "analysis_status": "not_completed",
        "protocol": "missing",
        "reason": "protocol_missing",
        "protocol_nudged": True,
    }
    assert "not_completed" in result.summary
    assert json.loads((ctx.workspace / RECEIPT).read_text())["analysis_status"] == "not_completed"


@pytest.mark.parametrize("suffix", ["png", "pdf"])
def test_export_refuses_unsafe_figures(ctx, suffix):
    assert record(ctx).status == "ok"
    stub_deliverables(ctx, attachment=suffix == "pdf")
    (ctx.workspace / MANUSCRIPT[0]).write_text(COMPLETE_MANUSCRIPT)
    if suffix == "png":
        path = ctx.workspace / "figures/summary.png"
        path.parent.mkdir()
        path.write_bytes(b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAACXJvV3NzeW50aGV0aWNkLJzxAAAADElEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC"))  # Private roWs chunk.
    assert dispatch("pe_export_package", {}, ctx)["error_code"] == "export_package_failed"
    assert not (ctx.workspace / RECEIPT).exists()


@pytest.mark.parametrize("content", ["PNG", "JPEG"])
def test_export_refuses_declared_jpg(ctx, content):
    from PIL import Image

    relative = "figures/summary.jpg"
    assert record(ctx, figures=[relative]).status == "ok"
    stub_deliverables(ctx)
    (ctx.workspace / MANUSCRIPT[0]).write_text(COMPLETE_MANUSCRIPT)
    path = ctx.workspace / relative
    path.parent.mkdir()
    image = Image.new("RGB", (1, 1))
    exif = image.getexif()
    exif[270] = "n=3"
    image.save(path, format=content, exif=exif)
    assert dispatch("pe_export_package", {}, ctx)["error_code"] == "export_package_failed"
    assert not (ctx.workspace / RECEIPT).exists()
    assert not (ctx.workspace / "deliverables/result_tables.json").exists()


@pytest.mark.parametrize("estimates, completed", [([UNSUPPORTED], False), ([ESTIMATE], True)], ids=["unsupported", "supported"])
def test_manuscript_without_supported_estimates_says_so(ctx, estimates, completed):
    if shutil.which("xelatex") is None and shutil.which("pdflatex") is None and shutil.which("tectonic") is None:
        pytest.skip("no local PDF renderer")
    assert record(ctx, estimates=estimates).status == "ok"
    assert call(ctx, "pe_results_write_manuscript", sections=SECTIONS).status == "ok"
    markdown = (ctx.workspace / "manuscript/manuscript.md").read_text()
    assert ("Analysis not completed" in markdown) is not completed
