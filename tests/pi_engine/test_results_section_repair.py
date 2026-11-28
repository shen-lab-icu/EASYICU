import json
from dataclasses import replace

import pytest

from easyicu.pi_engine.registry import dispatch
from tests.pi_engine.test_m1c_results import ESTIMATE, MANUSCRIPT, SECTIONS
from tests.pi_engine.test_m1c_results import ctx as ctx

CHECKPOINT = "manuscript/sections.json"
WRITE = "pe_results_write_manuscript"


def _record(ctx, **args):
    args.update(question="Synthetic question", database="synthetic")
    result = dispatch("pe_results_record", args, ctx)
    assert (result["status"], result["guard"]) == ("ok", "passed")


def test_section_repairs_resume_and_preserve_other_sections(ctx):
    rows = [["Major", 40], ["Sparse", "<10"]]
    table = dict(id="groups", title="Groups", columns=["Group", "Count"], rows=rows)
    _record(ctx, estimates=[ESTIMATE], tables=[table])
    draft = {"sections": SECTIONS, "citation_keys": ["strobe_2007"]}
    assert dispatch(WRITE, draft, ctx)["status"] == "ok"
    md, pdf, bib = (ctx.workspace / name for name in MANUSCRIPT)
    before, citations = md.read_bytes(), bib.read_bytes()
    first = {"results": "### Within-cohort summary\n\nSee the aggregate table."}
    second = {"abstract": "Revised summary.", "discussion": "Cohort-level findings."}
    for patch in (first, second):
        result = dispatch(WRITE, {"patch_sections": patch}, replace(ctx))
        assert (result["status"], result["guard"]) == ("ok", "passed")
        assert result["files"] == list(MANUSCRIPT)
        for key, prose in patch.items():
            before = before.replace(SECTIONS[key].encode(), prose.encode())
        assert md.read_bytes() == before and bib.read_bytes() == citations
    assert b"| Major | 40 |" in before and b"| Sparse | <10 |" in before
    assert b"{strobe_2007," in citations and pdf.read_bytes().startswith(b"%PDF-")


def test_section_repair_rejects_bad_requests_and_checkpoint(ctx):
    _record(ctx)
    patch = {"patch_sections": {"results": "Safe group-level prose."}}
    draft = {"sections": SECTIONS}
    assert dispatch(WRITE, patch, ctx)["error_code"] == "invalid_section_checkpoint"
    assert dispatch(WRITE, draft, ctx)["status"] == "ok"
    paths = [ctx.workspace / name for name in (*MANUSCRIPT, CHECKPOINT)]
    before = [path.read_bytes() for path in paths]
    invalid = [{}, {"sections": {"results": "Partial."}}, draft | patch]
    bad = [None, [], {}, {"unknown": "Prose."}, {"results": None}]
    bodies = ["  ", "é" * 32_001, "## Results\nText.\n## Results\nRepeated."]
    bodies.append("## Methods\nWrong section.")
    bad.extend({"results": body} for body in bodies)
    for args in invalid + [{"patch_sections": value} for value in bad]:
        assert dispatch(WRITE, args, ctx)["status"] == "error"
        assert [path.read_bytes() for path in paths] == before
    paths[-1].write_text("{", encoding="utf-8")
    assert dispatch(WRITE, patch, ctx)["error_code"] == "invalid_section_checkpoint"
    assert [path.read_bytes() for path in paths] == [*before[:-1], b"{"]
    independent = SECTIONS | {"title": "Independent synthetic analysis"}
    assert dispatch(WRITE, {"sections": independent}, ctx)["status"] == "ok"


@pytest.fixture
def empty_draft(ctx):
    _record(ctx)
    args = dict(sections=SECTIONS | {"conclusions": ""}, language="zh")
    args.update(authors=["Author A"], citation_keys=["strobe_2007"])
    assert dispatch(WRITE, args, ctx)["status"] == "ok"
    return [ctx.workspace / name for name in (*MANUSCRIPT, CHECKPOINT)]


@pytest.mark.parametrize(
    "key, body",
    [
        ("title", "#"),
        ("title", "## Methods\nInjected body prose."),
        ("results", "## Results\nProse.\n##\r\nInjected"),
        ("results", "## Results\nProse.\nMethods\n-------\nHijack"),
        ("results", "## Results\nProse.\nTitle\n=====\nHijack"),
        ("results", "Prose first.\n## Results\nWrong order."),
    ],
)
def test_patch_rejects_structural_bypasses(ctx, empty_draft, key, body):
    before = [p.read_bytes() for p in empty_draft]
    result = dispatch(WRITE, {"patch_sections": {key: body}}, ctx)
    assert result["error_code"] == "invalid_manuscript_patch"
    assert [p.read_bytes() for p in empty_draft] == before


def test_patch_rejects_explicit_metadata(ctx, empty_draft):
    before = [p.read_bytes() for p in empty_draft]
    args = dict(authors=["Author B"], language="zh")
    args["citation_keys"] = ["strobe_2007", "record_2015"]
    args["patch_sections"] = {"discussion": "Revised cohort discussion."}
    assert dispatch(WRITE, args, ctx)["error_code"] == "invalid_manuscript_patch"
    assert [p.read_bytes() for p in empty_draft] == before


@pytest.mark.parametrize("field", ["patch_sections", "rendered"])
def test_patch_rejects_corrupt_checkpoint_shape(ctx, empty_draft, field):
    *artifacts, checkpoint = empty_draft
    before = [p.read_bytes() for p in artifacts]
    data = json.loads(checkpoint.read_bytes())
    data["patch_sections"] = {"results": "stale"} if field == "patch_sections" else None
    if field == "rendered":
        data["rendered"] = dict.fromkeys(SECTIONS, "")
    corrupted = json.dumps(data).encode()
    checkpoint.write_bytes(corrupted)
    args = {"patch_sections": {"results": "Only results."}}
    assert dispatch(WRITE, args, ctx)["error_code"] == "invalid_section_checkpoint"
    assert [p.read_bytes() for p in empty_draft] == [*before, corrupted]


@pytest.mark.parametrize(
    "key, body",
    [
        ("methods", "Estimation steps:\n```python\n# group summary\nx = 1\n```"),
        ("results", "## 结果\n\n中文结果段落。"),
        ("results", "## results\n\nLowercase heading prose."),
        ("conclusions", "Updated takeaway."),
    ],
)
def test_patch_accepts_valid_empty_cohort_repairs(ctx, empty_draft, key, body):
    md, _, _, checkpoint = empty_draft
    args = {"patch_sections": {key: body}}
    result = dispatch(WRITE, args, ctx)
    assert (result["status"], result["guard"]) == ("ok", "passed")
    assert result["data"]["analysis_status"] == "not_completed"
    assert (body.partition("\n\n")[2] or body) in md.read_text()
    if key == "conclusions":
        duplicate = {"patch_sections": {key: body, "conclusion": body}}
        rejected = dispatch(WRITE, duplicate, ctx)
        assert rejected["error_code"] == "invalid_manuscript_patch"
    (ctx.workspace / "results/result_tables.json").unlink()
    before = md.read_bytes(), checkpoint.read_bytes()
    assert dispatch(WRITE, args, ctx)["error_code"] == "invalid_results_document"
    assert (md.read_bytes(), checkpoint.read_bytes()) == before
