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
    # S2805/LB-17: patch_sections removed; tip requires sections (dc13997ba)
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
        draft = draft | {"sections": draft["sections"] | patch}
        result = dispatch(WRITE, draft, replace(ctx))
        assert (result["status"], result["guard"]) == ("ok", "passed")
        assert result["files"] == list(MANUSCRIPT)
        for key, prose in patch.items():
            before = before.replace(SECTIONS[key].encode(), prose.encode())
        assert md.read_bytes() == before and bib.read_bytes() == citations
    assert b"| Major | 40 |" in before and b"| Sparse | <10 |" in before
    assert b"{strobe_2007," in citations and pdf.read_bytes().startswith(b"%PDF-")


def test_section_repair_rejects_bad_requests_and_checkpoint(ctx):
    # S2805/LB-17: patch_sections removed; tip requires sections (dc13997ba)
    _record(ctx)
    draft = {"sections": SECTIONS}
    assert dispatch(WRITE, draft, ctx)["status"] == "ok"
    paths = [ctx.workspace / name for name in (*MANUSCRIPT, CHECKPOINT)]
    before = [path.read_bytes() for path in paths]
    invalid = [{}, {"sections": {"results": "Partial."}}]
    for args in invalid:
        assert dispatch(WRITE, args, ctx)["status"] == "error"
        assert [path.read_bytes() for path in paths] == before
    paths[-1].write_text("{", encoding="utf-8")
    assert dispatch(WRITE, draft, ctx)["status"] == "ok"
    assert (
        json.loads(paths[-1].read_bytes())["sections"]["results"] == SECTIONS["results"]
    )
    independent = SECTIONS | {"title": "Independent synthetic analysis"}
    assert dispatch(WRITE, {"sections": independent}, ctx)["status"] == "ok"


@pytest.fixture
def empty_draft(ctx):
    _record(ctx)
    args = dict(sections=SECTIONS | {"conclusions": ""}, language="zh")
    args.update(authors=["Author A"], citation_keys=["strobe_2007"])
    assert dispatch(WRITE, args, ctx)["status"] == "ok"
    return [ctx.workspace / name for name in (*MANUSCRIPT, CHECKPOINT)]


@pytest.mark.parametrize("field", ["patch_sections", "rendered"])
def test_full_sections_replace_corrupt_checkpoint(ctx, empty_draft, field):
    # S2805/LB-17: patch_sections removed; tip requires sections (dc13997ba)
    *artifacts, checkpoint = empty_draft
    data = json.loads(checkpoint.read_bytes())
    data["patch_sections"] = {"results": "stale"} if field == "patch_sections" else None
    if field == "rendered":
        data["rendered"] = dict.fromkeys(SECTIONS, "")
    corrupted = json.dumps(data).encode()
    checkpoint.write_bytes(corrupted)
    args = {"sections": SECTIONS | {"results": "Revised results."}}
    assert dispatch(WRITE, args, ctx)["status"] == "ok"
    assert checkpoint.read_bytes() != corrupted
    assert (
        json.loads(checkpoint.read_bytes())["sections"]["results"]
        == args["sections"]["results"]
    )


@pytest.mark.parametrize(
    "key, body",
    [
        ("methods", "Estimation steps:\n```python\n# group summary\nx = 1\n```"),
        ("results", "## 结果\n\n中文结果段落。"),
        ("results", "## results\n\nLowercase heading prose."),
        ("conclusions", "Updated takeaway."),
    ],
)
def test_full_sections_accept_valid_empty_cohort_repairs(ctx, empty_draft, key, body):
    # S2805/LB-17: patch_sections removed; tip requires sections (dc13997ba)
    md, _, _, checkpoint = empty_draft
    saved = json.loads(checkpoint.read_bytes())
    args = {key: saved[key] for key in ("authors", "language", "citation_keys")}
    args["sections"] = SECTIONS | {key: body}
    if key == "conclusions":
        args["sections"].pop("conclusion", None)
    result = dispatch(WRITE, args, ctx)
    assert (result["status"], result["guard"]) == ("ok", "passed")
    assert result["data"]["analysis_status"] == "not_completed"
    assert (body.partition("\n\n")[2] or body) in md.read_text()
    if key == "conclusions":
        duplicate = args | {"sections": args["sections"] | {"conclusion": body}}
        rejected = dispatch(WRITE, duplicate, ctx)
        assert rejected["error_code"] == "pe_invalid_arguments"
    (ctx.workspace / "results/result_tables.json").unlink()
    before = md.read_bytes(), checkpoint.read_bytes()
    assert dispatch(WRITE, args, ctx)["error_code"] == "invalid_results_document"
    assert (md.read_bytes(), checkpoint.read_bytes()) == before


def test_blank_rendered_sections_do_not_write_checkpoint(ctx):
    _record(ctx)
    sections = dict(SECTIONS, introduction=" ")

    result = dispatch(WRITE, {"sections": sections}, ctx)

    assert result["status"] == "ok"
    assert result["files"] == list(MANUSCRIPT)
    assert not (ctx.workspace / CHECKPOINT).exists()
