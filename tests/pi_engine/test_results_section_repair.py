from dataclasses import replace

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
