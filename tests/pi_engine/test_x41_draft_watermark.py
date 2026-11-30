from shutil import which
from subprocess import check_output
import pytest
from test_c197_sandbox_literature import stub_pdf
from test_m1c_results import ESTIMATE, MANUSCRIPT, SECTIONS, call, ctx, record
from easyicu.pi_engine import tools_results as tr

__all__ = ["ctx", "stub_pdf"]
_CASES = (("en", "DRAFT -- NOT FOR SUBMISSION"), ("zh", "草稿 --- 请勿直接投稿"))
_TEX = ("tectonic", "latexmk", "xelatex", "pdflatex")


def test_x41_tex_watermark(ctx, monkeypatch, stub_pdf):
    del stub_pdf
    t, s, mp, fn = [], tr.render_pdf_for_run, monkeypatch.setattr, "render_pdf_for_run"
    mp(tr, fn, lambda **k: t.append(k["tex_path"].read_text("utf-8")) or s(**k))
    assert record(ctx, estimates=[ESTIMATE]).status == "ok"
    for lang, mark in _CASES:
        res = call(ctx, "pe_results_write_manuscript", sections=SECTIONS, language=lang)
        assert res.status == "ok" and mark in t[-1] and "\\fcolorbox{red}" in t[-1]
        assert mark not in tr.scaffold_to_latex(markdown="# T\n", language=lang)


def test_x41_pdf_watermark(ctx):
    if not (any(map(which, _TEX)) and (p2t := which("pdftotext"))):
        pytest.skip("local TeX engine and pdftotext required")
    assert record(ctx, estimates=[ESTIMATE]).status == "ok"
    assert call(ctx, "pe_results_write_manuscript", sections=SECTIONS).status == "ok"
    out = check_output([p2t, ctx.workspace / MANUSCRIPT[1], "-"], text=True)
    assert "DRAFT" in out and "NOT FOR SUBMISSION" in out
