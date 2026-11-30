from contextlib import nullcontext
from shutil import which
from subprocess import check_output
import pytest
from test_c197_sandbox_literature import stub_pdf
from test_m1c_results import ESTIMATE, MANUSCRIPT, SECTIONS, call, ctx, record
from easyicu.pi_engine import tools_results

__all__ = ["ctx", "stub_pdf"]
_TEX = ("tectonic", "latexmk", "xelatex", "pdflatex")


def test_x41_tex_watermark(ctx, monkeypatch, stub_pdf):
    monkeypatch.setattr(
        tools_results, "TemporaryDirectory", lambda **_: nullcontext(ctx.workspace)
    )
    assert record(ctx).status == "ok"
    assert call(ctx, "pe_results_write_manuscript", sections=SECTIONS).status == "ok"
    tex = (ctx.workspace / "manuscript.tex").read_text(encoding="utf-8")
    assert "DRAFT -- NOT FOR SUBMISSION" in tex and r"\fcolorbox{red}" in tex
    assert r"\fcolorbox{red}" not in tools_results.scaffold_to_latex(markdown="")


def test_x41_pdf_watermark(ctx):
    if not (any(map(which, _TEX)) and (pdftotext := which("pdftotext"))):
        pytest.skip("local TeX engine and pdftotext required")
    assert record(ctx, estimates=[ESTIMATE]).status == "ok"
    assert call(ctx, "pe_results_write_manuscript", sections=SECTIONS).status == "ok"
    text = check_output([pdftotext, ctx.workspace / MANUSCRIPT[1], "-"], text=True)
    assert "DRAFT" in text and "NOT FOR SUBMISSION" in text
