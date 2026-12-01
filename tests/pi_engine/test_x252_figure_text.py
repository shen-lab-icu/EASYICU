"""Synthetic regressions for figure metadata and isolated PDF stream text."""

import pymupdf
import pytest

from tests.pi_engine.test_x165_pubscan_fx import _imshow, _scan


@pytest.mark.parametrize(("tail", "reason"), [("3", "small_cell"), ("0", None), ("\0", "unsafe_artifact")])
def test_pdf_appearance_spans(tmp_path, tail, reason):
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((40, 40), "Aggregate n=20")
        page.insert_font(fontname="cour")
        resources = doc.xref_get_key(page.xref, "Resources")[1]
        appearance = doc.get_new_xref()
        doc.update_object(appearance, f"<</Type/XObject/Subtype/Form/BBox[0 0 8 8]/Resources {resources}>>")
        prefix = "n=3" if tail == "0" else "n="
        ops = f"BT /helv 9 Tf 1000 1000 Td <{prefix.encode().hex()}> Tj /cour 9 Tf <{tail.encode().hex()}> Tj ET"
        doc.update_stream(appearance, ops.encode())
        annot = page.add_rect_annot(pymupdf.Rect(0, 0, 8, 8))
        doc.xref_set_key(annot.xref, "AP", f"<</N {appearance} 0 R>>")
        assert _scan(tmp_path, "figures", "plot.pdf", doc.tobytes(garbage=1)) == reason


@pytest.mark.parametrize("kind", ["bar", "hatch"])
@pytest.mark.parametrize("fmt", ["png", "pdf", "svg"])
def test_matplotlib_publishes(tmp_path, kind, fmt):
    assert _scan(tmp_path, "figures", f"plot.{fmt}", _imshow(kind, fmt)) is None
