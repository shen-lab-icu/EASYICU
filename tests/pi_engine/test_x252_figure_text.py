"""Synthetic regressions for figure metadata and isolated PDF stream text."""

from io import BytesIO

import pymupdf
import pytest
from PIL import Image

from tests.pi_engine.test_x165_pubscan_fx import _imshow, _scan


@pytest.mark.parametrize(
    ("prefix", "tail", "spacing", "reason"),
    [
        ("n=", "3", 0, "small_cell"),
        ("n=3", "0", 0, None),
        ("n=", "\0", 0, "unsafe_artifact"),
        ("cou", "nt=3", 3, "small_cell"),
        ("n=", "30", 3, "unsafe_artifact"),
        ("", "30", 0, "unsafe_artifact"),
    ],
)
def test_pdf_appearance_spans(tmp_path, prefix, tail, spacing, reason):
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((40, 40), "Aggregate n=20")
        page.insert_font(fontname="cour")
        resources = doc.xref_get_key(page.xref, "Resources")[1]
        appearance = doc.get_new_xref()
        doc.update_object(
            appearance,
            f"<</Type/XObject/Subtype/Form/BBox[0 0 8 8]/Resources {resources}>>",
        )
        ops = (
            f"BT /helv 9 Tf 1000 1000 Td <{prefix.encode().hex()}> Tj "
            f"/cour 9 Tf {spacing} Tc <{tail.encode().hex()}> Tj ET"
        )
        doc.update_stream(appearance, ops.encode())
        annot = page.add_rect_annot(pymupdf.Rect(0, 0, 8, 8))
        doc.xref_set_key(annot.xref, "AP", f"<</N {appearance} 0 R>>")
        assert _scan(tmp_path, "figures", "plot.pdf", doc.tobytes(garbage=1)) == reason


@pytest.mark.parametrize("kind", ["bar", "hatch"])
@pytest.mark.parametrize("fmt", ["png", "pdf", "svg"])
def test_matplotlib_publishes(tmp_path, kind, fmt):
    assert _scan(tmp_path, "figures", f"plot.{fmt}", _imshow(kind, fmt)) is None


@pytest.mark.parametrize(
    ("tag", "value", "reason"),
    [
        (37510, b"UNICODE\0" + ("雪" * 64).encode("utf-16-be"), None),
        (37510, b"UNICODE\0" + ("雪" * 65).encode("utf-16-be"), "unsafe_artifact"),
        (37510, b"UNICODE\0" + "集計結果".encode("utf-16"), None),
        (37510, b"UNICODE\0" + "群,色\n甲,赤".encode("utf-16"), "unsafe_artifact"),
        (37510, b"ASCII\0\0\0Aggregate n=30\0", None),
        (37510, b"UNICODE\0\xff\xfe\xff", "unsafe_artifact"),
        (37510, b"UNKNOWN\0text", "unsafe_artifact"),
        (40092, "集計結果\0".encode("utf-16-le"), None),
        (40092, "群\t色\n甲\t赤".encode("utf-16-le"), "unsafe_artifact"),
        (270, "Aggregate n=30", None),
    ],
)
def test_exif_decoded_fields(tmp_path, tag, value, reason):
    with BytesIO() as buffer, Image.new("RGB", (1, 1)) as image:
        exif = image.getexif()
        exif[tag] = value
        image.save(buffer, "PNG", exif=exif)
        assert _scan(tmp_path, "figures", "plot.png", buffer.getvalue()) == reason
