from __future__ import annotations

import struct
import zlib
from pathlib import Path

import matplotlib
import pymupdf
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from easyicu.pi_engine import guard
from easyicu.pi_engine.contracts import EngineConfig, ToolContext

_IDS, _SC, _TS = {"identifier_key"}, {"small_cell"}, {"timestamp_blocked"}


def _ctx(tmp: Path, r: int = 10) -> ToolContext:
    return ToolContext("s", "r", tmp, {}, EngineConfig(round_to=r), tmp / "g.jsonl")


def _g(ctx: ToolContext, data: dict, **kw) -> tuple[dict, str]:
    return guard.guard_output(
        {"status": "ok", "summary": "Ok.", "data": data, **kw}, ctx
    )


def _png(p: Path, *cks: tuple[bytes, bytes]) -> Path:
    def ck(k: bytes, d: bytes) -> bytes:
        c = zlib.crc32(k + d) & 0xFFFFFFFF
        return struct.pack(">I", len(d)) + k + d + struct.pack(">I", c)

    ih = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    b = ck(b"IHDR", ih) + ck(b"IDAT", zlib.compress(b"\x00\xff\xff\xff"))
    p.write_bytes(
        b"\x89PNG\r\n\x1a\n" + b + b"".join(ck(k, d) for k, d in cks) + ck(b"IEND", b"")
    )
    return p


def test_meta_date_and_dmy_dates(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    bad = [
        {"description": "Cohort 14/05/2142", "n": 50},
        {"citation": "Study 14-05-2142", "n": 50},
        {"definition": "v1 2142/05/14", "n": 50},
        {"model_version": "2024-05-14 / 14/05/2142", "n": 50},
        {"note": "14-05-2142", "n": 50},
        {"14-05-2142": 1.5, "n": 50},
        {"columns": ["group", "14-05-2142", "n"], "rows": [["A", 1.5, 50]]},
    ]
    assert all(
        _g(ctx, p)[1] == "blocked"
        and _g(ctx, p)[0]["error_code"] == "timestamp_blocked"
        for p in bad
    )
    assert "timestamp_blocked" in guard.scan_text_lines(["Admitted 14-05-2142"])
    assert (
        _g(
            ctx,
            {"description": "Released 2024-05-14", "date_range": "2008-2019", "n": 50},
        )[1]
        == "passed"
    )


def test_figure_png_exif_and_svg_hardening(tmp_path: Path) -> None:
    sf, ns = guard.scan_figure_file, "xmlns='http://www.w3.org/2000/svg'"
    e1 = _png(tmp_path / "e1.png", (b"eXIf", b"II*\x00stay_id=999001 n=3 2142:05:14"))
    e2 = _png(tmp_path / "e2.png", (b"eXIf", "stay_id=999001 n=3".encode("utf-16-le")))
    assert _IDS | _SC | _TS <= set(sf(e1)) and _IDS | _SC <= set(sf(e2))
    assert sf(_png(tmp_path / "eo.png", (b"eXIf", b"II*\x00Aggregate n=120\x00"))) == []
    svgs = [
        (
            "<foreignObject><div><span>n</span><span>=3</span></div></foreignObject>",
            _SC,
        ),
        ("<g class='stay_id_999001 badge' aria-description='sub n=3'/>", _IDS | _SC),
        ("<g class='stay_id badge'/>", _IDS),
        ("<g data-at-risk='3' data-group-size='3' data-cohort-size='4'/>", _SC),
    ]
    for i, (f, w) in enumerate(svgs):
        (p := tmp_path / f"s{i}.svg").write_text(f"<svg {ns}>{f}</svg>")
        assert w <= set(sf(p))
    (cp := tmp_path / "ok.svg").write_text(
        f"<svg {ns}><g class='p' aria-description='n=120'/><foreignObject><p>n=120</p></foreignObject></svg>"
    )
    assert sf(cp) == []


def test_figure_pdf_dates_annots_and_xmp(tmp_path: Path) -> None:
    sf, base = guard.scan_figure_file, tmp_path / "base.pdf"
    fig, ax = plt.subplots()
    ax.bar(["A", "B"], [40, 60])
    ax.set_title("Aggregate (n=120)")
    fig.savefig(base)
    plt.close(fig)
    assert sf(base) == []
    with pymupdf.open(base) as d:
        d.set_metadata({"creationDate": "stay_id=999001 n=3", "modDate": "2142-05-14"})
        d.save(p_dt := tmp_path / "dt.pdf")
    with pymupdf.open(base) as d:
        an = d[0].add_text_annot((40, 40), "stay_id=999001 n=3")
        an.set_info(title="author_2142-05-14")
        an.update()
        d.save(p_an := tmp_path / "an.pdf")
    xh = "<x:xmpmeta xmlns:x='adobe:ns:meta/'><rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'>"
    xb = f"{xh}<rdf:Description xmlns:dc='http://purl.org/dc/elements/1.1/'><dc:description>stay_id=999001 n=3</dc:description></rdf:Description></rdf:RDF></x:xmpmeta>"
    xo = f"{xh}<rdf:Description xmlns:xmp='http://ns.adobe.com/xap/1.0/'><xmp:CreateDate>2026-11-26T08:15:00Z</xmp:CreateDate></rdf:Description></rdf:RDF></x:xmpmeta>"
    with pymupdf.open(base) as d:
        d.set_xml_metadata(xb)
        d.save(p_xm := tmp_path / "xm.pdf")
    with pymupdf.open(base) as d:
        d.set_xml_metadata(xo)
        d[0].add_text_annot((40, 40), "Aggregate n=120").update()
        d.save(p_ok := tmp_path / "ok.pdf")
    assert _IDS | _SC | _TS <= set(sf(p_dt)) and _IDS | _SC | _TS <= set(sf(p_an))
    assert _IDS | _SC <= set(sf(p_xm)) and sf(p_ok) == []


@pytest.mark.parametrize("r", [10, 1])
def test_sibling_summary_complementary_suppression(tmp_path: Path, r: int) -> None:
    c, gs = (
        _ctx(tmp_path, r),
        [{"label": "A", "n": 5, "rate": 0.05}, {"label": "B", "n": 95, "rate": 0.95}],
    )
    assert _g(c, {"summary": {"n": 100}, "groups": gs})[0]["data"]["groups"][1] == {
        "label": "B",
        "n": "suppressed",
    }
    tb = {"columns": ["group", "n", "rate"], "rows": [["A", 5, 0.05], ["B", 95, 0.95]]}
    assert _g(c, {"overall": {"total_n": 100}, "table": tb})[0]["data"]["table"][
        "rows"
    ][1] == ["B", "suppressed", None]
    es = [
        {"id": f"m1_{k}", "model_id": "m1", "n": v, "rate": v / 100}
        for k, v in (("a", 5), ("b", 95))
    ]
    be = _g(c, {"cohort_summary": {"n": 100}, "estimates": es, "tables": []})[0][
        "data"
    ]["estimates"][1]
    assert be["n"] == "suppressed" and "rate" not in be and not be["supported"]
    mp = {
        "groups": [{"label": "A", "n": 9}, {"label": "B", "n": 20, "mean": 0.4}],
        "model": {"n": 30, "events": 3},
    }
    assert _g(c, mp)[0]["data"]["groups"][1] == {"label": "B", "n": 20, "mean": 0.4}


@pytest.mark.parametrize("r", [10, 1])
def test_dict_strata_non_denominator_and_stays_children(tmp_path: Path, r: int) -> None:
    c = _ctx(tmp_path, r)
    ag = {"A": {"events": 5, "rate": 0.05}, "B": {"events": 95, "rate": 0.95}}
    assert _g(c, {"events": 100, "aggregates": ag})[0]["data"]["aggregates"]["B"] == {
        "events": "suppressed"
    }
    for k in (
        "stays",
        "patients",
        "cohort_size",
        "group_size",
        "total_n",
        "total_count",
    ):
        gs = [{"label": "A", k: 5, "rate": 0.05}, {"label": "B", k: 95, "rate": 0.95}]
        o, st = _g(c, {k: 100, "groups": gs})
        assert st == "redacted" and o["data"]["groups"][1] == {
            "label": "B",
            k: "suppressed",
        }


def test_safe_file_part_dates_and_interval_epoch_error_code(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    assert not guard.safe_file_part("tbl_2142-05-14") and not guard.safe_file_part(
        "fig_14-05-2142.png"
    )
    assert guard.safe_file_part("cohort_2008-2019.png")
    tb = [
        {
            "id": "tbl_2142-05-14",
            "title": "T",
            "columns": ["group", "n"],
            "rows": [["A", 50]],
        }
    ]
    assert _g(ctx, {"estimates": [], "tables": tb})[1] == "blocked"
    assert _g(ctx, {"n": 50}, files=["results/fig_2142-05-14.png"])[1] == "blocked"
    for pay in (
        {"ci": [1700000000.0, 1700000005.0], "n": 50},
        {"bounds": [1700000000, 1700000005], "n": 50},
    ):
        o, s = _g(ctx, pay)
        assert s == "blocked" and o["error_code"] == "timestamp_blocked"
    assert _g(ctx, {"ci": [0.1, 0.9], "n": 50})[1] == "passed"
