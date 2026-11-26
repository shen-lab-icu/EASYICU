import struct
import zlib

import pymupdf
import pytest

from easyicu.pi_engine import guard
from easyicu.pi_engine.contracts import EngineConfig, ToolContext

_I, _S, _T = {"identifier_key"}, {"small_cell"}, {"timestamp_blocked"}
_B, _P, _TS, _D = "blocked", "passed", "timestamp_blocked", "14-05-2142"
_XH = "<x:xmpmeta xmlns:x='adobe:ns:meta/'><rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'>"
_XB = f"{_XH}<rdf:Description xmlns:dc='http://purl.org/dc/elements/1.1/'><dc:description>stay_id=999001 n=3</dc:description></rdf:Description></rdf:RDF></x:xmpmeta>"
_XO = f"{_XH}<rdf:Description xmlns:xmp='http://ns.adobe.com/xap/1.0/'><xmp:CreateDate>2026-11-26T08:15:00Z</xmp:CreateDate></rdf:Description></rdf:RDF></x:xmpmeta>"
_MD = {"creationDate": "stay_id=999001 n=3", "modDate": "2142-05-14"}
_TB = [dict(id="tbl_2142-05-14", title="T", columns=["group", "n"], rows=[["A", 50]])]
_OK = {"description": "Released 2024-05-14", "date_range": "2008-2019", "n": 50}
_S0 = "<foreignObject><div><span>n</span><span>=3</span></div></foreignObject>"
_S1 = "<g class='stay_id_999001 badge' aria-description='sub n=3'/>"
_S4 = (
    "<g class='p' aria-description='n=120'/><foreignObject><p>n=120</p></foreignObject>"
)


def _g(tmp, data, r=10, **kw):
    c = ToolContext("s", "r", tmp, {}, EngineConfig(round_to=r), tmp / "g.jsonl")
    return guard.guard_output({"status": "ok", "summary": "Ok.", "data": data, **kw}, c)


def _ck(k, d):
    c = zlib.crc32(k + d) & 0xFFFFFFFF
    return struct.pack(">I", len(d)) + k + d + struct.pack(">I", c)


@pytest.mark.parametrize(
    "pay,st,ec",
    [
        ({"description": "Cohort 14/05/2142", "n": 50}, _B, _TS),
        ({"citation": f"Study {_D}", "n": 50}, _B, _TS),
        ({"definition": "v1 2142/05/14", "n": 50}, _B, _TS),
        ({"model_version": "2024-05-14 / 14/05/2142", "n": 50}, _B, _TS),
        ({"note": _D, "n": 50}, _B, _TS),
        ({_D: 1.5, "n": 50}, _B, _TS),
        ({"columns": ["group", _D, "n"], "rows": [["A", 1.5, 50]]}, _B, _TS),
        (_OK, _P, ""),
        ({"estimates": [], "tables": _TB}, _B, ""),
        ({"n": 50}, _B, "files"),
        ({"ci": [1700000000.0, 1700000005.0], "n": 50}, _B, _TS),
        ({"bounds": [1700000000, 1700000005], "n": 50}, _B, _TS),
        ({"ci": [0.1, 0.9], "n": 50}, _P, ""),
    ],
)
def test_dates_and_intervals(tmp_path, pay, st, ec):
    kw = {"files": ["results/fig_2142-05-14.png"]} if ec == "files" else {}
    o, s = _g(tmp_path, pay, **kw)
    assert s == st and (ec in ("", "files") or o["error_code"] == ec)


def test_safe_file_part_and_text_date():
    assert not guard.safe_file_part("tbl_2142-05-14")
    assert not guard.safe_file_part(f"fig_{_D}.png")
    assert guard.safe_file_part("cohort_2008-2019.png")
    assert _TS in guard.scan_text_lines([f"Admitted {_D}"])


@pytest.mark.parametrize(
    "kind,spec,want",
    [
        ("png", b"II*\x00stay_id=999001 n=3 2142:05:14", _I | _S | _T),
        ("png", "stay_id=999001 n=3".encode("utf-16-le"), _I | _S),
        ("png", b"II*\x00Aggregate n=120\x00", set()),
        ("svg", _S0, _S),
        ("svg", _S1, _I | _S),
        ("svg", "<g class='stay_id badge'/>", _I),
        ("svg", "<g data-at-risk='3' data-group-size='3' data-cohort-size='4'/>", _S),
        ("svg", _S4, set()),
        ("pdf", (None, None, None), set()),
        ("pdf", (_MD, None, None), _I | _S | _T),
        (
            "pdf",
            (None, ("stay_id=999001 n=3", "author_2142-05-14"), None),
            _I | _S | _T,
        ),
        ("pdf", (None, None, _XB), _I | _S),
        ("pdf", (None, ("Aggregate n=120", ""), _XO), set()),
    ],
)
def test_figure_hardening(tmp_path, kind, spec, want):
    p = tmp_path / f"f.{kind}"
    if kind == "png":
        h = _ck(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        d = _ck(b"IDAT", zlib.compress(b"\x00\xff\xff\xff"))
        raw = b"\x89PNG\r\n\x1a\n" + h + d + _ck(b"eXIf", spec) + _ck(b"IEND", b"")
        p.write_bytes(raw)
    elif kind == "svg":
        p.write_text(f"<svg xmlns='http://www.w3.org/2000/svg'>{spec}</svg>")
    else:
        md, an, xm = spec
        with pymupdf.open() as d:
            d.new_page().insert_text((40, 40), "Aggregate (n=120)")
            if md:
                d.set_metadata(md)
            if an:
                a = d[0].add_text_annot((40, 40), an[0])
                if an[1]:
                    a.set_info(title=an[1])
                a.update()
            if xm:
                d.set_xml_metadata(xm)
            d.save(p)
    r = guard.scan_figure_file(p)
    assert (r == []) if not want else (want <= set(r))


@pytest.mark.parametrize("r", [10, 1])
def test_complementary_suppression_and_strata(tmp_path, r):
    gs = [{"label": "A", "n": 5, "rate": 0.05}, {"label": "B", "n": 95, "rate": 0.95}]
    eb, er = {"label": "B", "n": "suppressed"}, ["B", "suppressed", None]
    o1 = _g(tmp_path, {"summary": {"n": 100}, "groups": gs}, r)[0]["data"]
    assert o1["groups"][1] == eb
    tb = {"columns": ["group", "n", "rate"], "rows": [["A", 5, 0.05], ["B", 95, 0.95]]}
    o2 = _g(tmp_path, {"overall": {"total_n": 100}, "table": tb}, r)[0]["data"]
    assert o2["table"]["rows"][1] == er
    e0 = dict(id="m1_a", model_id="m1", n=5, rate=0.05)
    e1 = dict(id="m1_b", model_id="m1", n=95, rate=0.95)
    p3 = {"cohort_summary": {"n": 100}, "estimates": [e0, e1], "tables": []}
    be = _g(tmp_path, p3, r)[0]["data"]["estimates"][1]
    assert be["n"] == "suppressed" and "rate" not in be and not be["supported"]
    g2 = [{"label": "A", "n": 9}, {"label": "B", "n": 20, "mean": 0.4}]
    o4 = _g(tmp_path, {"groups": g2, "model": {"n": 30, "events": 3}}, r)[0]["data"]
    assert o4["groups"][1] == g2[1]
    ag = {"A": {"events": 5, "rate": 0.05}, "B": {"events": 95, "rate": 0.95}}
    o5 = _g(tmp_path, {"events": 100, "aggregates": ag}, r)[0]["data"]
    assert o5["aggregates"]["B"] == {"events": "suppressed"}
    for k in "stays patients cohort_size group_size total_n total_count".split():
        gk = [{"label": "A", k: 5, "rate": 0.05}, {"label": "B", k: 95, "rate": 0.95}]
        o, st = _g(tmp_path, {k: 100, "groups": gk}, r)
        ek = {"label": "B", k: "suppressed"}
        assert st == "redacted" and o["data"]["groups"][1] == ek
