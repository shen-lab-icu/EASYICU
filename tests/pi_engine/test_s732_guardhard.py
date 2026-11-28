from collections import OrderedDict
import struct
import zlib

from PIL import Image
import pymupdf
import pytest

from easyicu.pi_engine import guard
from easyicu.pi_engine.contracts import EngineConfig, ToolContext

_I, _S, _T = {"identifier_key"}, {"small_cell"}, {"timestamp_blocked"}
_B, _P, _TS, _D = "blocked", "passed", "timestamp_blocked", "14-05-2142"
_XH = "<x:xmpmeta xmlns:x='adobe:ns:meta/'><rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'>"
_XT = "</rdf:RDF></x:xmpmeta>"
_XB = f"{_XH}<rdf:Description xmlns:dc='http://purl.org/dc/elements/1.1/'><dc:description>stay_id=999001 n=3</dc:description></rdf:Description>{_XT}"
_XO = f"{_XH}<rdf:Description xmlns:xmp='http://ns.adobe.com/xap/1.0/'><xmp:CreateDate>2026-11-26T08:15:00Z</xmp:CreateDate></rdf:Description>{_XT}"
_XA = f"{_XH}<rdf:Description xmlns:c='http://ex/' c:n='3' c:stay_id='12345' c:event_time='12'/>{_XT}"
_XC = f"{_XH}<rdf:Description xmlns:c='http://ex/' c:at-risk='3' c:stayId='12345' c:eventTime='12'/>{_XT}"
_XS = f"{_XH}<rdf:Description xmlns:dc='http://purl.org/dc/elements/1.1/' xmlns:xmp='http://ns.adobe.com/xap/1.0/'><dc:description>n<xmp:CreateDate>2026-11-26T08:15:00Z</xmp:CreateDate>=3</dc:description></rdf:Description>{_XT}"
_XOK = f"{_XH}<rdf:Description xmlns:xmp='http://ns.adobe.com/xap/1.0/' xmlns:pdf='http://ns.adobe.com/pdf/1.3/' xmlns:dc='http://purl.org/dc/elements/1.1/' xmp:CreateDate='2026-11-26T08:15:00Z' xmp:CreatorTool='Matplotlib' pdf:Producer='PyMuPDF' dc:format='application/pdf'/>{_XT}"
_XL = f"{_XH}<rdf:Description xmlns:c='urn:test'><c:{{0}}>{{1}}</c:{{0}}></rdf:Description>{_XT}"
_MD = {"creationDate": "stay_id=999001 n=3", "modDate": "2142-05-14"}
_TB = [dict(id="tbl_2142-05-14", title="T", columns=["group", "n"], rows=[["A", 50]])]
_OK = {"description": "Released 2024-05-14", "date_range": "2008-2019", "n": 50}
_S0 = "<foreignObject><div><span>n</span><span>=3</span></div></foreignObject>"
_S1 = "<g class='stay_id_999001 badge' aria-description='sub n=3'/>"
_S4 = (
    "<g class='p' aria-description='n=120'/><foreignObject><p>n=120</p></foreignObject>"
)
_DCN = "xmlns:dc='http://purl.org/dc/elements/1.1/'"
_SM1 = "<metadata><x><y>n</y><y>=3</y></x></metadata>"
_SM2 = f"<metadata><dc:date {_DCN}>2026-11-26T08:15:00Z</dc:date><x><y>n</y><y>=3</y></x></metadata>"
_SMOK = f"<metadata><dc:date {_DCN}>2026-11-26T08:15:00Z</dc:date><dc:title {_DCN}>Aggregate n=120</dc:title></metadata>"
_RDF = _XH.split(">", 1)[1]
_RDF_LEAF = f"<metadata>{_RDF}<rdf:Description xmlns:c='urn:test'><c:n>3</c:n></rdf:Description></rdf:RDF></metadata>"
_FAKE_META = f"<g><c:metadata xmlns:c='urn:evil'><dc:date {_DCN}>2142-05-14T08:15:00Z</dc:date></c:metadata></g>"
_RDF_DATE = f"<metadata>{_RDF}<rdf:Description {_DCN} dc:date='2026-11-26T08:15:00Z'/></rdf:RDF></metadata>"
_RDF_TYPE = f"<metadata>{_RDF}<rdf:Description rdf:resource='http://purl.org/dc/dcmitype/InteractiveResource'/></rdf:RDF></metadata>"
_XSEQ = _XL.format("n", "<rdf:Seq><rdf:li>3</rdf:li></rdf:Seq>")
_NAMED = {"kind": pymupdf.LINK_NAMED, "name": "stay_id_12345_n=3"}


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
        ({"estimates": [], "tables": _TB}, _B, _TS),
        ({"estimates": [], "tables": [dict(_TB[0], id=1700000000)]}, _B, _TS),
        ({"n": 50}, _B, "results/fig_2142-05-14.png"),
        ({"n": 50}, _B, "results/2142/05/14/fig.png"),
        ({"n": 50}, _B, "results/14/05/2142/fig.png"),
        ({"n": 50}, _B, "results/2142/5/14/fig.png"),
        ({"n": 50}, _B, "results/fig_2142_05_14.png"),
        ({"n": 50}, _P, "results/2008/2019/fig.png"),
        ({"note": "2142-5-14", "n": 50}, _B, _TS),
        ({"note": "2142/5/14", "n": 50}, _B, _TS),
        ({"note": "2142-05-4", "n": 50}, _B, _TS),
        ({"note": "14.05.2142", "n": 50}, _B, _TS),
        ({"note": "2142.05.14", "n": 50}, _B, _TS),
        ({"note": "fig.14.05.2142.png", "n": 50}, _B, _TS),
        ({"note": "14 May 2142", "n": 50}, _B, _TS),
        ({"note": "14-May-2142", "n": 50}, _B, _TS),
        ({"note": "May 14, 2142", "n": 50}, _B, _TS),
        ({"note": "May-14-2142", "n": 50}, _B, _TS),
        ({"note": "May 14,2142", "n": 50}, _B, _TS),
        ({"note": "version 0.1.6 ip 10.1.2.2024 May 2024", "n": 50}, _P, ""),
        ({"description": "2024-05-14t08:15", "n": 50}, _B, _TS),
        ({"description": "2024-05-14 8:15", "n": 50}, _B, _TS),
        ({"description": "2024-05-14  08:15", "n": 50}, _B, _TS),
        ({"description": "2024-05-14T8:15", "n": 50}, _B, _TS),
        ({"description": "2024-05-14, 08:15", "n": 50}, _B, _TS),
        ({"description": "2024-05-14 at 08:15", "n": 50}, _B, _TS),
        ({"description": "2024-05-14@08:15", "n": 50}, _B, _TS),
        ({"description": "2024-05-14-08:15", "n": 50}, _B, _TS),
        ({"description": "08:15 on 2024-05-14", "n": 50}, _B, _TS),
        ({"description": "2024-05-14/08:15", "n": 50}, _B, _TS),
        ({"description": "2024-05-14T1:10 matching", "n": 50}, _B, _TS),
        ({"description": "Protocol 2024-05-14 (1:10 matching)", "n": 50}, _P, ""),
        (
            {"description": "Model v2 (1:10 matching), protocol 2024-05-14", "n": 50},
            _P,
            "",
        ),
        ({"description": "2024-05-14 (08:15)", "n": 50}, _B, _TS),
        ({"description": "08:15:00 on 2024-05-14", "n": 50}, _B, _TS),
        ({"description": "2024-5-14", "n": 50}, _B, _TS),
        (
            {"description": "Propensity 1:10 matching, protocol 2024-05-14", "n": 50},
            _P,
            "",
        ),
        ({"ci": [1700000000.0, 1700000005.0], "n": 50}, _B, _TS),
        ({"bounds": [1700000000, 1700000005], "n": 50}, _B, _TS),
        ({"ci": [0.1, 0.9], "n": 50}, _P, ""),
    ],
)
def test_dates_and_intervals(tmp_path, pay, st, ec):
    kw = {"files": [ec]} if ec.startswith("results/") else {}
    o, s = _g(tmp_path, pay, **kw)
    assert s == st and (
        ec in ("",) or ec.startswith("results/") or o["error_code"] == ec
    )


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
        ("png", b"II*\x00UNICODE\x00" + "stay_id=12345".encode("utf-16-le"), _I),
        ("png", b"II*\x00UNICODE\x00" + "2142:05:14".encode("utf-16-le"), _T),
        ("png", b"II*\x00ABC" + "n=3".encode("utf-16-le"), _S),
        ("png", b"UNICODE\x00" + "n\t=\t3".encode("utf-16-le"), _S),
        ("png", b"MM\x00*X" + "n=3".encode("utf-16-be"), _S),
        ("png", b"II*\x00n=\t3\x00", _S),
        ("png", b"II*\x00n\n=3\x00", _S),
        ("png", b"II*\x00n\r=3\x00", _S),
        ("png", b"II*\x003\tpatients\x00", _S),
        ("png", b"II*\x00stay_id\t=\t12345\x00", _I),
        ("png", b"II*\x00Aggregate n=120\x00", set()),
        ("png", b"II*\x00A\x00" + "n=3".encode("utf-16-le"), _S),
        ("png", b"MM\x00*\x00A" + "n=3".encode("utf-16-be"), _S),
        ("png", b"MM\x00*\x00A\x00B" + "n=3".encode("utf-16-be"), _S),
        ("png", b"\x00A" + "n=3".encode("utf-16-be"), _S),
        ("png", b"MM\x00*X" + "n=30".encode("utf-16-be"), set()),
        ("pil", b"UNICODE\x00" + "In=3".encode("utf-16-le"), set()),
        *(
            (kind, prefix + s.encode(encoding), set())
            for s in ("pts=12", "mid=1", "in=3", "min=3", "bin=5", "grid=1")
            for kind, prefix, encoding in (
                ("pil", b"UNICODE\x00", "utf-16-le"),
                ("png", b"MM\x00*", "utf-16-be"),
            )
        ),
        *(("png", s.encode("utf-16-be"), set()) for s in ("pts=12", "mid=1", "in=3")),
        ("png", b"II*\x00n=\x0b3\x00", _S),
        ("png", b"II*\x00n=\x0c3\x00", _S),
        ("png", b"II*\x00A\x00" + "n=120".encode("utf-16-le"), set()),
        ("png", "12 patients".encode("utf-16-be"), set()),
        ("pil", b"UNICODE\x00" + "n=3".encode("utf-16-le"), _S),
        ("pil", b"UNICODE\x00" + "Aggregate n=120".encode("utf-16-le"), set()),
        ("svg", _S0, _S),
        ("svg", _S1, _I | _S),
        ("svg", "<g class='stay_id badge'/>", _I),
        ("svg", "<g data-at-risk='3' data-group-size='3' data-cohort-size='4'/>", _S),
        ("svg", "<g data-at.risk='3'/>", _S),
        ("svg", "<g data-at--risk='3'/>", _S),
        ("svg", "<g data-group--size='3'/>", _S),
        ("svg", "<g data-sample-size='3'/>", _S),
        ("svg", "<g data-denominator='3'/>", _S),
        ("svg", "<g data-counts='3'/>", _S),
        ("svg", "<g data-numerator='3' data-missing='3' data-non-missing='3'/>", _S),
        ("svg", "<g data-missing='0' data-sample-size='120'/>", set()),
        ("svg", _SM1, _S),
        ("svg", _SM2, _S),
        ("svg", f"<text><dc:date {_DCN}>2026-11-26T08:15:00Z</dc:date></text>", _T),
        ("svg", _SMOK, set()),
        ("svg", _RDF_LEAF, _S),
        ("svg", _FAKE_META, _T),
        ("svg", _RDF_DATE, set()),
        ("svg", _RDF_TYPE, set()),
        ("svg", "<metadata><x xmlns:c='urn:test' c:n='3'/></metadata>", _S),
        ("svg", "<metadata><x xmlns:c='urn:test' c:stay_id='12345'/></metadata>", _I),
        ("svg", "<metadata><x xmlns:c='urn:test' c:n='120'/></metadata>", set()),
        ("svg", f"<g><dc:date {_DCN}>2142-05-14T08:15:00Z</dc:date></g>", _T),
        ("svg", _S4, set()),
        ("pdf", (None, None, None, None, None), set()),
        ("pdf", (_MD, None, None, None, None), _I | _S | _T),
        (
            "pdf",
            (None, ("stay_id=999001 n=3", "author_2142-05-14"), None, None, None),
            _I | _S | _T,
        ),
        ("pdf", (None, None, _XB, None, None), _I | _S),
        ("pdf", (None, None, _XA, None, None), _I | _S | _T),
        ("pdf", (None, None, _XC, None, None), _I | _S | _T),
        ("pdf", (None, None, _XS, None, None), _S),
        ("pdf", (None, ("Aggregate n=120", ""), _XO, None, None), set()),
        ("pdf", (None, None, _XOK, None, None), set()),
        ("pdf", (None, None, _XL.format("n", 3), None, None), _S),
        ("pdf", (None, None, _XSEQ, None, None), _S),
        ("pdf", (None, None, _XL.format("stayId", 12345), None, None), _I),
        ("pdf", (None, None, _XL.format("eventTime", 12), None, None), _T),
        ("pdf", (None, None, _XL.format("n", 120), None, None), set()),
        ("pdf", (None, None, None, "https://ex/?stay_id=999001&n=3", None), _I | _S),
        ("pdf", (None, None, None, "https://ex/?n%3D3", None), _S),
        ("pdf", (None, None, None, "https://ex/?3+patients", None), _S),
        ("pdf", (None, None, None, "https://ex/?n%253D3", None), _S),
        ("pdf", (None, None, None, "https://ex/?n%25253D3", None), _S),
        ("pdf", (None, None, None, "https://ex/?3%252Bpatients", None), _S),
        ("pdf", (None, None, None, _NAMED, None), _I | _S),
        ("pdf", (None, None, None, "https://ex/?120+patients", None), set()),
        ("pdf", (None, None, None, {"file": "stay_id_12345_n=3.pdf"}, None), _I | _S),
        (
            "pdf",
            (None, None, None, None, [[1, "stay_id=999001 n=3 2142-05-14", 1]]),
            _I | _S | _T,
        ),
    ],
)
def test_figure_hardening(tmp_path, kind, spec, want):
    p = tmp_path / f"f.{'png' if kind == 'pil' else kind}"
    if kind == "png":
        h = _ck(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        d = _ck(b"IDAT", zlib.compress(b"\x00\xff\xff\xff"))
        raw = b"\x89PNG\r\n\x1a\n" + h + d + _ck(b"eXIf", spec) + _ck(b"IEND", b"")
        p.write_bytes(raw)
    elif kind == "pil":
        im = Image.new("RGB", (2, 2))
        ex = im.getexif()
        ex[0x9286] = spec
        im.save(p, exif=ex)
    elif kind == "svg":
        p.write_text(f"<svg xmlns='http://www.w3.org/2000/svg'>{spec}</svg>")
    else:
        md, an, xm, uri, toc = spec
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
            if uri:
                link = {"kind": pymupdf.LINK_URI, "uri": uri}
                if isinstance(uri, dict):
                    link = {"kind": pymupdf.LINK_LAUNCH, **uri}
                d[0].insert_link({"from": pymupdf.Rect(0, 0, 20, 20), **link})
            if toc:
                d.set_toc(toc)
            d.save(p)
    r = guard.scan_figure_file(p)
    assert (r == []) if not want else (want <= set(r))


@pytest.mark.parametrize("r", [1, 10])
@pytest.mark.parametrize("depth", [2, 3])
def test_nested_and_single_row_complements(tmp_path, r, depth):
    high = {"n": 95, "rate": 0.95}
    table = dict(columns=["group", "n", "events"], rows=[["A", 95, 5]])
    for n in (5, 20):
        table["rows"][0][2] = n
        a, b = {"n": n}, high
        if depth == 3:
            a, b = {"leaf": a}, {"leaf": b}
        key = "sub1" if depth == 3 else "old"
        strata = {"A": {"sub1": a}, "B": {key: b}}
        payload = {"summary": {"n": 100}, "strata": strata, "table": table}
        got = _g(tmp_path, payload, r)[0]["data"]
        leaf = got["strata"]["B"][key]
        rounded = 95 if r == 1 else 100
        assert (leaf["leaf"] if depth == 3 else leaf) == (
            {"n": "suppressed"} if n == 5 else dict(high, n=rounded)
        )
        row = ["A", "suppressed", "<10"] if n == 5 else ["A", rounded, n]
        assert got["table"]["rows"] == [row]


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


def test_independent_strata_and_tables(tmp_path):
    payload = {
        "summary": {"n": 100},
        "subgroup": {"rare": {"n": 5}, "common": {"n": 95}},
    }
    primary = {"exposed": {"n": 40, "rate": 0.25}, "unexposed": {"n": 60, "rate": 0.35}}
    table = dict(
        n=50, columns=["group", "n", "rate"], rows=[["X", 25, 0.2], ["Y", 25, 0.3]]
    )
    for name, section in (("primary", primary), ("clean_table", table)):
        got = _g(tmp_path, payload | {name: section}, r=1)[0]["data"]
        assert got[name] == section
        assert got["subgroup"] == {"rare": {"n": "<10"}, "common": {"n": "suppressed"}}
    clean = {"n": 50, "sub1": {"n": 25}, "sub2": {"n": 25}}
    strata = {"A": {"n": 50, "sub1": {"n": 5}, "sub2": {"n": 45}}, "B": clean}
    got = _g(tmp_path, {"summary": {"n": 100}, "strata": strata}, r=1)[0]["data"][
        "strata"
    ]
    assert got["A"] == {"n": 50, "sub1": {"n": "<10"}, "sub2": {"n": "suppressed"}}
    assert got["B"] == clean
    wrapped = {"A": {"group": {"n": 5}}, "B": {"group": {"n": 95}}}
    got = _g(tmp_path, {"summary": {"n": 100}, "strata": wrapped}, r=1)[0]["data"]
    assert got["strata"]["B"]["group"]["n"] == "suppressed"


def test_event_suppression_keeps_row_denominators(tmp_path):
    table = dict(columns=["group", "n", "events"], rows=[["A", 500, 5], ["B", 500, 45]])
    got = _g(tmp_path, {"summary": {"n": 1000}, "table": table})[0]["data"]
    assert got["table"]["rows"] == [["A", 500, "<10"], ["B", 500, "suppressed"]]


@pytest.mark.parametrize("r", [1, 10])
@pytest.mark.parametrize(
    "a,b,key",
    [
        (
            {"meta": {"label": "a"}, "metrics": {"n": 5, "rate": 0.05}},
            {"meta": {"label": "b"}, "metrics": {"n": 95, "rate": 0.95}},
            "metrics",
        ),
        ({"sub1": {"n": 5}}, {"sub1": {"n": 50}, "sub2": {"n": 45}}, "sub1"),
        (
            {"sub1": {"n": 5}, "meta": {"label": "x"}},
            {"sub1": {"n": 95, "rate": 0.95}},
            "sub1",
        ),
    ],
)
def test_multichild_stratum_complements(tmp_path, r, a, b, key):
    payload = {"summary": {"n": 100}, "strata": {"A": a, "B": b}}
    got = _g(tmp_path, payload, r)[0]["data"]["strata"]
    assert got["A"][key] == {"n": "<10"}
    assert got["B"][key] == {"n": "suppressed"}


def test_independent_single_child_sections(tmp_path):
    primary = {"only": {"n": 40, "rate": 0.25}}
    payload = {
        "summary": {"n": 100},
        "primary": primary,
        "subgroup": {"rare": {"n": 5}},
    }
    got = _g(tmp_path, payload)[0]["data"]
    assert got["primary"] == primary
    assert got["subgroup"] == {"rare": {"n": "<10"}}


@pytest.mark.parametrize("r", [10, 1])
@pytest.mark.parametrize(
    "case",
    [
        "clobber",
        "nested_sum",
        "pre_dict",
        "pre_single",
        "pre_list",
        "pre_table",
        "zero_ok",
        "all_sum",
        "ordered_dict",
        "nested_2d",
        "sep_sections",
    ],
)
def test_complementary_suppression_r1(tmp_path, r, case):
    gs = [{"label": "A", "n": 5, "rate": 0.05}, {"label": "B", "n": 95, "rate": 0.95}]
    eb, er = {"label": "B", "n": "suppressed"}, ["B", "suppressed", None]
    if case == "clobber":
        p = {"n": 100, "section": {"summary": {"n": 95}, "groups": gs}}
        assert _g(tmp_path, p, r)[0]["data"]["section"]["groups"][1] == eb
    elif case == "nested_sum":
        assert (
            _g(tmp_path, {"summary": {"overall": {"n": 100}}, "groups": gs}, r)[0][
                "data"
            ]["groups"][1]
            == eb
        )
    elif case == "pre_dict":
        p = {
            "n": 100,
            "aggregates": {
                "A": {"n": "<10", "rate": 0.05},
                "B": {"n": 95, "rate": 0.95},
            },
        }
        assert _g(tmp_path, p, r)[0]["data"]["aggregates"]["B"] == {"n": "suppressed"}
    elif case == "pre_single":
        assert (
            _g(tmp_path, {"total_n": 100, "n": 95, "events": "<10"}, r)[0]["data"]["n"]
            == "suppressed"
        )
    elif case == "pre_list":
        gp = [
            {"label": "A", "n": "<10", "rate": 0.05},
            {"label": "B", "n": 95, "rate": 0.95},
        ]
        assert _g(tmp_path, {"n": 100, "groups": gp}, r)[0]["data"]["groups"][1] == eb
    elif case == "pre_table":
        tb = {
            "summary": {"n": 95},
            "columns": ["group", "n", "rate"],
            "rows": [["A", "<10", 0.05], ["B", 95, 0.95]],
        }
        assert (
            _g(tmp_path, {"n": 100, "table": tb}, r)[0]["data"]["table"]["rows"][1]
            == er
        )
    elif case == "zero_ok":
        p = {
            "n": 100,
            "aggregates": {"A": {"n": 0, "rate": 0.0}, "B": {"n": 100, "rate": 1.0}},
        }
        assert _g(tmp_path, p, r)[0]["data"]["aggregates"]["B"]["n"] == 100
    elif case == "all_sum":
        assert (
            _g(tmp_path, {"all": {"n": 100}, "groups": gs}, r)[0]["data"]["groups"][1]
            == eb
        )
    elif case == "ordered_dict":
        p = OrderedDict(
            population=OrderedDict(n=100),
            strata=OrderedDict(
                A=OrderedDict(n=5, rate=0.05), B=OrderedDict(n=95, rate=0.95)
            ),
        )
        assert _g(tmp_path, p, r)[0]["data"]["strata"]["B"] == {"n": "suppressed"}
    elif case == "nested_2d":
        p = {
            "summary": {"n": 100},
            "strata": {
                "A": {"sub1": {"n": 5, "rate": 0.05}},
                "B": {"sub1": {"n": 95, "rate": 0.95}},
            },
        }
        assert _g(tmp_path, p, r)[0]["data"]["strata"]["B"]["sub1"] == {
            "n": "suppressed"
        }
    else:
        p = {
            "section1": {"A": {"n": 5}, "B": {"n": 95}},
            "section2": {"C": {"n": 50}, "D": {"n": 50}},
        }
        assert _g(tmp_path, p, r)[0]["data"]["section2"]["C"]["n"] == 50
