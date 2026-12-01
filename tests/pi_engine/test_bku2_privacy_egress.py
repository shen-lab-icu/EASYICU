from __future__ import annotations

import datetime as dt
import struct
import zlib
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from easyicu import resources
from easyicu.pi_engine import guard, tools_data
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch


@pytest.fixture
def ctx(tmp_path: Path) -> ToolContext:
    return ToolContext("s", "r", tmp_path, {}, EngineConfig(), tmp_path / "g.jsonl")


def _g(ctx: ToolContext, data: dict) -> tuple[dict, str]:
    p = {"status": "ok", "summary": "Aggregate.", "data": data}
    return guard.guard_output(p, ctx)


def _png(path: Path, *chunks: tuple[bytes, bytes], color=2, before_idat=False) -> Path:
    def ck(k: bytes, d: bytes) -> bytes:
        c = zlib.crc32(k + d) & 0xFFFFFFFF
        return struct.pack(">I", len(d)) + k + d + struct.pack(">I", c)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, color, 0, 0, 0)
    idat = ck(b"IDAT", zlib.compress(b"\x00" + b"\xff" * (3 if color else 1)))
    extra = b"".join(ck(k, d) for k, d in chunks)
    body = ck(b"IHDR", ihdr) + (extra + idat if before_idat else idat + extra) + ck(b"IEND", b"")
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + body)
    return path


def _mpl(path: Path, title: str, hatch: str | None = None) -> Path:
    fig, ax = plt.subplots()
    ax.bar(["A", "B"], [40, 60], hatch=hatch)
    ax.set_title(title)
    fig.savefig(path)
    plt.close(fig)
    return path


def test_complementary_suppression_blocks_differencing(ctx: ToolContext) -> None:
    rows = [["A", 5, 0.05], ["B", 95, 0.95], ["Total", 100, 1.0]]
    groups = [{"label": a, "n": b, "rate": c} for a, b, c in rows]
    out, st = _g(ctx, {"groups": groups})
    g = out["data"]["groups"]
    assert st == "redacted" and g[0] == {"label": "A", "n": "<10"}
    assert g[1] == {"label": "B", "n": "suppressed"} and g[2]["n"] == 100
    t_out, t_st = _g(ctx, {"columns": ["group", "n", "rate"], "rows": rows})
    assert t_st == "redacted" and t_out["data"]["rows"][0] == ["A", "<10", None]
    assert t_out["data"]["rows"][1] == ["B", "suppressed", None]
    d_out, d_st = _g(ctx, {"n": 100, "a_n": 5, "b_n": 95})
    assert d_st == "redacted" and d_out["data"]["b_n"] == "suppressed"
    assert d_out["data"]["n"] == 100 and d_out["data"]["a_n"] == "<10"


def test_complementary_suppression_keeps_safe_strata(ctx: ToolContext) -> None:
    rows = [("A", 20, 0.2), ("B", 80, 0.8), ("Total", 100, 1.0)]
    groups = [{"label": a, "n": b, "rate": c} for a, b, c in rows]
    out, st = _g(ctx, {"groups": groups})
    assert st == "passed" and out["data"]["groups"] == groups


@pytest.mark.parametrize(
    "payload",
    [
        {"intime": "2142-05-14T08:15:00", "n": 50},
        {"note": "2142-05-14T08:15:00", "n": 50},
        {"charttime": "2142-05-14", "n": 50},
        {"admittime": "synthetic", "n": 50},
        {"dob": "2090-01-02", "n": 50},
        {"recorded": dt.datetime(2142, 5, 14, 8, 15), "n": 50},
        {"day": dt.date(2142, 5, 14), "n": 50},
    ],
)
def test_blocks_calendar_timestamps_and_time_columns(ctx, payload) -> None:
    out, st = _g(ctx, payload)
    assert st == "blocked" and out["error_code"] == "timestamp_blocked"


def test_allows_relative_time_and_landmark_metadata(ctx: ToolContext) -> None:
    lm = {"time_origin": "icu_landmark", "time_columns": {"h": "hours"}, "n": 50}
    for data in ({"time": 24.0, "n": 50}, lm):
        assert _g(ctx, data)[1] == "passed" and _g(ctx, data)[0]["data"] == data


def test_scan_figure_file_blocks_unsafe_and_malformed_figures(tmp_path: Path) -> None:
    for s in ("stay_id=12345", "cohort n=3", "2142-05-14T08:15:00"):
        assert guard.scan_text_lines([s])
    t = '<svg xmlns="http://www.w3.org/2000/svg"><text>stay_id=12345</text></svg>'
    (svg := tmp_path / "b.svg").write_text(t)
    (tmp_path / "r.tiff").write_bytes(b"II*\x00")
    (tmp_path / "c.png").write_bytes(b"not-a-png")
    z = b"k\x00\x00" + zlib.compress(b"n=3")
    bad = [svg, _mpl(tmp_path / "s.svg", "Subgroup n=3")]
    bad += [_png(tmp_path / "b.png", (b"tEXt", b"k\x00stay_id=12345"))]
    bad += [_png(tmp_path / "z.png", (b"zTXt", z))]
    bad += [_mpl(tmp_path / "b.pdf", "Cohort stay_id=12345")]
    bad += [_mpl(tmp_path / "s.pdf", "Subgroup n=3")]
    bad += [tmp_path / nm for nm in ("missing.svg", "r.tiff", "c.png")]
    assert all(guard.scan_figure_file(p) for p in bad)


@pytest.mark.parametrize("hatch", [None, "//"])
@pytest.mark.parametrize("fonttype", [3, 42])
def test_scan_figure_file_allows_clean_svg_png_pdf(tmp_path: Path, hatch, fonttype) -> None:
    assert guard.scan_text_lines(["Aggregate cohort (n=120, n=<10), HR=1.42"]) == []
    for ext in ("svg", "png", "pdf"):
        with matplotlib.rc_context({"pdf.fonttype": fonttype, "svg.hashsalt": "synthetic"}):
            p = _mpl(
                tmp_path / f"ok.{ext}",
                "Aggregate (n=120, n=<10)",
                hatch,
            )
        assert guard.scan_figure_file(p) == []


_ROWS = b"signal,score\n10.1,40.2\n14.2,41.3\n"


@pytest.mark.parametrize("chunk", [b"roWs", b"ruBy", b"eXIf", b"IEND", None])
def test_scan_png_refuses_hidden_payload(tmp_path, chunk):
    path = tmp_path / "figure.png"
    if chunk is None:
        raw = _png(path).read_bytes()
        path.write_bytes(raw + _ROWS + raw[-12:])
    else:
        _png(path, (chunk, _ROWS))
    assert guard.scan_figure_file(path) == ["unsafe_artifact"]


@pytest.mark.parametrize("chunk,color,size,blocked", [
    (b"tRNS", 2, 7, True), (b"tRNS", 0, 3, True), (b"gAMA", 2, 8, True),
    (b"pHYS", 2, 9, True), (b"cHRM", 2, 32, False),
])
def test_png_standard_chunk_shapes(tmp_path, chunk, color, size, blocked):
    data = (b"\x00\x00\x75\x30" * 8)[:size]
    path = _png(tmp_path / "figure.png", (chunk, data), color=color, before_idat=True)
    assert guard.scan_figure_file(path) == (["unsafe_artifact"] if blocked else [])


@pytest.mark.parametrize("case", ["oversized_phys", "maker_note", "before_ihdr", "categorical_exif", None])
def test_png_format_refusal(tmp_path, case):
    from PIL import Image

    path = tmp_path / "figure.png"
    if case in {"maker_note", "categorical_exif"}:
        image = Image.new("RGB", (1, 1))
        exif = image.getexif()
        if case == "categorical_exif":
            exif[270] = "group,category\nalpha,red\nbeta,blue"
        else:
            exif[0x927C] = b"\x01\x02\x93\x04\xff\x07opaque"
        image.save(path, exif=exif)
    elif case is not None:
        chunk = (b"pHYs", struct.pack(">IIB", 100, 100, 1) + _ROWS)
        if case == "before_ihdr":
            chunk = (b"gAMA", struct.pack(">I", 45455))
        data = _png(path, chunk).read_bytes()
        start = len(data) - 24 - len(chunk[1])
        offset = 8 if case == "before_ihdr" else 33
        path.write_bytes(data[:offset] + data[start:-12] + data[offset:start] + data[-12:])
    result, status = guard.guard_figure_file(path if case is not None else None)
    assert status == "blocked"
    assert result["error_code"] == "sandbox_artifact_blocked"
    assert result["reasons"] == ["unsafe_artifact"] and result["forward_action"]


@pytest.mark.parametrize(
    "kind",
    [
        "embedded", "annotation", "private", "script", "layer",
        "untyped_font", "richmedia", "richmedia_action", "form", "extra_reference",
    ],
)
def test_publish_refuses_hidden_pdf_payload(tmp_path, kind):
    import pymupdf

    from easyicu.pi_engine.sandbox import SandboxPublishBlockedError, _publish

    stage, workspace = tmp_path / "stage", tmp_path / "workspace"
    folder = stage / "figures"
    folder.mkdir(parents=True)
    name = Path("summary.pdf")
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((40, 40), "Aggregate (n=120)")
        if kind == "embedded":
            doc.embfile_add("fixture.csv", _ROWS)
        elif kind == "annotation":
            page.add_file_annot((40, 40), _ROWS, "fixture.csv")
        elif kind == "layer":
            ocg = doc.add_ocg("Hidden", on=False)
            page.insert_text((40, 60), "Hidden", oc=ocg)
        elif kind == "richmedia":
            annot = doc.get_new_xref()
            doc.update_object(
                annot,
                "<< /Type /Annot /Subtype /RichMedia /Rect [0 0 1 1]"
                " /RichMediaContent << /Assets << /Names [] >> >> >>",
            )
            doc.xref_set_key(page.xref, "Annots", f"[{annot} 0 R]")
        elif kind == "richmedia_action":
            doc.xref_set_key(doc.pdf_catalog(), "OpenAction", "<</S/Rich#4dediaExecute>>")
        elif kind == "extra_reference":
            content = page.get_contents()[0]
            doc.xref_set_key(doc.pdf_catalog(), "Private", f"{content} 0 R")
        elif kind == "form":
            form = doc.get_new_xref()
            doc.update_object(form, "<</Type/XObject/Subtype/Form/BBox[0 0 100 100]>>")
            doc.update_stream(form, b"BT /helv 10 Tf 20 20 Td (n=3) Tj ET")
            _, resource = doc.xref_get_key(page.xref, "Resources")
            doc.xref_set_key(int(resource.split()[0]), "XObject", f"<</Unused {form} 0 R>>")
        else:
            xref = doc.get_new_xref()
            doc.update_object(xref, "<<>>")
            doc.update_stream(xref, _ROWS)
            key = {"private": "Private", "untyped_font": "ToUnicode"}.get(kind, "OpenAction")
            value = (
                f"{xref} 0 R"
                if kind in {"private", "untyped_font"}
                else f"<</S/JavaScript/JS {xref} 0 R>>"
            )
            doc.xref_set_key(doc.pdf_catalog(), key, value)
        doc.save(folder / name)
    result, status = guard.guard_figure_file(folder / name)
    assert status == "blocked"
    assert result["reasons"] == ["unsafe_artifact"] and result["forward_action"]
    assert guard.scan_figure_file(name, payload=(folder / name).read_bytes()) == [
        "unsafe_artifact"
    ]
    with pytest.raises(SandboxPublishBlockedError, match="unsafe_artifact"):
        list(_publish(stage, workspace, "synthetic", [("figures", name)], min_cell=10))
    assert not workspace.exists()


@pytest.mark.parametrize("kind", ["appearance", "pattern", "indirect"])
def test_pdf_content_streams_and_indirect_ownership(tmp_path, kind):
    import pymupdf

    path = tmp_path / "synthetic.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((40, 40), "Aggregate n=20")
        _, resources = doc.xref_get_key(page.xref, "Resources")
        xref = doc.get_new_xref()
        if kind == "indirect":
            doc.update_object(xref, f"[{page.get_contents()[0]} 0 R]")
            doc.xref_set_key(page.xref, "Contents", f"{xref} 0 R")
        else:
            key = "XObject" if kind == "appearance" else "Pattern"
            attrs = "/Subtype/Form" if kind == "appearance" else (
                "/Type/Pattern/PatternType 1/PaintType 1/TilingType 1/XStep 1/YStep 1"
            )
            doc.update_object(xref, f"<<{attrs}/BBox[0 0 1 1]/Resources {resources}>>")
            doc.update_stream(xref, b"BT /helv 0 Tf 1000 1000 Td <6e3d33> Tj ET")
            doc.xref_set_key(int(resources.split()[0]), key, f"<</Unused {xref} 0 R>>")
            if kind == "appearance":
                annot = page.add_rect_annot(pymupdf.Rect(0, 0, 1, 1))
                doc.xref_set_key(annot.xref, "AP", f"<</N {xref} 0 R>>")
        doc.save(path, garbage=1)
    assert guard.scan_figure_file(path) == ([] if kind == "indirect" else ["small_cell"])


@pytest.mark.parametrize("text", ["a\tb\nc\td", "x " * 31 + "yes", "x " * 31 + "ok"])
def test_png_exif_short_labels(tmp_path, text):
    from PIL import Image

    path = tmp_path / "synthetic.png"
    image = Image.new("RGB", (1, 1))
    exif = image.getexif()
    exif[270] = text
    image.save(path, exif=exif)
    assert guard.scan_figure_file(path) == ([] if len(text) == 64 else ["unsafe_artifact"])


@pytest.mark.parametrize("r", [10, 1])
def test_complementary_suppression_all_shapes(tmp_path: Path, r: int) -> None:
    c = ToolContext("s", "r", tmp_path, {}, EngineConfig(round_to=r), tmp_path / "g")
    a, b, t = {"n": 5, "rate": 0.05}, {"n": 95, "rate": 0.95}, {"n": 100, "rate": 1.0}
    d = _g(c, {"aggregates": {"A": a, "B": b, "Total": t}})[0]["data"]
    assert d["aggregates"]["B"] == {"n": "suppressed"}
    pks = "n total_n total_count cohort_size group_size stays patients".split()
    gs = [{"label": "A", **a}, {"label": "B", **b}]
    exp = {"label": "B", "n": "suppressed"}
    for k in pks:
        assert _g(c, {k: 100, "groups": gs})[0]["data"]["groups"][1] == exp
    g2 = [{"label": "A", "stays": 5, "n": 50, "rate": 0.1}]
    g2.append({"label": "B", "stays": 95, "n": 50, "rate": 0.9})
    b2 = _g(c, {"n": 100, "groups": g2})[0]["data"]["groups"][1]
    assert b2["stays"] == "suppressed" and "rate" not in b2
    tb = {"columns": ["group", "n", "rate"], "rows": [["A", 5, 0.05], ["B", 95, 0.95]]}
    for k in ("n", "total_n"):
        row = _g(c, {k: 100, "table": tb})[0]["data"]["table"]["rows"][1]
        assert row == ["B", "suppressed", None]
    es = [{"id": f"m1_{k}", "model_id": "m1", **x} for k, x in zip("abt", (a, b, t))]
    for pay in ({"estimates": es}, {"total_n": 100, "estimates": es[:2]}):
        be = _g(c, {**pay, "tables": []})[0]["data"]["estimates"][1]
        assert be["n"] == "suppressed" and "rate" not in be and not be["supported"]
    r2 = [["A", 5, 45, 50], ["B", 45, 55, 100], ["Total", 50, 100, 150]]
    rs = _g(c, {"columns": ["group", "c1_n", "c2_n", "total_n"], "rows": r2})[0]["data"]
    assert rs["rows"][0] == ["A", "<10", "suppressed", 50]
    assert rs["rows"][1] == ["B", "suppressed", "suppressed", 100]


def test_legacy_count_names_suppressed(ctx: ToolContext) -> None:
    o, s = _g(ctx, {"columns": ["time", "at_risk"], "rows": [[0, 100], [72, 4]]})
    assert s == "redacted" and o["data"]["rows"][1][1] == "<10"
    g = [{"label": "A", "group_events": 3, "n": 50}]
    assert _g(ctx, {"groups": g})[0]["data"]["groups"][0]["group_events"] == "<10"
    ks = ("group_size", "cohort_size", "stays", "patients", "icu_records")
    assert all(_g(ctx, {k: 4, "n": 50})[0]["data"][k] == "<10" for k in ks)


def test_blocks_dates_epochs_and_time_keys(ctx: ToolContext) -> None:
    ds = "2142-05-14 14/05/2142 2142/05/14 2142-05-14T08:15".split()
    ep = (17 * 10**8, 1.7e9, 1700000000.5, 5.439312e9, 10**12, 10**18)
    tk = ("admission_time", "measurement_time", "death_time_utc", "ts")
    bad = [{"columns": ["group", "note", "n"], "rows": [["A", "2142-05-14", 50]]}]
    bad += [{"columns": ["group", d, "n"], "rows": [["A", 1.5, 50]]} for d in ds]
    bad += [{"columns": ["group", ds[0], "n"], "rows": []}]
    bad += [{d: 1.5, "n": 50} for d in ds] + [{"table_id": "tbl_2142-05-14", "n": 50}]
    bad += [{"note": v, "n": 50} for v in (*ds, "05/14/2024 08:15")]
    bad += [{"val": v, "n": 50} for v in ep] + [{"event_time": ds[0], "n": 50}]
    bad += [{k: 12, "n": 50} for k in tk]
    rs = [_g(ctx, p) for p in bad]
    assert all(s == "blocked" and o["error_code"] == "timestamp_blocked" for o, s in rs)
    assert _g(ctx, {"ci": [1.7e9, 1700000005.0], "n": 50})[1] == "blocked"


def test_allows_relative_windows_and_clinical_values(ctx: ToolContext) -> None:
    ok = [
        {"start_time_hours": 0.0, "end_time_hours": 24.0, "n": 100},
        {"start_time_h": 0.0, "end_time_h": 24.0, "time_to_event_h": 12.5, "n": 100},
        {"window_start_time": 0.0, "window_end_time": 24.0, "lag_days": 2, "n": 100},
        {"date_range": "2008-2019", "cohort_period": "2008-2019", "n": 200000},
        {"columns": ["group", "time", "survival", "n"], "rows": [["A", 0, 1.0, 50]]},
    ]
    assert all(_g(ctx, d)[1] == "passed" and _g(ctx, d)[0]["data"] == d for d in ok)


def test_scan_figure_truncated_and_corrupt_pdf(tmp_path: Path) -> None:
    import pymupdf

    full = _mpl(tmp_path / "full.pdf", "Subject 999001")
    (tr := tmp_path / "t.pdf").write_bytes((b := full.read_bytes())[: len(b) // 2])
    enc = tmp_path / "e.pdf"
    with pymupdf.open(full) as doc:
        doc.save(enc, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="u")
    (emp := tmp_path / "z.pdf").write_bytes(b"")
    assert all(guard.scan_figure_file(p) == ["unsafe_artifact"] for p in (tr, enc, emp))


def test_scan_figure_bypasses_blocked(tmp_path: Path) -> None:
    ids, sc, ts = {"identifier_key"}, {"small_cell"}, {"timestamp_blocked"}
    sf = guard.scan_figure_file
    for s in ("2142-05-14", "14/05/2142", "event_time=12"):
        assert "timestamp_blocked" in guard.scan_text_lines([s])
    c1, c2 = b"Comment\x00stay_id=12345 n=3", b"Comment\x00clean"
    dup = _png(tmp_path / "dup.png", (b"tEXt", c1), (b"tEXt", c2))
    assert ids | sc <= set(sf(dup))
    h = b"Comment\x00\x00\x00"
    p1 = h + b"en\x00stay_id=999001 n=3 2142-05-14\x00clean"
    p2, p3 = h + b"stay_id=999001 n=3\x00\x00clean", h + b"en\x00n\x003"
    for i, (pl, w) in enumerate([(p1, ids | sc | ts), (p2, ids | sc), (p3, sc)]):
        assert w <= set(sf(_png(tmp_path / f"i{i}.png", (b"iTXt", pl))))
    u1, u2 = "http://www.w3.org/2000/svg", "http://purl.org/dc/elements/1.1/"
    ns = f"xmlns='{u1}' xmlns:dc='{u2}'"
    dc = "<metadata><dc:date>2142-05-14T08:15;N=3;MRN=999001</dc:date></metadata>"
    dt2 = "<dc:date aria-label='n=3'>2026-11-26T08:15:00</dc:date>stay_id=999001"
    svgs = [
        ("<text><tspan>n</tspan><tspan>=3</tspan></text>", sc),
        ("<text>n_events=3, at_risk=4</text>", sc),
        ("<g id='stay_id_999001' aria-label='n=3'/>", ids | sc),
        ("<g data-stay-id='42' data-n='3'/>", ids | sc),
        ("<style>/* stay_id=999001 n=3 */</style>", ids | sc),
        ("<text>Admitted 2142-05-14</text>", ts),
        (dc, ids | sc | ts),
        ("<metadata><date>2142-05-14T08:15:00</date></metadata>", ts),
        (f"<metadata>{dt2}</metadata>", ids | sc),
    ]
    for i, (frag, want) in enumerate(svgs):
        (p := tmp_path / f"v{i}.svg").write_text(f"<svg {ns}>{frag}</svg>")
        assert want <= set(sf(p))
    assert "small_cell" in sf(_mpl(tmp_path / "n.pdf", "n_events=3"))
    assert "timestamp_blocked" in sf(_mpl(tmp_path / "d.pdf", "2142-05-14"))


def test_large_cohort_count_and_typed_figure_refusal(tmp_path: Path) -> None:
    clean = _mpl(tmp_path / "eicu.svg", "eICU Cohort (n=150000, 2014-2015)")
    assert guard.scan_figure_file(clean) == []
    assert guard.guard_figure_file(clean)[1] == "passed"
    s = "<svg xmlns='http://www.w3.org/2000/svg'><text>n=3</text></svg>"
    (bad := tmp_path / "b.svg").write_text(s)
    res, st = guard.guard_figure_file(bad)
    assert st == "blocked" and res["forward_action"] and "small_cell" in res["reasons"]


@pytest.mark.parametrize("epoch", [False, True])
@pytest.mark.parametrize(
    ("field", "value"),
    [
        (None, None),
        ("definition", dt.datetime(2040, 1, 1, 1).isoformat()),
        ("reason", {"stay_id": "synthetic-stay"}),
        ("units", [[1, 2]]),
        ("definition_version", 10**9 + 1),
        ("definition_version", 30000001),
        ("definition_version", 5),
        ("definition_version", "stay_30000001"),
        ("definition_version", "None"),
    ],
)
def test_concept_discovery_guards_registered_version_and_other_fields(ctx, monkeypatch, field, value, epoch):
    ctx = replace(ctx, config=EngineConfig(engine="pi"), source={"database": "mimic_iv"})
    key, version = "synthetic_concept", "v-" + dt.date(2040, 1, 1).isoformat()
    if epoch:
        version = 1700000000
    registered = SimpleNamespace(definition_version=str(version), family=key)
    monkeypatch.setattr(resources, "_registered_dictionary", lambda: {key: registered})
    metadata = {
        "definition": "Change of 0.3 mg/dL or output below 0.5 mL/kg/h.",
        "units": ["mg/dL", "mL/kg/h"],
        "source_tables": ["synthetic_labs", "synthetic_outputs"],
        "available": True,
        "availability": "full",
        "reason": None,
        "definition_version": version,
    }
    if field is not None:
        metadata[field] = value
    monkeypatch.setattr(tools_data, "_definition_row", lambda profile, key: metadata)
    monkeypatch.setattr(tools_data, "matching_concept_variants", lambda query: [key])
    detail = dispatch("pe_concepts_get", {"key": key}, ctx)
    search = dispatch("pe_concepts_search", {"query": key}, ctx)
    if field is None:
        assert detail["status"] == search["status"] == "ok"
        assert detail["data"]["definition_version"] == version
        assert search["data"]["concepts"][key] == metadata
    else:
        assert detail["error_code"] == search["error_code"] == "privacy_blocked"


@pytest.mark.parametrize("database", ["mimic_iv", "eicu", "hirid", "aumc", "sic"])
def test_packaged_discovery_sha_version(ctx, database):
    ctx = replace(ctx, config=EngineConfig(engine="pi"), source={"database": database})
    key = "crrt_mode_input"
    version = resources.registered_definition(key).definition_version
    detail = dispatch("pe_concepts_get", {"key": key}, ctx)
    assert detail["status"] == "ok"
    assert detail["data"]["definition_version"] == version
    for query in ("crrt", "input"):
        result = dispatch("pe_concepts_search", {"query": query}, ctx)
        assert result["status"] == "ok"
        assert result["data"]["concepts"][key]["definition_version"] == version


@pytest.mark.parametrize(
    "shape", ["results", "extra", "table", "arbitrary", "raw_key", "get", "native_search", "native_sha"]
)
def test_discovery_version_requires_registered_discovery_source(ctx, shape):
    ctx = replace(ctx, config=EngineConfig(engine="pi"), source={"database": "mimic_iv"})
    key = "kdigo_creatinine_input"
    record = tools_data._definition_row(tools_data._profile(ctx), key)
    assert record["definition_version"] == "2026-08-20"
    sha_key = "crrt_mode_input"
    sha_record = tools_data._definition_row(tools_data._profile(ctx), sha_key)
    payloads = {
        "native_search": {"estimates": [], "tables": [], "database": "mimic_iv", "concepts": {key: record}},
        "native_sha": {"estimates": [], "tables": [], "key": sha_key, "database": "mimic_iv", "variants": [], **sha_record},
        "results": {"n": 100, "p_value": 0.01, "results": {key: record}},
        "extra": {"estimates": [], "tables": [], "extra": {key: record}},
        "table": {"columns": ["group", "n"], "rows": [["A", 50]], key: record},
        "arbitrary": {"arbitrary": {key.upper(): record}},
        "raw_key": {"database": "mimic_iv", "concepts": {key.upper(): record}},
        "get": {"key": key, "database": "mimic_iv", "variants": [], "n": 100, **record},
    }
    result, decision = guard.guard_output({"status": "ok", "data": payloads[shape]}, ctx)
    assert decision == "blocked"
    assert result["error_code"] == ("privacy_blocked" if shape == "native_sha" else "timestamp_blocked")


@pytest.mark.parametrize("database", ["mimic_iv", "eicu", "hirid", "aumc", "sic"])
def test_discovery_outcomes_dispatch(ctx, database):
    ctx = replace(ctx, config=EngineConfig(engine="pi"), source={"database": database})
    result = dispatch("pe_data_outcomes", {}, ctx)
    assert (result["status"], result["guard"]) == ("ok", "passed")
    assert result["data"]["outcomes"]


@pytest.mark.parametrize("poison", ["2142-05-14", 5, "stay_30000001"])
def test_discovery_outcomes_blocks_unregistered_versions(ctx, monkeypatch, poison):
    ctx = replace(ctx, config=EngineConfig(engine="pi"), source={"database": "mimic_iv"})
    definition_row = tools_data._definition_row
    monkeypatch.setattr(
        tools_data, "_definition_row",
        lambda profile, key: definition_row(profile, key) | {"definition_version": poison},
    )
    result = dispatch("pe_data_outcomes", {}, ctx)
    assert (result["status"], result["guard"], result["error_code"]) == ("error", "blocked", "privacy_blocked")


@pytest.mark.parametrize("overrides", [{}, {"sofa2": 5}, {"unregistered": None}])
def test_discovery_versions_mapping_is_checked_per_entry(ctx, monkeypatch, overrides):
    ctx = replace(ctx, config=EngineConfig(engine="pi"), source={"database": "mimic_iv"})
    key = "crrt_mode_input"
    definition_row = tools_data._definition_row
    versions = {key: resources.registered_definition(key).definition_version, "sofa2": resources.registered_definition("sofa2").definition_version, **overrides}
    monkeypatch.setattr(
        tools_data, "_definition_row",
        lambda profile, key: definition_row(profile, key) | {"definition_versions": versions},
    )
    result = dispatch("pe_concepts_get", {"key": key}, ctx)
    if overrides:
        assert result["guard"] == "blocked"
    else:
        assert result["guard"] == "passed"
        assert result["data"]["definition_versions"] == versions


def test_discovery_version_choices_require_exact_registered_metadata(ctx):
    from copy import deepcopy

    from easyicu.api.concepts import registered_definition_versions
    from easyicu.pi_engine.guard import guard_output

    versions = registered_definition_versions("sep3", "miiv")
    assert versions
    data = {
        "key": "sep3",
        "database": "miiv",
        "available": True,
        "definition_versions_parameter": "ConceptColumn.definition_versions",
        "definition_versions": versions,
    }
    payload = {"status": "ok", "data": data, "files": [], b"pi": ":"}
    result, decision = guard_output(payload, ctx)
    assert decision != "blocked"
    assert result["data"]["definition_versions"] == versions

    forged = deepcopy(payload)
    forged["data"]["definition_versions"][next(iter(versions))]["definition_id"] = (
        "forged"
    )
    result, decision = guard_output(forged, ctx)
    assert decision == "blocked"
    assert result["error_code"] == "privacy_blocked"

    unmarked = deepcopy(payload)
    del unmarked[b"pi"]
    result, decision = guard_output(unmarked, ctx)
    assert decision == "blocked"
    assert result["error_code"] == "privacy_blocked"
