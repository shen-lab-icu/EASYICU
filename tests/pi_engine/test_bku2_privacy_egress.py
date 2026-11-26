from __future__ import annotations

import datetime as dt
import struct
import zlib
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from easyicu.pi_engine import guard
from easyicu.pi_engine.contracts import EngineConfig, ToolContext


@pytest.fixture
def ctx(tmp_path: Path) -> ToolContext:
    return ToolContext("s", "r", tmp_path, {}, EngineConfig(), tmp_path / "g.jsonl")


def _g(ctx: ToolContext, data: dict) -> tuple[dict, str]:
    p = {"status": "ok", "summary": "Aggregate.", "data": data}
    return guard.guard_output(p, ctx)


def _png(path: Path, kind: bytes, data: bytes) -> Path:
    def ck(k: bytes, d: bytes) -> bytes:
        crc = zlib.crc32(k + d) & 0xFFFFFFFF
        return struct.pack(">I", len(d)) + k + d + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = ck(b"IDAT", zlib.compress(b"\x00\xff\xff\xff"))
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + ck(b"IHDR", ihdr)
        + idat
        + ck(kind, data)
        + ck(b"IEND", b"")
    )
    return path


def _mpl(path: Path, title: str) -> Path:
    fig, ax = plt.subplots()
    ax.bar(["A", "B"], [40, 60])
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
    r = t_out["data"]["rows"]
    assert (
        t_st == "redacted"
        and r[0] == ["A", "<10", None]
        and r[1] == ["B", "suppressed", None]
    )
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
def test_blocks_calendar_timestamps_and_time_columns(
    ctx: ToolContext, payload: dict
) -> None:
    out, st = _g(ctx, payload)
    assert st == "blocked" and out["error_code"] == "timestamp_blocked"


def test_allows_relative_time_and_landmark_metadata(ctx: ToolContext) -> None:
    lm = {"time_origin": "icu_landmark", "time_columns": {"h": "hours"}, "n": 50}
    for data in ({"time": 24.0, "n": 50}, lm):
        out, st = _g(ctx, data)
        assert st == "passed" and out["data"] == data


def test_scan_figure_file_blocks_unsafe_and_malformed_figures(tmp_path: Path) -> None:
    for s in ("stay_id=12345", "cohort n=3", "2142-05-14T08:15:00"):
        assert guard.scan_text_lines([s])
    svg = tmp_path / "b.svg"
    svg.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"><text>stay_id=12345</text></svg>'
    )
    (tmp_path / "r.tiff").write_bytes(b"II*\x00")
    (tmp_path / "c.png").write_bytes(b"not-a-png")
    z = b"k\x00\x00" + zlib.compress(b"n=3")
    bad = [
        svg,
        _mpl(tmp_path / "s.svg", "Subgroup n=3"),
        _png(tmp_path / "b.png", b"tEXt", b"k\x00stay_id=12345"),
        _png(tmp_path / "z.png", b"zTXt", z),
        _mpl(tmp_path / "b.pdf", "Cohort stay_id=12345"),
        _mpl(tmp_path / "s.pdf", "Subgroup n=3"),
        tmp_path / "missing.svg",
        tmp_path / "r.tiff",
        tmp_path / "c.png",
    ]
    assert all(guard.scan_figure_file(p) for p in bad)


def test_scan_figure_file_allows_clean_svg_png_pdf(tmp_path: Path) -> None:
    assert guard.scan_text_lines(["Aggregate cohort (n=120, n=<10), HR=1.42"]) == []
    for ext in ("svg", "png", "pdf"):
        p = _mpl(tmp_path / f"ok.{ext}", "Aggregate (n=120, n=<10)")
        assert guard.scan_figure_file(p) == []


@pytest.mark.parametrize("r", [10, 1])
def test_complementary_suppression_all_shapes(tmp_path: Path, r: int) -> None:
    c = ToolContext("s", "r", tmp_path, {}, EngineConfig(round_to=r), tmp_path / "g")
    a, b = {"n": 5, "rate": 0.05}, {"n": 95, "rate": 0.95}
    t = {"n": 100, "rate": 1.0}
    d = _g(c, {"aggregates": {"A": a, "B": b, "Total": t}})[0]["data"]
    assert d["aggregates"]["B"] == {"n": "suppressed"}
    g = _g(c, {"n": 100, "groups": [{"label": "A", **a}, {"label": "B", **b}]})[0]
    assert g["data"]["groups"][1] == {"label": "B", "n": "suppressed"}
    tb = {"columns": ["group", "n", "rate"], "rows": [["A", 5, 0.05], ["B", 95, 0.95]]}
    tr = _g(c, {"n": 100, "table": tb})[0]["data"]["table"]["rows"]
    assert tr[1] == ["B", "suppressed", None]
    es = [{"id": f"m1_{k}", "model_id": "m1", **x} for k, x in zip("abt", (a, b, t))]
    be = _g(c, {"estimates": es, "tables": []})[0]["data"]["estimates"][1]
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
    ds = ("2142-05-14", "14/05/2142", "05/14/2024 08:15", "2142/05/14")
    ep = (1700000000, 1700000000000, 1700000000000000000)
    tk = ("admission_time", "measurement_time", "death_time_utc", "ts")
    bad = [{"columns": ["group", "note", "n"], "rows": [["A", "2142-05-14", 50]]}]
    bad += [{"note": v, "n": 50} for v in ds] + [{"ts_val": v, "n": 50} for v in ep]
    bad += [{"event_time": "2142-05-14", "n": 50}, *[{k: 12, "n": 50} for k in tk]]
    for p in bad:
        o, s = _g(ctx, p)
        assert s == "blocked" and o["error_code"] == "timestamp_blocked"


def test_allows_relative_windows_and_clinical_values(ctx: ToolContext) -> None:
    ok = [
        {"start_time_hours": 0.0, "end_time_hours": 24.0, "n": 100},
        {"start_time_h": 0.0, "end_time_h": 24.0, "time_to_event_h": 12.5, "n": 100},
        {"window_start_time": 0.0, "window_end_time": 24.0, "lag_days": 2, "n": 100},
        {"date_range": "2008-2019", "cohort_period": "2008-2019", "n": 200000},
        {"columns": ["group", "time", "survival", "n"], "rows": [["A", 0, 1.0, 50]]},
    ]
    for d in ok:
        assert _g(ctx, d)[1] == "passed" and _g(ctx, d)[0]["data"] == d


def test_scan_figure_truncated_and_corrupt_pdf(tmp_path: Path) -> None:
    import pymupdf

    full = _mpl(tmp_path / "full.pdf", "Subject 999001")
    b = full.read_bytes()
    (tr := tmp_path / "t.pdf").write_bytes(b[: len(b) // 2])
    enc = tmp_path / "e.pdf"
    with pymupdf.open(full) as doc:
        doc.save(enc, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="u")
    (emp := tmp_path / "z.pdf").write_bytes(b"")
    assert all(guard.scan_figure_file(p) == ["unsafe_artifact"] for p in (tr, enc, emp))


def test_scan_figure_bypasses_blocked(tmp_path: Path) -> None:
    for s in ("2142-05-14", "14/05/2142", "event_time=12"):
        assert "timestamp_blocked" in guard.scan_text_lines([s])
    dup = _png(tmp_path / "dup.png", b"tEXt", b"Comment\x00stay_id=12345 n=3")
    c2 = b"Comment\x00clean"
    crc = struct.pack(">I", zlib.crc32(b"tEXt" + c2) & 0xFFFFFFFF)
    b0 = dup.read_bytes()
    dup.write_bytes(b0[:-12] + struct.pack(">I", 13) + b"tEXt" + c2 + crc + b0[-12:])
    assert {"identifier_key", "small_cell"} <= set(guard.scan_figure_file(dup))
    svgs = [
        ("<text><tspan>n</tspan><tspan>=3</tspan></text>", {"small_cell"}),
        ("<text>n_events=3, at_risk=4</text>", {"small_cell"}),
        ("<g id='stay_id_999001' aria-label='n=3'/>", {"identifier_key", "small_cell"}),
        ("<style>/* stay_id=999001 n=3 */</style>", {"identifier_key", "small_cell"}),
        ("<text>Admitted 2142-05-14</text>", {"timestamp_blocked"}),
    ]
    for i, (frag, want) in enumerate(svgs):
        p = tmp_path / f"v{i}.svg"
        p.write_text(f"<svg xmlns='http://www.w3.org/2000/svg'>{frag}</svg>")
        assert want <= set(guard.scan_figure_file(p))
    assert "small_cell" in guard.scan_figure_file(
        _mpl(tmp_path / "n.pdf", "n_events=3")
    )
    pdf2 = _mpl(tmp_path / "d.pdf", "2142-05-14")
    assert "timestamp_blocked" in guard.scan_figure_file(pdf2)


def test_large_cohort_count_and_typed_figure_refusal(tmp_path: Path) -> None:
    clean = _mpl(tmp_path / "eicu.svg", "eICU Cohort (n=150000, 2014-2015)")
    assert guard.scan_figure_file(clean) == []
    assert guard.guard_figure_file(clean)[1] == "passed"
    bad = tmp_path / "b.svg"
    bad.write_text("<svg xmlns='http://www.w3.org/2000/svg'><text>n=3</text></svg>")
    res, st = guard.guard_figure_file(bad)
    assert st == "blocked" and res["forward_action"] and "small_cell" in res["reasons"]
