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
