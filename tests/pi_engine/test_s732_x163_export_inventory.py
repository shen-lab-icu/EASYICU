"""Synthetic coverage of the export inventory's content checks."""

import json
from io import BytesIO

import pytest
from PIL import Image, PngImagePlugin

from easyicu.pi_engine.export_scan import scan_export_bytes
from easyicu.pi_engine.sandbox import _scan_text
from tests.pi_engine.test_s732_x163_export_scan import _export, _setup, db, m1

MRN = "48213377"
DATE = "2131-03-14 08:15"
NOW = "2026-11-30T01:00:00Z"
MD = "manuscript/manuscript.md"
BIB = "manuscript/references.bib"
LOG = "receipts/run.log"
RECEIPT, REP = "receipts/run_receipt.json", "results/replication/abcdefghijklmnop.json"
ROWS = "88.0, 65.2\n92.1, 70.4\n101.3, 58.9\n"
TABLE = "| bed | hr | map |\n|---|---|---|\n| a | 88 | 65 |\n| b | 92 | 70 |\n| c | 101 | 58 |"
REP_ROWS = [{"stay_id": i, "admittime": DATE, "hr": 80 + i} for i in range(3)]
BIB_LEAK = f"@article{{a, pmid = {{26903338}}, note = {{MRN {MRN} admitted {DATE}}}}}"


@pytest.mark.parametrize(
    ("path", "body"),
    [
        (MD, f"Patient MRN {MRN} was enrolled."),
        (MD, f"First admission on {DATE}."),
        (MD, TABLE),
        (BIB, BIB_LEAK),
        (BIB, f"@article{{a, title = {{PMID: {MRN}}}}}"),
        (LOG, f"subject_id={MRN} admittime={DATE}:00"),
        (LOG, ROWS),
        (RECEIPT, {"started_at": NOW, "admittime": DATE, "stay_id": 30012345}),
        (RECEIPT, {"extra": {"started_at": NOW}}),
        (RECEIPT, {"tools_called": {"ts": NOW}}),
        (REP, {"rows": REP_ROWS}),
        (REP, {"observations": [[88.0, 65.2], [92.1, 70.4]]}),
        (REP, [{"hr": 88, "map": 65}, {"hr": 92, "map": 70}]),
        (REP, {"nested": {"hr": [88, 92], "map": [65, 70]}}),
        (REP, {"nested": {"group": ["A", "B"], "n": [5, 30]}}),
        (REP, {"nested": {"group": ["A"], "n": [20, 30]}}),
        (RECEIPT, {"tools_called": [{"hr": 88, "map": 65}, {"hr": 92, "map": 70}]}),
        (REP, {"columns": ["group", "n"], "rows": [["A", 5], ["B", 30]]}),
        (REP, {"primary": {"deaths": 3}}),
        (REP, {"events_treated": 4}),
        (RECEIPT, '{"started_at": "safe", "started_at": "again"}'),
        (REP, '{"primary":'),
    ],
)
def test_inventory_refuses_before_certification(tmp_path, path, body):
    ctx = _setup(tmp_path)
    artifact = tmp_path / path
    artifact.parent.mkdir(parents=True, exist_ok=True)
    text = body if isinstance(body, str) else json.dumps(body)
    prefix = m1.COMPLETE_MANUSCRIPT + "\n" if path == MD else ""
    artifact.write_text(prefix + text + "\n")
    result, files = _export(ctx)
    assert result["status"] == "error" and not files
    assert not (tmp_path / "deliverables/result_tables.json").exists()


@pytest.mark.parametrize(
    ("path", "small"), [(MD, "Only 5 patients died."), (LOG, "cohort n=5")]
)
def test_numeric_rows_do_not_mask_small_cells(path, small):
    body = ROWS + small
    assert {"row_like", "small_cell"} <= set(_scan_text(body, ".txt", 10))
    assert scan_export_bytes(body.encode(), 10, path) == "export_small_cell_blocked"


def test_valid_citations_and_receipt_metadata(tmp_path):
    ctx = _setup(tmp_path)
    (tmp_path / MD).write_text(m1.COMPLETE_MANUSCRIPT + "\nSee PMID: 26903338.\n")
    (tmp_path / BIB).write_text("@article{a, note={PMID: 26903338}}\n")
    (tmp_path / "receipts").mkdir(exist_ok=True)
    receipt = {
        "started_at": NOW,
        "tools_called": [{"tool": "pe_export", "ts": NOW}],
        "deliverables": [{"path": MD, "bytes": 120}],
        "validator_findings": [{"severity": "warning", "code": "open_item"}],
    }
    (tmp_path / RECEIPT).write_text(json.dumps(receipt))
    result, files = _export(ctx)
    assert result["status"] == "ok" and {MD, BIB, RECEIPT} <= files.keys()


@pytest.mark.parametrize(
    "body",
    [
        {"nested": [{"group": "A", "n": 20}, {"group": "B", "n": 30}]},
        {"nested": {"group": ["A", "B"], "n": [20, 30]}},
        {"effect": {"ci": [1.1, 1.6]}, "labels": ["Low risk", "High-risk group"]},
    ],
)
def test_valid_aggregate_json_orientations(tmp_path, body):
    ctx = _setup(tmp_path)
    artifact = tmp_path / REP
    artifact.parent.mkdir(parents=True)
    artifact.write_text(json.dumps(body))
    result, files = _export(ctx)
    assert result["status"] == "ok" and REP in files


@pytest.mark.parametrize("suffix", ["jpg", "JPEG"])
def test_jpeg_has_actionable_refusal(tmp_path, suffix):
    ctx = _setup(tmp_path)
    (tmp_path / "figures").mkdir()
    figure = f"figures/summary.{suffix}"
    Image.new("RGB", (2, 2)).save(tmp_path / figure, "JPEG")
    assert m1.record(ctx, figures=[figure]).status == "ok"
    result, files = _export(ctx)
    assert result["error_code"] == "export_jpeg_unsupported" and not files
    assert all(fmt in result["summary"] for fmt in ("PNG", "SVG", "PDF"))
    assert not (tmp_path / "deliverables/result_tables.json").exists()


def test_workspace_preflight_has_actionable_jpeg_refusal(tmp_path):
    ctx = _setup(tmp_path)
    (tmp_path / "work").mkdir()
    Image.new("RGB", (2, 2)).save(tmp_path / "work/summary.jpeg")
    result, files = _export(ctx)
    assert result["error_code"] == "export_jpeg_unsupported" and not files
    assert all(fmt in result["summary"] for fmt in ("PNG", "SVG", "PDF"))


@pytest.mark.xfail(
    strict=True, reason="P2 follow-up for PNG ancillary chunk allow-list"
)
def test_private_png_chunk_is_refused():
    out = BytesIO()
    info = PngImagePlugin.PngInfo()
    info.add(b"ruBy", ROWS.encode())
    Image.new("RGB", (2, 2)).save(out, "PNG", pnginfo=info)
    assert scan_export_bytes(out.getvalue(), 10, "figures/a.png")


@pytest.mark.xfail(
    strict=True, reason="P2 follow-up for PDF embedded files and actions"
)
def test_embedded_pdf_file_is_refused():
    with pytest.importorskip("pymupdf").open() as doc:
        doc.new_page().insert_text((72, 72), "Manuscript")
        doc.embfile_add("rows.csv", ROWS.encode())
        assert scan_export_bytes(doc.tobytes(), 10, "manuscript/manuscript.pdf")


def test_numeric_lineage_labels_are_refused(tmp_path):
    (tmp_path / "guard.jsonl").write_text('{"tool":"pe_data_extract","status":"ok"}\n')
    output = tmp_path / "lineage.jsonl"
    assert db._write_lineage(tmp_path, tmp_path / "none.py", output)
    assert scan_export_bytes(output.read_bytes(), 10, output.name) is None
    record = json.loads(output.read_bytes())
    record["concept"] = [f"{80 + i}.{i}" for i in range(40)]
    with pytest.raises(ValueError):
        scan_export_bytes(json.dumps(record).encode(), 10, output.name)
