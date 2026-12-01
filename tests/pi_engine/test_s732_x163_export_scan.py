import hashlib
import json
import os
import signal
import sys
from pathlib import Path

from PIL import Image, PngImagePlugin

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.export_scan import scan_export_workspace
from easyicu.pi_engine.guard import guard_output
from easyicu.pi_engine.registry import dispatch
from tests.pi_engine import test_m1c_results as m1

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/pi_engine"))
import deliverables_bridge as db  # noqa: E402


def _timed(fn):
    old = signal.signal(signal.SIGALRM, lambda *_: 1 / 0)
    signal.alarm(2)
    try:
        return fn()
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def _setup(ws: Path, mc: int = 10) -> ToolContext:
    ws.mkdir(parents=True, exist_ok=True)
    ctx = ToolContext("s", "r", ws, {}, EngineConfig(engine="pi", min_cell=mc), ws / "g")
    assert m1.record(ctx, estimates=[m1.ESTIMATE]).status == "ok"
    m1.stub_deliverables(ctx)
    (ws / "manuscript/manuscript.md").write_text(m1.COMPLETE_MANUSCRIPT)
    return ctx


def _refused(ctx: ToolContext, code: str, bad=()):
    res = _timed(lambda: m1.call(ctx, "pe_export_package"))
    assert res.status == "error" and res.error_code == code
    assert not (ctx.workspace / "deliverables/result_tables.json").exists()
    assert not (ctx.workspace / "receipts/deliverables.json").exists()
    blob = json.dumps(res.model_dump())
    assert all(tok not in blob for tok in (str(ctx.workspace), "/", *bad))
    out, status = guard_output(res.model_dump(), ctx)
    assert status == "passed" and out["error_code"] == code


def _link(ws: Path, target: Path, dir_link: bool, name: str = "r.csv"):
    if dir_link:
        return (ws / "work").symlink_to(target)
    (ws / "work").mkdir()
    (ws / "work" / name).symlink_to(target)


def test_work_symlink_small_cell_csv_blocked(tmp_path: Path):
    for mode, body, mc in (
        ("file", "group,n,mean\nA,5,1.2\nB,40,2.3\n", 10),
        ("dir", "group,n\nA,5\nB,30\n", 10),
        ("floor", "group,n\nA,12\nB,30\n", 15),
        ("float", "group,n\nA,5.0\nB,30\n", 10),
    ):
        ctx = _setup(tmp_path / mode, mc)
        (st := ctx.workspace / "staged").mkdir()
        (st / "small.csv").write_text(body)
        _link(ctx.workspace, st if mode == "dir" else st / "small.csv", mode == "dir")
        _refused(ctx, "export_small_cell_blocked", ("5", "1.2", "small.csv"))


def test_work_symlink_escape_refused(tmp_path: Path):
    (out := tmp_path / "outside").mkdir()
    (out / "ok.csv").write_text("group,n\nA,30\nB,40\n")
    for dir_link in (False, True):
        ctx = _setup(tmp_path / f"ws_{dir_link}")
        _link(ctx.workspace, out if dir_link else out / "ok.csv", dir_link, "e.csv")
        _refused(ctx, "export_symlink_escape", ("outside", "ok.csv", "30"))


def test_work_symlink_loop_and_dangling_refused(tmp_path: Path):
    for kind, pairs in (
        ("self", [("l.csv", "l.csv")]),
        ("two", [("a.csv", "b.csv"), ("b.csv", "a.csv")]),
        ("dir", [("up", "..")]),
        ("dangling", [("d.csv", "missing.csv")]),
    ):
        ctx = _setup(tmp_path / kind)
        (w := ctx.workspace / "work").mkdir()
        for src, dst in pairs:
            (w / src).symlink_to(dst)
        _refused(ctx, "export_symlink_invalid", ("missing.csv", "l.csv"))


def test_work_fifo_and_nonregular_refused(tmp_path: Path):
    for kind in ("fifo", "link_fifo", "hardlink"):
        ctx = _setup(tmp_path / kind)
        (w := ctx.workspace / "work").mkdir()
        if kind == "fifo":
            os.mkfifo(w / "p.csv")
        elif kind == "link_fifo":
            (st := ctx.workspace / "staged").mkdir()
            os.mkfifo(st / "p.csv")
            (w / "l.csv").symlink_to(st / "p.csv")
        else:
            source = tmp_path / "external.csv"
            source.write_text("group,n\nA,30\n")
            os.link(source, w / "p.csv")
        _refused(ctx, "export_nonregular_file", ("p.csv", "external.csv"))


def test_valid_large_cell_export_and_plain(tmp_path: Path):
    for mode in ("plain", "file", "dir"):
        ctx = _setup(tmp_path / mode)
        (st := ctx.workspace / ("work" if mode == "plain" else "staged")).mkdir()
        (st / "ok.csv").write_text("group,n,mean-score\nA,20,1.2\nB,30,1.8\n")
        if mode == "plain":
            (deliv := ctx.workspace / "deliverables").mkdir()
            (deliv / "run.log").write_text("Aggregate export completed.\n")
        else:
            _link(ctx.workspace, st if mode == "dir" else st / "ok.csv", mode == "dir")
        assert all(dispatch("pe_export_package", {}, ctx)["status"] == "ok" for _ in range(2))
        assert (ctx.workspace / "receipts/deliverables.json").is_file()


def test_direct_scanner_malformed_inputs(tmp_path: Path):
    for ws, mc in ((None, 10), (tmp_path, True), (tmp_path, 0)):
        assert scan_export_workspace(ws, mc)[0] == "export_scan_failed"  # type: ignore[arg-type]
    (tmp_path / "work").mkdir()
    for name, raw in (("bad.bin", b"\x00\xff"), ("bad.json", b'{"n":20,"n":30}'), ("none.csv", b"")):
        (bad := tmp_path / "work" / name).write_bytes(raw)
        assert scan_export_workspace(tmp_path)[0] == "export_scan_failed"
        bad.unlink()


def test_scan_deliverables_smalln_symlinks(tmp_path: Path):
    ok, bad = ('{"cohort_flow":[{"n":%d,"mean":1}]}' % n for n in (30, 5))
    for case in ("clean", "smalln", "sym_work", "sym_sib", "fifo", "dir", "sym_sub"):
        want = {"clean": "clear", "smalln": "flagged"}.get(case, "unavailable")
        run, deliv = tmp_path / case, tmp_path / case / "work/deliverables"
        deliv.mkdir(parents=True)
        (deliv / "result_tables.json").write_text(bad if case == "smalln" else ok)
        if case == "sym_work":
            (run / "work").symlink_to((run / "work").rename(tmp_path / f"{case}_ext"))
        elif case == "sym_sib":
            (lk := tmp_path / f"{case}.json").write_text(bad)
            (deliv / "leaked.json").symlink_to(lk)
        elif case == "fifo":
            os.mkfifo(deliv / "extra.json")
        elif case == "dir":
            (deliv / "dir.json").mkdir()
        elif case == "sym_sub":
            (deliv / "sub").symlink_to(tmp_path, target_is_directory=True)
        assert _timed(lambda r=run: db.scan_deliverables_smalln(r)) == want


def _export(ctx: ToolContext) -> tuple[dict, dict]:
    res = dispatch("pe_export_package", {}, ctx)
    receipt = ctx.workspace / "receipts/deliverables.json"
    files = json.loads(receipt.read_bytes())["files"] if receipt.is_file() else []
    return res, {f["path"]: f["sha256"] for f in files}


def test_inventory_figures_scanned_before_writes(tmp_path: Path):
    for n in (5, 50):
        ctx = _setup(tmp_path / str(n))
        (fig := ctx.workspace / "figures/summary.png").parent.mkdir()
        (info := PngImagePlugin.PngInfo()).add_text("Description", f"Group count: n={n}")
        Image.new("RGB", (2, 2)).save(fig, pnginfo=info)
        res, files = _export(ctx)
        if n == 5:
            assert res["error_code"] == "export_small_cell_blocked" and not files
            assert not (ctx.workspace / "deliverables/result_tables.json").exists()
        else:  # Certified digest is computed from the scanned bytes.
            assert files["figures/summary.png"] == hashlib.sha256(fig.read_bytes()).hexdigest()
    ctx = _setup(tmp_path / "parent")
    (tmp_path / "outside").mkdir()
    (ctx.workspace / "receipts").symlink_to(tmp_path / "outside", target_is_directory=True)
    assert dispatch("pe_export_package", {}, ctx)["status"] == "error"
    assert not (ctx.workspace / "deliverables/result_tables.json").exists()


def test_manuscript_inventory_small_cell_and_citation_ids(tmp_path: Path):
    for case, rel, body, code in (
        ("prose", "manuscript/manuscript.md", m1.COMPLETE_MANUSCRIPT + "Only 5 patients died.\n", "export_small_cell_blocked"),
        ("pdf", "manuscript/manuscript.pdf", "% n=5\n", "export_small_cell_blocked"),
        ("pmid", "manuscript/references.bib", "@article{a, pmid = {26903338}}\n", None),
    ):
        ctx = _setup(tmp_path / case)
        (ctx.workspace / rel).write_text(body)
        res, files = _export(ctx)
        assert res.get("error_code") == code and bool(files) == (code is None)


def test_linked_jsonl_uses_structured_count_checks(tmp_path: Path):
    doc = json.dumps({"columns": ["group", "n"], "rows": [["A", 5], ["B", 30]]})
    lineage = {"tool": "pe_data_extract", "status": "ok", "arguments": {"concepts": [
        {"key": "lactate", "window": {"start_hours": 0, "end_hours": 24}, "aggregation": "max"}]}}
    (run := tmp_path / "bridge").mkdir()
    (run / "guard.jsonl").write_text(json.dumps(lineage) + "\n")
    assert db._write_lineage(run, run / "none.py", run / "lineage.jsonl")
    record = (run / "lineage.jsonl").read_text()
    for case, body, code in (
        ("json", doc, "export_small_cell_blocked"),
        ("jsonl", doc + "\n", "export_small_cell_blocked"),
        ("large", doc.replace("5]", "15]") + "\n" + doc.replace("5]", "45]"), None),
        ("lineage", record, None),
        ("lineage_n", record.replace('"status"', '"n": 5, "status"'), "export_scan_failed"),
        ("lineage_win", record.replace('"end_hours": 24', '"n": 5'), "export_scan_failed"),
        ("blank", doc.replace("5]", "15]") + "\n\n", "export_scan_failed"),
    ):
        ctx = _setup(tmp_path / case)
        (st := ctx.workspace / "staged").mkdir()
        (st / f"t.{case[:4] if case == 'json' else 'jsonl'}").write_text(body)
        _link(ctx.workspace, st, True)
        res, files = _export(ctx)
        assert res.get("error_code") == code and bool(files) == (code is None), case


def test_typed_inventory_records_keep_small_cell_scan(tmp_path: Path):
    from easyicu.pi_engine.replication_artifacts import ReplicationReport

    eff = {"n": 120, "estimate": 1.3, "ci_low": 1.1, "ci_high": 1.6, "measure": "OR"}
    rep = ReplicationReport(
        primary_database="miiv", primary_term="x", method="logistic", primary=eff,
        databases={"eicu": {"status": "replicated_estimate", **eff},
                   "aumc": {"status": "source_unavailable", "reason": "absent"}},
        pooled={"databases_pooled": 1},
        concordance={"verdict": "insufficient", "direction_agreement": None, "ci_overlap": None},
    )
    receipt = '{"started_at": "2026-11-30T01:00:00Z", "tools_called": {"pe_data_describe": 3}}'
    for case, rel, body, code in (
        ("replication", "results/replication/abcdefghijklmnop.json", rep.model_dump_json(), None),
        ("receipt", "receipts/run_receipt.json", receipt, None),
        ("receipt_small", "receipts/run.log", "cohort n=5\n", "export_small_cell_blocked"),
    ):
        ctx = _setup(tmp_path / case)
        (path := ctx.workspace / rel).parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
        res, files = _export(ctx)
        assert res.get("error_code") == code and (rel in files) == (code is None), case
