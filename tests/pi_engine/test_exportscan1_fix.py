import hashlib
import json
from pathlib import Path
import sys

import fitz
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/pi_engine"))
import deliverables_bridge as db  # noqa: E402
import gateway_pi  # noqa: E402
import launch_pi  # noqa: E402
import sandbox_pi  # noqa: E402

_CERT, _WHY = db._CERTIFIED, "deliverable_unverified"
_ALL = (*[Path(r).name for r in _CERT], "analysis.py", "run.log")
_S = dict.fromkeys(db.REQUIRED_S2432_SECTIONS, {}) | {"cohort_flow": [{"n": 30}]}
_s24 = sandbox_pi.import_s2432


def _seed(run: Path, cert: bool = True, raw=None) -> Path:
    w, s = run / "work", hashlib.sha256
    [(w / d).mkdir(parents=True) for d in ("manuscript", "receipts", "deliverables")]
    with fitz.open() as d:
        d.new_page().insert_text((72, 72), "ok")
        d.save(w / _CERT[0])
    (w / _CERT[1]).write_text("@article{s,year={2026}}\n")
    (w / _CERT[2]).write_text(json.dumps(_S))
    if cert:
        e = [{"path": k, "sha256": s((w / k).read_bytes()).hexdigest()} for k in _CERT]
        fs = e + raw if isinstance(raw, list) else (e if raw is None else raw)
        (w / "receipts/deliverables.json").write_text(json.dumps({"files": fs}))
    return w


@pytest.mark.parametrize("mode", ["tampered", "preplaced"])
def test_withheld_removed_and_not_collected(tmp_path: Path, mode: str):
    w, d = _seed(tmp_path, mode == "tampered"), tmp_path / "work/deliverables"
    (tmp_path / "stage.json").write_text('{"qid":"DE1","arm":"pi","db":"miiv"}')
    if mode == "tampered":
        (d / "result_tables.json").write_text(json.dumps({**_S, "outcomes": {"a": 1}}))
    else:
        [(d / Path(r).name).write_bytes((w / r).read_bytes()) for r in _CERT[:2]]
    res = db.bridge_deliverables(tmp_path, {}, {})
    chk = ("result_tables.json",) if mode == "tampered" else _ALL[:3]
    assert all(not res[n] and not (d / n).exists() for n in chk)
    assert all(res["withheld"][n] == _WHY for n in chk)
    assert not _s24("collect").collect_run(tmp_path)["five_artifacts_valid"]


@pytest.mark.parametrize("target", ["work", "deliverables"])
def test_symlinked_ancestors_withhold_all(tmp_path: Path, target: str):
    ext, run = tmp_path / "ext", tmp_path / "run"
    w = _seed(tmp_path / "s" if target == "work" else run)
    link = (run / "work") if target == "work" else (w / "deliverables")
    link.parent.mkdir(exist_ok=True)
    (w if target == "work" else link).rename(ext)
    link.symlink_to(ext)
    snap = {p.name: p.read_bytes() for p in ext.rglob("*") if p.is_file()}
    res = db.bridge_deliverables(run, {}, {})
    assert res["next_action"] and all(res["withheld"][k] == _WHY for k in _ALL)
    assert {p.name: p.read_bytes() for p in ext.rglob("*") if p.is_file()} == snap


def test_destination_swapped_to_symlink_no_redirect(tmp_path: Path, monkeypatch):
    w, out = _seed(tmp_path), tmp_path / "secret.txt"
    out.write_bytes(b"SECRET")
    dst, real = w / "deliverables/manuscript.pdf", hashlib.sha256

    def _swap(data=b""):
        if not dst.exists() and not dst.is_symlink() and data.startswith(b"%PDF"):
            dst.symlink_to(out)
        return real(data)

    monkeypatch.setattr(db.hashlib, "sha256", _swap)
    db.bridge_deliverables(tmp_path, {}, {})
    assert out.read_bytes() == b"SECRET" and not dst.is_symlink()


def test_tainted_receipts_fail_closed(tmp_path: Path):
    bad = [[{"path": p, "sha256": "a" * 64}] for p in ("../../o", "/etc/p", _CERT[0])]
    bad += [[{"path": "manuscript/x", "sha256": "x"}], ["x"], "x"]
    for i, raw in enumerate(bad):
        d = _seed(tmp_path / f"c{i}", raw=raw) / "deliverables"
        res = db.bridge_deliverables(tmp_path / f"c{i}", {}, {})
        assert all(res["withheld"][n] == _WHY for n in _ALL[:3])
        assert not any((d / n).exists() for n in _ALL[:3])


def test_launch_pi_records_withheld_in_receipt(tmp_path: Path, monkeypatch):
    run, m = tmp_path / "pi-DE1-wh", monkeypatch.setattr
    m(launch_pi, "private_root", lambda _p: True)
    m(_s24("launch"), "cpu_slot", lambda: [0])
    m(launch_pi.os, "sched_setaffinity", lambda *a: None)
    m(gateway_pi, "build_rounds", lambda _t: [("pe_data_describe", {})])
    launch_pi.run_engine_pi("DE1", run, stub=True, synthetic=True, skip_collect=True)
    rec = json.loads((run / "work/receipts/run_receipt.json").read_text())
    assert rec["withheld"]["result_tables.json"] == _WHY and rec["next_action"]
