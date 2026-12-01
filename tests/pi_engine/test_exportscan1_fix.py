import hashlib
import json
import os
from pathlib import Path
import signal
import sys
from importlib import import_module

import fitz
import pytest
from tests.support import pi_launch
from tests.support.pi_launch import private_pi_tmp_path as private_pi_tmp_path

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


def _invalidate_receipt(work: Path, mode: str) -> None:
    receipt = work / "receipts/deliverables.json"
    if mode == "missing":
        receipt.unlink(missing_ok=True)
    else:
        receipt.write_text('{"files":[{"path":"../escape","sha256":"invalid"}]}')


@pytest.mark.parametrize("mode", ["missing", "tainted"])
def test_withholds_foreign_artifacts_and_only_removes_owned(tmp_path: Path, mode: str):
    foreign_run, owned_run = tmp_path / "foreign", tmp_path / "owned"
    foreign, owned = _seed(foreign_run), _seed(owned_run)
    for relative in _CERT[:2]:
        (foreign / "deliverables" / Path(relative).name).write_bytes((foreign / relative).read_bytes())
    (foreign / "deliverables/analysis.py").write_text("pass\n")
    (foreign / "deliverables/run.log").write_text("synthetic\n")
    before = {file.name: (file.stat().st_ino, file.read_bytes())
              for file in (foreign / "deliverables").iterdir()}
    assert set(before) == set(_ALL)
    assert all(db.bridge_deliverables(owned_run, {}, {}).get(n) for n in _ALL)

    for run, work in ((foreign_run, foreign), (owned_run, owned)):
        _invalidate_receipt(work, mode)
        res = db.bridge_deliverables(run, {}, {})
        assert all(not res[n] and res["withheld"][n] == _WHY for n in _ALL)

    assert {file.name: (file.stat().st_ino, file.read_bytes())
            for file in (foreign / "deliverables").iterdir()} == before
    assert (owned / _CERT[2]).is_file()
    assert all(not (owned / "deliverables" / n).exists() for n in set(_ALL) - {"result_tables.json"})


@pytest.mark.parametrize("change", ["replaced", "edited", "hardlinked", "changed_digest", "corrupt_provenance"])
def test_owned_artifact_is_preserved_without_matching_proof(tmp_path: Path, change: str):
    work = _seed(tmp_path)
    assert db.bridge_deliverables(tmp_path, {}, {})["analysis.py"]
    target = work / "deliverables/analysis.py"
    if change == "replaced":
        replacement = work / "replacement.py"
        replacement.write_bytes(target.read_bytes())
        replacement.replace(target)
    elif change == "edited":
        target.write_bytes(b"#" + target.read_bytes()[1:-1] + b" ")
    elif change == "hardlinked":
        os.link(target, work / "other.py")
    elif change == "changed_digest":
        provenance = tmp_path / db._PROVENANCE
        record = json.loads(provenance.read_text())
        record[target.name][-1] = "0" * 64
        provenance.write_text(json.dumps(record))
    else:
        (tmp_path / db._PROVENANCE).write_text("{")
    snapshot = target.stat().st_ino, target.read_bytes()
    _invalidate_receipt(work, "missing")
    assert not db.bridge_deliverables(tmp_path, {}, {})["analysis.py"]
    assert (target.stat().st_ino, target.read_bytes()) == snapshot


def test_digest_mismatch_preserves_foreign_results(tmp_path: Path):
    work = _seed(tmp_path)
    target = work / _CERT[2]
    data = json.dumps({**_S, "outcomes": {"synthetic": 20}})
    target.write_text(data)
    res = db.bridge_deliverables(tmp_path, {}, {})
    assert not res[target.name] and res["withheld"][target.name] == _WHY
    assert target.read_text() == data


def test_certification_does_not_replace_foreign_analysis(tmp_path: Path):
    work = _seed(tmp_path)
    target = work / "deliverables/analysis.py"
    target.write_text("# independently produced script\n")
    res = db.bridge_deliverables(tmp_path, {}, {})
    assert not res[target.name] and res["withheld"][target.name] == _WHY
    assert target.read_text() == "# independently produced script\n"


@pytest.mark.parametrize("target", ["run", "work", "deliverables"])
def test_symlinked_ancestors_withhold_all(tmp_path: Path, target: str, monkeypatch):
    ext, run = tmp_path / "ext", tmp_path / "run"
    w = _seed(run)
    link = {"run": run, "work": run / "work", "deliverables": w / "deliverables"}[target]
    link.rename(ext)
    link.symlink_to(ext)
    snap = {p.name: p.read_bytes() for p in ext.rglob("*") if p.is_file()}

    def unexpected_certification_read(_work):
        pytest.fail("Unsafe ancestors must be refused before reading the receipt")

    monkeypatch.setattr(db, "_certified_digests", unexpected_certification_read)
    res = db.bridge_deliverables(run, {}, {})
    assert res["next_action"] and set(res["withheld"].values()) == {"deliverable_path_unsafe"}
    assert set(res["withheld"]) == set(_ALL)
    assert {p.name: p.read_bytes() for p in ext.rglob("*") if p.is_file()} == snap


@pytest.mark.parametrize("target", ["work", "deliverables"])
def test_swapped_directories_refused_after_pinned_receipt_open(tmp_path: Path, monkeypatch, target: str):
    run, other = tmp_path / "run", tmp_path / "other"
    work, replacement_work = _seed(run), _seed(other)
    original = work if target == "work" else work / target
    replacement = replacement_work if target == "work" else replacement_work / target
    parked = tmp_path / "parked"
    original_receipts = (work / "receipts").stat()
    real_open = os.open
    reads = []

    def swap_on_receipt(name, *args, **kwargs):
        if Path(name).name == "deliverables.json":
            original.rename(parked)
            replacement.rename(original)
            reads.append(os.path.samestat(os.fstat(kwargs["dir_fd"]), original_receipts))
        return real_open(name, *args, **kwargs)

    monkeypatch.setattr(db.os, "open", swap_on_receipt)
    res = db.bridge_deliverables(run, {}, {})
    assert reads == [True]
    assert set(res["withheld"].values()) == {"deliverable_path_unsafe"}
    assert not any(res[n] for n in _ALL)
    assert not list(run.rglob("analysis.py")) and not list(parked.rglob("analysis.py"))


def test_destination_swapped_to_symlink_no_redirect(tmp_path: Path, monkeypatch):
    w, out = _seed(tmp_path), tmp_path / "secret.txt"
    out.write_bytes(b"SECRET")
    dst, real = w / "deliverables/manuscript.pdf", hashlib.sha256

    def _swap(data=b""):
        if not dst.exists() and not dst.is_symlink() and data.startswith(b"%PDF"):
            dst.symlink_to(out)
        return real(data)

    monkeypatch.setattr(db.hashlib, "sha256", _swap)
    res = db.bridge_deliverables(tmp_path, {}, {})
    assert out.read_bytes() == b"SECRET" and dst.is_symlink()
    assert not res[dst.name] and res["withheld"][dst.name] == _WHY


def test_tainted_receipts_fail_closed(tmp_path: Path):
    bad = [[{"path": p, "sha256": "a" * 64}] for p in ("../../o", "/etc/p", _CERT[0])]
    bad += [[{"path": "manuscript/x", "sha256": "x"}], ["x"], "x"]
    for i, raw in enumerate(bad):
        d = _seed(tmp_path / f"c{i}", raw=raw) / "deliverables"
        original = (d / "result_tables.json").read_bytes()
        res = db.bridge_deliverables(tmp_path / f"c{i}", {}, {})
        assert all(res["withheld"][n] == _WHY for n in _ALL[:3])
        assert not any((d / n).exists() for n in _ALL[:2])
        assert (d / "result_tables.json").read_bytes() == original


@pytest.mark.parametrize("raw", ["", "{", "null", '{"files":[]}', '{"files":[],"files":[]}'])
def test_incomplete_receipts_withhold_before_writing(tmp_path: Path, raw: str):
    work = _seed(tmp_path)
    (work / "receipts/deliverables.json").write_text(raw)
    res = db.bridge_deliverables(tmp_path, {}, {})
    assert res["withheld"] == dict.fromkeys(_ALL, _WHY)
    assert set(p.name for p in (work / "deliverables").iterdir()) == {"result_tables.json"}


@pytest.mark.parametrize("configured", [False, True])
def test_launcher_rejected_root_requires_private_fallback(tmp_path, monkeypatch, request, configured):
    fallback = tmp_path / "configured"
    fallback.mkdir(mode=0o700)
    monkeypatch.setattr(pi_launch, "private_root", lambda path: path != tmp_path)
    monkeypatch.setattr(Path, "home", lambda: fallback)
    if configured:
        monkeypatch.setenv("EASYICU_PI_TEST_PRIVATE_ROOT", str(fallback))
        scratch = request.getfixturevalue("private_pi_tmp_path")
        assert scratch.parent == fallback and scratch.is_dir()
    else:
        monkeypatch.delenv("EASYICU_PI_TEST_PRIVATE_ROOT", raising=False)
        with pytest.raises(pytest.fail.Exception, match="unit-owned scratch"):
            request.getfixturevalue("private_pi_tmp_path")
        assert not list(fallback.iterdir())


@pytest.mark.parametrize("mode", ["certified", "missing", "tainted", "withheld", "changed_artifact", "changed_analysis"])
def test_collection_requires_certification_and_bridge_receipt(tmp_path: Path, monkeypatch, mode: str):
    work = _seed(tmp_path)
    bridged = db.bridge_deliverables(tmp_path, {}, {})
    assert all(bridged[n] for n in _ALL)
    if mode in {"missing", "tainted"}:
        _invalidate_receipt(work, mode)
    elif mode == "changed_artifact":
        (work / _CERT[2]).write_text("{}")
    elif mode == "changed_analysis":
        (work / "deliverables/analysis.py").write_text("pass\n")
    receipt = {"engine": "pi"}
    if mode == "withheld":
        receipt["withheld"] = {"result_tables.json": _WHY}
    db.write_run_receipt(tmp_path, receipt)
    calls = []

    def collect(run):
        calls.append(run)
        return {"five_artifacts_valid": True}

    _s24("collect")
    monkeypatch.setattr(import_module("collect"), "collect_run", collect)
    result = _s24("collect").collect_run(tmp_path)
    if mode == "certified":
        assert result == {"five_artifacts_valid": True} and calls == [tmp_path]
    else:
        assert result is None and not calls
        assert db.scan_deliverables_smalln(tmp_path) == "unavailable"


def test_launch_pi_records_withheld_in_receipt(private_pi_tmp_path: Path, monkeypatch):
    run, m = private_pi_tmp_path / "pi-DE1-wh", monkeypatch.setattr
    m(_s24("launch"), "cpu_slot", lambda: [0])
    m(launch_pi.os, "sched_setaffinity", lambda *a: None)
    m(gateway_pi, "build_rounds", lambda _t: [("pe_data_describe", {})])
    launch_pi.run_engine_pi("DE1", run, stub=True, synthetic=True)
    rec = json.loads((run / "work/receipts/run_receipt.json").read_text())
    assert rec["withheld"]["result_tables.json"] == _WHY and rec["next_action"]
    assert not (run / "collect.json").exists()
    assert json.loads((run / "meter.json").read_text())["small_cells"] == "unavailable"


@pytest.mark.parametrize("kind", ["src", "dst", "read"])
def test_fifo_never_blocks_and_withholds(tmp_path: Path, kind: str):
    t = _seed(tmp_path) / (_CERT[0] if kind == "src" else _CERT[2])
    t.unlink()
    os.mkfifo(t)
    old = signal.signal(signal.SIGALRM, lambda *_: 1 / 0)
    signal.alarm(2)
    try:
        if kind == "read":
            assert db._read_safe(t) in (b"", (b"", 0))
            with os.fdopen(os.open(t, os.O_RDWR | os.O_NONBLOCK), "wb", 0) as wf:
                assert wf.write(b"x") and db._read_safe(t) in (b"", (b"", 0))
            return
        res = db.bridge_deliverables(tmp_path, {}, {})
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
    assert not res[t.name] and res["withheld"][t.name] == _WHY and res["next_action"]


def test_hardlinked_destination_relinked_safely(tmp_path: Path):
    dst, out = _seed(tmp_path) / _CERT[2], tmp_path / "outside_rt.json"
    orig, _ = dst.read_bytes(), os.link(dst, out)
    assert db.bridge_deliverables(tmp_path, {}, {})["result_tables.json"]
    assert dst.stat().st_nlink == 1 and not os.path.samefile(dst, out)
    assert out.read_bytes() == orig
    _invalidate_receipt(dst.parent.parent, "missing")
    assert not db.bridge_deliverables(tmp_path, {}, {})["result_tables.json"]
    assert not dst.exists() and out.read_bytes() == orig


@pytest.mark.parametrize("name", ["manuscript.pdf", "run.log", "analysis.py"])
def test_directory_at_destination_fails_closed(tmp_path: Path, name: str):
    (_seed(tmp_path) / "deliverables" / name).mkdir()
    res = db.bridge_deliverables(tmp_path, {}, {})
    assert not res[name] and res["withheld"][name] == _WHY and res["next_action"]
    p = db.write_run_receipt(tmp_path, {"withheld": res["withheld"]})
    assert json.loads(p.read_text())["withheld"][name] == _WHY
