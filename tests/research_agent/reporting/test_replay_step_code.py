"""Offline replay copies only registered, opaque analysis code evidence."""

from pathlib import Path

import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.reporting.manuscript_provenance import _verify_record
from tools import replay_manuscript_gates as replay

CODE = b"raise RuntimeError('synthetic script must never execute')\n"
CODE_ID = "code_analysis_0123456789abcdef"


@pytest.fixture
def archive(tmp_path):
    return EvidenceStore(tmp_path / "archive", enforcement_mode="strict")


def _register(archive, *, kind="code", step="probe", evidence_id=CODE_ID, name="analysis.py"):
    path = archive.root / name
    path.write_bytes(CODE)
    return archive.register_file(
        source_path=path, kind=kind, description="Synthetic analysis script",
        evidence_id=evidence_id, produced_by_step=step,
    )


@pytest.mark.parametrize("kind", ["code", "log"])
def test_replay_copies_step_code_for_reader_provenance(archive, tmp_path, kind):
    record = _register(archive, kind=kind)
    snapshot = replay._snapshot(archive.root, tmp_path / "snapshot")

    _verify_record(snapshot, snapshot.get(record.evidence_id))
    assert (snapshot.root / record.relative_path).read_bytes() == CODE
    assert not (snapshot.root / "analysis.py").exists()


@pytest.mark.parametrize(("damage", "reason"), [
    ("digest", "replay_registered_aggregate_digest_mismatch"),
    ("size", "replay_registered_aggregate_size_mismatch"),
    ("oversize", "replay_archive_file_oversize"),
])
def test_replay_rejects_damaged_registered_code(archive, tmp_path, monkeypatch, damage, reason):
    record = _register(archive)
    path = archive.root / record.relative_path
    if damage == "digest":
        path.write_bytes(CODE.replace(b"RuntimeError", b"RuntimeIssue"))
    elif damage == "size":
        fdopen = replay.os.fdopen

        def shorten(fd, *args, **kwargs):
            stream = fdopen(fd, *args, **kwargs)
            if replay.os.fstat(fd).st_size == len(CODE):
                stream.read = lambda *args: CODE[:-1]
            return stream

        monkeypatch.setattr(replay.os, "fdopen", shorten)
    else:
        monkeypatch.setattr(replay, "_MAX_BYTES", 4096)
        with path.open("r+b") as stream:
            stream.truncate(replay._MAX_BYTES + 1)

    target = tmp_path / "snapshot"
    with pytest.raises(replay.ReplayError, match=reason):
        replay._snapshot(archive.root, target)
    assert not (target / record.relative_path).exists()


@pytest.mark.parametrize("case", ["unregistered", "wrong-pattern", "row-name", "no-step", "wrong-kind"])
def test_replay_refuses_ineligible_code(archive, tmp_path, case):
    control = _register(archive)
    evidence_id = "code_analysis_fedcba9876543210"
    if case == "unregistered":
        relative = Path("evidence", f"{evidence_id}__analysis.py")
        (archive.root / relative).write_bytes(CODE)
    else:
        record = _register(
            archive,
            evidence_id="other_script_fedcba9876543210" if case == "wrong-pattern" else evidence_id,
            name="patient_rows.py" if case == "row-name" else "analysis.py",
            step=None if case == "no-step" else "probe",
            kind="table" if case == "wrong-kind" else "code",
        )
        relative = Path(record.relative_path)

    snapshot = replay._snapshot(archive.root, tmp_path / "snapshot")

    assert (snapshot.root / control.relative_path).is_file()
    assert not (snapshot.root / relative).exists()
    if case == "unregistered":
        with pytest.raises(replay.ReplayError, match="replay_unsafe_archive_file"):
            replay._read_archive_file(archive.root, relative)


def test_replay_row_name_screen_applies_to_registered_code(archive, tmp_path, monkeypatch):
    control = _register(archive)
    record = _register(archive, evidence_id="code_analysis_fedcba9876543210", name="patient_rows.py")
    snapshot = replay._snapshot(archive.root, tmp_path / "snapshot")
    _verify_record(snapshot, control)

    # Exercise the independent filename screen even if a role pattern changes.
    monkeypatch.setattr(replay, "_registered_binding_product", lambda *args, **kwargs: True)
    with pytest.raises(replay.ReplayError, match="replay_unsafe_archive_file"):
        replay._read_archive_file(
            archive.root, Path(record.relative_path), registered_record=record.model_dump(),
        )
