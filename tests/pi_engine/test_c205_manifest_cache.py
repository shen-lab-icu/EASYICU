"""Offline checks for the process-local evaluator manifest cache."""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import pytest

from easyicu.pi_engine import tools_data


@dataclass
class Snapshot:
    registry: Path
    entry: dict
    member: Path
    hashes: list[Path]

    def register(self, *entries):
        self.registry.write_text(json.dumps(entries or (self.entry,)), encoding="utf-8")
        self.registry.chmod(0o600)

    def bind(self, entry=None):
        selected = self.entry if entry is None else entry
        return tools_data.bind_snapshot(selected["snapshot_id"], selected["database"])

    def assert_warm(self):
        self.hashes.clear()
        assert self.bind().model_dump() == self.entry
        assert not self.hashes


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    root = tmp_path / "snapshot"
    member = root / "nested" / "fixture.bin"
    member.parent.mkdir(parents=True)
    member.write_bytes(b"synthetic")
    entry = {
        "snapshot_id": "fixture",
        "database": "synthetic",
        "release": "fixture-release",
        "restriction": "fixture-restriction",
        "role": "evolve",
        "path": str(root),
        "manifest": {
            member.relative_to(root).as_posix(): hashlib.sha256(
                b"synthetic"
            ).hexdigest()
        },
    }
    fixture = Snapshot(tmp_path / "registry.json", entry, member, [])
    fixture.register()
    hash_file = tools_data.sha256_file

    def record_hash(path):
        fixture.hashes.append(path)
        return hash_file(path)

    monkeypatch.setenv("PI_ENGINE_SNAPSHOT_REGISTRY", str(fixture.registry))
    monkeypatch.setattr(tools_data, "sha256_file", record_hash)
    return fixture


def test_second_bind_uses_verified_signatures(snapshot):
    assert snapshot.bind().model_dump() == snapshot.entry
    assert snapshot.hashes == [snapshot.member]
    snapshot.assert_warm()


def test_touched_member_rehashes_and_refreshes_cache(snapshot):
    snapshot.bind()
    snapshot.hashes.clear()
    info = snapshot.member.stat()
    os.utime(snapshot.member, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000_000))
    assert snapshot.bind().model_dump() == snapshot.entry
    assert snapshot.hashes == [snapshot.member]
    snapshot.assert_warm()


def test_changed_bytes_with_restored_size_and_mtime_are_refused(snapshot):
    snapshot.bind()
    info = snapshot.member.stat()
    snapshot.member.write_bytes(b"Synthetic")
    os.utime(snapshot.member, ns=(info.st_atime_ns, info.st_mtime_ns))
    changed = snapshot.member.stat()
    assert (changed.st_size, changed.st_mtime_ns) == (info.st_size, info.st_mtime_ns)
    assert changed.st_ctime_ns != info.st_ctime_ns
    with pytest.raises(tools_data.Refused, match="^snapshot_manifest_mismatch$"):
        snapshot.bind()
    snapshot.member.write_bytes(b"synthetic")
    snapshot.bind()
    snapshot.assert_warm()


def test_extra_and_missing_nested_members_are_refused(snapshot):
    snapshot.bind()
    root = Path(snapshot.entry["path"])
    info = root.stat()
    extra = snapshot.member.with_name("unexpected.bin")
    extra.write_bytes(b"synthetic")
    assert root.stat().st_ctime_ns == info.st_ctime_ns
    with pytest.raises(tools_data.Refused, match="^snapshot_manifest_mismatch$"):
        snapshot.bind()
    extra.unlink()
    snapshot.bind()
    snapshot.member.unlink()
    assert root.stat().st_ctime_ns == info.st_ctime_ns
    with pytest.raises(tools_data.Refused, match="^snapshot_manifest_mismatch$"):
        snapshot.bind()
    snapshot.member.write_bytes(b"synthetic")
    snapshot.bind()
    snapshot.assert_warm()


def test_changed_registry_entry_is_rechecked(snapshot):
    snapshot.bind()
    snapshot.hashes.clear()
    snapshot.register({**snapshot.entry, "role": "held_out"})
    with pytest.raises(tools_data.Refused, match="^snapshot_role_refused$"):
        snapshot.bind()
    assert not snapshot.hashes

    wrong_manifest = {
        key: hashlib.sha256(b"different").hexdigest()
        for key in snapshot.entry["manifest"]
    }
    snapshot.register({**snapshot.entry, "manifest": wrong_manifest})
    with pytest.raises(tools_data.Refused, match="^snapshot_manifest_mismatch$"):
        snapshot.bind()
    assert snapshot.hashes == [snapshot.member]
    snapshot.register()
    snapshot.assert_warm()


def test_failed_verification_is_never_cached(snapshot):
    snapshot.member.write_bytes(b"different")
    for _ in range(2):
        with pytest.raises(tools_data.Refused, match="^snapshot_manifest_mismatch$"):
            snapshot.bind()
    assert snapshot.hashes == [snapshot.member, snapshot.member]
    snapshot.member.write_bytes(b"synthetic")
    snapshot.bind()
    snapshot.assert_warm()


def test_signature_error_falls_back_to_full_verification(snapshot, monkeypatch):
    snapshot.bind()
    snapshot.hashes.clear()
    lstat = Path.lstat
    fail_once = True

    def transient_error(path):
        nonlocal fail_once
        if path == snapshot.member and fail_once:
            fail_once = False
            raise OSError("synthetic stat failure")
        return lstat(path)

    monkeypatch.setattr(Path, "lstat", transient_error)
    assert snapshot.bind().model_dump() == snapshot.entry
    assert snapshot.hashes == [snapshot.member]


def test_snapshot_cache_evicts_oldest_verified_entry(snapshot):
    entries = [
        {**snapshot.entry, "snapshot_id": f"fixture-{index}"} for index in range(17)
    ]
    snapshot.register(*entries)
    for entry in entries[:16]:
        snapshot.bind(entry)
    snapshot.bind(entries[0])
    snapshot.bind(entries[-1])
    snapshot.hashes.clear()
    snapshot.bind(entries[1])
    assert not snapshot.hashes
    snapshot.bind(entries[0])
    assert snapshot.hashes == [snapshot.member]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="fork is unavailable")
def test_forked_child_verifies_manifest_before_caching(snapshot):
    snapshot.bind()
    snapshot.hashes.clear()
    pid = os.fork()
    if pid == 0:
        try:
            snapshot.bind()
        except Exception:
            os._exit(2)
        os._exit(0 if snapshot.hashes == [snapshot.member] else 1)
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    snapshot.assert_warm()
