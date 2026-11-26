"""Offline checks for the process-local evaluator manifest cache."""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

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

    def bind(self, entry=None, **kwargs):
        selected = self.entry if entry is None else entry
        return tools_data.bind_snapshot(
            selected["snapshot_id"], selected["database"], **kwargs
        )

    def assert_warm(self):
        self.hashes.clear()
        assert self.bind().model_dump() == self.entry
        assert not self.hashes


def _set_cutoff(monkeypatch, cutoff):
    monkeypatch.setattr(time, "CLOCK_REALTIME_COARSE", 5, raising=False)

    def read_clock(clock):
        assert clock == time.CLOCK_REALTIME_COARSE
        return cutoff

    monkeypatch.setattr(time, "clock_gettime_ns", read_clock)
    monkeypatch.setattr(time, "time_ns", lambda: cutoff + 1_000_000_000)


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    root = tmp_path / "sealed_ref_tmp"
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
    monkeypatch.setenv("PI_ENGINE_BASELINE_ROOT", str(tmp_path / "baseline"))
    monkeypatch.setattr(tools_data, "_verified_snapshots", {})
    _set_cutoff(monkeypatch, 10**20)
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


def test_changed_bytes_with_restored_size_and_mtime_are_refused(snapshot, monkeypatch):
    snapshot.bind()
    info = snapshot.member.stat()
    snapshot.member.write_bytes(b"Synthetic")
    os.utime(snapshot.member, ns=(info.st_atime_ns, info.st_mtime_ns))
    changed = snapshot.member.stat()
    assert (changed.st_size, changed.st_mtime_ns) == (info.st_size, info.st_mtime_ns)

    # Model a distinct ctime tick even when the two writes use the same kernel tick.
    lstat = Path.lstat

    def changed_ctime(path, *args, **kwargs):
        current = lstat(path, *args, **kwargs)
        if path != snapshot.member:
            return current
        fields = {
            field: getattr(current, field)
            for field in dir(current)
            if field.startswith("st_")
        }
        fields["st_ctime_ns"] = info.st_ctime_ns + 1
        return SimpleNamespace(**fields)

    monkeypatch.setattr(Path, "lstat", changed_ctime)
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
    with pytest.raises(tools_data.Refused, match="^role_not_allowed$"):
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
    snapshot.hashes.clear()
    assert snapshot.bind().model_dump() == snapshot.entry
    assert snapshot.hashes == [snapshot.member]
    snapshot.assert_warm()


def test_snapshot_cache_evicts_oldest_verified_entry(snapshot):
    entries = [snapshot.entry]
    (member_key,) = snapshot.entry["manifest"]
    content = snapshot.member.read_bytes()
    for index in range(1, 17):
        root = snapshot.registry.parent / f"snapshot-{index}"
        member = root / member_key
        member.parent.mkdir(parents=True)
        member.write_bytes(content)
        entries.append(
            {**snapshot.entry, "snapshot_id": f"fixture-{index}", "path": str(root)}
        )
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


@pytest.mark.parametrize("case", ["excluded", "overlap", "sealed"])
def test_unchanged_cache_hit_rechecks_binding(snapshot, monkeypatch, case):
    snapshot.bind()
    snapshot.assert_warm()
    path = Path(snapshot.entry["path"])
    kwargs = {}
    if case == "excluded":
        kwargs["excluded"] = (path,)
        reason = "snapshot_path_refused"
    elif case == "overlap":
        snapshot.register(
            snapshot.entry,
            {
                **snapshot.entry,
                "snapshot_id": "protected",
                "path": str(path / "held"),
                "role": "held_out",
            },
        )
        reason = "snapshot_registry_invalid"
    else:
        # Keep the registry outside the baseline whose sealed child is now the cached source.
        outside = path.parent.parent / (path.parent.name + "-registry.json")
        snapshot.registry.rename(outside)
        monkeypatch.setenv("PI_ENGINE_SNAPSHOT_REGISTRY", str(outside))
        monkeypatch.setenv("PI_ENGINE_BASELINE_ROOT", str(path.parent))
        reason = "snapshot_sealed_path_refused"
    with pytest.raises(tools_data.Refused, match=f"^{reason}$"):
        snapshot.bind(**kwargs)
    assert not snapshot.hashes


@pytest.mark.parametrize("selected", ["member", "directory", "future-mtime"])
def test_racy_timestamps_are_rehashed_until_aged(snapshot, monkeypatch, selected):
    root = Path(snapshot.entry["path"])
    target = root if selected == "directory" else snapshot.member
    cutoff = max(target.stat().st_ctime_ns, target.stat().st_mtime_ns)
    if selected == "future-mtime":
        cutoff += 1_000_000_000
        os.utime(target, ns=(cutoff + 1, cutoff + 1))
        sig = tools_data._stat_signature
        monkeypatch.setattr(tools_data, "_stat_signature", lambda i: (*sig(i)[:4], 0))
    if selected == "member":
        assert target.stat().st_ctime_ns == cutoff
    _set_cutoff(monkeypatch, cutoff)
    snapshot.bind()
    assert not tools_data._verified_snapshots
    snapshot.bind()
    assert snapshot.hashes == [snapshot.member, snapshot.member]

    _set_cutoff(monkeypatch, 10**20)
    snapshot.bind()
    assert snapshot.hashes == [snapshot.member] * 3
    snapshot.assert_warm()


def test_touched_directory_rehashes(snapshot):
    snapshot.bind()
    snapshot.hashes.clear()
    root = Path(snapshot.entry["path"])
    info = root.stat()
    os.utime(root, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000_000))
    snapshot.bind()
    assert snapshot.hashes == [snapshot.member]
    snapshot.assert_warm()


@pytest.mark.parametrize("case", ["member-set", "changed-during-hash"])
def test_incomplete_or_unstable_signatures_are_not_cached(snapshot, monkeypatch, case):
    signatures = tools_data._snapshot_signatures

    def incomplete(path):
        return {"": signatures(path)[""]}

    def changing(path):
        return signatures(path) if not snapshot.hashes else incomplete(path)

    with monkeypatch.context() as patch:
        patch.setattr(
            tools_data,
            "_snapshot_signatures",
            incomplete if case == "member-set" else changing,
        )
        snapshot.bind()
        assert not tools_data._verified_snapshots
    snapshot.bind()
    assert snapshot.hashes == [snapshot.member, snapshot.member]
    snapshot.assert_warm()
