"""The desktop build bundles a pinned, verified Codex CLI (S3057)."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "desktop" / "scripts"))
import build_common  # noqa: E402


def _tarball(member: str, payload: bytes) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as bundle:
        info = tarfile.TarInfo(member)
        info.size = len(payload)
        info.mode = 0o755
        bundle.addfile(info, io.BytesIO(payload))
    return buffer.getvalue()


def _pin(monkeypatch, files):
    archive = _tarball("codex-test-binary", b"#!/bin/sh\necho codex-cli 9.9.9\n")
    digest = hashlib.sha256(archive).hexdigest()
    monkeypatch.setattr(
        build_common,
        "CODEX_ARCHIVES",
        {False: ("codex-test.tar.gz", digest, "codex-test-binary", "codex")},
    )
    licenses = {"LICENSE": b"apache", "NOTICE": b"notice"}
    monkeypatch.setattr(
        build_common,
        "CODEX_LICENSE_FILES",
        {k: hashlib.sha256(v).hexdigest() for k, v in licenses.items()},
    )
    files.update({"codex-test.tar.gz": archive, **licenses})


def test_stage_codex_installs_the_pinned_binary_and_license(tmp_path, monkeypatch):
    files: dict[str, bytes] = {}
    _pin(monkeypatch, files)
    fetched = []

    def fetch(url, target):
        fetched.append(url)
        target.write_bytes(files[url.rsplit("/", 1)[1]])

    desktop = tmp_path / "desktop"
    receipt = build_common.stage_codex(
        desktop, tmp_path / "build", fetch=fetch, run_version=False
    )
    staged = desktop / "src-tauri/resources/codex"
    assert sorted(path.name for path in staged.iterdir()) == [
        "LICENSE",
        "NOTICE",
        "README.txt",
        "codex",
    ]
    assert (staged / "codex").stat().st_mode & 0o111
    assert receipt["codex"]["binary"] == "resources/codex/codex"
    assert all(url.startswith("https://") for url in fetched)
    # The verified download is reused, not fetched again.
    build_common.stage_codex(
        desktop, tmp_path / "build", fetch=fetch, run_version=False
    )
    assert len(fetched) == 3


def test_a_changed_download_is_refused(tmp_path, monkeypatch):
    files: dict[str, bytes] = {}
    _pin(monkeypatch, files)

    def tampered(url, target):
        target.write_bytes(b"not the pinned archive")

    with pytest.raises(RuntimeError, match="codex_bundle_digest_mismatch"):
        build_common.stage_codex(
            tmp_path / "desktop", tmp_path / "build", fetch=tampered, run_version=False
        )
    assert not (tmp_path / "desktop/src-tauri/resources/codex").exists()


def test_both_installers_declare_the_codex_resource_and_real_pins():
    for name in ("tauri.conf.json", "tauri.windows.conf.json"):
        config = json.loads(
            (ROOT / "desktop/src-tauri" / name).read_text(encoding="utf-8")
        )
        assert "resources/codex" in config["bundle"]["resources"]
    for windows in (False, True):
        archive, digest, member, installed = build_common.CODEX_ARCHIVES[windows]
        assert (
            len(digest) == 64
            and archive.startswith("codex-")
            and member.startswith("codex-")
        )
        assert installed == ("codex.exe" if windows else "codex")


def test_the_real_configs_stage_codex_and_synthetic_ones_do_not(tmp_path):
    desktop = ROOT / "desktop"
    assert build_common.declares_codex(desktop) and build_common.declares_codex(
        desktop, windows=True
    )
    synthetic = tmp_path / "desktop"
    (synthetic / "src-tauri").mkdir(parents=True)
    (synthetic / "src-tauri/tauri.conf.json").write_text(
        json.dumps({"bundle": {"resources": {"p": "p"}}})
    )
    (synthetic / "src-tauri/tauri.windows.conf.json").write_text("{}")
    assert not build_common.declares_codex(synthetic, windows=True)
    (synthetic / "src-tauri/tauri.windows.conf.json").write_text(
        json.dumps({"bundle": {"resources": ["resources/codex/", "p"]}})
    )
    assert build_common.declares_codex(synthetic, windows=True)
