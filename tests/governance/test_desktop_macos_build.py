"""macOS build isolation and artifact provenance contracts."""

import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

import pytest

from tests.support.desktop_bundle import load_script


def test_tauri_build_uses_the_locked_cargo_inputs(monkeypatch):
    module = load_script("build_macos")
    monkeypatch.delenv("EASYICU_TAURI_UPDATER", raising=False)
    calls = []

    def stop_before_build(command, **kwargs):
        calls.append(command)
        if command[:2] == ["npm", "run"]:
            raise RuntimeError("synthetic build boundary")

    monkeypatch.setattr(module, "_run", stop_before_build)
    with pytest.raises(RuntimeError, match="synthetic build boundary"):
        module._build_tauri()
    assert calls[-1][-2:] == ["--", "--locked"]


@pytest.mark.parametrize("signed_update", [False, True])
def test_updater_archive_uses_the_verified_dmg_payload(tmp_path, monkeypatch, signed_update):
    module = load_script("build_macos")
    monkeypatch.setenv("CARGO_TARGET_DIR", str(tmp_path))
    monkeypatch.setenv("EASYICU_TAURI_UPDATER", str(signed_update).lower())
    monkeypatch.delenv("APPLE_SIGNING_IDENTITY", raising=False)
    macos = tmp_path / "release/bundle/macos"
    app = macos / "EasyICU.app"
    app.mkdir(parents=True)
    archive = macos / "EasyICU.app.tar.gz"
    signature = macos / "EasyICU.app.tar.gz.sig"
    archive.write_bytes(b"stale archive")
    signature.write_bytes(b"stale signature")
    events = []

    def run(command, **kwargs):
        if "build" in command:
            assert "--config" not in command and command[-2:] == ["--", "--locked"]
        elif command[0] == "xattr":
            assert Path(command[-1]) != app
            events.append("clean")
        elif command[0] == "codesign" and "--sign" in command:
            assert command[-2] == "-"
            (Path(command[-1]) / "signed-payload").write_bytes(b"synthetic signed app")
            events.append("codesign")
        elif command[0] == "codesign" and "--verify" in command:
            assert "--strict" in command
            assert (Path(command[-1]) / "signed-payload").is_file()
            events.append("verify")
        elif command[0] == "tar":
            subprocess.run(command, check=True, capture_output=True)
            events.append("archive")
        elif "signer" in command:
            assert Path(command[-1]) == archive and not signature.exists()
            signature.write_bytes(b"synthetic minisign signature")
            events.append("signer")
        elif command[0] == "hdiutil":
            staging = Path(command[command.index("-srcfolder") + 1])
            assert (staging / "EasyICU.app/signed-payload").is_file()
            Path(command[-1]).touch()
            events.append("dmg")

    monkeypatch.setattr(module, "_run", run)
    assert module._build_tauri().is_file()
    expected = ["clean", "codesign", "verify"]
    if signed_update:
        expected += ["archive", "signer"]
        with tarfile.open(archive) as payload:
            assert payload.extractfile("EasyICU.app/signed-payload").read() == b"synthetic signed app"
        assert signature.read_bytes() == b"synthetic minisign signature"
    else:
        assert not archive.exists() and not signature.exists()
    assert events == [*expected, "dmg"]


def test_macos_build_does_not_inherit_a_source_python_runtime(monkeypatch):
    module = load_script("build_macos")
    monkeypatch.setenv("PYTHONPATH", "checkout/src")
    monkeypatch.setenv("PYTHONHOME", "another-python")
    calls = []
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **kw: calls.append(kw))
    module._run(["python", "-m", "pip", "check"])
    assert "PYTHONPATH" not in calls[0]["env"]
    assert "PYTHONHOME" not in calls[0]["env"]


def test_macos_receipt_binds_frozen_kernel_and_exact_installer(tmp_path, monkeypatch):
    module = load_script("build_macos")
    monkeypatch.setattr(module.sys, "platform", "darwin")
    monkeypatch.setattr(module.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(module, "BUILD_ROOT", tmp_path)
    monkeypatch.setenv("EASYICU_HOME", str(tmp_path))
    monkeypatch.setattr(module, "_select_python", lambda: "python")
    monkeypatch.setattr(module, "_select_node", lambda: Path("node"))
    monkeypatch.setattr(module, "_prepare_python_runtime", lambda *a: Path("python"))
    monkeypatch.setattr(module, "_prepare_node_runtime", lambda *a: None)
    monkeypatch.setattr(module, "_build_backend", lambda *a: Path("backend"))
    monkeypatch.setattr(module.common, "prepare_bundle", lambda **k: {})
    monkeypatch.setattr(module.common, "build_inputs", lambda **k: {})
    identity = {"identity_sha256": "synthetic"}
    monkeypatch.setattr(module.common, "verify_kernel_identity", lambda *a: identity)
    installer = tmp_path / "EasyICU.dmg"
    installer.write_bytes(b"synthetic installer")
    monkeypatch.setattr(module, "_build_tauri", lambda: installer)

    assert module.main([]) == 0
    receipt_path = tmp_path / "build-inputs.json"
    receipt = json.loads(receipt_path.read_text())
    assert receipt["target"] == "aarch64-apple-darwin"
    assert receipt["execution_kernel_identity"] == identity
    assert receipt["installer"] == {
        "name": installer.name, "sha256": hashlib.sha256(installer.read_bytes()).hexdigest(),
    }

    def refuse(*args):
        raise RuntimeError("kernel mismatch")

    monkeypatch.setattr(module.common, "verify_kernel_identity", refuse)
    monkeypatch.setattr(module, "_build_tauri", lambda: pytest.fail("unverified app packaged"))
    with pytest.raises(RuntimeError, match="kernel mismatch"):
        module.main([])
    assert not receipt_path.exists(), "failed rebuild must not retain a prior success receipt"
