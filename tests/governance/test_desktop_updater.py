import base64
import hashlib
import json
import os
from pathlib import Path

import pytest
import yaml

from tests.support.desktop_bundle import load_script

ROOT = Path(__file__).resolve().parents[2]
TAG = "v0.1.11"
VERSION = TAG[1:]
WINDOWS = f"EasyICU_{VERSION}_x64-setup.exe"
MACOS = f"EasyICU_{VERSION}_aarch64.app.tar.gz"
RELEASE = f"https://github.com/shen-lab-icu/EASYICU/releases/download/{TAG}"


def write_asset(root, name, signature):
    asset = root / name
    asset.write_bytes(b"synthetic installer")
    (root / f"{name}.sig").write_text(signature, encoding="utf-8")
    return asset


def test_manifest_contains_both_exact_release_urls_and_signatures(tmp_path):
    module = load_script("make_update_manifest")
    write_asset(tmp_path, WINDOWS, "windows signature\n")
    write_asset(tmp_path, MACOS, "macos signature")
    manifest = module.make_manifest(tmp_path, TAG, "Release notes")
    metadata = json.loads(manifest.read_text())
    assert manifest.name == "latest.json"
    assert set(metadata) == {"version", "notes", "pub_date", "platforms"}
    assert metadata["version"] == VERSION
    assert metadata["notes"] == "Release notes"
    assert metadata["pub_date"].endswith("Z")
    assert metadata["platforms"] == {
        "windows-x86_64": {"url": f"{RELEASE}/{WINDOWS}", "signature": "windows signature"},
        "darwin-aarch64": {"url": f"{RELEASE}/{MACOS}", "signature": "macos signature"},
    }


def test_manifest_refuses_mismatched_asset_version(tmp_path):
    module = load_script("make_update_manifest")
    write_asset(tmp_path, WINDOWS.replace(VERSION, "0.1.10"), "placeholder")
    with pytest.raises(ValueError, match="asset version does not match"):
        module.make_manifest(tmp_path, TAG)
    assert not (tmp_path / "latest.json").exists()


@pytest.fixture
def updater_scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "desktop/scripts"))
    return load_script("make_update_manifest"), load_script("verify_desktop_artifact")


def test_verifier_requires_manifest_tag_and_platform_urls(tmp_path, updater_scripts):
    build, verify = updater_scripts
    write_asset(tmp_path, WINDOWS, "placeholder")
    path = build.make_manifest(tmp_path, TAG)
    data = json.loads(path.read_text())
    config = tmp_path / "unused.json"
    path.write_text(json.dumps({**data, "version": "0.1.10"}))
    with pytest.raises(ValueError, match="version does not match"):
        verify.verify_updates(tmp_path, TAG, config)
    data["platforms"]["windows-x86_64"]["url"] = f"{RELEASE}/other.exe"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="platforms do not match"):
        verify.verify_updates(tmp_path, TAG, config)


def test_verifies_tauri_minisign_and_rejects_tampering(tmp_path, updater_scripts, capsys):
    ed25519 = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ed25519")
    serialization = pytest.importorskip("cryptography.hazmat.primitives.serialization")
    key = ed25519.Ed25519PrivateKey.generate()
    raw_key = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    key_id = os.urandom(8)
    encode = base64.b64encode
    public_key = encode(b"untrusted comment: test key\n" + encode(b"Ed" + key_id + raw_key))
    config = tmp_path / "tauri.conf.json"
    config.write_text(json.dumps({"plugins": {"updater": {"pubkey": public_key.decode()}}}))

    asset = tmp_path / WINDOWS
    asset.write_bytes(b"synthetic installer")
    trusted = b"test comment"
    signature = key.sign(hashlib.blake2b(asset.read_bytes()).digest())
    packet = b"ED" + key_id + signature
    global_signature = key.sign(signature + trusted)
    sig_path = tmp_path / f"{WINDOWS}.sig"

    def write_signature(comment):
        sig_path.write_bytes(encode(b"\n".join((
            b"untrusted comment: test signature", encode(packet),
            b"trusted comment: " + comment, encode(global_signature),
        ))))

    build, verify = updater_scripts
    write_signature(trusted)
    build.make_manifest(tmp_path, TAG)
    verify.verify_updates(tmp_path, TAG, config)
    assert "updater signatures verified" in capsys.readouterr().out
    write_signature(b"tampered comment")
    build.make_manifest(tmp_path, TAG)
    with pytest.raises(ValueError, match="invalid updater signature"):
        verify.verify_updates(tmp_path, TAG, config)
    write_signature(trusted)
    build.make_manifest(tmp_path, TAG)
    asset.write_bytes(b"tampered installer")
    with pytest.raises(ValueError, match="invalid updater signature"):
        verify.verify_updates(tmp_path, TAG, config)


def test_signing_and_release_manifest_are_conditional():
    path = ROOT / ".github/workflows/desktop_windows_build.yml"
    jobs = yaml.safe_load(path.read_text())["jobs"]
    key = "secrets.TAURI_SIGNING_PRIVATE_KEY"
    for job, suffix in [("installer", "*.exe.sig"), ("macos", "*.app.tar.gz.sig")]:
        steps = jobs[job]["steps"]
        i = next(i for i, step in enumerate(steps) if step.get("name", "").startswith("Enable updater artifacts"))
        assert steps[i]["if"] == "env.HAS_UPDATER_SIGNING_KEY == 'true'"
        assert steps[i]["env"]["HAS_UPDATER_SIGNING_KEY"] == "${{ " + key + " != '' }}"
        assert "EASYICU_TAURI_UPDATER=true" in steps[i]["run"]
        build = steps[i + 1]
        assert "if" not in build
        assert build["env"]["TAURI_SIGNING_PRIVATE_KEY"] == "${{ " + key + " }}"
        assert build["env"]["TAURI_SIGNING_PRIVATE_KEY_PASSWORD"] == ""
        upload = next(step for step in steps if step.get("name", "").startswith(("Retain installer", "Retain DMG")))
        assert suffix in upload["with"]["path"]
        assert "build-inputs.json" in upload["with"]["path"]

    release = next(step["run"] for step in jobs["release"]["steps"] if "gh release create" in step.get("run", ""))
    guarded = release.split("if ($winSig.Count -or $macTar.Count -or $macSig.Count) {\n", 1)[1].split("\n}\n", 1)[0]
    assert "make_update_manifest.py $releaseDir --tag $env:RELEASE_TAG" in guarded
    assert "verify_desktop_artifact.py updates $releaseDir --tag $env:RELEASE_TAG" in guarded
    assert "latest.json" in guarded
    assert '@updaterAssets --draft @stage --verify-tag' in release
