"""Packaging exclusion and build/runtime dev-path guards (S3079 X94-X160)."""
import hashlib
import json
import os
import shutil
import subprocess
import tomllib
from pathlib import Path
import pytest
from tests.support.desktop_bundle import DESKTOP, ROOT, load_script, write_files

FORBIDDEN = ("tools/seal_buckets", "tools/thesis_support", "tools/formal", "scripts/")


def _assert_clean(entries):
    assert not [e for e in entries if any(e.lstrip("./").startswith(p) or p in e for p in FORBIDDEN)]


def test_wheel_and_desktop_exclude_dev_and_sealed_tooling():
    st = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]
    assert st["package-dir"] == {"": "src"} and st["packages"]["find"]["where"] == ["src"]
    pkgs = [p.parent.relative_to(ROOT / "src").as_posix() for p in (ROOT / "src").rglob("__init__.py")]
    assert pkgs and all(p == "easyicu" or p.startswith("easyicu/") for p in pkgs)
    _assert_clean([*pkgs, *(v for vals in st["package-data"].values() for v in vals)])
    desktop = [k for cfg in ("tauri.conf.json", "tauri.windows.conf.json") for res in [json.loads((DESKTOP / "src-tauri" / cfg).read_text(encoding="utf-8"))["bundle"]["resources"]] for k in (res.keys() if isinstance(res, dict) else res)]
    _assert_clean(desktop)
    assert all(p not in (DESKTOP / "scripts/build_common.py").read_text(encoding="utf-8") for p in FORBIDDEN)
    for bad in FORBIDDEN:
        pytest.raises(AssertionError, _assert_clean, [f"{bad}/probe.py"])


def test_build_metadata_strip_strings_scan_and_rust_remap(tmp_path, monkeypatch):
    common, internal, manifest = load_script("build_common"), tmp_path / "b/_internal", tmp_path / "m"
    write_files(internal, {
        "easyicu-0.1.9.dist-info/direct_url.json": json.dumps({"url": f"file://{tmp_path}/src"}),
        "easyicu-0.1.9.dist-info/RECORD": "easyicu-0.1.9.dist-info/direct_url.json,sha256=x,1\neasyicu/__init__.py,sha256=y,1\n",
        "other-1.0.dist-info/direct_url.json": json.dumps({"url": "https://example.invalid/p.whl"}),
        "broken-1.0.dist-info/direct_url.json": "{file://truncated",
    })
    assert common.strip_local_install_metadata(internal) == 2 and (internal / "other-1.0.dist-info/direct_url.json").is_file()
    assert not (internal / "easyicu-0.1.9.dist-info/direct_url.json").exists() and "direct_url.json" not in (internal / "easyicu-0.1.9.dist-info/RECORD").read_text(encoding="utf-8")
    write_files(manifest, {"build-manifest.json": '{"version":"0.1.9","target":"neutral"}\n'})
    assert common.scan_bundle_dev_paths(manifest, forbidden_paths=(tmp_path / "r",)) == {"files_scanned": 1, "matched_files": 0, "match_count": 0}
    secret = tmp_path / "dev_checkout_dir"
    (manifest / "leak.bin").write_bytes(b"\x00" + str(secret).encode() + b"\x00easyicu_dev9")
    exc = pytest.raises(common.BuildPathLeakError, common.scan_bundle_dev_paths, manifest, forbidden_paths=(secret,))
    assert exc.value.report["match_count"] >= 2 and str(secret) not in str(exc.value)
    for bad_target in ([], tmp_path / "missing"):
        pytest.raises(RuntimeError, common.scan_bundle_dev_paths, bad_target).match("desktop_build_path_leak")
    rust = common.build_rust_env({"RUSTFLAGS": "-C opt-level=2"}, repo_root=tmp_path / "repo s", build_root=tmp_path / "b")
    assert rust["RUSTFLAGS"] is None and "-C\x1fopt-level=2\x1f--remap-path-prefix=" in rust["CARGO_ENCODED_RUSTFLAGS"]
    for driver in ("build_macos", "build_windows"):
        mod, seen = load_script(driver), []
        if driver == "build_windows":
            monkeypatch.setattr(mod.common, "windows_npm", lambda _: ["npm"])
        monkeypatch.setattr(mod, "_run", lambda cmd, **kw: (seen.append(kw.get("extra_env")), (_ for _ in ()).throw(RuntimeError("stop"))) if "build" in cmd else seen.append(kw.get("extra_env")))
        pytest.raises(RuntimeError, mod._build_tauri if driver == "build_macos" else lambda: mod._build_tauri(Path("node.exe"))).match("stop")
        assert seen[-1] and "--remap-path-prefix=" in seen[-1]["CARGO_ENCODED_RUSTFLAGS"]


def test_node_digest_pin_and_pi_engine_runtime_helpers(tmp_path, monkeypatch):
    common, fake_node, empty = load_script("build_common"), tmp_path / "node", tmp_path / "empty"
    fake_node.write_bytes(b"synthetic-node")
    empty.mkdir()
    monkeypatch.setenv("EASYICU_DESKTOP_NODE", str(fake_node))
    monkeypatch.setattr(common, "node_version", lambda *_: (22, 19, 0))
    monkeypatch.setattr(common.sys, "platform", "linux")
    monkeypatch.setenv("EASYICU_DESKTOP_NODE_SHA256", hashlib.sha256(b"synthetic-node").hexdigest())
    assert common.select_node() == fake_node.resolve()
    for bad_sha, msg in (("0" * 64, "desktop_node_digest_mismatch"), ("   ", "desktop_node_digest_invalid")):
        monkeypatch.setenv("EASYICU_DESKTOP_NODE_SHA256", bad_sha)
        pytest.raises(RuntimeError, common.select_node).match(msg)
    assert all("easyicu_dev9" not in (ROOT / r).read_text(encoding="utf-8") and "venv311" not in (ROOT / r).read_text(encoding="utf-8") for r in ("tools/pi_engine/run_engine_pi.sh", "tools/pi_engine/smoke_codex_login.sh"))
    res = subprocess.run(["/bin/bash", str(ROOT / "tools/pi_engine/run_engine_pi.sh"), "DE1", str(tmp_path)], env={"PATH": str(empty), "HOME": str(tmp_path)}, capture_output=True, text=True, check=False)
    assert res.returncode == 2 and "missing_python_interpreter" in res.stderr
    for auth_env in ({}, {"PI_ENGINE_AUTH_PATH": "   "}):
        proc = subprocess.run([shutil.which("node"), str(ROOT / "tools/pi_engine/codex_bridge.mjs"), "--check-offline", "gpt-6-luna"], env={"PATH": os.environ.get("PATH", ""), "PI_ENGINE_NODE_MODULES": str(tmp_path), **auth_env}, capture_output=True, text=True, check=False)
        assert proc.returncode == 2 and "missing_auth_path" in proc.stderr
