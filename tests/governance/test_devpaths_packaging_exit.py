"""Packaging membership, desktop metadata strip, and base auth contracts (S3079)."""
import importlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
import pytest
from tests.support.desktop_bundle import DESKTOP, ROOT, load_script, write_files

FORBIDDEN = ("tools/seal_buckets", "tools/thesis_support", "tools/formal", "tools/pi_engine")


def _has_forbidden(p: str) -> bool:
    n = p.strip("/")
    return n in ("scripts", "resources/scripts") or n.startswith(("scripts/", "resources/scripts/")) or any(n == f or n.startswith(f + "/") or f"/{f}/" in f"/{n}/" for f in FORBIDDEN)


def _assert_clean_wheel(names: list[str]) -> None:
    assert "easyicu/__init__.py" in names
    bad = [n for n in names if not (n.startswith("easyicu/") or n.split("/", 1)[0].endswith(".dist-info")) or _has_forbidden(n)]
    assert not bad, f"forbidden wheel members: {bad[:5]}"


def _assert_clean_tauri(tauri_dir: Path, resources) -> None:
    base = tauri_dir.resolve()
    entries = list(resources.keys()) if isinstance(resources, dict) else list(resources)
    assert entries
    for raw in entries:
        target = (base / str(raw)).resolve(strict=False)
        assert target.is_relative_to(base), f"tauri resource escapes src-tauri: {raw}"
        for m in ([target, *target.rglob("*")] if target.is_dir() else [target]):
            assert m.resolve(strict=False).is_relative_to(base), f"staged escape: {m}"
            assert not _has_forbidden(m.relative_to(base).as_posix()), f"forbidden staged member: {m}"


def test_actual_wheel_membership_excludes_dev_and_sealed_tooling(tmp_path: Path) -> None:
    if importlib.util.find_spec("setuptools") and importlib.util.find_spec("build.__main__"):
        cmd = [sys.executable, "-m", "build", "--wheel", "--no-isolation", "--outdir", str(tmp_path)]
    else:
        uv = shutil.which("uv") or pytest.skip("offline wheel builder unavailable")
        cmd = [uv, "build", "--wheel", "--offline", "--out-dir", str(tmp_path), str(ROOT)]
    debris = [p for p in (ROOT / "build", ROOT / "easyicu.egg-info", ROOT / "src/easyicu.egg-info") if not p.exists()]
    try:
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        with zipfile.ZipFile(next(tmp_path.glob("easyicu-*.whl"))) as zf:
            _assert_clean_wheel(zf.namelist())
    finally:
        for p in debris:
            shutil.rmtree(p, ignore_errors=True)
    for bad in ("scripts/complete_mined_ideas_demo.py", "tools/seal_buckets/seal_rebuild.py"):
        pytest.raises(AssertionError, _assert_clean_wheel, ["easyicu/__init__.py", bad])


def test_desktop_resolved_staged_resources_exclude_dev_tooling(tmp_path: Path) -> None:
    tauri = DESKTOP / "src-tauri"
    for cfg in ("tauri.conf.json", "tauri.windows.conf.json"):
        res = json.loads((tauri / cfg).read_text(encoding="utf-8"))["bundle"]["resources"]
        _assert_clean_tauri(tauri, res)
        pytest.raises(AssertionError, _assert_clean_tauri, tauri, [*res, "../../scripts"] if isinstance(res, list) else {**res, "../../scripts": "scripts"})
    staged = tmp_path / "src-tauri"
    write_files(staged, {"resources/backend/app": "ok", "p/node_modules/pkg/scripts/ok.js": "ok"})
    _assert_clean_tauri(staged, ["resources/backend", "p"])
    pytest.raises(AssertionError, _assert_clean_tauri, staged, {"../../tools/formal": "formal"})
    write_files(staged, {"resources/backend/tools/seal_buckets/seal_rebuild.py": "bad"})
    pytest.raises(AssertionError, _assert_clean_tauri, staged, ["resources/backend"])


def test_strip_local_install_metadata_uses_parsed_url_scheme(tmp_path: Path) -> None:
    common, internal = load_script("build_common"), tmp_path / "b/_internal"
    write_files(internal, {
        "easyicu-0.1.9.dist-info/direct_url.json": json.dumps({"url": f"file://{tmp_path}/src"}),
        "easyicu-0.1.9.dist-info/RECORD": "easyicu-0.1.9.dist-info/direct_url.json,sha256=x,1\neasyicu/__init__.py,sha256=y,1\n",
        "win-1.0.dist-info/direct_url.json": json.dumps({"url": "  FILE:///C:/dev/src  "}),
        "https-1.0.dist-info/direct_url.json": json.dumps({"url": "https://example.invalid/file:release.whl"}),
        "query-1.0.dist-info/direct_url.json": json.dumps({"url": "https://example.invalid/p.whl?u=file:///x"}),
        "corrupt-1.0.dist-info/direct_url.json": "{file://truncated",
        "nonobj-1.0.dist-info/direct_url.json": "[]",
        "badurl-1.0.dist-info/direct_url.json": json.dumps({"url": "https://[broken"}),
    })
    ext = tmp_path / "ext_direct_url.json"
    ext.write_text(json.dumps({"url": f"file://{tmp_path}/outside"}), encoding="utf-8")
    sym = internal / "sym-1.0.dist-info/direct_url.json"
    sym.parent.mkdir(parents=True)
    sym.symlink_to(ext)
    assert common.strip_local_install_metadata(internal) == 2
    assert all(not (internal / f"{k}.dist-info/direct_url.json").exists() for k in ("easyicu-0.1.9", "win-1.0"))
    assert "direct_url.json" not in (internal / "easyicu-0.1.9.dist-info/RECORD").read_text(encoding="utf-8")
    assert all((internal / f"{k}.dist-info/direct_url.json").is_file() for k in ("https-1.0", "query-1.0", "corrupt-1.0", "nonobj-1.0", "badurl-1.0"))
    assert (internal / "badurl-1.0.dist-info/direct_url.json").read_text(encoding="utf-8") == json.dumps({"url": "https://[broken"})
    assert sym.is_symlink() and ext.is_file()
    assert common.strip_local_install_metadata(None) == 0 and common.strip_local_install_metadata(tmp_path / "missing") == 0


def test_build_backend_continues_on_malformed_url_and_symlinked_direct_url(tmp_path: Path, monkeypatch) -> None:
    common, installed, build_root, desktop_root = load_script("build_common"), tmp_path / "pkg", tmp_path / "b", tmp_path / "d"
    write_files(installed, {"__init__.py": ""})
    ext = tmp_path / "outside_direct_url.json"
    ext.write_text(json.dumps({"url": f"file://{tmp_path}/outside"}), encoding="utf-8")
    bad_payload = json.dumps({"url": "https://[broken"})
    monkeypatch.setattr(common, "installed_package", lambda *a: installed)

    def freeze(_cmd) -> None:
        dist = build_root / "pyinstaller-dist/easyicu-backend"
        write_files(dist, {
            "easyicu-backend": "bin",
            "_internal/local-1.0.dist-info/direct_url.json": json.dumps({"url": f"file://{tmp_path}/src"}),
            "_internal/badurl-1.0.dist-info/direct_url.json": bad_payload,
        })
        link = dist / "_internal/sym-1.0.dist-info/direct_url.json"
        link.parent.mkdir(parents=True)
        link.symlink_to(ext)

    packaged = common.build_backend(Path("python"), build_root=build_root, desktop_root=desktop_root, run=freeze, windows=False)
    staged = packaged.parent / "_internal"
    assert packaged.is_file() and not (staged / "local-1.0.dist-info/direct_url.json").exists()
    assert (staged / "badurl-1.0.dist-info/direct_url.json").read_text(encoding="utf-8") == bad_payload
    assert (staged / "sym-1.0.dist-info/direct_url.json").is_symlink() and ext.is_file()


def test_codex_bridge_base_auth_when_env_unset(tmp_path: Path, monkeypatch) -> None:
    node = shutil.which("node") or pytest.skip("node unavailable")
    mod_dir = tmp_path / "node_modules"
    write_files(mod_dir, {"@earendil-works/pi-coding-agent/dist/index.js": "export const ModelRuntime = { async create(o) { return { async getAvailable() { return [{ id: 'gpt-6-luna', authPath: o.authPath ?? 'default' }]; } }; } };\n"})
    for k in ("PI_ENGINE_AUTH_PATH", "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("PI_ENGINE_NODE_MODULES", str(mod_dir))
    proc = subprocess.run([node, str(ROOT / "tools/pi_engine/codex_bridge.mjs"), "--check-offline", "gpt-6-luna"], capture_output=True, text=True, check=False)
    assert proc.returncode == 0 and json.loads(proc.stdout)["ok"] is True
    monkeypatch.syspath_prepend(str(ROOT / "tools/pi_engine"))
    assert importlib.import_module("launch_pi").check_codex_model("gpt-6-luna", Path(node), mod_dir, RuntimeError) == ["gpt-6-luna"]
