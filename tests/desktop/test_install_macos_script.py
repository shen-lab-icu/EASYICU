import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "install_macos.sh"
API = "https://api.github.com/repos/shen-lab-icu/EASYICU/releases"
DOWNLOADS = "https://github.com/shen-lab-icu/EASYICU/releases/download"
STUB = r'''
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

name = Path(sys.argv[0]).name
args = sys.argv[1:]
env = os.environ
with open("calls.jsonl", "a") as log:
    log.write(json.dumps([name, *args]) + "\n")

if name == "uname":
    assert args in (["-s"], ["-m"])
    print(env.get("OS", "Darwin") if args == ["-s"] else env.get("ARCH", "arm64"))
elif name == "sysctl":
    assert args == ["-n", "sysctl.proc_translated"]
    if "TRANSLATED" not in env:
        sys.exit(1)
    print(env["TRANSLATED"])
elif name == "curl":
    if args[0] == "-fsSL":
        assert args[1:3] == ["--retry", "3"]
        stable = {"tag_name": "v0.2.0", "draft": False, "prerelease": False}
        preview = {"tag_name": "v0.3.0", "draft": False, "prerelease": True}
        if args[-1].endswith("/latest"):
            payload = stable
        else:
            assert args[-1].endswith("?per_page=100")
            payload = [{**preview, "draft": True}, stable, preview]
        print(env.get("RELEASE_JSON", json.dumps(payload)))
        sys.exit(0)
    assert args[:4] == ["-fL", "--retry", "3", "-o"]
    dest, url = Path(args[4]), args[5]
    assert url.endswith("/" + dest.name)
    if dest.suffix == ".dmg":
        dest.write_bytes(dest.name.encode())
        if dest.name.endswith("_x86_64.dmg") and env.get("MISSING_INTEL"):
            sys.exit(22)
    else:
        assert dest.name == "SHA256SUMS.txt"
        dmg, = dest.parent.glob("*.dmg")
        digest = hashlib.sha256(dmg.read_bytes()).hexdigest()
        entry = f"{digest}  {dmg.name}\n"
        content = {
            "blank": "\n",
            "duplicate": entry + entry,
            "malformed": f"{digest}  {dmg.name} trailing\n",
            "mismatch": f"{'0' * 64}  {dmg.name}\n",
            "missing": f"{digest}  another.dmg\n",
            "partial": f"{digest[:-1]}  {dmg.name}\n",
            "wrong-order": f"{dmg.name}  {digest}\n",
            "binary-crlf": f"{digest.upper()} *{dmg.name}\r\n",
        }.get(env.get("CHECKSUM"), entry)
        dest.write_bytes(content.encode())
elif name == "shasum":
    assert args[:2] == ["-a", "256"]
    print(hashlib.sha256(Path(args[2]).read_bytes()).hexdigest(), args[2])
elif name == "hdiutil":
    if args[0] == "attach":
        assert args[:4] == ["attach", "-nobrowse", "-readonly", "-mountpoint"]
        mount, dmg = map(Path, args[4:])
        assert mount.parent == dmg.parent and dmg.is_file()
        if env.get("FAIL_ATTACH"):
            sys.exit(1)
        source = mount / "EasyICU.app"
        source.mkdir()
        (source / "version").write_text(env.get("BUNDLE_VERSION", dmg.name.split("_")[1]))
        print(f"/dev/disk9\tGUID_partition_scheme\t\n/dev/disk9s1\tApple_HFS\t{mount}")
    else:
        assert args == ["detach", "/dev/disk9"] or args[1].endswith("/mount")
elif name == "defaults":
    assert args[0] == "read" and args[2] == "CFBundleShortVersionString"
    print((Path(args[1]).parent.parent / "version").read_text())
elif name == "ditto":
    shutil.copytree(*args, symlinks=True)
elif name == "xattr":
    assert args[:2] == ["-drs", "com.apple.quarantine"]
    assert Path(args[2]).is_dir() and not Path(args[2]).is_relative_to(env["TMPDIR"])
elif name == "ruby":
    if args[0] == "-rfiddle/import":
        staged, installed = map(Path, args[-2:])
        old = installed.with_suffix(".old")
        installed.rename(old)
        staged.rename(installed)
        old.rename(staged)
    else:
        os.execv(env["SYSTEM_RUBY"], [env["SYSTEM_RUBY"], *args])
elif name == "pgrep":
    sys.exit(0 if env.get("RUNNING") else 1)
else:
    raise AssertionError(f"unexpected invocation of {name}")
'''


@pytest.fixture
def installer(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    temp = tmp_path / "temp"
    temp.mkdir()
    home = tmp_path / "home with spaces"
    home.mkdir()
    apps = home / "Applications"
    calls = tmp_path / "calls.jsonl"
    stub = bin_dir / "stub"
    stub.write_text(f"#!{sys.executable}\n" + STUB, encoding="utf-8")
    stub.chmod(0o700)
    for name in "uname sysctl curl shasum hdiutil defaults ditto xattr ruby pgrep sudo".split():
        (bin_dir / name).symlink_to(stub)
    for name in "awk grep ln mkdir mktemp mv readlink rm rmdir".split():
        (bin_dir / name).symlink_to(shutil.which(name))

    def run(*args, use_default_directory=False, **overrides):
        env = {
            "PATH": str(bin_dir), "HOME": str(home), "TMPDIR": str(temp),
            "SYSTEM_RUBY": shutil.which("ruby"),
            "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
            **overrides,
        }
        if not use_default_directory:
            env["EASYICU_INSTALL_DIR"] = str(apps)
        calls.write_text("")
        result = subprocess.run(
            ["/bin/bash", SCRIPT, *args], cwd=tmp_path, env=env,
            capture_output=True, text=True, timeout=20,
        )
        commands = [json.loads(line) for line in calls.read_text().splitlines()]
        assert not any(command[0] == "sudo" for command in commands)
        assert not list(temp.iterdir())
        for entry in ("EasyICU.app.new", "EasyICU.app.install-pending"):
            assert not os.path.lexists(apps / entry)
        return result, commands, apps / "EasyICU.app"

    return run


@pytest.mark.parametrize(("arch", "translated", "asset_arch"), [
    ("arm64", None, "aarch64"),
    ("x86_64", None, "x86_64"),
    ("x86_64", "1", "aarch64"),
])
def test_selects_architecture(installer, arch, translated, asset_arch):
    env = {} if translated is None else {"TRANSLATED": translated}
    result, calls, app = installer("--version", "v0.2.0", ARCH=arch, **env)
    assert result.returncode == 0, result.stderr
    assert [call[-1] for call in calls if call[0] == "curl"] == [
        f"{DOWNLOADS}/v0.2.0/EasyICU_0.2.0_{asset_arch}.dmg", f"{DOWNLOADS}/v0.2.0/SHA256SUMS.txt",
    ]
    assert [call[1] for call in calls if call[0] == "hdiutil"] == ["attach", "detach"]
    assert (app / "version").read_text() == "0.2.0"


def test_missing_intel_asset_does_not_fall_back_to_arm(installer):
    result, calls, app = installer("--version", "v0.2.0", ARCH="x86_64", MISSING_INTEL="1")
    assert result.returncode != 0
    assert "provides a DMG for x86_64" in result.stderr
    assert [call[-1] for call in calls if call[0] == "curl"] == [f"{DOWNLOADS}/v0.2.0/EasyICU_0.2.0_x86_64.dmg"]
    assert not {"hdiutil", "xattr"}.intersection(call[0] for call in calls)
    assert not app.exists()


@pytest.mark.parametrize("checksum", ["blank", "duplicate", "malformed", "mismatch", "missing", "partial", "wrong-order"])
def test_rejects_bad_checksum(installer, checksum):
    result, calls, app = installer("--version", "v0.2.0", CHECKSUM=checksum)
    assert result.returncode != 0
    error = "DMG checksum mismatch" if checksum == "mismatch" else "invalid DMG checksum"
    assert error in result.stderr
    assert not {"hdiutil", "ditto", "xattr"}.intersection(call[0] for call in calls)
    assert not app.exists()


def test_accepts_binary_marker_and_crlf_checksums(installer):
    result, _, app = installer("--version", "v0.2.0", CHECKSUM="binary-crlf")
    assert result.returncode == 0, result.stderr
    assert (app / "version").read_text() == "0.2.0"


@pytest.mark.parametrize(("flags", "endpoint", "tag"), [
    ((), "/latest", "v0.2.0"),
    (("--prerelease",), "?per_page=100", "v0.3.0"),
])
def test_discovers_release(installer, flags, endpoint, tag):
    result, calls, app = installer(*flags)
    assert result.returncode == 0, result.stderr
    urls = [call[-1] for call in calls if call[0] == "curl"]
    assert urls[0] == API + endpoint
    assert all(url.startswith(f"{DOWNLOADS}/{tag}/") for url in urls[1:])
    assert (app / "version").read_text() == tag[1:]


@pytest.mark.parametrize("payload", ["", "{", "null", "{}", '{"tag_name":"v0.2.0"}', "[]"])
def test_rejects_bad_release_metadata(installer, payload):
    result, calls, app = installer(RELEASE_JSON=payload)
    assert result.returncode != 0
    assert "Cannot find the latest stable release" in result.stderr
    assert [call[-1] for call in calls if call[0] == "curl"] == [API + "/latest"]
    assert not app.parent.exists()


def test_same_version_is_noop_even_if_running_and_newer_version_replaces_it(installer):
    result, _, app = installer("--version", "v0.2.0")
    assert result.returncode == 0, result.stderr
    marker = app / "original"
    marker.touch()

    result, calls, _ = installer("--version", "v0.2.0", RUNNING="1")
    assert result.returncode == 0, result.stderr
    assert "already installed" in result.stdout
    assert not {"curl", "hdiutil", "ditto", "xattr"}.intersection(call[0] for call in calls)
    assert marker.exists()

    result, calls, _ = installer("--version", "v0.10.0")
    assert result.returncode == 0, result.stderr
    assert (app / "version").read_text() == "0.10.0"
    assert not marker.exists()
    assert [call[-1] for call in calls if call[0] == "xattr"] == [str(app) + ".new"]

    result, calls, _ = installer("--version", "v0.2.0")
    assert result.returncode != 0
    assert "A newer EasyICU is installed" in result.stderr
    assert not any(call[0] == "curl" for call in calls)


def test_wrong_bundle_version_detaches_without_copying(installer):
    result, calls, app = installer("--version", "v0.2.0", BUNDLE_VERSION="0.1.0")
    assert result.returncode != 0
    assert "DMG does not contain EasyICU 0.2.0" in result.stderr
    assert calls[-1] == ["hdiutil", "detach", "/dev/disk9"]
    assert not app.exists()


def test_mount_failure_still_attempts_detach(installer):
    result, calls, app = installer("--version", "v0.2.0", FAIL_ATTACH="1")
    assert result.returncode != 0
    assert "Cannot mount the DMG" in result.stderr
    assert [call[1] for call in calls if call[0] == "hdiutil"] == ["attach", "detach"]
    assert not app.exists()


@pytest.mark.skipif(os.access("/Applications", os.W_OK), reason="Linux fixture needs an unwritable /Applications")
def test_falls_back_to_user_applications_without_sudo(installer):
    result, _, app = installer("--version", "v0.2.0", use_default_directory=True)
    assert result.returncode == 0, result.stderr
    assert "Using ~/Applications" in result.stdout
    assert (app / "version").read_text() == "0.2.0"


@pytest.mark.parametrize(("flags", "expected"), [
    (("--version", "v0.2.0"), "EasyICU_0.2.0_aarch64.dmg"),
    (("--prerelease",), "latest pre-release"),
    ((), "latest stable release"),
])
def test_dry_run_has_no_side_effects(installer, flags, expected):
    result, calls, app = installer("--dry-run", *flags)
    assert result.returncode == 0, result.stderr
    assert expected in result.stdout
    assert "Verify SHA-256" in result.stdout
    assert {call[0] for call in calls} == {"uname"}
    assert not app.parent.exists()


@pytest.mark.parametrize("flags", [
    ("--version",), ("--version", ""), ("--version", "0.2.0"), ("--version", "v0.2"),
    ("--version", "v0.2.0", "--version", "v0.3.0"), ("--version", "--dry-run", "v0.2.0"),
    ("--dry-run", "--dry-run"), ("--prerelease", "--prerelease"), ("--unknown",),
])
def test_rejects_invalid_options_before_any_commands(installer, flags):
    result, calls, app = installer(*flags)
    assert result.returncode != 0
    assert "Usage:" in result.stderr
    assert calls == []
    assert not app.parent.exists()


def test_shell_syntax():
    subprocess.run(["/bin/bash", "-n", SCRIPT], check=True)


@pytest.mark.skipif(shutil.which("shellcheck") is None, reason="shellcheck is unavailable")
def test_shellcheck():
    subprocess.run(["shellcheck", SCRIPT], check=True)
