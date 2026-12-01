import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tests.support.desktop_bundle import load_script

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "install_macos.sh"
LATEST_RELEASE_URL = "https://api.github.com/repos/shen-lab-icu/EASYICU/releases/latest"
STABLE_RELEASE = {"tag_name": "v1.4.7", "draft": False, "prerelease": False}
RELEASE_VERSION = STABLE_RELEASE["tag_name"][1:]
RELEASE_DOWNLOAD_URL = f"https://github.com/shen-lab-icu/EASYICU/releases/download/{STABLE_RELEASE['tag_name']}"
STUB = r'''
import fcntl
import json
import os
import shutil
import signal
import sys
from pathlib import Path

name = Path(sys.argv[0]).name
args = sys.argv[1:]
env = os.environ
with open(env["CALLS"], "a") as log:
    log.write(json.dumps([name, *args]) + "\n")

if name == "uname":
    print(env["OS"] if args == ["-s"] else env["ARCH"])
elif name == "sysctl":
    assert args == ["-n", "sysctl.proc_translated"]
    if "TRANSLATED" not in env:
        sys.exit(1)
    print(env["TRANSLATED"])
elif name == "pgrep":
    sys.exit(0 if env.get("RUNNING") else 1)
elif name == "defaults":
    assert args[0] == "read" and args[2] == "CFBundleShortVersionString"
    print((Path(args[1]).parent.parent / "version").read_text())
elif name == "curl":
    if args[0] == "-fsSL":
        assert args == ["-fsSL", "--retry", "3", env["LATEST_RELEASE_URL"]]
        print(env["RELEASE_JSON"])
        sys.exit(0)
    assert args[:4] == ["-fL", "--retry", "3", "-o"]
    destination, url = args[4:]
    assert url.endswith("/" + Path(destination).name)
    if url.endswith("SHA256SUMS.txt"):
        digest = "b" if env.get("BAD_HASH") else "a"
        item = "other.dmg" if env.get("MISSING_HASH") else next(Path(destination).parent.glob("*.dmg")).name
        Path(destination).write_text(digest * 64 + "  " + item + "\n")
    else:
        Path(destination).touch()
elif name == "shasum":
    assert args[:2] == ["-a", "256"] and Path(args[2]).is_file()
    print("a" * 64 + "  " + args[2])
elif name == "hdiutil":
    # Make the former fallback available so the upgrade test detects a retry.
    fallback_mount = Path(env["TMPDIR"]) / "Mounted Volume"
    if args[0] == "attach":
        assert args[:3] == ["attach", "-nobrowse", "-readonly"] and Path(args[-1]).is_file()
        if "-mountpoint" in args and env.get("FAIL_ATTACH"):
            sys.exit(1)
        mount = Path(args[4]) if "-mountpoint" in args else fallback_mount
        source = mount / "EasyICU.app"
        source.mkdir(parents=True)
        (source / "version").write_text(Path(args[-1]).name.split("_")[1])
        if env.get("EXTERNAL_QUARANTINE"):
            (source / "external").symlink_to(env["EXTERNAL_QUARANTINE"])
        print(f"/dev/disk9\tGUID_partition_scheme\t\n/dev/disk9s1\tApple_HFS\t{mount}")
    else:
        target = Path(args[1])
        assert len(args) == 2
        if target == Path("/dev/disk9"):
            if fallback_mount.exists():
                shutil.rmtree(fallback_mount)
        else:
            assert target.name == "mount" and target.parent.parent == Path(env["TMPDIR"])
        print("Disk ejected.")
elif name == "ditto":
    source, destination = map(Path, args)
    if env.get("FAIL_COPY"):
        destination.mkdir()
        sys.exit(1)
    shutil.copytree(source, destination, symlinks=True)
elif name == "ruby":
    if args[0] == "-rjson":
        os.execv(env["SYSTEM_RUBY"], [env["SYSTEM_RUBY"], *args])
    if args[0] == "-e":
        assert args[1] == 'exit(File.for_fd(9).flock(File::LOCK_EX | File::LOCK_NB) ? 0 : 1)'
        try:
            fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(1)
        sys.exit(0)
    assert args[:2] == ["-rfiddle/import", "-e"] and args[3] == "--"
    assert "renamex_np(*ARGV, 2)" in args[2]
    staged, installed = map(Path, args[4:])
    old = installed.with_suffix(".old")
    installed.rename(old)
    staged.rename(installed)
    old.rename(staged)
    if env.get("INTERRUPT_AFTER_SWAP"):
        os.kill(os.getppid(), signal.SIGKILL)
elif name == "xattr":
    bundle = Path(args[-1])
    assert bundle.is_dir()
    if env.get("INTERRUPT_XATTR"):
        os.kill(os.getppid(), signal.SIGTERM)
        sys.exit(1)
    external = bundle / "external"
    if external.is_symlink():
        quarantined = external.resolve().with_suffix(".quarantine")
        if "d" in args[0]:
            if "s" in args[0]:
                sys.exit(1)
            quarantined.unlink()
        elif "s" not in args[0] and quarantined.exists():
            print(f"{external}: com.apple.quarantine")
    if env.get("FAIL_XATTR"):
        if "d" in args[0]:
            sys.exit(1)
        print(f"{args[-1]}: com.apple.quarantine")
else:
    sys.exit(99)
'''


@pytest.fixture
def installer(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls.jsonl"
    temp = tmp_path / "temp"
    temp.mkdir()
    app = tmp_path / "Apps with spaces" / "EasyICU.app"
    stub = bin_dir / "stub"
    stub.write_text(f"#!{sys.executable}\n" + STUB)
    stub.chmod(0o700)
    for name in "uname sysctl curl shasum hdiutil ditto xattr defaults pgrep open ruby sudo kill".split():
        (bin_dir / name).symlink_to(stub)
    for name in "awk grep ln mkdir mktemp mv readlink rm rmdir".split():
        (bin_dir / name).symlink_to(shutil.which(name))

    def run(*args, installed=None, retains_pending=False, **overrides):
        if installed:
            app.mkdir(parents=True)
            (app / "version").write_text(installed)
        env = {
            "PATH": str(bin_dir), "TMPDIR": str(temp), "HOME": str(tmp_path),
            "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
            "EASYICU_INSTALL_DIR": str(app.parent), "SYSTEM_RUBY": shutil.which("ruby"),
            "LATEST_RELEASE_URL": LATEST_RELEASE_URL, "RELEASE_JSON": json.dumps(STABLE_RELEASE),
            "CALLS": str(calls), "OS": "Darwin", "ARCH": "arm64",
            **overrides,
        }
        existing_temp = set(temp.iterdir())
        calls.write_text("")
        result = subprocess.run(["/bin/bash", SCRIPT, *args], env=env, capture_output=True, text=True, timeout=20)
        records = [json.loads(line) for line in calls.read_text().splitlines()]
        assert not {"sudo", "kill", "open"}.intersection(record[0] for record in records)
        if not retains_pending:
            assert set(temp.iterdir()) == existing_temp
            assert not app.with_suffix(".app.new").exists()
            assert not app.with_suffix(".app.install-pending").is_symlink()
        assert not app.with_suffix(".app.install-lock").exists()
        return result, records, app

    return run


def test_rejects_unsupported_platform(installer):
    result, calls, app = installer(OS="Linux")
    assert result.returncode != 0
    assert "docs/installation.md" in result.stderr
    assert not any(command[0] == "curl" for command in calls)
    assert not app.exists()


def test_installs_native_intel_dmg(installer):
    result, calls, app = installer(ARCH="x86_64")
    assert result.returncode == 0, result.stderr
    assert [call[-1] for call in calls if call[0] == "curl"] == [
        LATEST_RELEASE_URL,
        f"{RELEASE_DOWNLOAD_URL}/EasyICU_{RELEASE_VERSION}_x86_64.dmg",
        f"{RELEASE_DOWNLOAD_URL}/SHA256SUMS.txt",
    ]
    assert (app / "version").read_text() == RELEASE_VERSION


@pytest.mark.parametrize("failure", ["BAD_HASH", "MISSING_HASH"])
def test_rejects_invalid_checksum(installer, failure):
    result, calls, app = installer(**{failure: "1"})
    assert result.returncode != 0
    error = "DMG checksum mismatch" if failure == "BAD_HASH" else "Missing or invalid DMG checksum"
    assert error in result.stderr
    assert not {"hdiutil", "ditto", "xattr"}.intersection(command[0] for command in calls)
    assert not app.exists()


@pytest.mark.parametrize("upgrade", [False, True])
def test_install_and_upgrade(installer, tmp_path, upgrade):
    args = ("--version", STABLE_RELEASE["tag_name"]) if upgrade else ()
    options = {"ARCH": "x86_64", "TRANSLATED": "1"} if upgrade else {}
    if upgrade:
        blocked, calls, app = installer(*args, installed="0.1.0", FAIL_ATTACH="1", **options)
        mounts = [call[1:] for call in calls if call[0] == "hdiutil"]
        assert [call[0] for call in mounts] == ["attach", "detach"]
        assert mounts[0][:4] == ["attach", "-nobrowse", "-readonly", "-mountpoint"]
        assert mounts[1] == ["detach", mounts[0][4]]
        assert blocked.returncode != 0
        assert "Cannot mount the DMG" in blocked.stderr
        assert (app / "version").read_text() == "0.1.0"
        assert not {"ditto", "xattr"}.intersection(call[0] for call in calls)

    result, calls, app = installer(*args, **options)
    assert result.returncode == 0, result.stderr
    assert (app / "version").read_text() == RELEASE_VERSION
    discovery = [] if upgrade else [LATEST_RELEASE_URL]
    assert [call[-1] for call in calls if call[0] == "curl"] == [
        *discovery,
        f"{RELEASE_DOWNLOAD_URL}/EasyICU_{RELEASE_VERSION}_aarch64.dmg",
        f"{RELEASE_DOWNLOAD_URL}/SHA256SUMS.txt",
    ]
    attach, detach = [call for call in calls if call[0] == "hdiutil"]
    assert attach[:5] == ["hdiutil", "attach", "-nobrowse", "-readonly", "-mountpoint"]
    mount, dmg = map(Path, attach[5:])
    assert mount == dmg.parent / "mount"
    assert dmg.parent.parent == tmp_path / "temp"
    assert detach == ["hdiutil", "detach", "/dev/disk9"]
    assert calls.index(["shasum", "-a", "256", str(dmg)]) < calls.index(attach)
    copies = [call for call in calls if call[0] == "ditto"]
    assert len(copies) == 1 and copies[0][-1] == str(app) + ".new"
    exchanges = [call[-2:] for call in calls if call[:2] == ["ruby", "-rfiddle/import"]]
    assert exchanges == ([[str(app) + ".new", str(app)]] if upgrade else [])
    clears = [call for call in calls if call[0] == "xattr"]
    assert clears == [["xattr", "-drs", "com.apple.quarantine", str(app) + ".new"]]
    final_line = result.stdout.splitlines()[-1]
    assert shlex.split(final_line.split("open -a ", 1)[1]) == [str(app)]


def test_same_version_skips_download(installer):
    result, calls, app = installer(installed="0.2.0", EASYICU_VERSION="0.2.0")
    assert result.returncode == 0
    assert "already installed" in result.stdout
    assert not any(command[0] == "curl" for command in calls)
    assert (app / "version").read_text() == "0.2.0"


def test_running_app_blocks_install(installer):
    result, calls, app = installer(RUNNING="1")
    assert result.returncode != 0
    assert "Quit EasyICU" in result.stderr
    assert [command[0] for command in calls[:2]] == ["uname", "uname"]
    assert sorted(command[0] for command in calls[2:4]) == ["curl", "ruby"]
    assert [command[:2] for command in calls[4:]] == [["ruby", "-e"], ["pgrep", "-ixq"]]
    assert [call[-1] for call in calls if call[0] == "curl"] == [LATEST_RELEASE_URL]
    assert not app.exists()


@pytest.mark.parametrize("failure", ["FAIL_COPY", "FAIL_XATTR"])
def test_failed_upgrade_preserves_original(installer, failure):
    result, calls, app = installer(installed="0.1.0", **{failure: "1"})
    assert result.returncode != 0
    error = "App copy failed" if failure == "FAIL_COPY" else "Cannot clear app quarantine"
    assert error in result.stderr
    assert (app / "version").read_text() == "0.1.0"
    assert calls[-1] == ["hdiutil", "detach", "/dev/disk9"]


def test_sigterm_during_quarantine_preserves_original_and_allows_retry(installer):
    result, calls, app = installer(installed="0.1.0", EASYICU_VERSION="0.2.0", INTERRUPT_XATTR="1")
    assert result.returncode != 0
    assert (app / "version").read_text() == "0.1.0"
    assert not any(call[:2] == ["ruby", "-rfiddle/import"] for call in calls)
    assert calls[-1] == ["hdiutil", "detach", "/dev/disk9"]

    retry, calls, _ = installer(EASYICU_VERSION="0.2.0")
    assert retry.returncode == 0, retry.stderr
    assert (app / "version").read_text() == "0.2.0"
    assert any(call[0] == "xattr" for call in calls)


def test_recovers_pending_install_before_same_version_fast_path(installer):
    result, calls, app = installer(
        installed="0.1.0", retains_pending=True, EASYICU_VERSION="0.2.0", INTERRUPT_AFTER_SWAP="1",
    )
    assert result.returncode == -signal.SIGKILL
    assert (app / "version").read_text() == "0.2.0"
    assert (app.with_suffix(".app.new") / "version").read_text() == "0.1.0"
    assert app.with_suffix(".app.install-pending").is_symlink()
    assert [call[0] for call in calls][-2:] == ["pgrep", "ruby"]
    assert any(call[0] == "xattr" for call in calls)

    retry, calls, _ = installer(EASYICU_VERSION="0.2.0")
    assert retry.returncode == 0, retry.stderr
    assert "already installed" in retry.stdout
    assert not {"curl", "xattr"}.intersection(call[0] for call in calls)


def test_lock_blocks_recovery_while_another_installer_is_active(installer):
    import fcntl

    _, _, app = installer(installed="0.2.0", EASYICU_VERSION="0.2.0")
    stage = app.with_suffix(".app.new")
    stage.mkdir()
    pending = app.with_suffix(".app.install-pending")
    pending.symlink_to(stage.name)

    descriptor = os.open(app.parent, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        result, calls, _ = installer(EASYICU_VERSION="0.2.0", retains_pending=True)
    finally:
        os.close(descriptor)

    assert result.returncode != 0
    assert "Cannot lock the install directory" in result.stderr
    assert pending.is_symlink() and stage.is_dir()
    assert not {"curl", "defaults", "xattr"}.intersection(call[0] for call in calls)


@pytest.mark.parametrize("target", [None, "unrelated", "EasyICU.app.new\n"])
def test_invalid_pending_marker_preserves_unowned_stage(installer, target):
    _, _, app = installer(installed="0.2.0", EASYICU_VERSION="0.2.0")
    stage = app.with_suffix(".app.new")
    stage.mkdir()
    pending = app.with_suffix(".app.install-pending")
    if target is None:
        pending.touch()
    else:
        pending.symlink_to(target)

    result, calls, _ = installer(EASYICU_VERSION="0.2.0", retains_pending=True)
    assert result.returncode != 0
    assert "Cannot recover the pending install" in result.stderr
    assert stage.is_dir()
    assert not {"curl", "defaults", "xattr"}.intersection(call[0] for call in calls)


def test_quarantine_operations_do_not_follow_bundle_symlinks(installer, tmp_path):
    external = tmp_path / "external.dat"
    external.touch()
    quarantine = external.with_suffix(".quarantine")
    quarantine.touch()

    result, calls, app = installer(EXTERNAL_QUARANTINE=str(external))
    assert result.returncode == 0, result.stderr
    assert (app / "external").is_symlink()
    assert (app / "external").resolve() == external
    assert quarantine.exists()
    assert [call[1:3] for call in calls if call[0] == "xattr"] == [
        ["-drs", "com.apple.quarantine"], ["-rs", str(app) + ".new"],
    ]


@pytest.mark.parametrize(("platform", "runner", "artifact_var", "name", "target"), [
    ("macos", "macOS", "MAC_DMG", "EasyICU_0.2.0_aarch64.dmg", "aarch64-apple-darwin"),
    ("windows", "Windows", "WINDOWS_INSTALLER", "EasyICU_0.2.0_x64-setup.exe", "x86_64-pc-windows-msvc"),
])
def test_signing_checklist_refreshes_receipt_for_final_bytes(tmp_path, platform, runner, artifact_var, name, target):
    checklist = SCRIPT.parents[1] / "docs" / "release_checklist.md"
    _, yaml_block = checklist.read_text(encoding="utf-8").split("```yaml\n", 1)
    steps = yaml.safe_load(yaml_block.split("\n```", 1)[0])["steps"]
    assert ["Sign and notarize macOS desktop bundle", "Authenticode-sign Windows installer"] == [
        step["name"] for step in steps[:-1]
    ]
    receipt_step = steps[-1]
    assert receipt_step["shell"] == "python"

    artifact = tmp_path / name
    unsigned = b"synthetic unsigned installer"
    signed = b"synthetic signed installer"
    artifact.write_bytes(signed)
    receipt_path = tmp_path / "build-inputs.json"
    original = {
        "source_commit": "a" * 40, "source_dirty": False, "target": target,
        "lock_hashes": {"synthetic": "b" * 64},
        "installer": {"name": "unsigned-" + name, "sha256": hashlib.sha256(unsigned).hexdigest()},
    }
    receipt_path.write_text(json.dumps(original), encoding="utf-8")
    verify = load_script("verify_desktop_artifact").verify_installer
    with pytest.raises(ValueError, match=f"{platform}_artifact_digest_mismatch"):
        verify(tmp_path, original["source_commit"], platform)

    env = {
        "PYTHONPATH": os.environ.get("PYTHONPATH", ""), "RUNNER_OS": runner, artifact_var: str(artifact),
        "EASYICU_DESKTOP_BUILD_DIR": str(tmp_path),
    }
    subprocess.run([sys.executable, "-c", receipt_step["run"]], env=env, check=True, timeout=20)
    digest = hashlib.sha256(signed).hexdigest()
    assert verify(tmp_path, original["source_commit"], platform) == (artifact.resolve(), digest)
    assert json.loads(receipt_path.read_text(encoding="utf-8")) == {
        **original, "installer": {"name": name, "sha256": digest},
    }


def test_shell_static_checks():
    source = SCRIPT.read_text()
    assert "sudo" not in source
    assert not re.search(r"\b(?:kill|killall|pkill)\b", source)
    subprocess.run(["/bin/bash", "-n", SCRIPT], check=True)


@pytest.mark.skipif(shutil.which("shellcheck") is None, reason="shellcheck is unavailable")
def test_shellcheck():
    subprocess.run(["shellcheck", SCRIPT], check=True)
