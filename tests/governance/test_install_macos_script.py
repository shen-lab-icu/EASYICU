import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "install_macos.sh"
STUB = r'''
import json
import os
import shutil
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
    assert args == ["-n", "hw.optional.arm64"]
    print(env.get("APPLE_SILICON", "0"))
elif name == "pgrep":
    sys.exit(0 if env.get("RUNNING") else 1)
elif name == "defaults":
    assert args[0] == "read" and args[2] == "CFBundleShortVersionString"
    print((Path(args[1]).parent.parent / "version").read_text())
elif name == "curl":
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
    if args[0] == "attach":
        assert args[:3] == ["attach", "-nobrowse", "-readonly"] and Path(args[-1]).is_file()
        if "-mountpoint" in args and env.get("FALLBACK"):
            sys.exit(1)
        mount = Path(args[4]) if "-mountpoint" in args else Path(env["TMPDIR"]) / "Mounted Volume"
        source = mount / "EasyICU.app"
        source.mkdir(parents=True)
        (source / "version").write_text(Path(args[-1]).name.split("_")[1])
        print(f"/dev/disk9\tGUID_partition_scheme\t\n/dev/disk9s1\tApple_HFS\t{mount}")
    else:
        assert args == ["detach", "/dev/disk9"]
        if env.get("FALLBACK"):
            shutil.rmtree(Path(env["TMPDIR"]) / "Mounted Volume")
        print("Disk ejected.")
elif name == "ditto":
    source, destination = map(Path, args)
    if env.get("FAIL_COPY"):
        destination.mkdir()
        sys.exit(1)
    shutil.copytree(source, destination)
elif name == "ruby":
    assert args[:2] == ["-rfiddle/import", "-e"] and args[3] == "--"
    assert "renamex_np(*ARGV, 2)" in args[2]
    staged, installed = map(Path, args[4:])
    old = installed.with_suffix(".old")
    installed.rename(old)
    staged.rename(installed)
    old.rename(staged)
elif name == "xattr":
    assert Path(args[-1]).is_dir()
    if env.get("FAIL_XATTR"):
        if args[0] == "-dr":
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
    for name in "awk grep mkdir mktemp mv rm rmdir".split():
        (bin_dir / name).symlink_to(shutil.which(name))

    def run(installed=None, **overrides):
        if installed:
            app.mkdir(parents=True)
            (app / "version").write_text(installed)
        env = {
            "PATH": str(bin_dir), "TMPDIR": str(temp), "HOME": str(tmp_path),
            "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
            "EASYICU_INSTALL_DIR": str(app.parent), "EASYICU_RELEASE_BASE": "file:///stub-release",
            "CALLS": str(calls), "OS": "Darwin", "ARCH": "arm64",
            **overrides,
        }
        result = subprocess.run(["/bin/bash", SCRIPT], env=env, capture_output=True, text=True, timeout=20)
        records = [json.loads(line) for line in calls.read_text().splitlines()]
        assert not {"sudo", "kill", "open"}.intersection(record[0] for record in records)
        assert not list(temp.iterdir())
        assert not app.with_suffix(".app.new").exists()
        assert not app.with_suffix(".app.install-lock").exists()
        return result, records, app

    return run


@pytest.mark.parametrize(("os_name", "arch"), [("Linux", "arm64"), ("Darwin", "x86_64")])
def test_rejects_unsupported_platform(installer, os_name, arch):
    result, calls, app = installer(OS=os_name, ARCH=arch)
    assert result.returncode != 0
    assert "docs/installation.md" in result.stderr
    assert not any(command[0] == "curl" for command in calls)
    assert not app.exists()


@pytest.mark.parametrize("failure", ["BAD_HASH", "MISSING_HASH"])
def test_rejects_invalid_checksum(installer, failure):
    result, calls, app = installer(**{failure: "1"})
    assert result.returncode != 0
    assert "checksum" in result.stderr
    assert not {"hdiutil", "ditto", "xattr"}.intersection(command[0] for command in calls)
    assert not app.exists()


@pytest.mark.parametrize("upgrade", [False, True])
def test_install_and_upgrade(installer, upgrade):
    options = {"ARCH": "x86_64", "APPLE_SILICON": "1", "FALLBACK": "1"} if upgrade else {}
    version = "0.2.0" if upgrade else re.search(r"^EASYICU_VERSION=(.+)$", SCRIPT.read_text(), re.M)[1]
    if upgrade:
        options["EASYICU_VERSION"] = version
    result, calls, app = installer(installed="0.1.0" if upgrade else None, **options)
    assert result.returncode == 0, result.stderr
    assert (app / "version").read_text() == version
    assert [call[-1] for call in calls if call[0] == "curl"] == [
        f"file:///stub-release/EasyICU_{version}_aarch64.dmg", "file:///stub-release/SHA256SUMS.txt",
    ]
    mounts = [call[1:] for call in calls if call[0] == "hdiutil"]
    assert [call[0] for call in mounts] == (["attach", "attach", "detach"] if upgrade else ["attach", "detach"])
    assert "-mountpoint" in mounts[0] and "-mountpoint" not in mounts[1]
    copies = [call for call in calls if call[0] == "ditto"]
    assert len(copies) == 1 and copies[0][-1] == str(app) + ".new"
    exchanges = [call[-2:] for call in calls if call[0] == "ruby"]
    assert exchanges == ([[str(app) + ".new", str(app)]] if upgrade else [])
    clears = [call for call in calls if call[0] == "xattr"]
    assert clears == [["xattr", "-dr", "com.apple.quarantine", str(app)]]
    final_line = result.stdout.splitlines()[-1]
    assert shlex.split(final_line.split("open -a ", 1)[1])[0] == str(app)
    assert "Unsigned clinician preview" in final_line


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
    assert [command[0] for command in calls] == ["uname", "uname", "pgrep"]
    assert not app.exists()


@pytest.mark.parametrize("failure", ["FAIL_COPY", "FAIL_XATTR"])
def test_failed_upgrade_preserves_original(installer, failure):
    result, calls, app = installer(installed="0.1.0", **{failure: "1"})
    assert result.returncode != 0
    assert (app / "version").read_text() == "0.1.0"
    assert calls[-1] == ["hdiutil", "detach", "/dev/disk9"]


def test_shell_static_checks():
    source = SCRIPT.read_text()
    assert "sudo" not in source
    assert not re.search(r"\b(?:kill|killall|pkill)\b", source)
    subprocess.run(["/bin/bash", "-n", SCRIPT], check=True)


@pytest.mark.skipif(shutil.which("shellcheck") is None, reason="shellcheck is unavailable")
def test_shellcheck():
    subprocess.run(["shellcheck", SCRIPT], check=True)
