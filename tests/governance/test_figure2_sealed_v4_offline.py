import json
import subprocess
import sys

from tools.run_figure2_sealed_v4_ci import ARCHIVE_BOOTSTRAP, _PYTEST_BOOTSTRAP


def test_archive_bootstrap_allows_hostname_and_blocks_network(tmp_path):
    probe = (
        ARCHIVE_BOOTSTRAP
        + """
import socket
from unittest.mock import patch

def no_network_fallback(event, args):
    if event in {"socket.connect", "socket.getaddrinfo"}:
        raise AssertionError(f"Archive hook allowed {event}")

def assert_blocked(operation, *args):
    try:
        operation(*args)
    except RuntimeError as error:
        assert str(error) == "Figure 2 sealed replay requires offline execution"
    else:
        raise AssertionError(f"Archive hook allowed {operation.__name__}")

sys.addaudithook(no_network_fallback)
for event in (
    "socket.getnameinfo", "socket.gethostbyname", "socket.gethostbyaddr",
    "socket.bind", "socket.sendto", "socket.sendmsg", "urllib.Request",
    "os.system", "subprocess.Popen", "os.exec", "os.posix_spawn", "os.fork",
):
    assert_blocked(sys.audit, event)
assert_blocked(socket.getaddrinfo, "example.invalid", 80)

# Bypass name resolution so this probe must reach the connect audit event.
address = ("127.0.0.1", 9)
resolved = [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", address)]
with patch.object(socket, "getaddrinfo", return_value=resolved):
    assert_blocked(socket.create_connection, address)

assert socket.gethostname()
"""
    )
    subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe, str(tmp_path)],
        cwd=tmp_path,
        check=True,
    )


def test_replay_child_announces_hook_and_denies_event(tmp_path):
    package = tmp_path / "benchmarks/figure2_canonical9/successor_v4"
    package.mkdir(parents=True)
    for path in (package, package.parent, package.parent.parent):
        (path / "__init__.py").touch()
    (package / "paper_rubric_v4.py").write_text(
        "def load_figure2_paper_rubric():\n"
        "    return type('Manifest', (), {'scorer_tree_sha256': 'synthetic'})()\n"
    )
    (tmp_path / "test_probe.py").write_text(
        "import socket\nimport pytest\n"
        "def test_probe():\n"
        "    with pytest.raises(RuntimeError, match='requires offline execution'):\n"
        "        socket.getaddrinfo('127.0.0.1', 9)\n"
    )
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            _PYTEST_BOOTSTRAP,
            str(tmp_path),
            "synthetic",
            json.dumps(["test_probe.py::test_probe"]),
            "-q",
            "test_probe.py",
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "offline audit hook active: 14 denied events" in result.stdout
