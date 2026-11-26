import json
import subprocess
import sys

from tools import run_figure2_sealed_v4_ci as runner
from tools.run_figure2_sealed_v4_ci import ARCHIVE_BOOTSTRAP


def test_archive_bootstrap_allows_hostname_and_blocks_network(tmp_path):
    probe = (
        ARCHIVE_BOOTSTRAP
        + """
import os
import socket
import subprocess
import urllib.request
def no_fallback(event, args):
    if event in {"socket.getaddrinfo", "socket.getnameinfo", "socket.gethostbyname",
                 "socket.gethostbyaddr", "socket.bind", "socket.connect", "socket.sendto",
                 "socket.sendmsg", "urllib.Request", "os.system", "subprocess.Popen",
                 "os.exec", "os.posix_spawn", "os.fork", "os.forkpty"}:
        raise AssertionError(f"Archive hook allowed {event}")

def assert_blocked(operation, *args):
    try:
        operation(*args)
    except RuntimeError as error:
        assert str(error) == "Figure 2 sealed replay requires offline execution"
    else:
        raise AssertionError(f"Archive hook allowed {operation}")

sys.addaudithook(no_fallback)
address = ("127.0.0.1", 9)
sock = socket.socket()
datagram = socket.socket(type=socket.SOCK_DGRAM)
for operation, args in (
    (socket.getaddrinfo, ("127.0.0.1", 9)),
    (socket.getnameinfo, (address, 0)),
    (socket.gethostbyname, ("localhost",)),
    (socket.gethostbyaddr, ("127.0.0.1",)),
    (sock.bind, (address,)), (sock.connect, (address,)),
    (sock.connect_ex, (address,)), (datagram.sendto, (b"x", address)),
    (datagram.sendmsg, ([b"x"], [], 0, address)),
    (urllib.request.urlopen, ("http://127.0.0.1:9/",)),
    (os.system, ("true",)), (subprocess.Popen, ([sys.executable],)),
    (os.execv, (sys.executable, [sys.executable])),
    (os.posix_spawn, (sys.executable, [sys.executable], {})),
    (os.posix_spawnp, (sys.executable, [sys.executable], {})),
    (os.fork, ()), (os.forkpty, ()),
):
    assert_blocked(operation, *args)
assert socket.gethostname()
"""
    )
    subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe, str(tmp_path)],
        cwd=tmp_path,
        check=True,
    )


def test_replay_child_announces_hook_and_denies_event(tmp_path, capsys, monkeypatch):
    package = tmp_path / "benchmarks/figure2_canonical9/successor_v4"
    package.mkdir(parents=True)
    for path in (package, *package.parents[:2]):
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
    policy = package.parent / "figure2_versioned_ci_v4.json"
    policy.write_text(
        json.dumps({"expected_successor_nodes": ["test_probe.py::test_probe"]})
    )
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(runner, "FIGURE2_V4_SEAL_DIGEST", "synthetic")
    runner._replay(tmp_path, work, tmp_path, {"files": {}})
    assert capsys.readouterr().out == "offline audit hook active: 15 denied events\n"
    assert "1 passed" in (tmp_path / "test_probe.log").read_text()
