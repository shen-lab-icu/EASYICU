"""Exercise hosted lifecycle decisions with real synthetic children and Unix sockets."""

import json
import os
import select
import socket
import subprocess
import sys

import psutil
import pytest
from pathlib import Path
from tempfile import TemporaryDirectory

from tools import hosted_instances as tooling


LISTENER = """
import signal, socket, sys

if 'ignore-term' in sys.argv:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
with socket.socket(socket.AF_UNIX) as listener:
    listener.bind(sys.argv[sys.argv.index('--uds') + 1])
    listener.listen()
    if 'ignore-term' in sys.argv:
        print('ready', flush=True)
    while True:
        signal.pause()
"""


@pytest.fixture
def instance(tmp_path_factory):
    # Keep the pathname within the Unix socket address limit.
    # Skip the xdist worker directory so the Unix socket pathname stays short.
    with TemporaryDirectory(prefix="i", dir=tmp_path_factory.getbasetemp().parent) as directory:
        root = Path(directory)
        (root / "run").mkdir(mode=0o700)
        env = {"EASYICU_WEB_UNIX_SOCKET": str(root / "run/web.sock"),
               "EASYICU_CODE_ROOT": str(tooling.CHECKOUT)}
        path = root / "instance.env"
        path.write_text("".join(f"{key}={json.dumps(value)}\n" for key, value in env.items()))
        path.chmod(0o600)
        yield root


@pytest.fixture
def child():
    popen = subprocess.Popen
    processes = []

    def spawn(script, *args, **kwargs):
        process = popen([sys.executable, "-c", script, *args], **kwargs)
        processes.append(process)
        return process

    yield spawn
    for process in processes:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=5)
        if process.stdout is not None:
            process.stdout.close()


def test_stop_kills_unresponsive_child(instance, child, monkeypatch):
    path = instance / "run/web.sock"
    process = child(LISTENER, "uvicorn", "easyicu.webserver.app:app", "--uds", str(path),
                    "ignore-term", stdout=subprocess.PIPE)
    assert select.select([process.stdout], [], [], 5)[0]
    assert process.stdout.readline() == b"ready\n"
    pid_file = tooling._pid_path(instance)
    pid_file.write_text(json.dumps({"pid": process.pid, "create_time": psutil.Process(process.pid).create_time()}))
    monkeypatch.setattr(tooling, "STOP_GRACE_SECONDS", 0.1, raising=False)

    assert tooling.stop_instance(instance) == "killed_after_timeout"
    assert process.poll() is not None
    assert not pid_file.exists()
    assert not path.exists()


def test_stop_preserves_other_process_and_socket(instance, child, monkeypatch):
    path = instance / "run/web.sock"
    process = child(LISTENER, "uvicorn", "easyicu.webserver.app:app", "--uds", str(path),
                    "ignore-term", stdout=subprocess.PIPE)
    assert select.select([process.stdout], [], [], 5)[0]
    assert process.stdout.readline() == b"ready\n"
    record = tooling._pid_path(instance)
    record.write_text(json.dumps({"pid": process.pid,
                                  "create_time": psutil.Process(process.pid).create_time() - 0.005}))
    wait = psutil.Process.wait
    # Cap a broken stop path during the baseline and identity mutation runs.
    monkeypatch.setattr(psutil.Process, "wait", lambda process, timeout: wait(process, min(timeout, 0.1)))

    outcome = tooling.stop_instance(instance)
    assert process.poll() is None
    assert path.is_socket()
    assert outcome == "not_running"


def test_start_refuses_live_socket(instance, monkeypatch):
    def unexpected_launch(*args, **kwargs):
        pytest.fail("a live socket must prevent launch")

    monkeypatch.setattr(tooling.subprocess, "Popen", unexpected_launch)
    path = instance / "run/web.sock"
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(os.fspath(path))
        listener.listen()
        with pytest.raises(ValueError) as error:
            tooling.start_instance(instance)

    assert error.value.code == "socket_in_use"
    assert path.is_socket()


def test_start_removes_stale_socket_and_waits(instance, child, monkeypatch):
    path = instance / "run/web.sock"
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(os.fspath(path))

    def launch(command, **kwargs):
        assert not path.exists(), "a stale socket must be removed before launch"
        return child(LISTENER, *command[2:], **kwargs)

    monkeypatch.setattr(tooling.subprocess, "Popen", launch)
    tooling.start_instance(instance)

    with socket.socket(socket.AF_UNIX) as peer:
        peer.connect(os.fspath(path))
    assert tooling._recorded_process(instance) is not None


def test_start_reports_child_exit_with_private_log(instance, child, monkeypatch):
    def launch(command, **kwargs):
        process = child("raise SystemExit(3)", **kwargs)
        process.wait(timeout=5)
        return process

    monkeypatch.setattr(tooling.subprocess, "Popen", launch)
    with pytest.raises(ValueError) as error:
        tooling.start_instance(instance)

    assert error.value.code == "process_exited"
    assert error.value.log_path == instance / "run/web.log"
    assert not tooling._pid_path(instance).exists()


def test_start_timeout_reaps_child(instance, child, monkeypatch):
    def launch(command, **kwargs):
        started.append(child("import signal\nwhile True: signal.pause()", *command[2:], **kwargs))
        return started[-1]

    started = []
    monkeypatch.setattr(tooling.subprocess, "Popen", launch)
    monkeypatch.setattr(tooling, "START_TIMEOUT_SECONDS", 0.1, raising=False)

    with pytest.raises(ValueError) as error:
        tooling.start_instance(instance)

    assert error.value.code == "startup_timeout"
    assert started[0].poll() is not None
    assert not tooling._pid_path(instance).exists()
