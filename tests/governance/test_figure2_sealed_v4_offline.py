import subprocess
import sys

from tools.run_figure2_sealed_v4_ci import ARCHIVE_BOOTSTRAP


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
