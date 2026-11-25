"""Agent-namespace runtime wrapper (reused from C180 spike/harness/runtime.py, P-only).

Runs inside the network-isolated agent bwrap. Exposes a local TCP loopback port
forwarding exclusively to the host Unix socket /bridge/gateway.sock, then starts
the headless pi 1.6.0 session with PROMPT.md on stdin.
"""

from __future__ import annotations

from pathlib import Path
from select import select
import socket
import socketserver
import subprocess
import sys
from threading import Thread

PORT = 17592


class _ForwardHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
            peer.connect("/bridge/gateway.sock")
            endpoints = {peer: self.request, self.request: peer}
            while True:
                readable, _, _ = select(list(endpoints), [], [], 210)
                if not readable:
                    break
                for source in readable:
                    data = source.recv(65_536)
                    if not data:
                        return
                    endpoints[source].sendall(data)


class _ReusableTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> int:
    node_program = sys.argv[1]
    with _ReusableTCPServer(("127.0.0.1", PORT), _ForwardHandler) as forwarding:
        worker = Thread(target=forwarding.serve_forever, daemon=True)
        worker.start()
        try:
            command = [node_program, "/pi_engine/pi_runner.mjs", f"http://127.0.0.1:{PORT}/v1"]
            with Path("/pi_engine/PROMPT.md").open("rb") as prompt:
                return subprocess.call(command, stdin=prompt)
        finally:
            forwarding.shutdown()
            worker.join()


if __name__ == "__main__":
    raise SystemExit(main())
