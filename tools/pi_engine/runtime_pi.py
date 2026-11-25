"""In-sandbox TCP->Unix forwarder that launches pi_runner.mjs."""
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
            peers = {peer: self.request, self.request: peer}
            while readable := select(list(peers), [], [], 210)[0]:
                for src in readable:
                    if not (data := src.recv(65536)):
                        return
                    peers[src].sendall(data)


class _ReusableTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address, daemon_threads = True, True


def main() -> int:
    with _ReusableTCPServer(("127.0.0.1", PORT), _ForwardHandler) as srv:
        worker = Thread(target=srv.serve_forever, daemon=True)
        worker.start()
        try:
            with Path("/pi_engine/PROMPT.md").open("rb") as prompt:
                return subprocess.call([sys.argv[1], "/pi_engine/pi_runner.mjs", f"http://127.0.0.1:{PORT}/v1"], stdin=prompt)
        finally:
            srv.shutdown()
            worker.join()


if __name__ == "__main__":
    raise SystemExit(main())
