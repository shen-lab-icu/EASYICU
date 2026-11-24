"""Verify the local proxy key through the pinned SDK without provider traffic."""

from __future__ import annotations

import json
import os
import shlex
import shutil
from pathlib import Path

import pytest

from easyicu.webserver.pi_copilot.gateway import PiGatewayClient

ROOT = Path(__file__).resolve().parents[3]
APP = ROOT / "src/easyicu/webserver/pi_copilot/node_app"


def test_proxy_cache_key_survives_sidecar_resume(tmp_path: Path) -> None:
    node = shutil.which("node")
    if not node or not (APP / "node_modules/@earendil-works/pi-coding-agent/package.json").is_file():
        pytest.skip("Pinned Node dependencies are not installed in this checkout")

    payloads = tmp_path / "wire.jsonl"
    preload = tmp_path / "mock-proxy.mjs"
    preload.write_text(
        f"""
        import {{ appendFileSync, readdirSync, readFileSync }} from "node:fs";
        import {{ join }} from "node:path";
        globalThis.fetch = async (_url, options) => {{
          const body = JSON.parse(options.body);
          const directory = process.env.EASYICU_PI_SESSION_DIR;
          const file = readdirSync(directory).find(name => name.endsWith(".jsonl"));
          const session = JSON.parse(readFileSync(join(directory, file), "utf8").split("\\n", 1)[0]);
          appendFileSync({json.dumps(str(payloads))}, JSON.stringify({{
            keyMatchesSession: Boolean(body.prompt_cache_key) && body.prompt_cache_key === session.id,
            toolSchema: body.tools?.some(tool => tool.function?.name.startsWith("easyicu_")) ?? false,
          }}) + "\\n");
          const reply = {{
            id: "synthetic-chunk", object: "chat.completion.chunk", created: 1,
            model: "synthetic-chat",
            choices: [{{ index: 0, delta: {{ role: "assistant", content: "Ready." }}, finish_reason: "stop" }}],
            usage: {{ prompt_tokens: 120, completion_tokens: 10, total_tokens: 130 }},
          }};
          return new Response("data: " + JSON.stringify(reply) + "\\n\\ndata: [DONE]\\n\\n", {{
            headers: {{ "Content-Type": "text/event-stream" }},
          }});
        }};
        """,
        encoding="utf8",
    )
    wrapper = tmp_path / "node"
    wrapper.write_text(
        f"#!/bin/sh\nexec {shlex.quote(node)} --import {shlex.quote(str(preload))} \"$@\"\n",
        encoding="utf8",
    )
    wrapper.chmod(0o700)

    session_file = None
    pi_session_id = None
    for prompt in ("Say ready.", "Say ready again."):
        gateway = PiGatewayClient(
            app_dir=APP,
            session_dir=tmp_path / "sessions",
            cwd=ROOT,
            environ={
                "PATH": os.pathsep.join((str(tmp_path), str(Path(node).parent))),
                "HOME": str(tmp_path),
                "TMPDIR": str(tmp_path),
                "EASYICU_PI_PROVIDER": "easyicu-local",
                "EASYICU_PI_API_KEY": "synthetic-api-key",
                "EASYICU_PI_BASE_URL": "http://127.0.0.1:8317/v1",
                "EASYICU_PI_MODEL": "synthetic-chat",
            },
        )
        try:
            params = {"session_id": "synthetic-cache", "agent_mode": "workspace"}
            if session_file:
                params["session_file"] = session_file
            opened = gateway.request("session.create", params, timeout=20)
            session_file = opened["session_file"]
            if pi_session_id is not None:
                assert opened["pi_session_id"] == pi_session_id
            pi_session_id = opened["pi_session_id"]
            state = gateway.request(
                "session.prompt", {"session_id": "synthetic-cache", "message": prompt}, timeout=20,
            )
            assert state["transcript"][-1]["stop_reason"] == "stop"
        finally:
            gateway.close()

    first, second = [json.loads(line) for line in payloads.read_text(encoding="utf8").splitlines()]
    assert first["keyMatchesSession"] and second["keyMatchesSession"]
    assert first["toolSchema"] and second["toolSchema"]
