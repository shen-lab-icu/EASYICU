"""Offline hosted Pi sessions with a synthetic model transport."""

import os
import shutil
import time
from pathlib import Path

import pytest

from easyicu.webserver.pi_copilot.gateway import PiGatewayClient
from easyicu.webserver.pi_copilot.service import PiCopilotService

PI_NODE_APP = Path(__file__).resolve().parents[2] / "src/easyicu/webserver/pi_copilot/node_app"
_PINNED_DEPS = (
    Path.home()
    / "easyicu_dev9/m1/code_b1a43dbee/src/easyicu/webserver/pi_copilot/node_app/node_modules"
)


def hosted_pi_sidecar(tmp_path, monkeypatch, model_fixture):
    dependencies = Path(os.environ.get("PM4_PI_NODE_MODULES", str(_PINNED_DEPS)))
    if not dependencies.is_dir() or not shutil.which("node"):
        pytest.skip("The locally installed pinned Pi runtime is required.")
    app = tmp_path / "node_app"
    shutil.copytree(PI_NODE_APP, app, ignore=shutil.ignore_patterns("node_modules"))
    (app / "node_modules").symlink_to(dependencies, target_is_directory=True)
    shutil.copyfile(PI_NODE_APP.parent / "tool_catalog.json", tmp_path / "tool_catalog.json")
    (app / "shared").mkdir()
    shutil.copyfile(
        PI_NODE_APP.parents[1] / "static/js/screens-guided-pi-research-draft.js",
        app / "shared/screens-guided-pi-research-draft.cjs",
    )
    fixture = app / "src/model-fixture.mjs"
    fixture.write_text(model_fixture, encoding="utf-8")
    entry = app / "src/main.mjs"
    entry.write_text(
        'import "./model-fixture.mjs";\n' + entry.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    gateway = PiGatewayClient(
        app_dir=app,
        session_dir=tmp_path / "sessions",
        cwd=tmp_path / "workspace",
        environ={
            "PATH": str(Path(shutil.which("node")).parent),
            "TMPDIR": str(tmp_path),
            "EASYICU_PI_API_KEY": "offline-fixture-key",
            "EASYICU_PI_PROVIDER": "easyicu-local",
            "EASYICU_PI_BASE_URL": "http://127.0.0.1:1/v1",
            "EASYICU_PI_MODEL": "synthetic",
            "EASYICU_PI_API": "openai-completions",
        },
    )
    monkeypatch.setattr(gateway, "_runtime_integrity_status", lambda **_: True)
    installation_status = gateway.installation_status
    monkeypatch.setattr(
        gateway,
        "installation_status",
        lambda: {
            **installation_status(),
            "provider_connection_verified": True,
        },
    )
    service = PiCopilotService(gateway=gateway, store_path=tmp_path / "copilot.json")
    monkeypatch.setattr(service, "_provider_gate", lambda **_: {})
    try:
        yield service
    finally:
        process = gateway._process
        if process and process.poll() is None and process.stdin is not None:
            process.stdin.close()
            process.wait(timeout=5)
        service.close()


def wait_for_hosted_turn(condition):
    deadline = time.monotonic() + 30
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert condition()
