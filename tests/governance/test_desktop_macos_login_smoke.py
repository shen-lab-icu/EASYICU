"""Run the macOS sign-in gate against a loopback backend on ordinary CI."""

import os
import subprocess
import sys

import pytest
import yaml

from tests.support.desktop_bundle import DESKTOP, ROOT

STUB = r"""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Timer

parser = argparse.ArgumentParser()
for name in ('port', 'parent-pid', 'state-dir', 'runtime-dir', 'node-bin'):
    parser.add_argument('--' + name, required=True)
args = parser.parse_args()
profile = Path.cwd()
bin_dir = profile / 'bin'
assert Path(args.state_dir) == profile / 'state'
assert Path(args.runtime_dir) == profile / 'runtime'
assert os.getppid() == int(args.parent_pid)
assert Path(args.node_bin).is_file()

token = os.environ['EASYICU_DESKTOP_SESSION_TOKEN']
assert len(token) == 64
env = dict(os.environ)
env.pop('LC_CTYPE', None)  # Python can insert its C locale coercion setting.
assert env == {
    'HOME': str(profile / 'home'),
    'PATH': f'{bin_dir}:/usr/bin:/bin',
    'TMPDIR': str(profile),
    'EASYICU_CODEX_EXECUTABLE': str(bin_dir / 'codex'),
    'EASYICU_DESKTOP_SESSION_TOKEN': token,
    'EASYICU_DISABLE_PROVIDER_ENV_FILE': '1',
}
assert shutil.which('osascript') == str(bin_dir / 'osascript')
# Select CPython's default macOS controller on Linux too. Only its PATH-resolved
# subprocess is replaced, so webbrowser still generates the AppleScript input.
platform = sys.platform
try:
    sys.platform = 'darwin'
    import webbrowser
    assert isinstance(webbrowser.get(), webbrowser.MacOSXOSAScript)
finally:
    sys.platform = platform

calls = profile / 'opener.jsonl'
sample = 'https://auth.openai.com/oauth/authorize?state=desktop%20smoke&scope=openid'
if MODE == 'early':
    assert webbrowser.open(sample)


def login_url():
    with subprocess.Popen(
        [os.environ['EASYICU_CODEX_EXECUTABLE'], 'app-server'],
        env={**os.environ, 'CODEX_HOME': str(profile / 'codex-home')},
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    ) as codex:
        def request(request_id, method, params):
            print(json.dumps({'id': request_id, 'method': method, 'params': params}),
                  file=codex.stdin, flush=True)
            reply = json.loads(codex.stdout.readline())
            assert reply['id'] == request_id
            return reply['result']

        assert request(1, 'initialize', {})['codexHome'] == str(profile / 'codex-home')
        print(json.dumps({'method': 'initialized'}), file=codex.stdin, flush=True)
        assert request(2, 'account/read', {'refreshToken': False})['account'] is None
        reply = request(3, 'account/login/start', {'type': 'chatgpt', 'codexStreamlinedLogin': True})
        assert reply['type'] == 'chatgpt' and reply['loginId']
        codex.stdin.close()
        assert codex.wait(timeout=2) == 0
        return reply['authUrl']


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        assert self.path == '/api/catalog'
        self.send_response(200 if self.authorized() else 403)
        self.end_headers()

    def do_POST(self):
        assert MODE != 'early', 'the gate should reject an early opener before POST'
        assert self.authorized() and self.path == '/api/agent-runs/codex-auth/login'
        assert self.rfile.read(int(self.headers['Content-Length'])) == b'{}'
        url = login_url()
        if MODE == 'wrong_host':
            url = url.replace('auth.openai.com', 'auth.openai.com.invalid')
        if MODE == 'http_url':
            url = url.replace('https:', 'http:')
        if MODE == 'wrong_fixture':
            url += '&changed=yes'
        command = f'open location "{url}"'
        invalid_commands = {
            'extra_arg': command,
            'wrong_command': f'log "{url}"',
            'blank_command': '',
            'duplicate_command': f'{command}\n{command}',
            'partial_command': command[:-1],
        }
        if MODE in invalid_commands:
            argv = ['osascript', 'extra'] if MODE == 'extra_arg' else ['osascript']
            subprocess.run(argv, input=invalid_commands[MODE], text=True)
        elif MODE not in {'no_open', 'deferred_open'}:
            assert webbrowser.open(url)
        if MODE == 'double_open':
            assert webbrowser.open(url)
        if MODE == 'partial_call':
            calls.write_bytes(json.dumps(url).encode())
        if MODE == 'blank_call':
            calls.write_bytes(b'\n')
        reply = {'ok': True, 'login_started': True, 'browser_opened': True, 'auth_url': url}
        if MODE == 'no_url':
            del reply['auth_url']
        if MODE == 'blank_url':
            reply['auth_url'] = '  '
        if MODE == 'numeric_url':
            reply['auth_url'] = 42
        if MODE == 'different_url':
            reply['auth_url'] += '&changed=yes'
        if MODE == 'open_false':
            reply['browser_opened'] = False
        body = json.dumps(reply).encode()
        body = {
            'truncated': body[:-1],
            'null_reply': b'null',
            'duplicate_key': b'{"auth_url":null,' + body[1:],
        }.get(MODE, body)
        self.send_response(400 if MODE == 'http_error' else 200)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()
        if MODE in {'deferred_open', 'deferred_duplicate'}:
            Timer(1, webbrowser.open, args=(url,)).start()
        if MODE == 'backend_exit':
            os._exit(0)

    def authorized(self):
        return self.headers.get('X-EasyICU-Desktop-Token') == token


HTTPServer(('127.0.0.1', int(args.port)), Handler).serve_forever()
"""


CASES = {
    "ok": "",
    "deferred_open": "",
    "no_open": "expected exactly one opener call, recorded 0",
    "double_open": "expected exactly one opener call, recorded 2",
    "deferred_duplicate": "expected exactly one opener call, recorded 2",
    "backend_exit": "backend exited during opener observation",
    "wrong_host": "HTTPS URL at auth.openai.com",
    "http_url": "HTTPS URL at auth.openai.com",
    "wrong_fixture": "sign-in did not use the offline Codex fixture URL",
    **dict.fromkeys(
        ("extra_arg", "wrong_command", "blank_command", "duplicate_command", "partial_command"),
        "expected one open location URL on osascript stdin without arguments",
    ),
    "no_url": "missing a copyable auth_url",
    "blank_url": "missing a copyable auth_url",
    "numeric_url": "missing a copyable auth_url",
    "different_url": "copyable auth_url differs from the URL sent to osascript",
    "open_false": "did not report a started login and successful browser launch",
    "early": "opener was called before login start",
    "partial_call": "opener record is incomplete",
    "blank_call": "JSONDecodeError",
    "truncated": "JSONDecodeError",
    "null_reply": "missing a copyable auth_url",
    "duplicate_key": "duplicate JSON fields",
    "http_error": "login start returned HTTP 400",
    "missing_backend": "FileNotFoundError",
}


@pytest.mark.skipif(os.name != "posix", reason="the packaged opener smoke launches POSIX fixtures")
@pytest.mark.parametrize(("mode", "failure"), CASES.items(), ids=CASES)
def test_packaged_login_gate(tmp_path, monkeypatch, mode, failure):
    app = tmp_path / "Installed 临床 Apps" / "EasyICU.app"
    resources = app / "Contents/Resources/resources"
    backend = resources / "backend/easyicu-backend"
    backend.parent.mkdir(parents=True)
    (resources / "node").touch()
    if mode != "missing_backend":
        backend.write_text(f"#!{sys.executable}\nMODE = {mode!r}\n{STUB}", encoding="utf-8")
        backend.chmod(0o700)
    monkeypatch.setenv("X17_AMBIENT_SENTINEL", "must not reach the backend")
    monkeypatch.setenv("BROWSER", "ambient-browser")
    result = subprocess.run(
        [sys.executable, str(DESKTOP / "scripts/smoke_macos_login.py"), "--app", str(app)],
        capture_output=True, text=True, timeout=15,
    )
    if failure:
        assert result.returncode == 1, result
        assert failure in result.stderr
        assert result.stdout == ""
    else:
        assert result.returncode == 0, result.stderr
        assert "one opener call matched the copyable sign-in URL" in result.stdout


def test_macos_workflow_requires_login_gate_on_the_installed_app_before_upload():
    workflow = yaml.safe_load((ROOT / ".github/workflows/desktop_windows_build.yml").read_text())
    steps = workflow["jobs"]["macos"]["steps"]
    install = next(step for step in steps if "smoke_macos.py --dmg" in step.get("run", ""))
    gate = next(step for step in steps if "smoke_macos_login.py" in step.get("run", ""))
    upload = next(step for step in steps if step.get("with", {}).get("name") == "EasyICU-macos-arm64")
    assert steps.index(install) < steps.index(gate) < steps.index(upload)
    assert ' --app "$RUNNER_TEMP/EasyICU 临床 profile/Applications/EasyICU.app"' in gate["run"]
    assert gate.get("if", "success()") == "success()"
    assert gate.get("continue-on-error", False) is False
