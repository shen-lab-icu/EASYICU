"""Synthetic failures at recorded dispatch and the provider request boundary."""

from http.client import HTTPConnection
from io import StringIO
import json
import os
import socket
from subprocess import CompletedProcess
from types import SimpleNamespace
from uuid import uuid4

import duckdb
from lifelines import CoxPHFitter
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pytest
from pydantic import ValidationError

from easyicu.pi_engine import tools_data
from easyicu.pi_engine.contracts import EngineConfig
from tests.support.node import run_node
import test_provider_payload_canary as canary

TEXT = "SaffronDiagnosticError"
NUMBER = 42.781943
STAMP = "2292-02-03T04:05:06"
TABLE = "tables/error_probe.parquet"
BUILD = "pe_data_build_table"
SANDBOX = "pe_sandbox_run_python"


def _no_canary(bodies):
    markers = {"free_text": [TEXT], "numeric": [NUMBER], "timestamp": [STAMP]}
    if any(TEXT.encode() in body for body in bodies):
        pytest.fail("row canary reached raw provider payload", pytrace=False)
    canary._assert_no_canaries(bodies, markers)


def _setup_gateway(root, monkeypatch, names, *, relay=None, source=None):
    monkeypatch.syspath_prepend(str(canary.ROOT / "tools/pi_engine"))
    from gateway_pi import PiGateway

    (root / "bridge").mkdir()
    (root / "work").mkdir(exist_ok=True)
    gateway = PiGateway(
        "\0" + uuid4().hex,
        run=root,
        stage={},
        model=canary.MODEL,
        stub=False,
        relay=relay,
        config=EngineConfig(engine="pi", disabled_tool_groups={"safeguards"}),
        allowed_tools=names,
        **dict.fromkeys(("api_key", "proxy_env", "node_bin", "pi_modules")),
        event_sink=StringIO(),
        guard_sink=StringIO(),
        utc_now_fn=lambda: "synthetic",
        events_cls=lambda: SimpleNamespace(consume=lambda _: None, total=0),
        source_override=source or {},
    )
    gateway.scope_checked = True  # Exercise provider output on an established turn.
    return gateway


def _request(gateway, tool=None, output=None):
    item = dict(type="function_call_output", call_id="call_pm7_stub_0", output=output)
    request = dict(model=canary.MODEL, stream=True, input=[item] if output else [])
    request["tools"] = [dict(type="function", name=tool)] if tool else []
    client = HTTPConnection("localhost", timeout=10)
    with socket.socket(socket.AF_UNIX) as client.sock:
        client.sock.settimeout(10)
        client.sock.connect(gateway.server_address)
        client.request("POST", "/v1/responses", json.dumps(request).encode())
        response = client.getresponse()
        return response.status, response.read()


def _producer(case, root, seen):
    value = pd.read_parquet(root / "work" / TABLE).iloc[0]
    try:
        if case == "extract":
            raise OSError(f"Cannot decode the record containing {value.measure}")
        if case.endswith("_schema"):
            detail = {
                "type": "value_error",
                "ctx": {"error": ValueError(value.measure)},
            }
            raise ValidationError.from_exception_data("SyntheticRow", [detail])
        if case == "pandas_date":
            pd.Timestamp(value.stamp).as_unit("ns")
        elif case == "arrow_cast":
            pc.cast(pa.array([value.measure]), pa.int64())
        else:
            with duckdb.connect(config={"threads": 1}) as database:
                if case == "duck_unique":
                    database.execute("CREATE TABLE probe(measure VARCHAR UNIQUE)")
                    database.execute("INSERT INTO probe VALUES (?)", [value.measure])
                    database.execute("INSERT INTO probe VALUES (?)", [value.measure])
                elif case == "duck_bad_cast":
                    database.execute("SELECT CAST(? AS INTEGER[])", [value.measure])
                else:
                    database.execute("SELECT CAST(? AS INTEGER)", [value.measure])
    except (OSError, ValueError, duckdb.Error) as exc:
        seen.append(type(exc).__name__)
        marker = STAMP[:10] if case == "pandas_date" else TEXT
        if marker not in str(exc):
            pytest.fail("producer error did not contain the row canary", pytrace=False)
        raise
    pytest.fail("producer did not raise", pytrace=False)


@pytest.mark.parametrize(
    ("case", "tool", "code", "observed"),
    [
        ("duck_bad_cast", BUILD, "pe_column_unavailable", "ConversionException"),
        ("duck_conversion", BUILD, "pe_column_unavailable", "ConversionException"),
        ("duck_unique", BUILD, "pe_column_unavailable", "ConstraintException"),
        ("arrow_cast", BUILD, "pe_column_unavailable", "ArrowInvalid"),
        ("pandas_date", BUILD, "pe_column_unavailable", "OutOfBoundsDatetime"),
        ("extract", BUILD, "pe_table_failed", "OSError"),
        ("method_schema", "pe_methods_linear", "method_failed", "ValidationError"),
        ("get_schema", "pe_concepts_get", "pe_invalid_arguments", "ValidationError"),
        ("pandas_numeric", "pe_methods_linear", "method_failed", None),
        ("cox", "pe_methods_cox", "method_failed", "ConvergenceWarning"),
        ("sandbox_traceback", SANDBOX, "sandbox_failed", "ValueError"),
        ("sandbox_stderr", SANDBOX, "sandbox_output_rejected", None),
        ("sandbox_spoof", SANDBOX, "sandbox_failed", "unknown"),
    ],
)
def test_error_result_reaches_relay(case, tool, code, observed, tmp_path, monkeypatch):
    from easyicu.pi_engine import sandbox, tools_methods

    (tmp_path / "work/tables").mkdir(parents=True)
    frame = pd.DataFrame(
        {
            "measure": TEXT,
            "stamp": STAMP,
            "outcome": [0, 1] * 15,
            "duration": range(1, 31),
            "constant": NUMBER,
        }
    )
    frame.to_parquet(tmp_path / "work" / TABLE, index=False)
    monkeypatch.syspath_prepend(str(canary.ROOT / "tools/pi_engine"))
    from stub_model_pi import fixture

    seen, captured, source = [], [], None

    def produce(*args, **kwargs):
        _producer(case, tmp_path, seen)

    if tool == BUILD:
        source = canary._synthetic_source(tmp_path, monkeypatch)[0]
        args = {"name": "probe", "concepts": [{"key": "age"}]}
        if case == "extract":
            monkeypatch.setattr(tools_data, "_select_stays", produce)
        else:
            monkeypatch.setattr(tools_data.api, "load_concepts", produce)
    elif case == "get_schema":
        source, args = {"database": "eicu"}, {"key": "age"}
        monkeypatch.setattr(tools_data, "_definition_row", produce)
    elif tool == SANDBOX:
        read = f"import sys, pandas as pd\nvalue = pd.read_parquet({TABLE!r}).measure.iloc[0]\n"
        command = {
            "sandbox_traceback": "print(value, file=sys.stderr)\nraise ValueError(value)",
            "sandbox_stderr": "print(value, file=sys.stderr)",
            "sandbox_spoof": 'print(value + ": message", file=sys.stderr)\nraise SystemExit(1)',
        }
        args = {"code": read + command[case]}
        original = sandbox._capture

        def capture(argv):
            result = original(argv)
            if TEXT.encode() not in result[2]:
                pytest.fail("missing stderr canary", pytrace=False)
            return result

        monkeypatch.setattr(sandbox, "_capture", capture)
    else:
        model = {"outcome": "outcome", "covariates": ["measure"]}
        if case == "method_schema":
            model["covariates"] = ["constant"]
            monkeypatch.setattr(tools_methods, "fit_estimator", produce)
        if case == "cox":
            model = dict(event="outcome", duration="duration", covariates=["constant"])
            original = CoxPHFitter.fit

            def fit(self, *args, **kwargs):
                try:
                    return original(self, *args, **kwargs)
                except Exception as exc:
                    seen.append(type(exc).__name__)
                    raise

            monkeypatch.setattr(CoxPHFitter, "fit", fit)
        args = {"table_path": TABLE, "model": model}

    with canary._serve(canary._provider([(tool, args)], fixture, captured)) as relay:
        url = f"http://127.0.0.1:{relay.server_port}/v1"
        gateway = _setup_gateway(
            tmp_path, monkeypatch, {tool}, relay=url, source=source
        )
        with canary._serve(gateway):
            status, events = _request(gateway, tool)
            assert status == 200
            assert b"response.output_item.done" in events
            output = gateway.dispatch_tool(tool, args)
            assert _request(gateway, tool, json.dumps(output))[0] == 200
    assert len(captured) == 2 and gateway.failure is None
    result = json.loads(json.loads(captured[-1])["input"][0]["output"])
    assert (result["status"], result.get("error_code")) == ("error", code)
    if observed and tool != SANDBOX:
        assert seen == [observed]
    _no_canary(captured)
    if tool == SANDBOX and observed:
        assert result["data"] == {"error_class": "ScriptCrash"}


@pytest.mark.parametrize(
    "placement",
    ["new", "directory_link", "file_link", "hardlink", "fifo", "invalid_utf8"],
)
def test_bridge_stderr_tail_is_private(tmp_path, monkeypatch, placement):
    gateway = _setup_gateway(tmp_path, monkeypatch, set())
    import gateway_pi

    private, outside = tmp_path / "private", tmp_path / "bridge"
    tail = private / "codex_bridge.stderr.tail"
    target = outside / "untouched"
    target.write_bytes(b"unchanged")
    if placement == "directory_link":
        private.symlink_to(outside, target_is_directory=True)
    elif placement not in {"new", "invalid_utf8"}:
        private.mkdir(mode=0o700)
        {
            "file_link": tail.symlink_to,
            "hardlink": lambda p: os.link(p, tail),
            "fifo": lambda _: os.mkfifo(tail),
        }[placement](target)
    captured = []
    token = b"A" * 40
    diagnostic = (
        b"ValueError: " + TEXT.encode() + b" https://user:pass@example.test " + token
    )
    if placement == "invalid_utf8":
        diagnostic += b"\xff"

    def fail(*args, input, **kwargs):
        captured.append(input)
        return CompletedProcess(args, 1, b"", diagnostic)

    monkeypatch.setattr(gateway_pi.subprocess, "run", fail)
    with canary._serve(gateway):
        status, error = _request(gateway)
        assert (status, json.loads(error)) == (502, {"error": "codex_bridge_failed"})
        assert _request(gateway, output=error.decode())[0] == 502
    assert len(captured) == 2
    output = json.loads(captured[-1])["input"][0]["output"]
    assert output.encode() == error
    _no_canary(captured)
    assert target.read_bytes() == b"unchanged"
    assert not (outside / tail.name).exists(), "stderr tail in agent mount"
    if placement != "directory_link":
        assert tail.stat().st_mode & 0o777 == 0o600
        expected = diagnostic.replace(b"user:pass", b"<cred>").replace(
            token, b"<redacted>"
        )
        if placement == "invalid_utf8":
            expected = expected[:-1] + b"\xef\xbf\xbd"
        assert tail.read_bytes() == expected


@pytest.mark.requires_node
def test_subagent_stderr_stays_out_of_provider_request(tmp_path, monkeypatch):
    from tools.pi_engine.sandbox_pi import node_binary, pi_node_modules
    from tools.pi_engine.stub_model_pi import fixture

    root = canary.ROOT / "src/easyicu/pi_engine"
    child, marker = tmp_path / "fail.cjs", tmp_path / "spawned"
    path = "/private/mimic/stay_998877.parquet"
    message = f"ValueError: {TEXT} row_val={NUMBER} path={path}"
    child.write_text(
        f"require('fs').writeFileSync({json.dumps(str(marker))}, '1');"
        f"console.error({json.dumps(message)}); process.exitCode = 1;"
    )
    env = {
        **os.environ,
        "PI_CODING_AGENT_DIR": str(tmp_path / "pi"),
        "EASYICU_PI_AGENTS_DIR": str(root / "agents"),
        "EASYICU_PI_CLI": str(child),
        "EASYICU_PI_GUARD_HOOK": str(root / "extensions/guard_hook.ts"),
        "EASYICU_PI_RUN_PIDS_FILE": str(tmp_path / "pids.jsonl"),
        "EASYICU_PI_SUBAGENT_EXTENSIONS": "",
    }
    proc = run_node(
        str(node_binary()),
        str(canary.ROOT / "tests/pi_engine/fixtures/subagent_stderr_canary.mjs"),
        str(pi_node_modules()),
        str(root / "extensions/subagent/index.ts"),
        script_file=True,
        cwd=tmp_path,
        env=env,
        timeout=20,
        check=True,
    )
    result = json.loads(proc.stdout)
    assert marker.is_file() and result["failed"] is True and result["text"]
    captured = []
    with canary._serve(canary._provider([], fixture, captured)) as relay:
        gateway = _setup_gateway(
            tmp_path,
            monkeypatch,
            set(),
            relay=f"http://127.0.0.1:{relay.server_port}/v1",
        )
        with canary._serve(gateway):
            assert _request(gateway, output=result["text"])[0] == 200
    assert len(captured) == 1 and gateway.failure is None
    if any(
        value.encode() in body
        for body in captured
        for value in (path, TEXT, str(NUMBER))
    ):
        pytest.fail(
            "synthetic subagent stderr reached the provider request", pytrace=False
        )
