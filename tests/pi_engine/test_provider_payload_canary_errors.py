"""Synthetic failures at recorded dispatch and the provider request boundary."""

from http.client import HTTPConnection
from io import StringIO
import json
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
    return PiGateway(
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
        assert result["data"] == {"error_class": observed}


def test_bridge_stderr_tail_is_private(tmp_path, monkeypatch):
    gateway = _setup_gateway(tmp_path, monkeypatch, set())
    import gateway_pi

    row = tmp_path / "synthetic_cell.txt"
    row.write_text(TEXT)
    captured = []

    def fail(*args, input, **kwargs):
        captured.append(input)
        return CompletedProcess(args, 1, b"", b"ValueError: " + row.read_bytes())

    monkeypatch.setattr(gateway_pi.subprocess, "run", fail)
    with canary._serve(gateway):
        status, error = _request(gateway)
        assert (status, json.loads(error)) == (502, {"error": "codex_bridge_failed"})
        assert _request(gateway, output=error.decode())[0] == 502
    assert len(captured) == 2
    output = json.loads(captured[-1])["input"][0]["output"]
    assert output.encode() == error
    _no_canary(captured)
    tail = "codex_bridge.stderr.tail"
    assert not (tmp_path / "bridge" / tail).exists(), "stderr tail in agent mount"
    assert (tmp_path / "private" / tail).stat().st_mode & 0o777 == 0o600
