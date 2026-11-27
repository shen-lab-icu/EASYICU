"""Synthetic failures at recorded dispatch and the provider request boundary."""

from decimal import Decimal
from http.client import HTTPConnection
from io import StringIO
import json
from pathlib import Path
import re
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

from easyicu.pi_engine import tools_data
from easyicu.pi_engine.contracts import EngineConfig
from test_provider_payload_canary import (
    MODEL,
    ROOT,
    _provider,
    _serve,
    _synthetic_source,
)

TEXT = "SaffronDiagnosticError"
NUMBER = Decimal("42.781943")
STAMP = "2292-02-03T04:05:06"
TABLE = "tables/error_probe.parquet"
BUILD = "pe_data_build_table"
SANDBOX = "pe_sandbox_run_python"


def _no_canary(bodies):
    epoch = int(pd.Timestamp(STAMP, tz="UTC").timestamp())
    calendar = re.escape(STAMP[:10]) + r"(?!\d)"
    tokens = {NUMBER, *(round(NUMBER, n) for n in range(3, 8)), epoch, epoch * 1000}
    for body in bodies:
        text = body.decode()
        while True:
            numbers = re.findall(r"(?<![\w.])[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", text)
            if (
                TEXT in text
                or re.search(calendar, text)
                or tokens.intersection(map(Decimal, numbers))
            ):
                pytest.fail("row canary reached provider payload", pytrace=False)
            decoded = re.sub(
                r'\\u[\da-fA-F]{4}|\\["\\/]', lambda m: json.loads(f'"{m[0]}"'), text
            )
            if decoded == text:
                break
            text = decoded


def _post(endpoint, path, payload):
    class Connection(HTTPConnection):
        def connect(self):
            self.sock = socket.socket(socket.AF_UNIX)
            self.sock.settimeout(10)
            self.sock.connect(endpoint)

    client = Connection("localhost")
    try:
        client.request("POST", path, json.dumps(payload).encode())
        response = client.getresponse()
        return response.status, response.read()
    finally:
        client.close()


def _setup_gateway(root, monkeypatch, names, *, relay=None, source=None):
    monkeypatch.syspath_prepend(str(ROOT / "tools/pi_engine"))
    from gateway_pi import PiGateway

    (root / "bridge").mkdir()
    return PiGateway(
        "\0" + uuid4().hex,
        run=root,
        stage={},
        model=MODEL,
        stub=False,
        relay=relay,
        config=EngineConfig(engine="pi", disabled_tool_groups={"safeguards"}),
        allowed_tools=names,
        api_key=None,
        proxy_env=None,
        node_bin=None,
        pi_modules=None,
        event_sink=StringIO(),
        guard_sink=StringIO(),
        utc_now_fn=lambda: "synthetic",
        events_cls=lambda: SimpleNamespace(consume=lambda _: None),
        source_override=source or {},
    )


def _request(gateway, tool=None, output=None):
    item = dict(type="function_call_output", call_id="call_pm7_stub_0", output=output)
    request = dict(model=MODEL, stream=True, input=[item] if output else [])
    request["tools"] = [dict(type="function", name=tool)] if tool else []
    return _post(gateway.server_address, "/v1/responses", request)


def _producer(case, root, seen):
    value = pd.read_parquet(root / "work" / TABLE).iloc[0]
    try:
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
    except (ValueError, duckdb.Error) as exc:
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
        ("pandas_numeric", "pe_methods_linear", "method_failed", None),
        (
            "lifelines",
            "pe_methods_cox",
            "method_failed",
            "ConvergenceWarning",
        ),
        ("sandbox_traceback", SANDBOX, "sandbox_failed", "ValueError"),
        ("sandbox_stderr", SANDBOX, "sandbox_output_rejected", None),
        ("sandbox_spoof", SANDBOX, "sandbox_failed", "unknown"),
    ],
)
def test_error_result_reaches_relay(case, tool, code, observed, tmp_path, monkeypatch):
    from easyicu.pi_engine import sandbox

    (tmp_path / "work/tables").mkdir(parents=True)
    (tmp_path / "private").mkdir()
    # Independently staged synthetic rows, never embedded in tool arguments.
    frame = pd.DataFrame(
        {
            "measure": [TEXT] * 30,
            "stamp": [STAMP] * 30,
            "outcome": [0, 1] * 15,
            "duration": range(1, 31),
            "constant": [float(NUMBER)] * 30,
        }
    )
    frame.to_parquet(tmp_path / "work" / TABLE, index=False)
    monkeypatch.syspath_prepend(str(ROOT / "tools/pi_engine"))
    from stub_model_pi import fixture

    seen, captured, source = [], [], None
    if tool == BUILD:
        source = _synthetic_source(tmp_path, monkeypatch)[0]
        args = {"name": "probe", "concepts": [{"key": "age"}]}
        if case == "extract":

            def fail_selection(*_):
                value = pd.read_parquet(tmp_path / "work" / TABLE).measure.iloc[0]
                seen.append("OSError")
                raise OSError(f"Cannot decode the record containing {value}")

            monkeypatch.setattr(tools_data, "_select_stays", fail_selection)
        else:
            monkeypatch.setattr(
                tools_data.api,
                "load_concepts",
                lambda *a, **k: _producer(case, tmp_path, seen),
            )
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
                pytest.fail(
                    "sandbox stderr did not contain the row canary", pytrace=False
                )
            if case == "sandbox_traceback":
                assert b"Traceback" in result[2]
            return result

        monkeypatch.setattr(sandbox, "_capture", capture)
    else:
        model = {"outcome": "outcome", "covariates": ["measure"]}
        if case == "lifelines":
            model = {
                "event": "outcome",
                "duration": "duration",
                "covariates": ["constant"],
            }
            original = CoxPHFitter.fit

            def fit(self, *args, **kwargs):
                try:
                    return original(self, *args, **kwargs)
                except Exception as exc:
                    seen.append(type(exc).__name__)
                    raise

            monkeypatch.setattr(CoxPHFitter, "fit", fit)
        args = {"table_path": TABLE, "model": model}

    with _serve(_provider([(tool, args)], fixture, captured)) as relay:
        url = f"http://127.0.0.1:{relay.server_port}/v1"
        with _serve(
            _setup_gateway(tmp_path, monkeypatch, {tool}, relay=url, source=source)
        ) as gateway:
            status, events = _request(gateway, tool)
            assert status == 200
            reply = next(
                json.loads(line[6:])
                for line in events.splitlines()
                if line.startswith(b'data: {"type": "response.output_item.done"')
            )
            call = reply["item"]
            output = gateway.dispatch_tool(call["name"], json.loads(call["arguments"]))
            assert _request(gateway, tool, json.dumps(output))[0] == 200
    assert len(captured) == 2 and gateway.failure is None
    result = json.loads(json.loads(captured[-1])["input"][0]["output"])
    assert (result["status"], result.get("error_code")) == ("error", code)
    if seen or tool == BUILD or case == "lifelines":
        assert seen == [observed]
    _no_canary(captured)
    if tool == SANDBOX and observed:
        assert result["data"] == {"error_class": observed}


def test_bridge_stderr_tail_is_private(tmp_path, monkeypatch):
    (tmp_path / "private").mkdir()
    gateway = _setup_gateway(tmp_path, monkeypatch, set())
    import gateway_pi

    row = tmp_path / "row.json"
    row.write_text(json.dumps({"measure": TEXT}))
    captured = []

    def fail(*args, input, **kwargs):
        captured.append(input)
        value = json.loads(row.read_text())["measure"]
        return CompletedProcess(args, 1, b"", f"ValueError: {value}\n".encode())

    monkeypatch.setattr(gateway_pi.subprocess, "run", fail)
    with _serve(gateway):
        status, error = _request(gateway)
        assert (status, json.loads(error)) == (502, {"error": "codex_bridge_failed"})
        assert _request(gateway, output=error.decode())[0] == 502
    assert len(captured) == 2
    assert json.loads(json.loads(captured[-1])["input"][0]["output"]) == json.loads(
        error
    )
    _no_canary(captured)
    assert not (tmp_path / "bridge/codex_bridge.stderr.tail").exists(), (
        "stderr tail in agent mount"
    )
    assert (tmp_path / "private/codex_bridge.stderr.tail").is_file()
