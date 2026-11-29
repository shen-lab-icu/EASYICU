"""Review regressions at the guarded dispatch and local provider boundaries."""

from http.client import HTTPConnection
import json
import os
import socket
import warnings

from lifelines import CoxPHFitter
from lifelines.exceptions import ConvergenceWarning
import pandas as pd
from pydantic import ValidationError
from pydantic_core import PydanticCustomError
import pytest

from easyicu.concept.availability_signal import ConceptAvailabilityRecord
from easyicu.pi_engine import receipts, tools_data, tools_methods
from easyicu.webserver.raw_source_authority import RawSourceAuthorityError
from tests.support.node import run_node
import test_provider_payload_canary as canary
from test_provider_payload_canary_errors import (
    BUILD,
    NUMBER as NATIVE_COX_VALUE,
    SANDBOX,
    TABLE,
    _request,
    _setup_gateway,
)

CELL = "PaprikaReviewCanary"
NUMBER = 73.528194
LINEAR = "pe_methods_linear"
LOOKUP = "pe_concepts_get"
COX = "pe_methods_cox"


def _dispatch(gateway, tool, args):
    client = HTTPConnection("localhost", timeout=10)
    with socket.socket(socket.AF_UNIX) as client.sock:
        client.sock.settimeout(10)
        client.sock.connect(gateway.server_address)
        client.request("POST", "/tool", json.dumps({"name": tool, "arguments": args}))
        reply = client.getresponse()
        assert reply.status == 200
        return reply.read().decode()


@pytest.mark.parametrize(
    "case,tool",
    [
        ("sandbox_class", SANDBOX),
        ("extra_arg", LOOKUP),
        ("bad_pin", BUILD),
        ("dynamic_class", LINEAR),
        ("spoofed_identity", LINEAR),
        ("gateway_fallback", LINEAR),
        ("availability", BUILD),
        ("availability_supported", BUILD),
        ("availability_empty", BUILD),
        ("pandas_numeric", LINEAR),
        ("unowned_validation", LINEAR),
        ("cox_warning_contract", COX),
        ("cox_warning_native", COX),
    ],
)
def test_review_input_at_provider(case, tool, tmp_path, monkeypatch):
    """The native lifelines warning omits the constant value; the contract case injects it."""
    from tools.pi_engine.stub_model_pi import fixture

    (tmp_path / "work/tables").mkdir(parents=True)
    table = tmp_path / "work" / TABLE
    marker = "PermissionError" if case == "sandbox_class" else CELL
    constant = NATIVE_COX_VALUE if case == "cox_warning_native" else NUMBER
    pd.DataFrame(
        {
            "measure": marker,
            "constant": constant,
            "signal": range(1, 31),
            "outcome": [0, 1] * 15,
            "duration": range(1, 31),
        }
    ).to_parquet(table, index=False)
    cell = pd.read_parquet(table).measure.iloc[0]
    source, seen = None, []
    args = {
        "table_path": TABLE,
        "model": {"outcome": "outcome", "covariates": ["signal"]},
    }
    code, expected = "method_failed", {}

    if case == "sandbox_class":
        args = {
            "code": f"import sys, pandas as pd\n"
            f"value = pd.read_parquet({TABLE!r}).measure.iloc[0]\n"
            "sys.stderr.write(value + ': report\\n')\nraise SystemExit(1)"
        }
        code, expected = "sandbox_failed", {"error_class": "ScriptCrash"}
    elif case == "extra_arg":
        source, args = {"database": "eicu"}, {"key": "age", cell: None}
        code, expected = (
            "pe_invalid_arguments",
            {"invalid_fields": ["arguments: Expected object. extra_forbidden"]},
        )
    elif case == "bad_pin":
        source = canary._synthetic_source(tmp_path, monkeypatch)[0]
        args = {
            "name": "probe",
            "concepts": [{"key": "age", "definition_versions": {cell: "v1"}}],
        }
        code, expected = (
            "pe_invalid_arguments",
            {"invalid_fields": ["concepts[]: Expected object. value_error"]},
        )
    elif case in {"dynamic_class", "spoofed_identity"}:

        def fail(**_):
            if case == "dynamic_class":
                raise type(cell, (ValueError,), {})(cell)
            lookalike = type(
                RawSourceAuthorityError.__name__,
                (RawSourceAuthorityError,),
                {"__module__": RawSourceAuthorityError.__module__},
            )
            raise type("RuntimeError", (ValueError,), {})(cell) from lookalike(
                cell, cell
            )

        monkeypatch.setattr(tools_methods, "fit_estimator", fail)
        expected = {"cause": "Exception", "error_class": "Exception"}
    elif case == "gateway_fallback":

        def fail(*_):
            raise type(cell, (RuntimeError,), {})()

        monkeypatch.setattr(receipts, "record_analysis", fail)
        code = "pe_tool_failed"
    elif case.startswith("availability"):
        source = canary._synthetic_source(tmp_path, monkeypatch)[0]
        args = {"name": "probe", "concepts": [{"key": "age"}]}
        supported = "required_component_missing"
        reason = {
            "availability": cell,
            "availability_supported": supported,
            "availability_empty": None,
        }[case]

        def load(key, *, availability_sink, **_):
            availability_sink[key] = ConceptAvailabilityRecord(
                key, "eicu", "source_unavailable", reason_code=reason
            )
            return {key: pd.DataFrame()}

        monkeypatch.setattr(tools_data.api, "load_concepts", load)
        code, expected = (
            "pe_column_unavailable",
            {
                "availability_reason": supported
                if case == "availability_supported"
                else "blocked",
            },
        )
    elif case == "pandas_numeric":
        args["model"]["covariates"] = ["measure"]
        expected = {"column": "measure", "expected_dtype": "numeric"}
    elif case == "unowned_validation":

        def fail(**_):
            errors = [
                {
                    "type": "too_short",
                    "loc": ("levels",),
                    "input": [],
                    "ctx": {"field_type": "List", "min_length": 1, "actual_length": 0},
                },
                {
                    "type": PydanticCustomError(
                        cell, "Bad value {value}", {"value": cell}
                    ),
                    "loc": ("levels", cell),
                    "input": cell,
                },
            ]
            raise ValidationError.from_exception_data("Synthetic", errors)

        monkeypatch.setattr(tools_methods, "fit_estimator", fail)
        expected = {
            "error_class": "ValidationError",
            "cause": "ValidationError",
            "invalid_fields": ["too_short", "validation_error"],
        }
    elif tool == COX:
        args["model"] = {
            "event": "outcome",
            "duration": "duration",
            "covariates": ["constant"],
        }

        original_fit = CoxPHFitter.fit

        def capture_warning(self, frame, *args, **kwargs):
            try:
                if case == "cox_warning_contract":
                    warnings.warn(
                        f"Synthetic convergence warning: {frame.constant.iloc[0]}",
                        ConvergenceWarning,
                        stacklevel=1,
                    )
                return original_fit(self, frame, *args, **kwargs)
            except ConvergenceWarning as exc:
                seen.append(str(constant) in str(exc))
                raise

        monkeypatch.setattr(CoxPHFitter, "fit", capture_warning)

    captured = []
    with canary._serve(canary._provider([(tool, args)], fixture, captured)) as relay:
        gateway = _setup_gateway(
            tmp_path,
            monkeypatch,
            {tool},
            relay=f"http://127.0.0.1:{relay.server_port}/v1",
            source=source,
        )
        with canary._serve(gateway):
            assert _request(gateway, tool)[0] == 200
            output = _dispatch(gateway, tool, args)
            assert _request(gateway, tool, output)[0] == 200
    assert gateway.calls == 1 and gateway.failure is None and len(captured) == 2
    relayed = json.loads(captured[-1])["input"][0]["output"]
    assert relayed == output
    assert marker not in relayed and str(constant) not in relayed
    result = json.loads(relayed)
    assert (result["status"], result["error_code"]) == ("error", code)
    assert result["guard"] == ("blocked" if case == "gateway_fallback" else "passed")
    assert all(result["data"].get(key) == value for key, value in expected.items())
    if case == "gateway_fallback":
        assert result["summary"] == "Tool dispatch failed."
    if case == "unowned_validation":
        assert result["data"] == expected
    if tool == COX:
        assert seen == [case == "cox_warning_contract"]


@pytest.mark.parametrize(
    "case,field",
    [
        ("valid", None),
        ("duplicate_group", "group_levels: Expected array. value_error"),
        ("duplicate_variable", "variables[0].levels: Expected array. value_error"),
        ("duplicate_second", "variables[1].levels: Expected array. value_error"),
        ("summary", "model.variables[].summary: Expected string. literal_error"),
    ],
)
def test_table_one_schema_hints(case, field, tmp_path, monkeypatch):
    from tools.pi_engine.stub_model_pi import fixture

    tool = "pe_methods_describe"
    groups, categories = ["alpha", "beta"], ["option_a", "option_b", "option_c"]
    (tmp_path / "work/tables").mkdir(parents=True)
    pd.DataFrame(
        {"group": groups * 15, "category": categories * 10, "measure": range(30)}
    ).to_parquet(tmp_path / "work" / TABLE, index=False)
    group_levels, levels = groups.copy(), categories.copy()
    if case == "duplicate_group":
        group_levels.append(groups[0])
    if case in {"duplicate_variable", "duplicate_second"}:
        levels.append(categories[0])
    variables = [
        dict(
            column="category",
            summary=CELL if case == "summary" else "count_percent",
            levels=levels,
        ),
    ]
    if case == "duplicate_second":
        variables.insert(0, {"column": "measure"})
    args = {
        "table_path": TABLE,
        "model": {
            "group_by": "group",
            "group_levels": group_levels,
            "variables": variables,
        },
    }
    captured = []
    with canary._serve(canary._provider([(tool, args)], fixture, captured)) as relay:
        gateway = _setup_gateway(
            tmp_path,
            monkeypatch,
            {tool},
            relay=f"http://127.0.0.1:{relay.server_port}/v1",
        )
        with canary._serve(gateway):
            assert _request(gateway, tool)[0] == 200
            output = _dispatch(gateway, tool, args)
            assert _request(gateway, tool, output)[0] == 200
    assert gateway.calls == 1 and gateway.failure is None and len(captured) == 2
    assert json.loads(captured[-1])["input"][0]["output"] == output
    result = json.loads(output)
    if field is None:
        assert result["status"] == "ok"
        assert result["guard"] in {"passed", "redacted"}
        assert result["data"]["tables"]
    else:
        code = "pe_invalid_arguments" if case == "summary" else "method_failed"
        assert (result["status"], result["error_code"], result["guard"]) == (
            "error",
            code,
            "passed",
        )
        assert result["data"]["invalid_fields"] == [field]
        assert all(value not in output for value in [*groups, *categories, CELL])


@pytest.mark.parametrize("extra_key", ["", " ", "unowned-window-field"])
def test_review_optional_window_extra_key(extra_key, tmp_path, monkeypatch):
    cell = "PaprikaRound3Canary"
    gateway = _setup_gateway(
        tmp_path, monkeypatch, {BUILD}, source={"database": "eicu"}
    )
    args = {"concepts": [{"key": "age", "window": {extra_key: cell}}]}
    with canary._serve(gateway):
        output = _dispatch(gateway, BUILD, args)
    result = json.loads(output)
    assert result["error_code"] == "pe_invalid_arguments" and cell not in output
    assert result["guard"] == "passed"
    fields = result["data"]["invalid_fields"]
    assert "concepts[].window.: Expected null. extra_forbidden" not in fields
    assert "concepts[].window: Expected object or null. extra_forbidden" in fields


def test_const_option_reports_schema_type(tmp_path, monkeypatch):
    tool = "pe_methods_psm"
    gateway = _setup_gateway(tmp_path, monkeypatch, {tool})
    args = {
        "table_path": TABLE,
        "model": {
            "outcome": "outcome",
            "covariates": ["signal"],
            "treatment": "group",
            "effect": "mean_difference",
            "caliper": CELL,
        },
    }
    with canary._serve(gateway):
        output = _dispatch(gateway, tool, args)
    result = json.loads(output)
    assert (result["error_code"], result["guard"]) == ("pe_invalid_arguments", "passed")
    assert set(result["data"]["invalid_fields"]) == {
        "model.caliper: Expected number or string or null. float_type",
        "model.caliper: Expected number or string or null. literal_error",
    }
    assert CELL not in output and "'auto'" not in output


@pytest.mark.parametrize(
    "reason,status", [("mapped_present", "full"), ("data_missing", "degraded")]
)
@pytest.mark.parametrize(
    "code",
    [
        CELL,
        {"detail": CELL},
        "required_component_missing ",
        "",
        None,
        "required_component_missing",
    ],
)
def test_review_nonblocked_availability_reason(
    reason, status, code, tmp_path, monkeypatch
):
    (tmp_path / "work/tables").mkdir(parents=True)
    (tmp_path / "private").mkdir(mode=0o700)
    source = canary._synthetic_source(tmp_path, monkeypatch)[0]
    gateway = _setup_gateway(tmp_path, monkeypatch, {BUILD}, source=source)

    def load(key, *, availability_sink, patient_ids, **_):
        availability_sink[key] = ConceptAvailabilityRecord(
            key, "eicu", reason, reason_code=code
        )
        id_col, stays = next(iter(patient_ids.items()))
        return {
            key: pd.DataFrame(
                {id_col: stays if status == "full" else stays[:0], key: 40.0}
            )
        }

    monkeypatch.setattr(tools_data.api, "load_concepts", load)
    with canary._serve(gateway):
        output = _dispatch(
            gateway, BUILD, {"name": "probe", "concepts": [{"key": "age"}]}
        )
    result = json.loads(output)
    assert (result["status"], result["guard"]) == ("ok", "passed"), result.get(
        "error_code"
    )
    availability = next(
        row["availability"]
        for row in result["data"]["definitions"]
        if row["key"] == "age"
    )
    assert availability == {
        "status": status,
        "reason": code if code == "required_component_missing" else reason,
    }
    assert CELL not in output


@pytest.mark.requires_node
@pytest.mark.parametrize("mode", ["single", "tasks", "chain"])
def test_review_subagent_channels(mode, tmp_path, monkeypatch):
    from tools.pi_engine.sandbox_pi import node_binary, pi_node_modules
    from tools.pi_engine.stub_model_pi import fixture

    root = canary.ROOT / "src/easyicu/pi_engine"
    child, started = tmp_path / "fail.cjs", tmp_path / "started"
    stderr, error, partial = (
        "SafflowerStderrCanary",
        "MarjoramErrorCanary",
        "VerbenaPartialCanary",
    )
    message = {
        "role": "assistant",
        "stopReason": "error",
        "errorMessage": error,
        "usage": {
            "input": 0,
            "output": 0,
            "cacheRead": 0,
            "cacheWrite": 0,
            "totalTokens": 0,
            "cost": {"total": 0},
        },
        "content": [{"type": "text", "text": partial}],
    }
    event = json.dumps({"type": "message_end", "message": message})
    child.write_text(
        f"require('fs').writeFileSync({json.dumps(str(started))}, '1');"
        f"console.error({json.dumps(stderr)}); console.log({json.dumps(event)}); process.exitCode = 1;"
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
        mode,
        script_file=True,
        cwd=tmp_path,
        env=env,
        timeout=20,
        check=True,
    )
    result = json.loads(proc.stdout)
    assert started.is_file() and result["failed"] is True and result["text"]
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
    assert gateway.failure is None and len(captured) == 1
    leaked = [
        name
        for name, value in zip(("stderr", "error", "partial"), (stderr, error, partial))
        if any(value.encode() in body for body in captured)
    ]
    if leaked:
        pytest.fail(
            f"subagent streams reached the provider: {', '.join(leaked)}", pytrace=False
        )
