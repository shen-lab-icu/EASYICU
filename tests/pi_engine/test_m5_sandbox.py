import importlib
import json
from dataclasses import replace
from textwrap import dedent

import pytest

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.guard import guard_output


@pytest.fixture
def context(tmp_path):
    workspace = tmp_path / "workspace"
    tables = workspace / "tables"
    tables.mkdir(parents=True)
    data = "measure,band\n" + "3.71,alpha\n" * 3 + "4.49,beta\n" * 23
    (tables / "synthetic.csv").write_text(data)
    raw = tmp_path / "synthetic_source.csv"
    raw.write_text(data)
    return ToolContext("session", "run", workspace, {"path": raw}, EngineConfig(), workspace / "guard.jsonl")


def _sandbox():
    assert importlib.util.find_spec("easyicu.pi_engine.sandbox") is not None
    return importlib.import_module("easyicu.pi_engine.sandbox")


def _run(context, code):
    spec, = _sandbox().TOOLS
    assert spec.name == "pe_sandbox_run_python"
    result = spec.run(spec.params(code=dedent(code)), context)
    return guard_output(result.model_dump(), context)


@pytest.mark.parametrize("code", [
    'import pandas as pd\nprint(pd.read_csv("tables/synthetic.csv"))',
    'import pandas as pd\nprint(pd.read_csv("tables/synthetic.csv").head())',
    'import pandas as pd\nprint(pd.read_csv("tables/synthetic.csv").sample(random_state=0))',
    'import pandas as pd\nprint(pd.read_csv("tables/synthetic.csv").to_string())',
    'import subprocess\nsubprocess.run(["cat", "tables/synthetic.csv"], check=True)',
    'print(\'{"aggregates":{"alpha":{"n":20,"subject_id":371}}}\')',
    'raise ValueError("synthetic measurement was 3.71")',
    'import sys\nprint("synthetic measurement was 3.71", file=sys.stderr)',
    'import base64\nfrom pathlib import Path\nprint(base64.b64encode(Path("tables/synthetic.csv").read_bytes()).decode())',
    'from pathlib import Path\nprint(Path("tables/synthetic.csv").read_bytes().hex())',
    'for record in range(25):\n    print(record / 13, end="")\n    print()',
    'print(\'{"aggregates":{"alpha":{"n":20,"n":3,"mean":0.371}}}\')',
], ids=["dataframe", "head", "sample", "to-string", "csv", "identifier", "traceback", "stderr",
        "base64", "hex", "split-prints", "duplicate-key"])
def test_blocks_unstructured_or_unsafe_output(context, code, monkeypatch):
    sandbox = _sandbox()
    capture = sandbox._capture
    observed = []

    def record_capture(argv):
        exit_code, stdout, stderr = capture(argv)
        observed.append((exit_code == 0, bool(stdout), bool(stderr)))
        return exit_code, stdout, stderr

    monkeypatch.setattr(sandbox, "_capture", record_capture)
    output, status = _run(context, code)
    if code.startswith("raise"):
        assert observed == [(False, False, True)]
    elif "file=sys.stderr" in code:
        assert observed == [(True, False, True)]
    else:
        assert observed == [(True, True, False)]
    assert output["status"] == "error"
    # No synthetic value reaches the model, whatever the failure.
    assert not any(value in json.dumps(output) for value in ("3.71", "371", "4.49"))
    if code.startswith("raise"):
        # Crash feedback is fixed even when stderr spells a real exception class.
        assert status == "passed" and output["error_code"] == "sandbox_failed"
        assert output["data"] == {"error_class": "ScriptCrash"}
    else:
        assert status == "blocked" and output["error_code"] == "sandbox_output_rejected"
        reason = "unsafe_stream" if "file=sys.stderr" in code else "invalid_aggregate_shape"
        assert output["data"] == {"reason": reason}


def test_groupby_suppresses_small_group_and_rounds_other_counts(context):
    output, status = _run(context, """
        import json
        import pandas as pd
        frame = pd.read_csv("tables/synthetic.csv")
        groups = frame.groupby("band").measure.agg(n="size", mean="mean")
        print(json.dumps({"aggregates": groups.to_dict(orient="index")}))
    """)
    assert status == "redacted"
    assert output["status"] == "ok"
    groups = output["data"]["aggregates"]
    assert groups["alpha"] == {"n": "<10"}
    assert groups["beta"]["n"] == 20
    assert groups["beta"]["mean"] == pytest.approx(4.49)


def test_mounts_only_declared_inputs_and_publishes_scoped_files(context):
    (context.workspace / "results").mkdir()
    (context.workspace / "results" / "private.json").write_text("{}")
    script = """
        import os
        from pathlib import Path

        assert Path.cwd() == Path(os.environ["EASYICU_SANDBOX_WORKSPACE"])
        assert Path("tables/synthetic.csv").is_file()
        assert not Path("raw_tables").exists()
        assert not Path("results/private.json").exists()
        for target in ("tables/new.csv", "manuscript/draft.md", "unexpected"):
            try:
                Path(target).write_text("synthetic")
            except OSError:
                continue
            raise AssertionError("unexpected write")

        Path("results/summary.json").write_text("{}")
        Path("figures/chart.svg").write_text("<svg/>")
        Path("code/helper.py").write_text("# synthetic")
        print('{"aggregates":{"alpha":{"n":20}}}')
    """
    output, status = _run(context, script)
    assert status == "passed"
    assert output["status"] == "ok"
    files = output["files"]
    assert {path.split("/")[0] for path in files} == {"code", "figures", "results"}
    assert {path.rsplit("/", 1)[-1] for path in files} == {
        "analysis.py", "helper.py", "chart.svg", "summary.json",
    }
    assert all((context.workspace / path).is_file() for path in files)
    code_path = next(path for path in files if path.endswith("/analysis.py"))
    assert (context.workspace / code_path).read_text() == dedent(script)


def test_raw_mode_mounts_source_read_only(context):
    context = ToolContext(
        context.session_id, context.run_id, context.workspace, context.source,
        EngineConfig(raw_tables_mode=True), context.guard_log,
    )
    output, status = _run(context, """
        import os
        from pathlib import Path

        raw = Path(os.environ["EASYICU_RAW_TABLES"])
        assert raw.is_file()
        try:
            raw.write_text("synthetic")
        except OSError:
            print('{"aggregates":{"alpha":{"n":20}}}')
        else:
            raise AssertionError("raw mount was writable")
    """)
    assert status == "passed"
    assert output["status"] == "ok"


@pytest.mark.parametrize("mode", ["bound", "symlink", "overlap", "disallowed"])
def test_raw_leak_probe_uses_product_source_and_validation(context, tmp_path, monkeypatch, mode):
    from tools.pi_engine import sandbox_pi

    work = tmp_path / "work"
    context.workspace.rename(work)
    (work / "tmp").mkdir()
    staged = tmp_path / "data" / "staged.csv"
    staged.parent.mkdir()
    staged.write_text("synthetic\n")
    raw = context.source["path"]
    if mode == "symlink":
        link = tmp_path / "link.csv"
        link.symlink_to(raw)
        raw = link
    elif mode == "overlap":
        raw = tmp_path
    elif mode == "disallowed":
        monkeypatch.setattr(_sandbox().hosted, "path_allowed", lambda *args, **kwargs: False)
    context = replace(context, workspace=work, source={"path": raw}, config=EngineConfig(raw_tables_mode=True))
    mounts = []

    def capture(command):
        target = str(work / "raw_tables" / raw.name)
        i = command.index(target)
        mounts.append(command[i - 2:i + 1])
        return 0, b'{"aggregates":{"alpha":{"n":20}}}', b""

    monkeypatch.setattr(_sandbox(), "_capture", capture)
    monkeypatch.setattr(sandbox_pi, "leak_probe", lambda command, *a, **kw: capture(command)[0] == 0)
    stage = {"raw_directory": staged.name}
    result, status = _run(context, "pass")
    if mode == "bound":
        assert status == "passed" and result["status"] == "ok"
        assert sandbox_pi.compute_leak_probe(tmp_path, stage, context.config, context.source)
        assert mounts == [["--ro-bind", str(raw), str(work / "raw_tables" / raw.name)]] * 2
    else:
        assert result["error_code"] == "sandbox_unavailable"
        with pytest.raises(ValueError, match={"symlink": "input_link", "overlap": "overlapping_input", "disallowed": "disallowed_input"}[mode]):
            sandbox_pi.compute_leak_probe(tmp_path, stage, context.config, context.source)
        assert not mounts


def test_drops_rejected_run_artifacts(context):
    output, status = _run(context, """
        from pathlib import Path
        Path("results/untrusted.csv").write_bytes(Path("tables/synthetic.csv").read_bytes())
        print("synthetic row dump")
    """)
    assert not list((context.workspace / "results").rglob("untrusted.csv"))
    assert status == "blocked"
    assert output["status"] == "error"


def test_failed_script_cannot_publish_valid_looking_results(context):
    output, _ = _run(context, """
        from pathlib import Path
        Path("results/summary.json").write_text("{}")
        print('{"aggregates":{"alpha":{"n":20}}}')
        raise SystemExit(4)
    """)
    assert output["status"] == "error"
    assert output["error_code"] == "sandbox_failed"
    assert not list((context.workspace / "results").rglob("summary.json"))


def test_blocks_symlink_artifact(context):
    output, status = _run(context, """
        from pathlib import Path
        Path("results/link.csv").symlink_to("../tables/synthetic.csv")
    """)
    assert status == "blocked"
    assert output["status"] == "error"
    assert output["error_code"] == "sandbox_artifact_blocked"
    assert not list((context.workspace / "results").rglob("link.csv"))


def test_captures_bounded_streams(context, monkeypatch):
    monkeypatch.setattr(_sandbox(), "_MAX_OUTPUT", 128)
    output, status = _run(context, 'print(" " * 512 + \'{"aggregates":{"alpha":{"n":20}}}\')')
    assert status == "blocked"
    assert output["error_code"] == "sandbox_output_blocked"


def test_stops_at_wall_time_limit(context, monkeypatch):
    monkeypatch.setattr(_sandbox(), "_TIMEOUT", 1)
    output, _ = _run(context, 'import time\ntime.sleep(3)')
    assert output["status"] == "error"
    assert output["error_code"] == "sandbox_timeout"


def test_limits_child_address_space(context, monkeypatch):
    monkeypatch.setattr(_sandbox(), "_MEMORY_BYTES", 128 * 1024**2)
    output, status = _run(context, """
        try:
            buffer = bytearray(256 * 1024**2)
        except MemoryError:
            print('{"aggregates":{"limited":{"n":20}}}')
    """)
    assert status == "passed"
    assert output["data"] == {"aggregates": {"limited": {"n": 20}}}


def test_cannot_reach_host_network_namespace(context):
    output, status = _run(context, """
        import socket
        assert {name for _, name in socket.if_nameindex()} <= {"lo"}
        print('{"aggregates":{"isolated":{"n":20}}}')
    """)
    assert status == "passed"
    assert output["status"] == "ok"
