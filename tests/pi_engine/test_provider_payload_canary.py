"""Synthetic, offline canaries at the pi engine's relay request boundary."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
import json
import os
from pathlib import Path
from random import Random
import shutil
import subprocess
from textwrap import dedent
from threading import Thread
from types import SimpleNamespace
from uuid import uuid4

import pandas as pd
import pytest

from easyicu.pi_engine.contracts import EngineConfig
from easyicu.pi_engine.tools_data import SnapshotEntry, input_hashes
from easyicu.research_agent.canonical_json import canonical_sha256

ROOT = Path(__file__).resolve().parents[2]
MODEL = "synthetic-canary-model"
QUESTION = "Compare synthetic groups — aggregate results only.\nKeep the audit local."
TABLE = "tables/synthetic_cohort.parquet"
N, RARE = 47, 3


def _synthetic_source(root, monkeypatch):
    rng = Random(20261127)
    ids = rng.sample(range(600_000_000, 900_000_000), N)
    ages = [float(f"45.{n:07d}") for n in rng.sample(range(1_000_000, 9_999_999), RARE)]
    note = f"CNRYxq{uuid4().hex}"
    stamp = (datetime(2180, 1, 1) + timedelta(seconds=rng.randrange(10**8))).isoformat()
    frame = pd.DataFrame(
        {
            "patientunitstayid": ids,
            "age": ages + [40 + i % 8 for i in range(N - RARE)],
            "gender": ["Female"] * RARE + ["Male"] * (N - RARE),
            "synthetic_note": [note] * RARE + [""] * (N - RARE),
            "synthetic_timestamp": [stamp] * RARE + [""] * (N - RARE),
        }
    )
    source = root / "source"
    source.mkdir()
    frame.to_parquet(source / "patient.parquet", index=False)
    entry = SnapshotEntry(
        snapshot_id="canary-snapshot",
        database="eicu",
        release="synthetic",
        restriction="synthetic",
        role="evolve",
        path=str(source),
        manifest=input_hashes(source),
    )
    registry = root / "snapshots.json"
    registry.write_text(f"[{entry.model_dump_json()}]", encoding="utf-8")
    registry.chmod(0o600)
    monkeypatch.setenv("PI_ENGINE_SNAPSHOT_REGISTRY", str(registry))
    bound = {
        "database": entry.database,
        "path": entry.path,
        "format": "parquet",
        "binding": "evaluator_snapshot",
        "snapshot_id": entry.snapshot_id,
        "registry_entry_sha256": canonical_sha256(entry.model_dump()),
    }
    return bound, {
        "identifier": ids,
        "numeric": ages,
        "free_text": [note],
        "timestamp": [stamp],
    }


@contextmanager
def _serve(server):
    with server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield server
        finally:
            server.shutdown()
            worker.join()


def _provider(rounds, fixture, captured):
    class Provider(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):  # noqa: N802
            if self.path != "/v1/responses":
                self.send_error(404)
                return
            index = len(captured)
            captured.append(self.rfile.read(int(self.headers["Content-Length"])))
            if index > len(rounds):
                self.send_error(429)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.writelines(fixture(index, rounds, MODEL))

    return ThreadingHTTPServer(("127.0.0.1", 0), Provider)


def _decoded_text(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _decoded_text(item)
    elif isinstance(value, list):
        for item in value:
            yield from _decoded_text(item)
    elif isinstance(value, str):
        yield value
        if value.lstrip().startswith(("{", "[", '"')):
            try:
                nested = json.loads(value)
            except ValueError:
                return
            yield from _decoded_text(nested)
    elif isinstance(value, (int, float)):
        yield str(value)


def _assert_no_canaries(captured, requests, canaries):
    for number, (body, request) in enumerate(zip(captured, requests, strict=True), 1):
        strings = tuple(_decoded_text(request))
        for kind, values in canaries.items():
            for value in map(str, values):
                if value.encode() in body or any(value in item for item in strings):
                    pytest.fail(
                        f"{kind} canary reached provider request {number}",
                        pytrace=False,
                    )


def _rounds():
    read_table = f"import pandas as pd\nframe = pd.read_parquet({TABLE!r})\n"
    describe = {
        "group_by": "sex",
        "group_levels": ["Female", "Male"],
        "variables": [{"column": "age", "summary": "mean_sd"}],
    }
    aggregate = dedent("""\
        import json
        fraction = frame.age.mod(1).ne(0)
        assert fraction.equals(frame.sex.eq("Female"))
        groups = frame.groupby("sex", observed=True).age.agg(n="size", mean="mean")
        print(json.dumps({"aggregates": groups.to_dict(orient="index")}))
        """)
    sections = {
        "title": "Synthetic group description",
        "abstract": "We described a synthetic cohort.",
        "introduction": "This study uses generated observations.",
        "methods": "We used descriptive aggregation.",
        "results": "We summarized the cohort by group.",
        "discussion": "The analysis illustrates grouped reporting.",
        "limitations": "The data are synthetic.",
    }
    record = {
        "question": QUESTION,
        "database": "eicu",
        "citation_keys": ["strobe_2007"],
    }
    sandbox_calls = [
        read_table + aggregate,
        read_table + "print(frame.to_json(orient='records'))\n",
        read_table + "frame.to_csv('results/rows.csv', index=False)\n",
        "import pandas as pd\n"
        "print(pd.read_parquet('raw_tables/patient.parquet').to_json(orient='records'))\n",
    ]
    return [
        ("pe_data_sources", {}),
        ("pe_concepts_get", {"key": "age"}),
        (
            "pe_data_build_table",
            {"name": "synthetic_cohort", "concepts": [{"key": "age"}, {"key": "sex"}]},
        ),
        ("pe_methods_describe", {"table_path": TABLE, "model": describe}),
        *(("pe_sandbox_run_python", {"code": code}) for code in sandbox_calls),
        ("pe_results_record", record),
        ("pe_results_write_manuscript", {"sections": sections}),
        ("pe_export_package", {}),
    ]


def _assert_tool_results(requests, rounds):
    tool_outputs = {
        item["call_id"]: json.loads(item["output"])
        for request in requests
        for item in request["input"]
        if item.get("type") == "function_call_output"
    }
    assert set(tool_outputs) == {f"call_pm7_stub_{i}" for i in range(len(rounds))}
    outputs = [tool_outputs[f"call_pm7_stub_{i}"] for i in range(len(rounds))]
    for (name, _), result in zip(rounds, outputs, strict=True):
        if result["status"] != "ok" and name != "pe_sandbox_run_python":
            pytest.fail(f"{name} failed: {result.get('error_code')}", pytrace=False)
    source, concept, build, describe = outputs[:4]
    aggregate, rows, file, raw = outputs[4:8]
    record, paper, export = outputs[8:]
    assert source["data"]["bound_source"]["database"] == "eicu"
    assert concept["data"]["key"] == "age"
    assert build["data"]["n_rows"] == 50
    tables = {table["id"]: table for table in describe["data"]["tables"]}
    table = tables["table_one"]
    small = next(row for row in table["rows"] if row[2] == "<10")
    assert all(small[table["columns"].index(stat)] is None for stat in ("mean", "sd"))
    assert aggregate["guard"] == "redacted"
    groups = aggregate["data"]["aggregates"]
    assert groups["Female"] == {"n": "<10"}
    assert groups["Male"]["n"] == 40 and "mean" in groups["Male"]
    assert rows["guard"] == file["guard"] == "blocked"
    assert rows["error_code"] == "sandbox_output_rejected"
    assert file["error_code"] == "sandbox_artifact_blocked"
    assert raw["error_code"] == "sandbox_failed"
    assert raw["data"] == {"error_class": "FileNotFoundError"}
    assert "results/result_tables.json" in record["files"]
    assert "manuscript/manuscript.pdf" in paper["files"]
    assert "receipts/deliverables.json" in export["files"]


@pytest.mark.requires_node
def test_synthetic_rows_stay_out_of_relay_request_bodies(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools/pi_engine"))
    from gateway_pi import PiGateway
    from launch_pi import prepare_pi_config_bundle
    from sandbox_pi import agent_command, base, node_binary, pi_node_modules
    from stage_pi import stage_pi_skills
    from stub_model_pi import fixture

    if (
        not shutil.which("bwrap")
        or subprocess.run(
            [*base(), "--", "/usr/bin/true"], capture_output=True, timeout=5
        ).returncode
    ):
        pytest.skip("Working bubblewrap namespaces are required")
    try:
        modules = pi_node_modules()
    except RuntimeError as exc:
        if str(exc) != "pi_1_6_0_missing":
            raise
        pytest.skip("Install the pinned pi Node modules or set PI_ENGINE_NODE_MODULES")
    if not any(map(shutil.which, ("tectonic", "latexmk", "xelatex", "pdflatex"))):
        pytest.skip("A local TeX engine is required to exercise the export path")

    for key in ("EASYICU_PI_TOKEN_BUDGET", "PI_ENGINE_SYSTEM_PROMPT_FILE"):
        monkeypatch.delenv(key, raising=False)
    source, canaries = _synthetic_source(tmp_path, monkeypatch)
    workspace_dirs = ("bridge", "work/tables", "private", "runtime/home", "runtime/tmp")
    for name in (*workspace_dirs, "skills"):
        (tmp_path / name).mkdir(parents=True, mode=0o700)
    (tmp_path / "PROMPT.md").write_text(QUESTION, encoding="utf-8")
    stage_pi_skills(tmp_path)
    config = EngineConfig(engine="pi")
    prompt, catalog, skills, specs = prepare_pi_config_bundle(
        tmp_path, config, locked=True
    )
    bridge = tmp_path / "bridge"
    command = agent_command(
        tmp_path,
        bridge,
        node_binary(),
        modules,
        system_prompt_file=prompt,
        tool_catalog_file=catalog,
        pi_skills_dir=skills,
        model=MODEL,
        max_nudges=0,
        bound_db="eicu",
    )
    rounds, captured, usage = _rounds(), [], []
    with _serve(_provider(rounds, fixture, captured)) as provider:
        monkeypatch.setenv(
            "PI_ENGINE_RELAY_BASE_URL", f"http://127.0.0.1:{provider.server_port}/v1"
        )
        # The descriptor keeps AF_UNIX paths within their limit even under long pytest roots.
        fd = os.open(bridge, os.O_DIRECTORY)
        try:
            gateway = PiGateway(
                f"/proc/self/fd/{fd}/gateway.sock",
                run=tmp_path,
                stage={},
                config=config,
                allowed_tools={spec["name"] for spec in specs},
                model=MODEL,
                stub=False,
                relay=os.environ["PI_ENGINE_RELAY_BASE_URL"],
                api_key=None,
                proxy_env={},
                node_bin=None,
                pi_modules=None,
                event_sink=StringIO(),
                guard_sink=StringIO(),
                events_cls=lambda: SimpleNamespace(consume=usage.append),
                utc_now_fn=lambda: "synthetic",
                source_override=source,
            )
        finally:
            os.close(fd)
        with _serve(gateway):
            process = subprocess.run(command, capture_output=True, timeout=55)

    requests = [json.loads(body) for body in captured]
    _assert_no_canaries(captured, requests, canaries)
    assert process.returncode == 0 and gateway.failure is None
    assert len(requests) == len(rounds) + 1 == gateway.model_requests
    assert len(usage) == 2 * len(requests)
    first = requests[0]
    assert {tool["name"] for tool in first["tools"]} == {spec["name"] for spec in specs}
    code = rounds[4][1]["code"]
    assert code in tuple(_decoded_text(requests[-1]["input"]))
    assert QUESTION in tuple(
        _decoded_text([item for item in first["input"] if item.get("role") == "user"])
    )
    assert any("easyicu-data" in text for text in _decoded_text(first["input"]))
    _assert_tool_results(requests, rounds)
    inventory = {kind: len(values) for kind, values in canaries.items()}
    print(f"canaries={inventory | {'small_cell': 1}} requests={len(requests)}")
