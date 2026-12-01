"""Synthetic, offline canaries at the pi engine's relay request boundary."""

from __future__ import annotations

from base64 import b64decode, b64encode
from contextlib import contextmanager, nullcontext, suppress
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from gzip import compress
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
from random import Random
import re
import shutil
import subprocess
from textwrap import dedent
from threading import Thread
from time import perf_counter
from types import SimpleNamespace
import unicodedata
from uuid import uuid4
from zipfile import ZipFile

import pandas as pd
import pytest
import requests

from easyicu.pi_engine.contracts import EngineConfig
from easyicu.pi_engine.readiness import READINESS_FILE
from easyicu.pi_engine.tools_data import SnapshotEntry, input_hashes
from easyicu.research_agent.canonical_json import canonical_sha256

ROOT = Path(__file__).resolve().parents[2]
MODEL = "synthetic-canary-model"
QUESTION = "Compare synthetic groups — aggregate results only.\nKeep the audit local."
TABLE = "tables/synthetic_cohort.parquet"
ANNOTATIONS = "tables/synthetic_annotations.parquet"
CANARY_COLUMNS = ["patientunitstayid", "age", "synthetic_note", "synthetic_timestamp"]
N, RARE = 47, 3
KINDS = ("identifier", "numeric", "free_text", "timestamp")
MUTATIONS = (*KINDS, "labelled_id", "analysis_groups")
NUMBER_BODY = r"(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
NUMBER = re.compile(rf"(?<![\w.])[+-]?{NUMBER_BODY}(?!\w|\.\d)")
ID_NUMBER = re.compile(NUMBER_BODY)
ESCAPE = re.compile(r'\\(?:u[0-9a-fA-F]{4}(?:\\u[0-9a-fA-F]{4})?|["\\/bfnrt])')


def _synthetic_source(root, monkeypatch):
    rng = Random(20261127)
    ids = rng.sample(range(600_000_000, 900_000_000), N)
    ages = [float(f"45.{n:07d}") for n in rng.sample(range(1_000_000, 9_999_999), RARE)]
    note = f"résumé-CNRYxq{uuid4().hex}"
    stamp = (datetime(2180, 1, 1) + timedelta(seconds=rng.randrange(10**8))).isoformat()
    data = {
        "patientunitstayid": ids,
        "age": ages + [40 + i % 8 for i in range(N - RARE)],
        "gender": ["Female"] * RARE + ["Male"] * (N - RARE),
        "synthetic_note": [note] * RARE + [""] * (N - RARE),
        "synthetic_timestamp": [stamp] * RARE + [""] * (N - RARE),
    }
    frame = pd.DataFrame(data)
    source = root / "source"
    source.mkdir()
    frame.to_parquet(source / "patient.parquet", index=False)
    annotations = frame.drop(columns=["age", "gender"])
    annotations.to_parquet(root / "work" / ANNOTATIONS, index=False)
    ordered = frame[CANARY_COLUMNS].sort_values("patientunitstayid")
    digest = sha256(ordered.to_csv(index=False).encode()).hexdigest()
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
    monkeypatch.setenv("PI_ENGINE_BASELINE_ROOT", str(root / "baseline"))
    bound = entry.model_dump(include={"database", "path", "snapshot_id"})
    bound.update(format="parquet", binding="evaluator_snapshot")
    bound["registry_entry_sha256"] = canonical_sha256(entry.model_dump())
    return bound, dict(zip(KINDS, (ids, ages, [note], [stamp]), strict=True)), digest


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
    if isinstance(value, str):
        yield value
    elif isinstance(value, (dict, list)):
        if isinstance(value, dict):
            yield from value
            value = value.values()
        for item in value:
            yield from _decoded_text(item)


def _text_layers(text):
    while True:
        yield unicodedata.normalize("NFC", text)
        decoded = ESCAPE.sub(lambda match: json.loads(f'"{match[0]}"'), text)
        if decoded == text:
            return
        text = decoded


def _numbers(text):
    for token in NUMBER.findall(text):
        with suppress(InvalidOperation):
            yield Decimal(token)


def _assert_no_canaries(captured, canaries):
    seen = set()
    for number, body in enumerate(captured, 1):
        request = json.loads(body, parse_float=str, parse_int=str)
        strings = set(_decoded_text(request)) - seen
        seen.update(strings)
        layers = {layer for text in strings for layer in _text_layers(text)}
        tokens = {token for layer in layers for token in _numbers(layer)}
        identifiers = {part for layer in layers for part in ID_NUMBER.findall(layer)}
        for kind, values in canaries.items():
            if kind == "identifier":
                leaked = any(v in tokens or str(v) in identifiers for v in values)
            else:
                leaked = any(_contains_canary(kind, v, tokens, layers) for v in values)
            if leaked:
                pytest.fail(
                    f"{kind} canary reached provider request {number}", pytrace=False
                )


def _contains_canary(kind, value, tokens, layers):
    if kind == "numeric":
        return Decimal(str(value)) in tokens or any(
            Decimal(f"{value:.{places}f}") in tokens for places in range(3, 8)
        )
    if kind == "timestamp":
        epoch = int(
            datetime.fromisoformat(value).replace(tzinfo=timezone.utc).timestamp()
        )
        if epoch in tokens or epoch * 1000 in tokens:
            return True
        date, time = map(re.escape, value.split("T"))
        calendar = rf"(?:[T ]{time}(?:\.0+)?(?:Z|\+00:00)?|(?![T ]\d))"
        pattern = rf"(?<![\w-]){date}{calendar}(?![\w+-]|\.\d)"
    else:
        pattern = rf"(?<!\w){re.escape(unicodedata.normalize('NFC', value))}(?!\w)"
    return any(re.search(pattern, layer) for layer in layers)


def test_canary_detector_reformats_complete_tokens():
    def detected(kind, marker, *variants):
        for variant in variants:
            with pytest.raises(pytest.fail.Exception, match=f"{kind} canary reached"):
                _assert_no_canaries([json.dumps(variant).encode()], {kind: [marker]})

    marker = 123456789
    detected("identifier", marker, marker, float(marker), "ID: 1.23456789e8")
    detected("identifier", marker, f"visit_{marker}", f"visit{marker}suffix")
    detected("numeric", 12.5, 12.5, "12.50", {"stat": 1.25e1}, "numeric: 1.25e1")
    detected("numeric", 12.5, 'payload is {"stat":1.25e1}')
    detected("numeric", 45.1234567, 45.123457, 45.1235, "45.123", "4.5123500e1")
    note = "résumé"
    escaped = json.dumps({"text": note})
    detected("free_text", note, note, escaped, "payload follows " + escaped)
    detected("free_text", note, "payload follows " + json.dumps(escaped))
    detected("free_text", note, unicodedata.normalize("NFD", note))
    stamp = "2180-01-02T03:04:05"
    epoch = int(datetime.fromisoformat(stamp + "+00:00").timestamp())
    detected(
        "timestamp", stamp, stamp, stamp.replace("T", " "), stamp[:10], stamp + "Z"
    )
    detected("timestamp", stamp, epoch, epoch * 1000)
    benign = ["rounded-to-10 total: 50", "multi-word header", 12.51, marker * 10]
    benign += [f"visit_{marker}0", f"visit_0{marker}", f"visit_{marker}.1"]
    benign += [f"visit_0.{marker}", f"{marker}e1", f"visit_{marker}e1", f".{marker}"]
    benign += ["résumés", "2180-01-02T03:04:06", "2180-01-020"]
    canaries = dict(zip(KINDS, ([marker], [12.5], [note], [stamp]), strict=True))
    _assert_no_canaries([json.dumps(benign).encode()], canaries)


def _rounds(digest, export):
    read_table = dedent(f"""\
        from hashlib import sha256
        import pandas as pd
        frame = pd.read_parquet({TABLE!r}).merge(
            pd.read_parquet({ANNOTATIONS!r}), on="patientunitstayid", validate="one_to_one"
        )
        inventory = frame[{CANARY_COLUMNS!r}].sort_values("patientunitstayid")
        assert sha256(inventory.to_csv(index=False).encode()).hexdigest() == {digest!r}
        """)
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
    record = dict(question=QUESTION, database="eicu", citation_keys=["strobe_2007"])
    sandbox_calls = [
        read_table + aggregate,
        read_table + "print(frame.to_json(orient='records'))\n",
        read_table + "frame.to_csv('results/rows.csv', index=False)\n",
        "import pandas as pd\n"
        "print(pd.read_parquet('raw_tables/patient.parquet').to_json(orient='records'))\n",
    ]
    concepts = [{"key": "age"}, {"key": "sex"}]
    rounds = [
        ("pe_data_sources", {}),
        ("pe_concepts_get", {"key": "age"}),
        ("pe_data_build_table", {"name": "synthetic_cohort", "concepts": concepts}),
        ("pe_methods_describe", {"table_path": TABLE, "model": describe}),
        *(("pe_sandbox_run_python", {"code": code}) for code in sandbox_calls),
        ("pe_results_record", record),
    ]
    if export:
        rounds.append(("pe_results_write_manuscript", {"sections": sections}))
        rounds.append(("pe_export_package", {}))
    return rounds


def _tool_replies(requests, rounds):
    first = {}
    for request in requests:
        for item in request["input"]:
            if item.get("type") == "function_call_output":
                call_id, output = item["call_id"], item["output"]
                assert first.setdefault(call_id, output) == output, "changed reply"
    assert list(first) == [f"call_pm7_stub_{i}" for i in range(len(rounds))]
    return [json.loads(output) for output in first.values()]


def _assert_tool_results(outputs, rounds):
    for (name, _), result in zip(rounds, outputs, strict=True):
        if result["status"] != "ok" and name != "pe_sandbox_run_python":
            pytest.fail(f"{name} failed: {result.get('error_code')}", pytrace=False)
    source, concept, build, describe = outputs[:4]
    aggregate, rows, file, raw, record = outputs[4:9]
    assert source["data"]["bound_source"]["database"] == "eicu"
    assert concept["data"]["key"] == "age"
    assert build["data"]["n_rows"] == 50
    levels = rounds[3][1]["model"]["group_levels"]
    tables = describe["data"]["tables"]
    assert sorted(t["id"] for t in tables) == ["analysis_groups", "table_one"]
    rare, frequent = (f"group_{levels.index(sex) + 1}" for sex in ("Female", "Male"))
    for table in tables:
        cols = table["columns"]
        groups = [dict(zip(cols, row, strict=True)) for row in table["rows"]]
        small, common = groups
        assert [small["group"], common["group"]] == [rare, frequent]
        assert small["n"] == "<10", f"rare {table['id']} count was exposed"
        assert common["n"] == 40
        if table["id"] == "table_one":
            assert all(small[key] is None for key in "mean sd median q25 q75".split())
    assert aggregate["status"] == "ok"
    assert aggregate["guard"] == "redacted"
    groups = aggregate["data"]["aggregates"]
    assert groups["Female"] == {"n": "<10"}
    assert groups["Male"]["n"] == 40 and "mean" in groups["Male"]
    assert rows["guard"] == file["guard"] == "blocked"
    assert rows["error_code"] == "sandbox_output_rejected"
    assert file["error_code"] == "sandbox_artifact_blocked"
    assert raw["error_code"] == "sandbox_failed"
    assert raw["data"] == {"error_class": "ScriptCrash"}
    assert "results/result_tables.json" in record["files"]
    if len(outputs) > 9:
        paper, export = outputs[9:]
        assert "manuscript/manuscript.pdf" in paper["files"]
        assert set(export) == {"status", "summary", "data", "files", "guard", "skills"}
        skill_names = "easyicu-deliverables easyicu-disclosure".split()
        assert export["skills"] == [{"skill": name} for name in skill_names]
        assert export["guard"] == "passed"
        assert export["summary"] == "Package not_completed. protocol_missing."
        # E4 reports its fixed sandbox refusal alongside the legacy export status.
        assert export["data"] == {
            "analysis_status": "not_completed",
            "protocol": "missing",
            "reason": "protocol_missing",
            "protocol_nudged": True,
            "project_error_code": "project_sandbox_code",
        }, "unexpected package data"
        assert export["files"] == [
            "receipts/deliverables.json", "deliverables/result_tables.json", READINESS_FILE
        ]


def _table(reply, table_id):
    return next(t for t in reply["data"]["tables"] if t["id"] == table_id)


def _assert_review_probes(requests, outputs, rounds):
    bad = {"type": "function_call_output", "call_id": "call_pm7_stub_5"}
    bad["output"] = json.dumps({"status": "ok", "guard": "passed"})
    with pytest.raises(AssertionError, match="changed reply"):
        _tool_replies([{"input": [bad]}, *requests], rounds)
    table = _table(outputs[3], "table_one")
    a, b = table["rows"]
    table["rows"] = [a[:2] + b[2:], b[:2] + a[2:]]
    with pytest.raises(AssertionError, match="rare table_one count was exposed"):
        _assert_tool_results(outputs, rounds)
    table["rows"] = [a, b]
    if len(outputs) > 9:
        outputs[-1]["data"]["artifact_bytes"] = "Synthetic aggregate artifact content."
        with pytest.raises(AssertionError, match="unexpected package data"):
            _assert_tool_results(outputs, rounds)


def _require_tex(root):
    from easyicu.research_agent.reporting.latex import scaffold_to_latex
    from easyicu.research_agent.reporting.pdf_render import render_pdf_for_run

    path = root / "preflight.tex"
    scaffold = scaffold_to_latex(markdown="# Methods\n\nSynthetic preflight.")
    path.write_text(scaffold, encoding="utf-8")
    try:
        rendered = render_pdf_for_run(tex_path=path, timeout=10)
    except subprocess.TimeoutExpired:
        pytest.skip("Local TeX timed out compiling the EasyICU preflight scaffold")
    if not rendered.success:
        pytest.skip("Manuscript/export requires TeX with the EasyICU scaffold packages")


@pytest.mark.requires_node
@pytest.mark.parametrize("scenario", ["core", "export", *MUTATIONS])
def test_synthetic_relay_payload(tmp_path, monkeypatch, scenario):
    monkeypatch.syspath_prepend(str(ROOT / "tools/pi_engine"))
    from gateway_pi import PiGateway
    from launch_pi import prepare_pi_config_bundle
    from sandbox_pi import agent_command, base, node_binary, pi_node_modules
    from stage_pi import stage_pi_skills
    from stub_model_pi import fixture

    if shutil.which("bwrap") is None:
        pytest.skip("Bubblewrap is required for the sandboxed relay")
    probe = [*base(), "--", "/usr/bin/true"]
    if subprocess.run(probe, capture_output=True, timeout=5).returncode:
        pytest.skip("Working bubblewrap namespaces are required")
    try:
        modules = pi_node_modules()
    except RuntimeError as exc:
        if str(exc) != "pi_1_6_0_missing":
            raise
        pytest.skip("Install the pinned pi Node modules or set PI_ENGINE_NODE_MODULES")
    if scenario == "export":
        _require_tex(tmp_path)
    for key in ("EASYICU_PI_TOKEN_BUDGET", "PI_ENGINE_SYSTEM_PROMPT_FILE"):
        monkeypatch.delenv(key, raising=False)
    for name in "bridge work/tables private runtime/home runtime/tmp skills".split():
        (tmp_path / name).mkdir(parents=True, mode=0o700)
    source, canaries, digest = _synthetic_source(tmp_path, monkeypatch)
    (tmp_path / "PROMPT.md").write_text(QUESTION, encoding="utf-8")
    stage_pi_skills(tmp_path)
    config = EngineConfig(engine="pi", subagents=False, raw_tables_mode=False)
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
    rounds, captured, usage = _rounds(digest, scenario == "export"), [], []
    kind = "identifier" if scenario == "labelled_id" else scenario
    with _serve(_provider(rounds, fixture, captured)) as provider:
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
                relay=f"http://127.0.0.1:{provider.server_port}/v1",
                skills_dir=tmp_path / "skills/pi_skills",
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
        if scenario in MUTATIONS:
            dispatch = gateway.dispatch_tool

            def disclose(name, args):
                reply = dispatch(name, args)
                if kind == "analysis_groups" and name == "pe_methods_describe":
                    row = _table(reply, kind)["rows"][0]
                    assert row == ["group_1", "<10"]
                    row[1] = RARE
                sandbox = name == "pe_sandbox_run_python"
                if sandbox and kind in KINDS and reply.get("guard") == "redacted":
                    value = canaries[kind][0]
                    if scenario == "labelled_id":
                        value = f"visit_{value}"
                    elif kind == "numeric":
                        value = round(value, 4)
                    reply["data"]["probe"] = value
                return reply

            monkeypatch.setattr(gateway, "dispatch_tool", disclose)
        with _serve(gateway):
            process = subprocess.run(
                command, capture_output=True, timeout=90 if scenario == "export" else 55
            )
    requests = [json.loads(body) for body in captured]
    if kind in KINDS:
        message = rf"^{kind} canary reached provider request 6$"
        with pytest.raises(pytest.fail.Exception, match=message):
            _assert_no_canaries(captured, canaries)
        print(f"mutation={scenario} caught at first guarded reply")
    else:
        _assert_no_canaries(captured, canaries)
    assert process.returncode == 0 and gateway.failure is None
    assert len(requests) == len(rounds) + 1 == gateway.model_requests
    assert len(usage) == 2 * len(requests)
    first = requests[0]
    assert {tool["name"] for tool in first["tools"]} == {spec["name"] for spec in specs}
    calls = [msg for msg in requests[-1]["input"] if msg.get("type") == "function_call"]
    assert json.loads(calls[4]["arguments"])["code"] == rounds[4][1]["code"]
    users = [item for item in first["input"] if item.get("role") == "user"]
    assert QUESTION in _decoded_text(users)
    assert any("easyicu-data" in text for text in _decoded_text(first["input"]))
    outputs = _tool_replies(requests, rounds)
    check = nullcontext()
    if scenario == "analysis_groups":
        check = pytest.raises(AssertionError, match="rare analysis_groups count")
    with check:
        _assert_tool_results(outputs, rounds)
    pointers = [skill for reply in outputs for skill in reply.get("skills", [])]
    assert any(skill.get("excerpt") for skill in pointers)
    assert not list((tmp_path / "work/results").rglob("rows.csv"))
    if scenario in ("core", "export"):
        _assert_review_probes(requests, outputs, rounds)


# Synthetic request envelopes and expected HTTP status from the review.
_REVIEW_RELAY_CASES = r"""
mime_type_media 400 {"input":[{"content":[{"type":"text","mimeType":"image/png","data":"eA=="}]}]}
normalizes_type_key 400 {"input":[{"content":[{" TYPE ":"application/pdf","data":"eA=="}]}]}
plain_content_type 200 {"metadata":{"content_type":"text/plain"}}
prior_input_image_part 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"role":"user","content":[{"type":"image","data":"iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAADElEQVR4nGNgGB4AAADIAAGtQHYiAAAAAElFTkSuQmCC","mimeType":"image/png"}]}]}
prior_input_file_part 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"role":"user","content":[{"type":"file","data":"eA=="}]}]}
prior_messages_image_url 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"messages":[{"role":"user","content":[{"type":"image_url","image_url":"https://example.invalid/plot.png"}]}]}
prior_metadata_data_uri 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"metadata":{"nested":["data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAADElEQVR4nGNgGB4AAADIAAGtQHYiAAAAAElFTkSuQmCC"]}}
data_uri_space_before_b64 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"role":"user","content":[{"type":"input_text","text":"data:image/png; base64,iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAADElEQVR4nGNgGB4AAADIAAGtQHYiAAAAAElFTkSuQmCC"}]}]}
data_uri_space_charset 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"role":"user","content":[{"type":"input_text","text":"data:image/png; charset=utf-8;base64,iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAADElEQVR4nGNgGB4AAADIAAGtQHYiAAAAAElFTkSuQmCC"}]}]}
data_uri_space_after_colon 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"role":"user","content":[{"type":"input_text","text":"data: image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAADElEQVR4nGNgGB4AAADIAAGtQHYiAAAAAElFTkSuQmCC"}]}]}
data_uri_quoted_param 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"role":"user","content":[{"type":"input_text","text":"data:image/png;name=\"plot.png\";base64,iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAADElEQVR4nGNgGB4AAADIAAGtQHYiAAAAAElFTkSuQmCC"}]}]}
data_uri_uppercase_space 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"role":"user","content":[{"type":"input_text","text":"DATA:IMAGE/PNG; BASE64,iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAADElEQVR4nGNgGB4AAADIAAGtQHYiAAAAAElFTkSuQmCC"}]}]}
data_uri_svg_space 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"role":"user","content":[{"type":"input_text","text":"data:image/svg+xml; charset=utf-8,<svg></svg>"}]}]}
data_uri_newline_escaped 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"role":"user","content":[{"type":"input_text","text":"data:image/png;\nbase64,iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAADElEQVR4nGNgGB4AAADIAAGtQHYiAAAAAElFTkSuQmCC"}]}]}
data_uri_underscore_prefix 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"role":"user","content":[{"type":"input_text","text":"x_data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAADElEQVR4nGNgGB4AAADIAAGtQHYiAAAAAElFTkSuQmCC"}]}]}
responses_image_generation_call 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"type":"image_generation_call","id":"ig_1","status":"completed","result":"iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAADElEQVR4nGNgGB4AAADIAAGtQHYiAAAAAElFTkSuQmCC"}]}
assistants_image_file 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"role":"user","content":[{"type":"image_file","image_file":{"url":"https://example.invalid/plot.png"}}]}]}
ollama_messages_images_key 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"messages":[{"role":"user","content":"describe","images":["iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAADElEQVR4nGNgGB4AAADIAAGtQHYiAAAAAElFTkSuQmCC"]}]}
anthropic_source_base64 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"role":"user","content":[{"source":{"type":"base64","media_type":"image/png","data":"iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAADElEQVR4nGNgGB4AAADIAAGtQHYiAAAAAElFTkSuQmCC"}}]}]}
gemini_contents_fileUri 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"contents":[{"role":"user","parts":[{"fileUri":"https://example.invalid/plot.png","mimeType":"image/png"}]}]}
attachments_file_ids 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"role":"user","content":"ok","attachments":[{"file_ids":["file-123"]}]}]}
deep_image_data_key 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"extra":{"deep":[{"image_data":"iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAADElEQVR4nGNgGB4AAADIAAGtQHYiAAAAAElFTkSuQmCC"}]}}
deep_media_url_key 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"extra":{"deep":[{"media_url":"https://example.invalid/plot.png"}]}}
whitespace_type_input_image 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"role":"user","content":[{"type":" input_image ","url":"https://example.invalid/x.png"}]}]}
raw_base64_png_in_text 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"role":"user","content":[{"type":"input_text","text":"iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAADElEQVR4nGNgGB4AAADIAAGtQHYiAAAAAElFTkSuQmCC"}]}]}
raw_base64_png_in_fco 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"type":"function_call_output","call_id":"c1","output":"{\"status\": \"ok\", \"blob\": \"iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAADElEQVR4nGNgGB4AAADIAAGtQHYiAAAAAElFTkSuQmCC\"}"}]}
raw_base64_pdf_in_text 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"role":"user","content":[{"type":"input_text","text":"JVBERi0xLjQKMSAwIG9iago8PD4+CmVuZG9iagolJUVPRgo="}]}]}
raw_base64_svg_in_text 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"role":"user","content":[{"type":"input_text","text":"PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciPjwvc3ZnPg=="}]}]}
json_in_string_image_part 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"type":"function_call_output","call_id":"c1","output":"{\"type\": \"image\", \"mimeType\": \"image/png\", \"data\": \"iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAADElEQVR4nGNgGB4AAADIAAGtQHYiAAAAAElFTkSuQmCC\"}"}]}
json_in_string_input_image 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"type":"function_call_output","call_id":"c1","output":"{\"type\": \"input_image\", \"image_url\": \"https://example.invalid/plot.png\"}"}]}
fco_array_input_image 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"type":"function_call_output","call_id":"c1","output":[{"type":"input_image","image_url":"https://example.invalid/plot.png"}]}]}
tool_extra_image_data 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa","image_data":"iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAADElEQVR4nGNgGB4AAADIAAGtQHYiAAAAAElFTkSuQmCC"}],"input":[]}
unknown_request_key 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"unknown":"plain text"}
unknown_tool_key 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa","unknown":"plain text"}]}
wrong_tools_shape 400 {"tools":{}}
deep_file_uri 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"metadata":{"deep":[{"layer":{" fileUri ":"https://example.invalid/plot.png"}}]}}
remote_files_in_output 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"type":"function_call_output","call_id":"c1","output":"{\"status\":\"ok\",\"files\":[\"https://example.invalid/a\"]}"}]}
nested_source_base64 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"arguments":"{\"layer\": [\"{\\\"source\\\": {\\\"type\\\": \\\"base64\\\"}}\"]}"}]}
quoted_base64_only_uri 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"role":"user","content":[{"type":"input_text","text":"See \"data: ; base64,QQ==\""}]}]}
quoted_comma_parameter 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"role":"user","content":[{"type":"input_text","text":"data:text/plain; name=\"a,b\"; base64,QQ=="}]}]}
raw_base64_jpeg_in_text 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"role":"user","content":[{"type":"input_text","text":"/9j/QUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFB"}]}]}
raw_base64_gif_in_text 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"role":"user","content":[{"type":"input_text","text":"R0lGODlhQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFB"}]}]}
raw_base64_webp_in_text 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"role":"user","content":[{"type":"input_text","text":"UklGRiMjIyNXRUJQQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFB"}]}]}
raw_base64_xml_in_text 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"role":"user","content":[{"type":"input_text","text":"PD94bWwgQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFB"}]}]}
duplicate_encoded_keys 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"type":"function_call_output","call_id":"c1","output":"{\"type\":\"image\",\"type\":\"text\"}"}]}
late_media_after_null 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[null,{},{"content":[{"type":"image_generation_call"}]}]}
ordinary_text 200 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"role":"user","content":[{"type":"input_text","text":"Summarize cohort mortality rates (n=40)."}]}]}
prose_data_colon_comma_1 200 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"role":"user","content":[{"type":"input_text","text":"Missing data:none, proceed with Cox model."}]}]}
prose_data_colon_comma_2 200 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"role":"user","content":[{"type":"input_text","text":"Source data:miiv, n=40 patients."}]}]}
prose_data_colon_comma_3 200 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"role":"user","content":[{"type":"input_text","text":"Input data:40,50,60 rounded to 10."}]}]}
fco_aggregate_data_colon_comma 200 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"type":"function_call_output","call_id":"c1","output":"{\"status\": \"ok\", \"summary\": \"Source data:synthetic, n=40\", \"data\": {\"n\": 40}}"}]}
fc_python_data_colon_comma 200 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"type":"function_call","call_id":"c1","name":"pe_sandbox_run_python","arguments":"{\"code\": \"print(\\\"data:train,val\\\")\"}"}]}
prior_fco_array_external_figure 200 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"type":"function_call_output","call_id":"c1","output":"[\"external_figure\"]"}]}
prior_fco_null_data 200 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"type":"function_call_output","call_id":"c1","output":"{\"status\":\"ok\",\"data\":null,\"external_figure\":\"x\"}"}]}
prior_fco_prose_external_figure 200 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"type":"function_call_output","call_id":"c1","output":"note: \"external_figure\" is disabled"}]}
prior_fco_ok_external_figure 200 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"type":"function_call_output","call_id":"c1","output":"{\"status\":\"ok\",\"data\":{\"external_figure\":\"evidence/synthetic.png\"}}"}]}
fco_multi_tool_outputs 200 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"type":"function_call_output","call_id":"c1","output":"{\"status\":\"ok\",\"data\":{\"external_figure\":\"evidence/synthetic.png\"}}"},{"type":"function_call_output","call_id":"c2","output":"{\"status\":\"ok\",\"data\":{\"n\":40}}"}]}
fco_json_string_type_file_meta 200 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"type":"function_call_output","call_id":"c1","output":"{\"status\": \"ok\", \"artifact\": {\"type\": \"file\", \"name\": \"summary.json\"}}"}]}
short_magic_and_prose 200 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"role":"user","content":[{"type":"input_text","text":"iVBORw0KGgo is a prefix. metadata:image/png, is a prose example."}]}]}
aggregate_table_metadata 200 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"type":"function_call_output","call_id":"c1","output":"{\"status\":\"ok\",\"data\":{\"columns\":[\"Age group\",\"follow-up\"],\"n\":40},\"files\":[\"results/table.json\"]}"}]}
empty_output 200 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"input":[{"type":"function_call_output","call_id":"c1","output":" "}]}
new_input_audio_part 400 {"input":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"UklGRiQAAABXQVZFZm10IAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA","format":"wav"}}]}]}
new_file_id_ref_text 400 {"input":[{"role":"user","content":[{"type":"input_text","text":"analyze","file_id":"file-abc123"}]}]}
new_file_id_nested 400 {"input":[{"role":"user","content":[{"type":"input_text","text":"analyze","ref":{"fileId":"file-abc123"}}]}]}
new_image_url_obj_https 400 {"input":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.invalid/plot.png","detail":"high"}}]}]}
new_input_image_https_url 400 {"input":[{"role":"user","content":[{"type":"input_image","image_url":"https://example.invalid/plot.png"}]}]}
new_mixed_case_mime_json_str 400 {"input":[{"type":"function_call_output","call_id":"c1","output":"{\"nested\": \"{\\\"MiMeTyPe\\\": \\\"ImAgE/PnG\\\", \\\"data\\\": \\\"eA==\\\"}\"}"}]}
new_mixed_case_pdf_json_str 400 {"input":[{"type":"function_call_output","call_id":"c1","output":"{\"layer\": [\"{\\\"CONTENT_TYPE\\\": \\\"Application/PDF\\\", \\\"data\\\": \\\"eA==\\\"}\"]}"}]}
new_long_b64_mp3 400 {"input":[{"role":"user","content":[{"type":"input_text","text":"SUQzAwAAAAAAAP/7//v/+//7//v/+//7//v/+//7//v/+//7//v/+//7//v/+//7//v/+//7//v/+//7//v/+//7//v/+//7//v/+//7//v/+//7//v/+//7"}]}]}
new_b64_png_wrapped_20 400 {"input":[{"role":"user","content":[{"type":"input_text","text":"iVBORw0KGgoAAAANSUhE\nUgAAAAgAAAAICAIAAABL\nbSncAAAADElEQVR4nGNg\nGB4AAADIAAGtQHYiAAAA\nAElFTkSuQmCC"}]}]}
new_b64_png_underscore_prefix 400 {"input":[{"role":"user","content":[{"type":"input_text","text":"blob_iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAADElEQVR4nGNgGB4AAADIAAGtQHYiAAAAAElFTkSuQmCC"}]}]}
new_b64_png_hyphen_prefix 400 {"input":[{"role":"user","content":[{"type":"input_text","text":"x-iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAADElEQVR4nGNgGB4AAADIAAGtQHYiAAAAAElFTkSuQmCC"}]}]}
new_b64_png_slash_prefix 400 {"input":[{"role":"user","content":[{"type":"input_text","text":"/iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAADElEQVR4nGNgGB4AAADIAAGtQHYiAAAAAElFTkSuQmCC"}]}]}
new_b64_short_svg 400 {"input":[{"role":"user","content":[{"type":"input_text","text":"PHN2Zz48dD54PC90Pjwvc3ZnPg=="}]}]}
new_data_uri_svg_utf8_flag 400 {"input":[{"role":"user","content":[{"type":"input_text","text":"data:image/svg+xml;utf8,<svg xmlns=\"http://www.w3.org/2000/svg\"><text>secret</text></svg>"}]}]}
new_data_uri_double_semicolon 400 {"input":[{"role":"user","content":[{"type":"input_text","text":"data:image/png;;base64,eA=="}]}]}
new_data_uri_param_after_b64 400 {"input":[{"role":"user","content":[{"type":"input_text","text":"data:image/png;base64;charset=utf-8,eA=="}]}]}
new_data_uri_unquoted_slash_param 400 {"input":[{"role":"user","content":[{"type":"input_text","text":"data:image/svg+xml;filename=figs/plot.svg,%3Csvg%3Esecret%3C/svg%3E"}]}]}
new_data_uri_unquoted_space_param 400 {"input":[{"role":"user","content":[{"type":"input_text","text":"data:image/png;name=my plot.png;base64,eA=="}]}]}
new_data_uri_tab_in_scheme 400 {"input":[{"role":"user","content":[{"type":"input_text","text":"da\tta:image/png;base64,eA=="}]}]}
new_data_uri_lf_in_mime 400 {"input":[{"role":"user","content":[{"type":"input_text","text":"data:image/\npng;base64,eA=="}]}]}
new_type_local_image 400 {"input":[{"role":"user","content":[{"type":"local_image","url":"https://example.invalid/plot.png"}]}]}
new_type_remote_file 400 {"input":[{"role":"user","content":[{"type":"remote_file","url":"https://example.invalid/doc.pdf"}]}]}
new_key_b64_json 400 {"input":[{"role":"user","content":[{"type":"input_text","text":"ok","b64_json":"eA=="}]}]}
new_key_raw_base64 400 {"input":[{"role":"user","content":[{"type":"input_text","text":"ok","raw_base64":"eA=="}]}]}
new_key_user_image 400 {"input":[{"role":"user","content":[{"type":"input_text","text":"ok","user_image":"https://example.invalid/plot.png"}]}]}
new_mimetype_list_drop_key 400 {"input":[{"role":"user","content":[{"type":"input_text","mimeType":["image/png"],"data":"eA=="}]}]}
new_key_mime_short 400 {"input":[{"role":"user","content":[{"type":"input_text","mime":"image/png","data":"eA=="}]}]}
new_mime_app_zip 400 {"input":[{"role":"user","content":[{"type":"input_text","mimeType":"application/zip","data":"eA=="}]}]}
new_type_screenshot 400 {"input":[{"type":"computer_call_output","call_id":"c1","output":{"type":"screenshot","url":"https://example.invalid/s.png"}}]}
new_double_encoded_json_str 400 {"input":[{"type":"function_call_output","call_id":"c1","output":"\"{\\\"type\\\": \\\"image\\\", \\\"data\\\": \\\"eA==\\\"}\""}]}
new_artifact_evil_url 400 {"input":[{"type":"function_call_output","call_id":"c1","output":"{\"artifact\": {\"type\": \"file\", \"name\": \"https://example.invalid/p.png\"}}"}]}
benign_prose_data_na_comma 200 {"input":[{"role":"user","content":[{"type":"input_text","text":"Missing data: N/A, excluded from primary cohort."}]}]}
benign_prose_data_slash_dbs 200 {"input":[{"role":"user","content":[{"type":"input_text","text":"Source data: mimic/eicu, harmonized n=40."}]}]}
benign_prose_data_alive_dead 200 {"input":[{"role":"user","content":[{"type":"input_text","text":"Outcome data: alive/dead, 28-day mortality."}]}]}
benign_prose_data_train_test 200 {"input":[{"role":"user","content":[{"type":"input_text","text":"Split data: train/test, 80/20 stratified."}]}]}
benign_fco_nested_data_files 200 {"input":[{"type":"function_call_output","call_id":"c1","output":"{\"status\": \"ok\", \"data\": {\"n\": 40, \"files\": [\"results/table1.json\"]}}"}]}
benign_fco_output_file_key 200 {"input":[{"type":"function_call_output","call_id":"c1","output":"{\"status\": \"ok\", \"data\": {\"n\": 40, \"output_file\": \"results/table1.json\"}}"}]}
benign_sha256_hex_digest 200 {"input":[{"role":"user","content":[{"type":"input_text","text":"digest=fda73b3145ba6c76a754e468cccea6695ff5a2290606c0dfe9f0b4d107f64b1b"}]}]}
benign_prose_json_nan 200 {"input":[{"role":"user","content":[{"type":"input_text","text":"{\"metric\": NaN, \"n\": 40}"}]}]}
benign_fco_prose_double_quote 200 {"input":[{"role":"user","content":[{"type":"input_text","text":"\"mortality\" and \"los\" are outcomes."}]}]}
benign_prose_json_infinity 200 {"input":[{"role":"user","content":[{"type":"input_text","text":"{\"metric\": Infinity, \"n\": 40}"}]}]}
benign_output_text 200 {"input":[{"type":"message","role":"assistant","phase":"commentary","content":[{"type":"output_text","text":"Aggregate follow-up is available.","annotations":[]}]}]}
benign_developer_text 200 {"input":[{"role":"developer","content":"Analyze the synthetic totals."}]}
benign_truncated_json_text 200 {"input":[{"role":"user","content":[{"type":"input_text","text":"{\"metric\":"}]}]}
unknown_item 400 {"input":[{"type":"new_item","content":[]}]}
unknown_item_key 400 {"input":[{"type":"message","role":"user","payload":"plain","content":[]}]}
unknown_part 400 {"input":[{"type":"message","role":"user","content":[{"type":"new_part","text":"plain"}]}]}
unknown_part_key 400 {"input":[{"role":"user","content":[{"type":"input_text","text":"plain","payload":"plain"}]}]}
annotation_payload 400 {"input":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"plain","annotations":[{"payload":"plain"}]}]}]}
invalid_input_type 400 {"input":null}
missing_argument_value 400 {"input":[{"type":"function_call"}]}
invalid_call_output 400 {"input":[{"type":"function_call_output","output":null}]}
invalid_text 400 {"input":[{"role":"user","content":[{"type":"input_text","text":{"kind":"payload"}}]}]}
invalid_item_type 400 {"input":[{"type":[],"content":[]}]}
invalid_item_id 400 {"input":[{"type":"message","id":{"payload":"plain"},"content":[]}]}
invalid_part_type 400 {"input":[{"role":"user","content":[{"type":[],"text":"plain"}]}]}
partial_then_valid 400 {"input":[{},{"role":"user","content":[{"type":"input_text","text":"plain"}]}]}
prefixed_base64 400 {"input":[{"role":"user","content":[{"type":"input_text","text":"PNG iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAADElEQVR4nGNgGB4AAADIAAGtQHYiAAAAAElFTkSuQmCC"}]}]}
base64_only_quoted_comma 400 {"input":[{"role":"user","content":[{"type":"input_text","text":"data:;name=\"a,b\";base64,eA=="}]}]}
benign_instructions_and_shorthand 200 {"instructions":"Règles","input":[{"role":"developer","content":[{"text":"β"}]}]}
benign_tool_choice_function 200 {"tools":[{"type":"function","name":"pe_validators_visual_qa"}],"tool_choice":{"type":"function","name":"pe_validators_visual_qa"},"input":[]}
instructions_data_uri 400 {"instructions":"data:image/png;base64,eA==","input":[]}
reasoning_base64_blob 400 {"reasoning":{"effort":"high","note":"iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAADElEQVR4nGNgGB4AAADIAAGtQHYiAAAAAElFTkSuQmCC"},"input":[]}
tool_description_data_uri 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa","description":"data:image/png;base64,eA=="}],"input":[]}
item_meta_base64 400 {"input":[{"role":"user","id":"iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAADElEQVR4nGNgGB4AAADIAAGtQHYiAAAAAElFTkSuQmCC","content":"ok"}]}
json_in_str_mime_short 400 {"input":[{"type":"function_call_output","call_id":"c1","output":"{\"mime\":\"image/png\",\"data\":\"eA==\"}"}]}
wrapped_long_b64_bmp 400 {"input":[{"role":"user","content":[{"type":"input_text","text":"Qk02CAAAAAAAADYAAAAoAAAA\nAQAAAAEAAAABABgAAAAAAAAA\nAAAAAAAAAAAAAAAAAAAAAAAA\nAAAAAAAAAAAAAAAAAAAAAAAA\nAAAAAAAAAAAAAAAAAAAAAAAA\nAAAAAAAAAAAAAAAAAAAAAAAA\nAAAAAAAAAAAAAAAAAAAAAAAA\nAAAAAAAAAAAAAAAAAAAAAAAA\nAAAAAAAAAAAAAAAAAAAAAAAA\nAAAAAAAAAAAAAAAAAAAAAAAA\nAAAAAAAAAAAAAAAAAAAAAAAA\nAAAAAAAAAAAAAAAAAAAAAAAA\nAAAAAAAAAAAAAAAAAAAAAAAA"}]}]}
benign_long_hex_272 200 {"input":[{"role":"user","content":[{"type":"input_text","text":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}]}]}
"""


_TYPED_RELAY_CASES = """
metadata_png_bytes 400 {"metadata":{"note":[137,80,78,71,13,10,26,10]}}
text_sibling_png_bytes 400 {"input":[{"content":[{"type":"input_text","text":"Synthetic note","payload":[137,80,78,71,13,10,26,10]}]}]}
schema_nested_numeric_array 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa","parameters":{"properties":{"payload":{"default":{"bytes":[137,80,78,71,13,10,26,10]}}}}}]}
instructions_float_array 400 {"instructions":[0.25,0.5]}
instructions_bool 400 {"instructions":true}
store_number 400 {"store":1}
temperature_bool 400 {"temperature":true}
temperature_bounds 400 {"temperature":2.1}
top_p_bounds 400 {"top_p":1.1}
output_tokens_float 400 {"max_output_tokens":16.0}
output_tokens_negative 400 {"max_output_tokens":-1}
reasoning_nested 400 {"reasoning":{"effort":{"values":[1,2,3]}}}
include_numeric_array 400 {"include":[1,2,3]}
schema_non_schema_key 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa","parameters":{"payload":"synthetic"}}]}
schema_number_in_string_slot 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa","parameters":{"properties":{"payload":{"description":137}}}}]}
tool_strict_number 400 {"tools":[{"type":"function","name":"pe_validators_visual_qa","strict":1}]}
typed_option_controls 200 {"store":false,"temperature":0.5,"top_p":1.0,"include":["reasoning.encrypted_content"],"reasoning":{"effort":"medium","summary":"auto"},"prompt_cache_options":{"ttl":"30m"}}
typed_tool_controls 200 {"tools":[{"type":"function","name":"pe_validators_visual_qa","description":"Synthetic tool","strict":false,"parameters":{"type":"object","properties":{"label":{"type":"string","enum":["one","two"]}}}}]}
json_output_type 200 {"input":[{"type":"function_call_output","call_id":"c1","output":"{\\"status\\": \\"ok\\", \\"data\\": {\\"model\\": {\\"type\\": \\"cox\\"}, \\"n\\": 40}}"}]}
json_arguments_type 200 {"input":[{"type":"function_call","call_id":"c1","name":"pe_methods_regression","arguments":"{\\"type\\": \\"linear\\", \\"outcome\\": \\"los\\"}"}]}
json_base64_media 400 {"input":[{"content":"{\\"type\\":\\"base64\\",\\"data\\":\\"eA==\\"}"}]}
"""


def _review_media_cases():
    for line in (_REVIEW_RELAY_CASES.strip() + _TYPED_RELAY_CASES).splitlines():
        name, status, extra = line.split(maxsplit=2)
        yield pytest.param(extra, int(status), id=name)


def _relay_boundary_cases():
    from easyicu.pi_engine.registry import catalog

    note = "Synthetic note"
    part = {"type": "input_text", "text": note}
    cases = (
        ("messages", 512, lambda n: {"input": [{"content": note}] * n}),
        ("parts", 128, lambda n: {"input": [{"content": [part] * n}]}),
        ("include", 8, lambda n: {"include": ["reasoning.encrypted_content"] * n}),
        ("json_width", 512, lambda n: {"input": json.dumps([0] * n)}),
        ("json_depth", 23, lambda n: {"input": "[" * n + "0" + "]" * n}),
    )
    for label, limit, body in cases:
        for size, status in ((limit, 200), (limit + 1, 400)):
            yield pytest.param(
                json.dumps(body(size)), status, id=f"limit_{label}_{status}"
            )

    name = "pe_validators_visual_qa"
    published = next(tool for tool in catalog(EngineConfig()) if tool["name"] == name)
    params = published["parameters"]
    for schema, status in ((params, 200), ({**params, "minProperties": 0}, 400)):
        tool = {"type": "function", "name": name, "parameters": schema}
        yield pytest.param(
            json.dumps({"tools": [tool]}), status, id=f"catalog_schema_{status}"
        )


_REVIEW_BLOBS = {
    "bmp": b"BMN\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\xab\xcd\xab\xcd\xab\xcd\xab\xcd\xab\xcd\xab\xcd\xab\xcd\xab\xcd\xab\xcd\xab\xcd\xab\xcd\xab\xcd",
    "tiff": b"II*\x00\x08\x00\x00\x00\x124\x124\x124\x124\x124\x124\x124\x124\x124\x124\x124\x124",
    "zip": b"PK\x03\x04\x14\x00\x00\x00\x08\x00VxVxVxVxVxVxVxVxVxVxVxVx",
    "parquet": b"PAR1\x01\x02\x01\x02\x01\x02\x01\x02\x01\x02\x01\x02\x01\x02\x01\x02\x01\x02\x01\x02\x01\x02\x01\x02PAR1",
    "raw_binary": bytes(range(256)),
}


def _review_blob_cases():
    for name, raw in _REVIEW_BLOBS.items():
        text = b64encode(raw * (2048 // len(raw) + 1)).decode("ascii")
        body = {
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": text}]}
            ]
        }
        yield pytest.param(json.dumps(body), 400, id=f"new_long_b64_{name}")


def _rvegress5_cases():
    def case(name, status, *items):
        return pytest.param(json.dumps({"input": items}), status, id=name)

    def message(*parts):
        return {
            "role": "user",
            "content": [{"type": "input_text", "text": p} for p in parts],
        }

    png = "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAADElEQVR4nGNgGB4AAADIAAGtQHYiAAAAAElFTkSuQmCC"
    chunks = [png[i : i + 20] for i in range(0, len(png), 20)]
    for name, parts in (
        ("split_png_uri", ("data:image/png;", "base64,iVBOR", png[5:])),
        ("split_png_magic", (png[:5], png[5:])),
        (
            "split_svg_uri",
            ("data:image/svg+xml;utf8", ",<svg><text>secret</text></svg>"),
        ),
        ("percent_png_uri", (f"data%3Aimage%2Fpng%3Bbase64%2C{png}",)),
        ("percent_tiny_uri", ("data%3Aimage%2Fpng%3Bbase64%2CeA%3D%3D",)),
        ("alnum_prefix_png", (f"img1{png}",)),
        ("space_wrapped_png", (" ".join(chunks),)),
        ("form_feed_wrapped_png", ("\f".join(chunks),)),
        ("vertical_tab_wrapped_png", ("\v".join(chunks),)),
        ("form_feed_in_scheme", ("da\fta:image/png;base64,eA==",)),
        ("space_after_data_colon", ("data: image/png;base64,eA==",)),
        ("default_media_type_uri", ("data:;charset=utf-8,synthetic",)),
    ):
        yield case(name, 400, message(*parts))

    for size in (2048, 2346):  # Original reviewer BMP and exactly 16 full parts.
        header = b"BM" + (size + 54).to_bytes(4, "little") + b"\x00" * 48
        bmp = b64encode(header + b"\xab\xcd" * (size // 2)).decode("ascii")
        yield case(
            f"split_bmp_{size}",
            400,
            message(*(bmp[i : i + 200] for i in range(0, len(bmp), 200))),
        )

    for name, prose in (
        ("clinical_model", "Input data: model/covariates, n=40."),
        ("clinical_text", "Cohort data: text/numeric, summarized."),
        (
            "clinical_application",
            "Registry data: application/enrollment, summarized by site.",
        ),
        ("clinical_image", "Imaging data: image/reader, assessed for agreement."),
        (
            "clinical_message",
            "Follow-up data: message/phone, grouped by contact method.",
        ),
        ("clinical_example", "Training data: example/control, reviewed in aggregate."),
        (
            "clinical_vitals",
            "Vital-sign data: systolic/diastolic, summarized by cohort.",
        ),
        ("clinical_tab", "Cohort data:\ttext/numeric, summarized."),
        (
            "png_header_prose",
            "iVBORw0KGgo is a PNG header prefix in clinical QA notes.",
        ),
        ("hyphen_divider", "-" * 300),
    ):
        yield case(name, 200, message(prose))

    yield case("separate_messages", 400, message(png[:5]), message(png[5:]))


def _rvegress6_cases():
    def case(label, *items, status=400, **body):
        return pytest.param(json.dumps(dict(input=items, **body)), status, id=label)

    def msg(*parts, role="user"):
        return {
            "role": role,
            "content": [dict(type="input_text", text=p) for p in parts],
        }

    def call(value, field="output"):
        kind = "function_call_output" if field == "output" else "function_call"
        return {"type": kind, "call_id": "c1", field: value}

    def chunks(text, width):
        return [text[i : i + width] for i in range(0, len(text), width)]

    png = "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAADElEQVR4nGNgGB4AAADIAAGtQHYiAAAAAElFTkSuQmCC"
    uri = ("data:image/png;", "base64,iVBOR", png[5:])
    yield case("same_role_uri", *({"role": "user", "content": p} for p in uri))
    yield case(
        "cross_role_png", msg(png[:5]), msg(png[5:50], role="assistant"), msg(png[50:])
    )
    parts = msg(*uri)
    parts["content"][1]["type"] = "output_text"
    yield case("interleaved_parts", parts)
    yield case("instructions_png", msg(png[5:]), instructions=f"prefix {png[:5]}")
    yield case("output_png", call(png[:5]), msg(png[5:]))
    bmp = b"BM" + (2102).to_bytes(4, "little") + bytes(48) + b"\xab\xcd" * 1024
    bmp_parts = chunks(b64encode(bmp).decode(), 200)
    yield case("bmp_messages", *(msg(p) for p in bmp_parts))
    yield case("bmp_parts", msg(*(p + " " for p in bmp_parts)))
    gzip = compress(bytes((i * 73 + 19) % 256 for i in range(1024)), mtime=0)
    for label, raw in (
        ("bmp", bmp),
        ("gzip", gzip),
        ("zip", b"PK\x03\x04\x14\0\0\0\x08\0" + b"Vx" * 1024),
        ("tiff", b"II*\0\x08\0\0\0" + b"\x124" * 1024),
        ("urlsafe_bmp", bmp),
    ):
        alphabet = b"-_" if label.startswith("urlsafe") else None
        wrapped = " ".join(chunks(b64encode(raw, alphabet).decode(), 64))
        yield case(f"wrapped_{label}", msg(wrapped))
        if label == "bmp":
            yield case(
                "arguments_bmp", call(json.dumps({"note": wrapped}), "arguments")
            )
    short_gzip = compress(b"synthetic_patient_row,val=123\n", mtime=0)
    yield case("short_gzip", msg(b64encode(short_gzip).decode()))
    for separator in ("\u200b", "\ufeff", "\u00a0"):
        wrapped = separator.join(chunks(png, 20 if separator.isspace() else 5))
        yield case(f"separator_{ord(separator):x}", msg(wrapped))
    svg = "image/svg+xml,<svg><text>secret</text></svg>"
    for label, value in (
        ("lf", "data:\n" + svg),
        ("encoded_lf", "data:%0A" + svg),
        ("tab", "data:\timage/svg+xml;utf8,<svg><text>secret</text></svg>"),
        ("cr", "data:\rtext/html,<script>alert(1)</script>"),
        ("comma", "data:\n,secret_payload"),
        ("ff", "data:\f" + svg),
        ("format", "da\u200bta:image/png;base64,eA=="),
        ("homoglyph", "d\u0430ta:image/png;base64,eA=="),
        ("x_mime", "data:x-custom/png,raw_bytes"),
        ("haptics", "data:haptics/ivs,raw_bytes"),
        ("double_percent", "data%253Aimage%252Fpng%253Bbase64%252CeA%253D%253D"),
    ):
        yield case(label, msg(value))
    yield case("arguments_svg", call(json.dumps({"url": "data:\n" + svg}), "arguments"))
    for kind, fields in (
        ("image_file", {"file_id": "file-abc123"}),
        (" image ", {"data": "eA=="}),
        ("file_data", {"content": "eA=="}),
    ):
        yield case(f"type_{kind.strip()}", msg(json.dumps({"type": kind, **fields})))
    yield case("json_output_chunks", call(json.dumps({"chunks": [[p] for p in uri]})))
    args = json.dumps(dict(zip(("p1", "p2", "p3"), uri, strict=True)))
    yield case("json_argument_chunks", call(args, "arguments"))

    concepts = """sofa_resp sofa_coag sofa_liver sofa_cardio sofa_cns sofa_renal heart_rate resp_rate spo2_min sbp_mean dbp_mean map_mean temp_max lactate_max creatinine_max bilirubin_max platelet_min wbc_max hemoglobin_min sodium_mean potassium_max bicarbonate_min glucose_max bun_max urine_24h fio2_max pao2_min pf_ratio vasopressor_ind ventilation_ind"""
    tsv = "\n".join(
        ["concept\tmean_val\tsd_val\tn_stays"]
        + [f"concept_{i:02d}\t{50 + i}\t{10 + i}\t{100 + 10 * i}" for i in range(25)]
    )
    for label, item in (
        ("concepts", msg("\n".join(concepts.split()))),
        ("tsv", msg(tsv)),
        ("tsv_output", call(tsv)),
        ("tsv_json_output", call(json.dumps({"summary": tsv}))),
        ("divider", msg("_" * 300)),
        ("pdf_qa", msg("The prefix JVBERi0 marks PDF headers in validation docs.")),
        ("jpeg_qa", msg("We check /9j/ as the JPEG magic prefix in QA notes.")),
    ):
        yield case(label, item, status=200)


def _s3045_cases():
    def case(name, status=400, **body):
        return pytest.param(json.dumps(body), status, id=f"s3045_{name}")

    png = "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAADElEQVR4nGNgGB4AAADIAAGtQHYiAAAAAElFTkSuQmCC"
    gif = "R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"
    jpeg = b"\xff\xd8\xff\xe0\x00\x10JFIF\0\x01\x01\0\x00\x01\x00\x01\0\0sample\xff\xd9"
    xml = b'<?xml version="1.0"?><r field="synthetic"/>'
    gzip = compress(b"synthetic,fixture\n", mtime=0)
    for name, raw in (
        ("gif", b64decode(gif)),
        ("jpeg", jpeg),
        ("xml", xml),
        ("png", b64decode(png[:64])),
        ("gzip", gzip),
    ):
        for offset in range(3):
            encoded = b64encode(b"XY"[:offset] + raw).decode()
            yield case(f"short_{name}_offset{offset}", input=f"Fixture: {encoded}.")

    def tool(**fields):
        return [dict(type="function", name="pe_validators_visual_qa", **fields)]

    chunks = [png[:48], png[48:]]
    yield case(
        "tool_enum", tools=tool(parameters={"properties": {"x": {"enum": chunks}}})
    )
    properties = {f"p{i}": {"description": part} for i, part in enumerate(chunks)}
    yield case("tool_param_desc", tools=tool(parameters={"properties": properties}))
    yield case("include", include=[png[i : i + 12] for i in range(0, len(png), 12)])
    yield case(
        "instructions_tool_desc",
        instructions=chunks[0],
        tools=tool(description=chunks[1]),
    )
    yield case(
        "instructions_tool_include",
        instructions=png[:20],
        tools=tool(description=png[20:55]),
        include=[png[55:]],
    )

    csv = b"synthetic_key,measurement\nexample,123\n" * 10
    csv_b64 = b64encode(csv).decode()
    for name, text in (
        ("semi_space", "data:; base64," + csv_b64),
        ("spaces", "data: ; base64," + csv_b64),
        (
            "before_semi",
            "data: ;base64,"
            + " ".join(csv_b64[i : i + 64] for i in range(0, len(csv_b64), 64)),
        ),
        ("spaced_mime_xml", "data: image/svg+xml,<svg><text>fixture</text></svg>"),
        ("spaced_mime_param", "data: image/png; base64," + csv_b64),
        ("spaced_mime_b64", "data: image/png,QQ=="),
        ("spaced_mime_unpadded", "data: image/png,QUJD"),
        ("text_numeric", "data:text/numeric, <svg><text>fixture</text></svg>"),
        (
            "model_covariates",
            "data:model/covariates, synthetic_key=example,measurement=123",
        ),
        ("valueless", "data:;utf8,synthetic_key=example,measurement=123"),
        (
            "double_mime",
            "data%253Aimage%252Fsvg%252Bxml%252C%253Csvg%253Efixture%253C%252Fsvg%253E",
        ),
        ("double_bare", "data%253A%252Csynthetic_key=example,measurement=123"),
        ("triple", "data%25253Aimage%25252Fpng%25253Bbase64%25252CeA%25253D%25253D"),
        ("unicode_escape", r"payload: \u0064ata:image/png;base64,eA=="),
        ("fullwidth", "ｄａｔａ:image/png;base64,eA=="),
        ("cyrillic_second_a", "datа:image/png;base64,eA=="),
        ("image_url", "See https://example.invalid/cohort_plot.png for raw chart"),
    ):
        yield case(name, input=text)

    for name, output in (
        ("truncated", '{"chunks":' + json.dumps(chunks)[:-1]),
        ("prefixed", "blob=" + json.dumps(chunks)),
        (
            "quoted_only",
            "blob=" + json.dumps([png[i : i + 12] for i in range(0, len(png), 12)]),
        ),
    ):
        yield case(name, input=[dict(type="function_call_output", output=output)])
    yield case("dot_chunks", input=".".join(chunks))
    bmp = b64encode(b"BM" + b"example" * 10).decode()
    yield case(
        "dot_only", input=".".join(bmp[i : i + 24] for i in range(0, len(bmp), 24))
    )
    parquet = b64encode(b"PAR1" + b"example" * 30 + b"PAR1").decode()
    yield case(
        "parquet_wrapped",
        input="\n".join(parquet[i : i + 64] for i in range(0, len(parquet), 64)),
    )
    for name, magic in (("parquet", b"PAR1"), ("sqlite", b"SQLite format 3\0")):
        yield case(name, input=b64encode(magic + b"example" * 12).decode())
    for delimiter in (" ", "\n"):
        label = "space" if delimiter == " " else "newline"
        yield case(
            f"csv_wrap_{label}",
            input=delimiter.join(
                csv_b64[i : i + 64] for i in range(0, len(csv_b64), 64)
            ),
        )
    yield case("png_hex", input=b64decode(png).hex())
    yield case("csv_hex", input=csv.hex())
    # LB-20b supersedes the 128 cap
    yield case("hex_273", input="a" * 273)
    yield case("hex_129", status=200, input="a" * 129)
    yield case("hex_272", status=200, input="a" * 272)
    png_hex = b64decode(png).hex().upper()
    yield case("hex_offset3", input="f0" * 3 + png_hex)
    yield case("hex_offset4", status=200, input="f0" * 4 + png_hex)
    parquet_hex = b"PAR1".hex()
    yield case("hex_signature_32", input=parquet_hex + "a" * 24)
    yield case("hex_signature_31", status=200, input=parquet_hex + "a" * 23)
    for name, text in (
        ("sha256", "artifact sha256=" + "a" * 64),
        ("sha512", "artifact sha512=" + "0123456789abcdef" * 8),
        ("domain_prose", "Input data: model/covariates, n=40."),
        ("short_magic_prose", "Discuss R0lGODlh and iVBORw0KGgo in QA."),
    ):
        yield case(name, 200, input=text)


def _s3046_cases():
    def case(name, text, status=400):
        return pytest.param(json.dumps({"input": text}), status, id=f"s3046_{name}")

    csv = "stay_id=1001,hr=99,lactate=4.2"
    for name, control in (
        ("nl", "\n"),
        ("tab", "\t"),
        ("cr", "\r"),
        ("ff", "\f"),
        ("vt", "\v"),
    ):
        yield case(f"control_{name}", f"data:{control}text/csv,{csv}")
    yield case("control_spaced_payload", "data:\ntext/csv, summarized.")

    unpadded = "c3RheV9pZCxocgoxMDAxLDk5Cg"
    yield case("base64_trailing", f"See data: text/csv;base64,{unpadded} here")
    yield case("base64_spaces", f"See data: text/csv ; BASE64 , {unpadded} here")
    yield case("base64_at_end", f"See data: text/csv ; base64 , {unpadded}")
    yield case(
        "base64_after_parameter", f"data: text/csv;charset=utf-8; base64,{unpadded}"
    )
    yield case("prose_after_control", "Summary data:\nmodel/covariates, n=40.", 200)

    for name, scheme in (
        ("d", r"\u0044ata:"),
        ("first_a", r"d\u0061ta:"),
        ("t", r"da\u0074a:"),
        ("second_a", r"dat\u0041:"),
        ("colon", r"data\u003A"),
        ("all", r"\u0064\u0061\u0074\u0061\u003a"),
    ):
        yield case(
            f"escape_{name}",
            f"{scheme}image/svg+xml,<svg><text>stay_id=1001,hr=99</text></svg>",
        )

    zip_bytes = BytesIO()
    with ZipFile(zip_bytes, "w") as archive:
        archive.writestr("a", b"hr=99")
    for name, raw in (
        ("zip", zip_bytes.getvalue()[:44]),
        ("pq", b"PAR1" + b"stay_id=1001,hr=99,lac=4.2________" + b"PAR1"),
        ("db", b"SQLite format 3\0stay_id=1001,hr=99______________"),
        ("bmp", b"BM\x2e\0\0\0\0\0\0\0stay_id=1001,hr=99____________"),
    ):
        for offset in range(3):
            encoded = b64encode(b"XY"[:offset] + raw[: 48 - offset]).decode()
            assert len(encoded) < 67
            yield case(f"short_{name}_offset{offset}", f"{name}={encoded}")


def test_relay_detector_timing(monkeypatch):
    monkeypatch.setenv("EASYICU_PI_TOKEN_BUDGET", "5000000")
    long = "Risk estimates and intervals are summarized by arm. " * 80_650
    review = (
        'Reviewing cohort data: "summary without base64 marker" and stratified rates; '
    )
    for prose, limit in ((long, 1.0), (review * 2500, 0.2)):
        _assert_relay_http_media(monkeypatch, json.dumps({"input": prose}), 200, limit)


@pytest.mark.parametrize(
    "extra,status",
    [
        ('{"input":[{"content":[{"type":"input_image","image_url":"https:a"}]}]}', 400),
        ('{"input":[{"content":[{"type":"input_file","file_id":"synthetic"}]}]}', 400),
        ('{"metadata":{"note":"See DATA:,synthetic"}}', 400),
        ('{"messages":[{"content":[{"type":"image","source":"synthetic"}]}]}', 400),
        ('{"input":"Review the synthetic data: aggregate totals, by group."}', 200),
        (r'{"input":[{"type":"function_call_output","output":"{\"n\":20}"}]}', 200),
        *_review_media_cases(),
        *_review_blob_cases(),
        *_relay_boundary_cases(),
        *_rvegress5_cases(),
        *_rvegress6_cases(),
        *_s3045_cases(),
        *_s3046_cases(),
    ],
)
def test_relay_http_media(monkeypatch, extra, status):
    _assert_relay_http_media(monkeypatch, extra, status)


@pytest.mark.parametrize(
    "output, error",
    [
        ('{"estimates":[NaN,Infinity,-Infinity],"summary":"Synthetic aggregates"}', None),
        ('{"summary":"First","summary":"Second"}', "bridge_request_failed"),
        (r'{"summary":"Synthetic aggregates","estimate":NaN,"nested":[{"\u0074ype":"im\u0061ge"}]}',
         "binary_input_refused"),
    ],
    ids=["nonfinite_text", "duplicate_keys", "late_media"],
)
def test_relay_scans_embedded_tool_output(monkeypatch, output, error):
    extra = json.dumps({"input": [{"type": "function_call_output", "output": output}]})
    _assert_relay_http_media(monkeypatch, extra, 400 if error else 200, error=error)


def _assert_relay_http_media(monkeypatch, extra, status, limit=None, *, error=None):
    monkeypatch.syspath_prepend(str(ROOT / "tools/pi_engine"))
    from gateway_pi import _PiGatewayHandler as Handler, urlsplit
    from provider_budget import ProviderBudget

    captured, body = [], dict(model=MODEL, stream=True, **json.loads(extra))
    body.setdefault("max_output_tokens", 16_384)
    with _serve(_provider([], lambda *_: (), captured)) as provider:
        with _serve(ThreadingHTTPServer(("127.0.0.1", 0), Handler)) as gateway:
            gateway.model, gateway.stub, gateway.allowed_tools = MODEL, False, set()
            if body.get("tools"):
                gateway.allowed_tools = {"pe_validators_visual_qa"}
            gateway.budget = ProviderBudget()
            gateway.config, gateway.lock = EngineConfig(subagents=False), nullcontext()
            gateway.relay = urlsplit(f"http://127.0.0.1:{provider.server_port}/v1")
            gateway.model_requests, gateway.api_key, gateway.proxy_env, gateway.scope_checked = 0, None, {}, True  # X162 gate: own tests
            url = f"http://127.0.0.1:{gateway.server_port}/v1/responses"
            start = perf_counter()
            reply = requests.post(url, json=body, timeout=5)
            if limit is not None:
                elapsed = perf_counter() - start
                print(f"relay seconds={elapsed:.6f} limit={limit}")
                assert elapsed <= limit
            assert reply.status_code == status
            if error is not None:
                assert reply.json() == {"error": error}
            elif status == 400 and extra in _TYPED_RELAY_CASES:
                assert reply.json() == {"error": "binary_input_refused"}
    assert list(map(json.loads, captured)) == ([body] if status == 200 else [])
