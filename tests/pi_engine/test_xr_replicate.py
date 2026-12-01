"""Offline regression coverage for guarded cross-database replication."""
from dataclasses import replace
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from easyicu.pi_engine import receipts, registry, tools_data, tools_methods, tools_replication
from easyicu.pi_engine.builder_definitions import definition_record
from easyicu.pi_engine.contracts import EngineConfig, ToolContext, ToolResult
from easyicu.pi_engine.run_trust import attach_run_trust
from easyicu.pi_engine.workspace import EngineWorkspace
from easyicu.webserver import demo_source_storage as storage
from easyicu.webserver.pi_copilot.service import PiCopilotService
from easyicu.webserver.routes import pi_copilot

RUN = "pe_replicate_across_dbs"
CHECK = "pe_validators_replication"
TABLE = "pe_data_build_table"
METHOD = "pe_methods_logistic"
SANDBOX = "pe_sandbox_run_python"


@pytest.fixture
def run(tmp_path, monkeypatch):
    ctx = ToolContext("session", "run", tmp_path, {"database": "source_a", "path": "fixture"},
                      EngineConfig(engine="pi"), tmp_path / "guard.jsonl")
    databases = ("source_a", "source_b", "source_c", "source_d", "source_e", "source_g", "source_h", "source_f")
    roster = [SimpleNamespace(name=db) for db in databases]
    specs = [SimpleNamespace(database=db) for db in databases[:-1]]
    monkeypatch.setattr(storage, "SOURCES", specs)
    monkeypatch.setattr(storage, "source_paths", lambda spec: SimpleNamespace(raw=Path(spec.database)))
    monkeypatch.setattr(storage, "verified_public_demo_raw",
                        lambda raw: next((spec for spec in specs if spec.database == str(raw)), None))
    monkeypatch.setattr(tools_data, "get_packaged_registry", lambda: roster)
    monkeypatch.setattr(tools_data, "availability_source_snapshot", lambda _: nullcontext())

    def profile(source_ctx):
        db = source_ctx.source["database"]

        def concept(key):
            absent = db == "source_d" and key == "signal"
            return SimpleNamespace(defined=True, mapped=not absent, derivation_status=None,
                                   derivation_reason_code=None)

        return SimpleNamespace(database=db, schema_database=db, concept=concept, concepts=())

    monkeypatch.setattr(tools_data, "_profile", profile)
    monkeypatch.setattr(tools_data, "structural_outcome_unavailability", lambda *args: None)
    calls = []

    def build(params, target):
        db = target.source["database"]
        calls.append((TABLE, db, params.model_dump(mode="json", exclude_unset=True)))
        defs = [tools_data.definition_record(c.key, {"adult": True}) for c in params.concepts]
        return ToolResult(status="ok", summary="Synthetic table built.", files=[f"tables/{params.name}.parquet"], data={
            "path": f"tables/{params.name}.parquet",
            "n_rows": 7 if db == "source_e" else 43,
            "columns": {"adjuster": {"non_missing": 0 if db == "source_c" else 43}},
            "cohort_flow": {}, "definitions": defs,
        })

    def method(params, target):
        db = target.source["database"]
        calls.append((METHOD, db, params.model_dump(mode="json", exclude_unset=True)))
        if db == "source_h":
            def unsupported(*_):
                raise tools_methods._small_cell()

            return tools_methods._execute(params, target, run=unsupported)
        log_effect = {"source_a": .2, "source_b": .6, "source_c": -.4, "source_g": .3}.get(db, .2)
        width = .1 * 1.959963984540054
        estimate = tools_methods.Estimate(
            id="logistic_1", label="signal", measure="OR", method="logistic", n=40,
            estimate=math.exp(log_effect), ci_low=math.exp(log_effect - width),
            ci_high=math.exp(log_effect + width),
        )
        table = tools_methods.ResultTable(id="analysis_groups", title="Group counts",
                                          columns=["group", "n"], rows=[["Overall", 43]])
        return tools_methods._result("Synthetic method fit.", [estimate], [table])

    monkeypatch.setattr(tools_data, "TOOLS", tuple(
        replace(spec, run=build) if spec.name == TABLE else spec for spec in tools_data.TOOLS
    ))
    monkeypatch.setattr(tools_methods, "TOOLS", tuple(
        replace(spec, run=method) if spec.name == METHOD else spec for spec in tools_methods.TOOLS
    ))
    return ctx, calls


def record(ctx, name, args, output):
    writer = getattr(receipts, "record_analysis", None)
    if writer:
        writer(ctx, name, args, output)


def seed(ctx):
    table = {"name": "cohort", "population": {"adult": True}, "outcomes": [],
             "concepts": [{"key": "signal", "window": {"start_hours": 1, "end_hours": 5},
                           "aggregation": "median"}, {"key": "response"}, {"key": "adjuster"}]}
    model = {"table_path": "tables/cohort.parquet",
             "model": {"outcome": "response", "covariates": ["signal", "adjuster"]}}
    record(ctx, TABLE, table, registry.dispatch(TABLE, table, ctx))
    answer = registry.dispatch(METHOD, model, ctx)
    record(ctx, METHOD, model, answer)
    return answer


def replicate(ctx, **args):
    answer = registry.dispatch(RUN, args, ctx)
    assert answer["status"] == "ok", answer.get("error_code")
    return answer


def test_replays_bound_typed_calls_and_discloses_gaps(run):
    ctx, calls = run
    seed(ctx)
    result = replicate(ctx)["data"]
    rows = result["databases"]
    assert {db: row["status"] for db, row in rows.items()} == {
        "source_b": "replicated_estimate", "source_c": "replicated_estimate",
        "source_d": "concept_unavailable", "source_e": "not_estimable",
        "source_f": "source_unavailable",
        "source_g": "replicated_estimate",
        "source_h": "not_estimable",
    }
    assert rows["source_d"]["concept_gaps"]["signal"] == "absent"
    assert rows["source_c"]["concept_gaps"]["adjuster"] == "missing_is_unknown"
    assert rows["source_e"]["reason"] == "small_cell"
    assert rows["source_f"]["reason"] == "no_verified_source"
    assert rows["source_h"]["reason"] == "small_cell"
    assert [db for tool, db, _ in calls if tool == METHOD] == [
        "source_a", "source_b", "source_c", "source_g", "source_h",
    ]
    initial = {tool: args for tool, db, args in calls if db == "source_a"}
    assert all(args == initial[tool] for tool, _, args in calls)


def test_suppression_and_guarded_artifact(run):
    ctx, _ = run
    seed(ctx)
    answer = replicate(ctx)
    artifact = json.loads((ctx.workspace / answer["files"][0]).read_bytes())
    assert answer["guard"] == "passed"
    assert artifact == answer["data"]
    assert artifact["databases"]["source_e"]["n"] is None
    assert artifact["databases"]["source_e"]["estimate"] is None
    assert artifact["databases"]["source_b"]["n"] == 40
    relevant = [json.loads(row) for row in ctx.guard_log.read_text().splitlines()]
    assert [row["tool"] for row in relevant].count(METHOD) == 5
    assert all(row["status"] != "blocked" for row in relevant)


def test_database_flows_and_live_progress_are_bound_and_guarded(run, monkeypatch):
    ctx, _ = run
    service = PiCopilotService(store_path=ctx.workspace / "copilot.json")
    service.workspace_root = ctx.workspace / "workspace"
    service.project_store.bind("project", "study")
    service.project_store.bind("other", "other-study")
    monkeypatch.setattr(pi_copilot, "get_pi_copilot_service", lambda: service)
    workspace = EngineWorkspace(service.workspace_root, "project", "study")
    ctx = workspace.create_run(ctx.session_id, ctx.run_id, ctx.source, ctx.config)
    writer = receipts.RunReceipt(ctx, {"provider": "stub", "id": "stub-model"}, {RUN})
    specs = tools_data.TOOLS
    build = next(tool.run for tool in specs if tool.name == TABLE)
    flows = {
        db: {
            "source_icu_stays": {"n": n},
            "age": {"n": n - 4, "excluded": 4},
            "eligible": {"n": n - 34, "excluded": 30},
            "analysis": {"n": n - 44, "excluded": 10},
        }
        for db, n in (("source_a", 80), ("source_b", 90))
    }

    def build_flow(params, target):
        result = build(params, target)
        result.data.update(
            definitions=[definition_record("population", {}), *result.data["definitions"]],
            cohort_flow=flows[target.source["database"]],
        )
        return result

    monkeypatch.setattr(tools_data, "TOOLS", tuple(
        replace(spec, run=build_flow) if spec.name == TABLE else spec for spec in specs
    ))
    seed(ctx)
    flows["source_a"] = {"source_icu_stays": {"n": 120}}
    table_args = receipts.read_analysis(ctx)["tables"]["tables/cohort.parquet"]
    assert receipts.dispatch_recorded(TABLE, table_args, ctx)["status"] == "ok"
    replay = tools_replication._replicate
    seen = []

    def observe(database, *args):
        seen.append(receipts.read_receipt(ctx.workspace)["database_progress"])
        return replay(database, *args)

    monkeypatch.setattr(tools_replication, "_replicate", observe)
    answer = replicate(ctx, databases=["source_b"])
    writer.record_tool(RUN, answer)
    receipt = receipts.read_receipt(ctx.workspace)
    assert seen == [{"source_a": "done", "source_b": "running"}]
    assert receipt["database_progress"] == {"source_a": "done", "source_b": "done"}
    assert receipt["deliverables"][0]["path"] == answer["files"][0]
    artifact = json.loads((ctx.workspace / answer["files"][0]).read_bytes())
    assert answer["guard"] == "passed"
    assert artifact == answer["data"]
    left = artifact["primary_cohort_flow"]
    right = artifact["databases"]["source_b"]["cohort_flow"]
    assert [flow[0]["n"] for flow in (left, right)] == [80, 90]
    for flow in (left, right):
        assert flow[1]["step"] == "age"
        assert flow[1]["excluded"] is None
        assert flow[3]["excluded"] is None

    seen.clear()
    invalid = registry.dispatch(RUN, {"databases": ["unknown"]}, ctx)
    assert invalid["error_code"] == "unknown_database"
    assert receipts.read_receipt(ctx.workspace)["database_progress"] == receipt["database_progress"]
    replicate(ctx, databases=["SOURCE_B ", "source_f", "source_b"])
    assert seen == [
        {"source_a": "done", "source_b": "running", "source_f": "queued"},
        {"source_a": "done", "source_b": "done", "source_f": "running"},
    ]
    assert receipts.read_receipt(ctx.workspace)["database_progress"]["source_f"] == "failed"

    def abort(*_):
        raise OSError("Synthetic execution error.")

    monkeypatch.setattr(tools_replication, "_replicate", abort)
    failed = registry.dispatch(RUN, {"databases": ["source_b", "source_c"]}, ctx)
    assert failed["error_code"] == "pe_tool_failed" and not failed["files"]
    assert receipts.read_receipt(ctx.workspace)["database_progress"] == {
        "source_a": "done", "source_b": "failed", "source_c": "failed",
    }

    writer.finish("done")
    prefix = "/api/copilot/pi/engine-runs"
    receipt_url = f"{prefix}/run/receipt"
    scoped = f"{receipt_url}?project_id=project"
    relative = answer["files"][0]
    path = ctx.workspace / relative
    with TestClient(FastAPI(routes=pi_copilot.router.routes), raise_server_exceptions=False) as client:
        responses = {url: client.get(url).json() for url in (
            "/api/copilot/pi/engine-config?project_id=project", f"{prefix}?project_id=project", scoped,
        )}
        projection = responses[scoped]["replication"]
        assert projection == {"reports": [{
            db: [{k: cell[k] for k in ("step", "n", "excluded")} for cell in flow]
            for db, flow in (("source_a", left), ("source_b", right))
        }], "incomplete": False}
        assert client.get(f"{prefix}/run/files/{relative}").status_code == 404
        assert client.get(f"{receipt_url}?project_id=other").status_code == 404
        empty = {"reports": [], "incomplete": True}
        if node := shutil.which("node"):
            subprocess.run(
                [node, "-e", r"""
const assert = require('node:assert/strict');
const responses = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
global.window = { fetch: async url => {
  assert.ok(Object.hasOwn(responses, url), url);
  return { ok: true, json: async () => responses[url] };
} };
for (const name of ['screens-guided-pi-modules', 'html-escape', 'screens-guided-pi-engine'])
  require('./src/easyicu/webserver/static/js/' + name + '.js');
const engine = window.EasyICU.guidedPi.require('piEngine');
(async () => {
  engine.render({ projectId: 'project' });
  await engine.load('project');
  engine.state.open.add('deliverables:run');
  await engine.loadDeliverables('run');
  const html = engine.render({ projectId: 'project' });
  assert.match(html, /Research run · Complete/);
  assert.match(html, /<td>source_b<\/td><td>Did not complete<\/td>/);
  assert.match(html, /<caption>source_a<\/caption>.*<caption>source_b<\/caption>/s);
  assert.doesNotMatch(html, /could not be read/);
})().catch(error => { console.error(error); process.exitCode = 1; });
"""],
                cwd=Path(__file__).resolve().parents[2], input=json.dumps(responses), text=True, check=True,
            )
        receipt_path = ctx.workspace / receipts.RECEIPT_FILE
        original = json.loads(receipt_path.read_bytes())
        valid_items = original.pop("deliverables")
        invalid = [None, 1, "", [], {}, {"sha256": "a" * 64}, {"path": relative}]
        invalid += [valid_items[0] | {"path": value} for value in (7, " ")]
        invalid += [valid_items[0] | {"sha256": value} for value in (None, "", "bad")]
        cases = [({"deliverables": items}, []) for items in ([None], None, {}, [])]
        cases.append(({}, []))
        cases += [
            ({"deliverables": [bad, *valid_items]}, projection["reports"]) for bad in invalid
        ]
        cases.append(({"deliverables": [*valid_items, None]}, projection["reports"]))
        for metadata, reports in cases:
            receipt_path.write_text(json.dumps(original | metadata))
            response = client.get(scoped)
            assert response.status_code == 200
            public = response.json()
            assert public["status"] == responses[scoped]["status"] == "done"
            assert public["database_progress"] == responses[scoped]["database_progress"]
            incomplete = metadata.get("deliverables") != []
            assert public["replication"] == {"reports": reports, "incomplete": incomplete}
        receipt_path.write_text(json.dumps(original | {"deliverables": valid_items}))
        before = {url: client.get(url) for url in (receipt_url, scoped)}
        stored = receipts.read_receipt(ctx.workspace)
        for url, response in before.items():
            base_receipt = stored | ({"replication": projection} if url == scoped else {})
            expected = attach_run_trust(ctx.workspace, base_receipt)
            config = expected.pop("engine_config")
            del expected["model"]
            expected.update(engine=config["engine"], min_cell=config["min_cell"],
                            unavailable_deliverables=0,
                            replication=projection if url == scoped else empty,
                            deliverables=[dict(path=item["path"], bytes=item["bytes"],
                                               review_state="unreviewed", available=False) for item in valid_items])
            assert response.json() == expected
            changes = sorted(key for key in expected.keys() | base_receipt.keys()
                             if key != "trust" and expected.get(key) != base_receipt.get(key))
            print(f"Healthy {'scoped' if url == scoped else 'unscoped'} delta: {changes}")
        config = original["engine_config"]
        malformed = tuple({"engine_config": value} for value in (
            config | {"min_cell": "invalid"},
            {key: value for key, value in config.items() if key != "min_cell"},
            {key: value for key, value in config.items() if key != "round_to"},
            None,
            {},
        ))
        invalid_digest = valid_items[0] | {"sha256": "\ud800"}
        corrupt = (
            {"deliverables": [invalid_digest, *valid_items]},
            {"notes": {"": "验证", "\ud800": True, "nested": ["\udfff", r"\ud800"]}},
            {"engine_config": config | {"\udfff": True}},
            {"engine_config": config | {"min_cell": "\ud800"}},
            *malformed,
            {"replication": {"\ud800": None}},
        )
        for metadata in corrupt:
            receipt_path.write_text(json.dumps(original | {"deliverables": valid_items} | metadata))
            after = {url: client.get(url) for url in before}
            assert [response.status_code for response in after.values()] == [200, 200]
            for url, response in after.items():
                expected = before[url].json()
                if "engine_config" in metadata:
                    del expected["engine"], expected["min_cell"]
                    expected["replication"] = empty
                if "deliverables" in metadata:
                    if url == scoped:
                        expected["replication"] = projection | {"incomplete": True}
                assert response.json() == expected
        receipt_path.write_text(json.dumps(original | {"deliverables": valid_items}))
        for url, response in before.items():
            assert client.get(url).content == response.content
        for index, excluded in ((1, 4), (2, 30), (3, 10)):
            artifact["primary_cohort_flow"][index]["excluded"] = excluded
        path.write_text(json.dumps(artifact))
        assert client.get(scoped).json()["replication"] == {"reports": [], "incomplete": True}
        writer.record_tool(RUN, answer)
        flow = client.get(scoped).json()["replication"]["reports"][0]["source_a"]
        assert [flow[i]["excluded"] for i in (1, 3)] == ["<10", "suppressed"]
        bad_flows = ({"primary_cohort_flow": [{"step": "Eligible", "n": n}]} for n in (40.0, True, "2026-01-01"))
        for change in ({"databases": "xy"}, {"databases": None}, *bad_flows):
            path.write_text(json.dumps(artifact | change))
            writer.record_tool(RUN, answer)
            assert client.get(scoped).json()["replication"] == {"reports": [], "incomplete": True}

        synthetic_flow = [{"step": "source_icu_stays", "n": 43}]
        path.write_text(json.dumps(artifact | {"primary_cohort_flow": synthetic_flow}))
        writer.record_tool(RUN, answer)
        stored = json.loads(receipt_path.read_bytes())
        healthy = client.get(scoped).json()["replication"]
        assert healthy["reports"][0]["source_a"][0]["n"] == 40
        tool = {"tool": TABLE, "guard_status": "passed"}
        for settings in ({"round_to": 1}, {"min_cell": 9}, {"engine": "legacy", "round_to": 1}, {"allow_external_figure_upload": "yes"}):
            corrupt = stored | {"engine_config": config | settings, "tools_called": [tool | {"n_rows": 43}]}
            receipt_path.write_text(json.dumps(corrupt))
            for url in (scoped, receipt_url):
                response = client.get(url)
                assert response.status_code == 200
                assert response.json()["replication"] == empty
                assert response.json()["tools_called"] == [tool]

        forged = {"reports": [{"source_a": synthetic_flow}], "incomplete": False}
        receipt_path.write_text(json.dumps(stored | {"replication": forged}))
        assert client.get(receipt_url).json()["replication"] == empty
        assert client.get(scoped).json()["replication"] == healthy
        deep = '{"nested":[' * 300 + 'null' + ']}' * 300
        receipt_path.write_text(json.dumps(stored)[:-1] + ',"replication":' + deep + '}')
        for url in (scoped, receipt_url):
            response = client.get(url)
            assert response.status_code == 200
            assert response.json()["replication"] == (healthy if url == scoped else empty)
        for truncated in ('{"status":', 'null', '[]', ''):
            receipt_path.write_text(truncated)
            assert all(client.get(url).status_code == 404 for url in (scoped, receipt_url))


def test_progress_ignores_invalid_or_untrusted_sidecar(run):
    ctx, _ = run
    receipts.RunReceipt(ctx, {}, {RUN})
    path = ctx.workspace / "receipts/replication_progress.json"
    full = '{"source_b":"done"}'.ljust(4096)
    path.write_text(full)
    assert receipts.read_receipt(ctx.workspace)["database_progress"] == {"source_b": "done"}
    for body in (
        "", "null", '{"source_b":', '{"source_b":"done","source_b":"failed"}',
        '{"source_b":"unexpected"}', '{"unregistered":"done"}', full + "x",
    ):
        path.write_text(body)
        assert "database_progress" not in receipts.read_receipt(ctx.workspace)
    path.unlink()
    other = ctx.workspace / "outside.json"
    other.write_text('{"source_b":"done"}')
    for link in (lambda: path.symlink_to(other), lambda: os.link(other, path), lambda: os.mkfifo(path)):
        link()
        assert "database_progress" not in receipts.read_receipt(ctx.workspace)
        path.unlink()


def test_headless_demo_binding_projects_versioned_source(monkeypatch, tmp_path):
    spec = next(spec for spec in storage.SOURCES if spec.database == "miiv")
    monkeypatch.setattr(storage, "source_paths", lambda _: SimpleNamespace(raw=tmp_path / "demo"))
    monkeypatch.setattr(storage, "verified_public_demo_raw", lambda _: spec)
    source = tools_replication.bind_demo_source("miiv")
    assert source is not None and source["release"] == spec.version
    ctx = ToolContext("session", "run", tmp_path, source, EngineConfig(engine="pi"), tmp_path / "guard.jsonl")
    answer = receipts.dispatch_recorded("pe_data_sources", {}, ctx)
    assert answer["status"] == "ok" and answer["guard"] == "passed"
    bound = answer["data"]["bound_source"]
    assert bound["database"] == "miiv_demo" and bound["binding"] == "public_demo"
    assert spec.version in bound["label"] and bound["source_id"] == spec.id
    assert {"release", "path"}.isdisjoint(bound)


def test_guard_withholds_unsafe_artifact_before_writing(run, monkeypatch):
    ctx, _ = run
    seed(ctx)
    monkeypatch.setattr(tools_replication, "_coverage", lambda *_: {"patient_id": "absent"})
    result = registry.dispatch(RUN, {"databases": ["source_b"]}, ctx)
    assert result.get("error_code") == "replication_artifact_unsafe"
    assert not list((ctx.workspace / "results/replication").glob("*.json"))


def test_pool_and_heterogeneity_on_log_scale(run):
    ctx, _ = run
    seed(ctx)
    pooled = replicate(ctx, databases=["source_b"])["data"]["pooled"]
    assert pooled["databases_pooled"] == 2
    assert pooled["estimate"] == pytest.approx(math.exp(.4))
    assert pooled["i_squared"] == pytest.approx(87.5)
    assert pooled["tau_squared"] == pytest.approx(.07)
    assert pooled["ci_low"] == pytest.approx(math.exp(.4 - 1.959963984540054 * .2))


@pytest.mark.parametrize(("targets", "verdict", "direction", "overlap"), [
    (["source_b"], "discordant", True, False),
    (["source_c"], "discordant", False, False),
    (["source_g"], "concordant", True, True),
    (["source_d"], "insufficient", None, None),
])
def test_concordance(run, targets, verdict, direction, overlap):
    ctx, _ = run
    seed(ctx)
    data = replicate(ctx, databases=targets)["data"]
    assert data["concordance"]["verdict"] == verdict
    row = data["databases"][targets[0]]
    assert (row["direction_agreement"], row["ci_overlap"]) == (direction, overlap)
    if verdict == "insufficient":
        assert data["pooled"]["reason"] == "fewer_than_two_estimates"


def test_sandbox_cannot_be_replayed_and_explicit_reference_survives(run):
    ctx, calls = run
    prior = seed(ctx)
    record(ctx, SANDBOX, {"code": "synthetic private script"}, {"status": "ok", "guard": "passed"})
    answer = registry.dispatch(RUN, {}, ctx)
    assert answer.get("error_code") == "not_replicable"
    assert answer["data"]["reason"] == "sandbox_primary"
    assert [db for _, db, _ in calls] == ["source_a", "source_a"]
    assert all("synthetic private script" not in path.read_text() for path in (ctx.workspace / "receipts").glob("*.json"))
    assert replicate(ctx, estimate_ref=prior["data"]["estimates"][0]["id"], databases=["source_d"])


def test_disabled_group_hides_replication():
    enabled = EngineConfig(engine="pi")
    assert RUN in {tool["name"] for tool in registry.catalog(enabled)}
    disabled = EngineConfig.model_validate({"engine": "pi", "disabled_tool_groups": ["replicate"]})
    assert RUN not in {tool["name"] for tool in registry.catalog(disabled)}


def check(ctx, prose, heading="Results"):
    path = ctx.workspace / "manuscript/manuscript.md"
    path.parent.mkdir(exist_ok=True)
    path.write_text(f"# Study\n\n## {heading}\n\n{prose}\n", encoding="utf-8")
    answer = registry.dispatch(CHECK, {}, ctx)
    assert (answer["status"], answer["guard"]) == ("ok", "passed")
    return {finding["code"] for finding in answer["data"]["findings"]}


def test_validator_missing_evidence(run):
    ctx, _ = run
    assert check(ctx, "The finding was replicated.") == {"replication_evidence_missing"}
    assert not check(ctx, "The finding was not replicated.")
    assert not check(ctx, "Previous work was replicated.", "Introduction")


def test_validator_contradicted_direction_and_concordance(run):
    ctx, _ = run
    seed(ctx)
    replicate(ctx)
    assert check(ctx, "The results were consistent across databases.") == {"replication_contradicted"}
    assert check(ctx, "The association was replicated with a higher effect in source_c.") == {
        "replication_contradicted",
    }
    assert not check(ctx, "The association was replicated in the same direction in source_b.")


def test_validator_unavailable_database(run):
    ctx, _ = run
    seed(ctx)
    replicate(ctx)
    assert check(ctx, "External validation in source_d reproduced the finding.") == {
        "replication_database_unavailable",
    }


@pytest.mark.parametrize("prose", [
    "The finding was replicated in source_g.",
    "The association was reproduced in source_g.",
    "The association was independently confirmed in source_g.",
    "External validation in source_g reproduced the finding.",
    "The finding was consistent across databases.",
    "这一发现已在 source_g 中复现。",
    "这一结果在各数据库间一致。",
    "在 source_g 中进行外部验证。",
])
def test_validator_consistent_paraphrases(run, prose):
    ctx, _ = run
    assert check(ctx, prose, "Supplementary Results") == {"replication_evidence_missing"}
    seed(ctx)
    replicate(ctx, databases=["source_g"])
    assert not check(ctx, prose, "Supplementary Results")


def test_typed_replay_has_no_code_input(run):
    ctx, _ = run
    seed(ctx)
    result = registry.dispatch(RUN, {"code": "synthetic invalid input"}, ctx)
    assert result.get("error_code") == "pe_invalid_arguments"


def test_failed_method_result_does_not_create_a_receipt(run):
    ctx, _ = run
    record(ctx, SANDBOX, {}, {"status": "ok", "guard": "passed"})
    record(ctx, SANDBOX, {}, {"status": "error", "guard": "blocked"})
    path = ctx.workspace / "receipts/analysis_calls.json"
    assert path.is_file()
    assert len(json.loads(path.read_bytes())["analyses"]) == 1


def _stub_launch():
    """Inject synthetic extractors only; keep the actual stub, gateway and engine."""
    import sys

    import numpy as np
    import pandas as pd

    import gateway_pi
    import launch_pi

    specs = tuple(SimpleNamespace(database=db) for db in ("miiv", "eicu_demo"))
    storage.SOURCES = specs
    storage.source_paths = lambda spec: SimpleNamespace(raw=Path(spec.database))
    storage.verified_public_demo_raw = lambda raw: next((spec for spec in specs if spec.database == str(raw)), None)
    tools_data.verified_public_demo_raw = storage.verified_public_demo_raw
    gateway_pi.bound_source = lambda *_: {"database": "miiv", "path": "miiv", "format": "parquet"}
    tools_data._profile = lambda ctx: SimpleNamespace(
        database=ctx.source["database"], schema_database=ctx.source["database"],
        concept=lambda key: SimpleNamespace(defined=True, mapped=True, derivation_status=None,
                                            derivation_reason_code=None),
    )
    tools_data._select_stays = lambda *_: (list(range(60)), {"synthetic": {"n": 60}})

    def load(column, database, source, id_col, stays):
        x = np.asarray(stays) / 10
        y = (2 if database == "miiv" else 2.1) * x + np.cos(x)
        return pd.DataFrame({id_col: stays, column.key: x if column.key == "signal" else y}), None  # (values, record)

    tools_data._load_column = load
    original_rounds = gateway_pi.build_rounds

    def rounds(available):
        scaffold = original_rounds(available - {SANDBOX})
        build = {"name": "synthetic", "concepts": [{"key": "signal"}, {"key": "response"}]}
        model = {"table_path": "tables/synthetic.parquet",
                 "model": {"outcome": "response", "covariates": ["signal"]}}
        result = [(TABLE, build), ("pe_methods_linear", model)]
        if RUN in available:
            result.append((RUN, {"databases": ["eicu_demo"]}))
        return [*result, *scaffold, ("pe_export_package", {})]

    gateway_pi.build_rounds = rounds
    sys.argv = sys.argv[2:]
    launch_pi.main()


def test_stub_harness_exports_with_replication_toggle(tmp_path):
    import os
    import shlex
    import shutil
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[2]
    if not shutil.which("bwrap") or not shutil.which("pdftotext"):
        pytest.skip("The offline PI harness requires bwrap and pdftotext.")
    launcher = tmp_path / "python-stub"
    launcher.write_text(f"#!/bin/bash\nexec {shlex.quote(sys.executable)} -B "
                        f"{shlex.quote(str(Path(__file__).resolve()))} \"$@\"\n", encoding="utf-8")
    launcher.chmod(0o700)
    for enabled in (True, False):
        work = tmp_path / ("enabled" if enabled else "disabled")
        config = {"disabled_tool_groups": [] if enabled else ["replicate"]}
        command = [str(root / "tools/pi_engine/run_engine_pi.sh"), "DE1", str(work),
                   "--stub", "--synthetic", "--config-json", json.dumps(config)]
        env = {**os.environ, "PI_ENGINE_PYTHON": str(launcher), "PI_ENGINE_WALL_SECONDS": "60"}
        with (tmp_path / f"{work.name}.log").open("wb") as log:
            result = subprocess.run(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
        assert result.returncode == 0
        manifest = json.loads((work / "work/receipts/deliverables.json").read_bytes())
        files = [record["path"] for record in manifest["files"]]
        artifacts = list((work / "work/results/replication").glob("*.json"))
        assert "deliverables/result_tables.json" in files
        assert bool(artifacts) == enabled
        if enabled:
            report = json.loads(artifacts[0].read_bytes())
            assert report["databases"]["eicu_demo"]["status"] == "replicated_estimate"
            assert artifacts[0].relative_to(work / "work").as_posix() in files


if __name__ == "__main__":
    _stub_launch()
