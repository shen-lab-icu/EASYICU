"""Synthetic dispatch tests for the discovery lifecycle."""
from contextlib import nullcontext
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from statsmodels.stats.multitest import multipletests

from easyicu.pi_engine import discovery_safeguards, receipts, registry, tools_data, tools_methods
from easyicu.pi_engine.contracts import EngineConfig, Estimate, ResultTable, ToolContext, ToolResult, ToolSpec
from easyicu.webserver import demo_source_storage as storage


@pytest.fixture
def engine(tmp_path, monkeypatch):
    from easyicu.pi_engine.tools_data import BuildTableParams
    from easyicu.pi_engine.tools_methods import RegressionSpec, TableParams

    (work := tmp_path / "work").mkdir()
    (private := tmp_path / "private").mkdir()
    ctx = ToolContext("session", "run", work, {"database": "miiv"},
                      EngineConfig(engine="pi"), work / "guard_log.jsonl", private_dir=private)
    state = {"p": 0.003, "n": 40, "method_state": "estimate", "replication": None,
             "calls": [], "replication_calls": []}

    def build(params, _ctx):
        state["calls"].append(("build", params.model_dump(mode="json")))
        path = f"tables/{params.name}.parquet"
        columns = [*params.concepts, *params.outcome_columns()]
        definitions = [tools_data.definition_record(c.key, params.population.model_dump(mode="json")) for c in columns]
        return ToolResult(status="ok", summary="Synthetic table built.", files=[path],
                          data={"path": path, "n_rows": 40, "columns": {}, "cohort_flow": {}, **({"definitions": definitions} if definitions else {})})

    def run(params, _ctx):
        state["calls"].append(("method", params.model_dump(mode="json")))
        if state["method_state"] == "failed":
            return ToolResult(status="error", summary="Synthetic fit failed.", error_code="method_failed")
        estimates = [] if state["method_state"] == "null" else [Estimate(
            id="coefficient", label=params.model.covariates[0], measure="coefficient", method="synthetic",
            estimate=0.6, ci_low=0.2, ci_high=1.1, p_value=state["p"], n=state["n"],
        )]
        table = ResultTable(id="groups", title="Group counts", columns=["group", "n"], rows=[["Overall", 40]])
        return tools_methods._result("Synthetic fit completed.", estimates, [table])

    data_tools = tuple(replace(tool, run=build) if tool.name == "pe_data_build_table" else tool
                       for tool in tools_data.TOOLS)
    method = ToolSpec("pe_methods_synthetic", "methods", "Fit a synthetic association.",
                      TableParams[RegressionSpec], run)
    monkeypatch.setattr(tools_data, "TOOLS", data_tools)
    monkeypatch.setattr(tools_methods, "TOOLS", (*tools_methods.TOOLS, method))
    dispatch = registry.dispatch

    def router(name, args, context):
        if name == "pe_replicate_across_dbs":
            state["replication_calls"].append(args)
            if state["replication"] is not None:
                return state["replication"]
            result = dispatch(name, args, context)
            state["replication_result"] = result
            return result
        return dispatch(name, args, context)

    monkeypatch.setattr(registry, "dispatch", router)
    return ctx, state


@pytest.fixture
def xr_engine(engine, monkeypatch):
    ctx, state = engine
    databases = ["source_a", "source_b"]
    sources = [SimpleNamespace(database=db) for db in databases]
    monkeypatch.setattr(storage, "SOURCES", sources)
    monkeypatch.setattr(storage, "source_paths", lambda spec: SimpleNamespace(raw=Path(spec.database)))
    monkeypatch.setattr(storage, "verified_public_demo_raw",
                        lambda raw: next((spec for spec in sources if spec.database == str(raw)), None))
    monkeypatch.setattr(tools_data, "get_packaged_registry", lambda: [SimpleNamespace(name=db) for db in databases])
    monkeypatch.setattr(tools_data, "availability_source_snapshot", lambda _: nullcontext())
    concept = SimpleNamespace(defined=True, mapped=True, derivation_status=None, derivation_reason_code=None)
    monkeypatch.setattr(tools_data, "_profile", lambda ctx: SimpleNamespace(
        database=ctx.source["database"], schema_database=ctx.source["database"], concept=lambda _: concept,
    ))
    monkeypatch.setattr(tools_data, "structural_outcome_unavailability", lambda *_: None)
    monkeypatch.setattr(discovery_safeguards, "get_database_profile",
                        lambda db: SimpleNamespace(key=db, parent_key=None))
    return (replace(ctx, source={"database": "source_a", "path": "fixture"}), state), databases


def _dispatch(engine, tool_name, **args):
    return registry.dispatch(tool_name, args, engine[0])


def _spec(idea="candidate", *, negative=False):
    spec = {
        "idea_id": idea, "discovery_db": "miiv", "population": {"adult": True},
        "exposure": {"key": "age"}, "outcome": {"key": "death"}, "covariates": [],
        "method": {"tool": "pe_methods_synthetic", "arguments": {
            "table_path": f"tables/{idea}.parquet", "model": {"outcome": "death", "covariates": ["age"]},
        }},
    }
    if negative:
        spec["negative_control"] = {"outcome": {"key": "height"},
                                    "rationale": "The pre-existing endpoint precedes the exposure window."}
    return spec


def _freeze(engine, idea="candidate", **options):
    return _dispatch(engine, "pe_spec_freeze", **(_spec(idea, **options) | {"discovery_db": engine[0].source["database"]}))


def _build(engine, idea="candidate", *, adult=True):
    return _dispatch(engine, "pe_data_build_table", name=idea, population={"adult": adult},
                     concepts=[{"key": "age"}], outcomes=["death"])


def _method(engine, idea="candidate", *, digest=None, **changes):
    call = _spec(idea)["method"]["arguments"]
    kwargs = call | {"idea_id": idea}
    if digest is not None:
        kwargs["spec_hash"] = digest
    return _dispatch(engine, "pe_methods_synthetic", **(kwargs | changes))


def _frozen_attempt(engine, idea="candidate", **options):
    digest = _freeze(engine, idea, **options)["data"]["sha256"]
    assert _build(engine, idea)["status"] == "ok"
    assert _method(engine, idea, digest=digest)["data"]["discovery"]["status"] == "frozen"
    return digest


def test_freeze_canonical_immutable_hash(engine):
    first = _freeze(engine)
    assert first["status"] == "ok"
    path = engine[0].workspace / first["files"][0]
    content = path.read_bytes()
    assert first["data"]["sha256"] == hashlib.sha256(content).hexdigest()
    assert _freeze(engine)["data"]["sha256"] == first["data"]["sha256"]
    changed = _spec() | {"population": {"adult": False}}
    assert _dispatch(engine, "pe_spec_freeze", **changed)["error_code"] == "spec_already_frozen"
    assert path.read_bytes() == content


def test_exploratory_before_freeze(engine):
    result = _method(engine)
    assert result["data"]["discovery"]["status"] == "exploratory"


def test_deviation_records_argument_and_hash_fields(engine):
    digest = _freeze(engine)["data"]["sha256"]
    _build(engine)
    result = _method(engine, digest="a" * 64, model={"outcome": "height", "covariates": ["age"]})
    assert result["status"] == "ok"
    assert result["data"]["discovery"]["status"] == "deviation"
    assert set(result["data"]["discovery"]["changed_fields"]) == {"method.arguments.model.outcome", "spec_hash"}
    assert _method(engine, digest=digest)["data"]["discovery"]["status"] == "frozen"


def test_outcome_read_order_from_receipts(engine):
    _build(engine, "earlier_table")
    digest = _freeze(engine)["data"]["sha256"]
    _build(engine)
    result = _method(engine, digest=digest)["data"]["discovery"]
    assert result["status"] == "deviation"
    assert result["outcome_read_order"] == "before_freeze"


def test_table_population_deviation(engine):
    digest = _freeze(engine)["data"]["sha256"]
    _build(engine, adult=False)
    result = _method(engine, digest=digest)["data"]["discovery"]
    assert result["status"] == "deviation"
    assert result["changed_fields"] == ["table.population.adult"]


def test_confirmation_dispatches_frozen_spec(xr_engine):
    engine, _ = xr_engine
    digest = _freeze(engine)["data"]["sha256"]
    _build(engine)
    attempt = _method(engine, digest=digest)
    primary_ref = next((row["id"] for row in attempt["data"].get("estimates", [])), None)
    _, state = engine
    state["replication"] = {"status": "ok", "data": {"status": "confirmed"}}
    result = _dispatch(engine, "pe_spec_confirm", idea_id="candidate")
    assert result["data"]["confirmation_status"] == "confirmed"
    assert bool(primary_ref and state["replication_calls"] == [{"estimate_ref": primary_ref, "databases": ["source_b"]}])


@pytest.mark.parametrize("cause", ["no-independent-source", "tool-disabled"])
def test_confirmation_unavailable_is_typed(xr_engine, cause):
    engine, databases = xr_engine
    digest = _freeze(engine)["data"]["sha256"]
    _build(engine)
    fit = _method(engine, digest=digest)
    if cause == "no-independent-source":
        databases.remove("source_b")
    else:
        engine = (replace(engine[0], config=EngineConfig(engine="pi", disabled_tool_groups=["replicate"])), engine[1])
    result = _dispatch(engine, "pe_spec_confirm", idea_id="candidate")
    assert result["data"]["confirmation_status"] == "replication_unavailable"
    expected = [] if cause == "no-independent-source" else [
        {"estimate_ref": row["id"], "databases": ["source_b"]} for row in fit["data"].get("estimates", [])
    ]
    assert engine[1]["replication_calls"] == expected


def test_confirmation_refusal_is_typed(xr_engine):
    engine, _ = xr_engine
    _frozen_attempt(engine)
    # No native analysis was journaled, so the live XR tool must refuse the replay.
    result = _dispatch(engine, "pe_spec_confirm", idea_id="candidate")
    assert result["data"]["confirmation_status"] == "replication_failed"
    assert engine[1]["replication_result"]["error_code"] == "not_replicable"


def test_confirmation_without_verified_target_is_unavailable(xr_engine, monkeypatch):
    engine, _ = xr_engine
    _recorded_attempt(engine)
    monkeypatch.setattr(storage, "SOURCES", ())
    result = _dispatch(engine, "pe_spec_confirm", idea_id="candidate")
    assert result["data"]["confirmation_status"] == "replication_unavailable"
    replication = engine[1]["replication_result"]
    assert replication["status"] == "ok" and replication["data"]["databases"]["source_b"]["status"] == "source_unavailable"


def test_unlabelled_logistic_keeps_native_result(engine, monkeypatch):
    ctx, _ = engine
    method = next(tool for tool in tools_methods.TOOLS if tool.name == "pe_methods_synthetic")
    args = {"table_path": "tables/ordinary.parquet", "model": {"outcome": "response", "covariates": ["signal"]}}
    fixture = method.run(method.params.model_validate(args), ctx)
    monkeypatch.setattr(tools_methods, "TOOLS", tuple(
        replace(tool, run=lambda *_: fixture) if tool.name == "pe_methods_logistic" else tool
        for tool in tools_methods.TOOLS
    ))
    enabled = registry.dispatch("pe_methods_logistic", args, ctx)
    disabled = replace(ctx, config=EngineConfig(engine="pi", disabled_tool_groups=["safeguards"]))
    baseline = registry.dispatch("pe_methods_logistic", args, disabled)
    assert baseline["status"] == "ok"
    assert enabled["skills"]
    assert bool({key: value for key, value in enabled.items() if key != "skills"}
        == {key: value for key, value in baseline.items() if key != "skills"} and enabled["data"]["estimates"] and enabled["data"]["tables"])
    attempt = json.loads((ctx.workspace / "results/ideas/ledger.jsonl").read_bytes())
    assert attempt["primary"]["estimate"] == baseline["data"]["estimates"][0]["estimate"]


def test_frozen_spec_on_the_same_table_does_not_bind_an_unlabelled_call(engine, monkeypatch):
    """A frozen protocol must not change an unbound call that merely reuses its table (S2520)."""
    ctx, _ = engine
    assert _freeze(engine)["status"] == "ok"
    assert _build(engine)["status"] == "ok"
    args = _spec()["method"]["arguments"]
    method = next(tool for tool in tools_methods.TOOLS if tool.name == "pe_methods_synthetic")
    fixture = method.run(method.params.model_validate(args), ctx)  # model ids are per call; pin one result
    monkeypatch.setattr(tools_methods, "TOOLS", tuple(
        replace(tool, run=lambda *_: fixture) if tool.name == "pe_methods_synthetic" else tool
        for tool in tools_methods.TOOLS
    ))
    enabled = registry.dispatch("pe_methods_synthetic", dict(args), ctx)
    disabled = replace(ctx, config=EngineConfig(engine="pi", disabled_tool_groups=["safeguards"]))
    baseline = registry.dispatch("pe_methods_synthetic", dict(args), disabled)
    assert baseline["status"] == "ok"
    assert json.dumps(enabled, sort_keys=True) == json.dumps(baseline, sort_keys=True)


def _recorded_attempt(engine):
    ctx, _ = engine
    digest = _freeze(engine)["data"]["sha256"]
    table = {"name": "candidate", "population": {"adult": True}, "concepts": [{"key": "age"}], "outcomes": ["death"]}
    receipts.dispatch_recorded("pe_data_build_table", table, ctx)
    name = "pe_methods_synthetic"
    arguments = _spec()["method"]["arguments"]
    fit = receipts.dispatch_recorded(name, arguments | {"idea_id": "candidate", "spec_hash": digest}, ctx)
    return arguments, fit


def test_bound_primary_reaches_journal_and_results(xr_engine):
    engine, _ = xr_engine
    ctx, _ = engine
    arguments, fit = _recorded_attempt(engine)
    journal = receipts.read_analysis(ctx)["analyses"]
    assert bool(journal and journal[-1]["estimates"] and journal[-1]["estimates"] == fit["data"].get("estimates"))
    assert journal[-1]["arguments"] == arguments
    assert fit["data"]["discovery"]["status"] == "frozen"
    assert fit["data"]["primary"]["estimate"] == fit["data"]["estimates"][0]["estimate"]
    recorded = registry.dispatch("pe_results_record", {"question": "Synthetic association", "database": "source_a",
                                                       "estimates": fit["data"]["estimates"],
                                                       "tables": fit["data"]["tables"]}, ctx)
    assert recorded["status"] == "ok"
    saved = json.loads((ctx.workspace / recorded["files"][0]).read_bytes())
    assert saved["estimates"] == fit["data"]["estimates"] and saved["tables"] == fit["data"]["tables"]
    confirmation = _dispatch(engine, "pe_spec_confirm", idea_id="candidate")
    assert confirmation["data"]["confirmation_status"] == "confirmed"


def test_ledger_appends_nulls_and_failures(engine):
    ctx, state = engine
    state["method_state"] = "null"
    _method(engine, "null_case")
    path = ctx.workspace / "results/ideas/ledger.jsonl"
    assert path.is_file()
    prefix = path.read_bytes()
    assert json.loads(prefix)["primary"]["reason"] == "no_primary_estimate"
    state["method_state"] = "failed"
    assert _method(engine, "failed_case")["status"] == "error"
    assert path.read_bytes().startswith(prefix)
    assert json.loads(path.read_bytes().splitlines()[-1])["primary"]["reason"] == "method_failed"
    assert _dispatch(engine, "pe_ledger_summary")["data"]["attempts"] == 2


def test_bh_matches_reference_and_requires_confirmation(engine):
    _, state = engine
    values = [0.003, 0.025, 0.08, 0.004]
    ideas = ("first", "second", "third", "fourth")
    digests = {idea: _freeze(engine, idea)["data"]["sha256"] for idea in ideas}
    for idea, p_value in zip(ideas, values):
        state["p"] = p_value
        _build(engine, idea)
        _method(engine, idea, digest=digests[idea])
    state["replication"] = {"status": "ok", "data": {"status": "confirmed"}}
    _dispatch(engine, "pe_spec_confirm", idea_id="first")
    assert _dispatch(engine, "pe_spec_confirm", idea_id="third")["data"]["confirmation_status"] == "confirmed"
    data = _dispatch(engine, "pe_ledger_summary")["data"]
    assert data["attempts"] == len(values)
    assert [row["q_value"] for row in data["attempts_by_number"].values()] == pytest.approx(
        multipletests(values, method="fdr_bh")[1]
    )
    assert data["confirmed_discoveries"] == ["first"]


def test_negative_control_uses_same_method_and_flags_residual_confounding(engine):
    _frozen_attempt(engine, negative=True)
    _, state = engine
    output = _dispatch(engine, "pe_spec_confirm", idea_id="candidate")["data"]["negative_control"]
    assert output["residual_confounding"] is True
    assert output["primary"]["estimate"] == pytest.approx(0.6)
    assert state["calls"][-1][1]["model"] == {"outcome": "height", "covariates": ["age"]}
    assert _dispatch(engine, "pe_ledger_summary")["data"]["attempts"] == 1


def test_negative_control_not_declared_and_rejects_unregistered(engine):
    spec = _spec(negative=True)
    spec["negative_control"]["outcome"]["key"] = "unknown_synthetic_concept"
    assert _dispatch(engine, "pe_spec_freeze", **spec)["status"] == "error"
    _frozen_attempt(engine)
    output = _dispatch(engine, "pe_spec_confirm", idea_id="candidate")["data"]["negative_control"]
    assert output == {"status": "not_declared"}


@pytest.mark.parametrize("text", [
    "We attempted 1 idea. External confirmation failed. Benjamini–Hochberg adjustment was applied.",
    "1 hypothesis was tested. The finding was not confirmed. We applied BH correction.",
    "The discovery ledger records 1 attempt. Replication was unsuccessful. FDR control used Benjamini-Hochberg.",
    "共尝试了1个想法。外部验证失败。采用BH校正。",
    "发现台账记录1次尝试。未通过复现。使用本杰明尼-霍赫贝格法控制假发现率。",
    'Discovery disclosure: {"idea_id":"candidate","attempts":1,"confirmation_status":"not_confirmed","adjustment":"benjamini_hochberg"}',
], ids=["english-ledger", "english-tested", "english-fdr", "chinese-bh", "chinese-fdr", "typed"])
def test_disclosure_paraphrases(engine, text):
    assert _disclose(engine, text) == []


def _disclose(engine, text):
    _frozen_attempt(engine)
    engine[1]["replication"] = {"status": "ok", "data": {"status": "not_confirmed"}}
    _dispatch(engine, "pe_spec_confirm", idea_id="candidate")
    manuscript = engine[0].workspace / "manuscript/manuscript.md"
    manuscript.parent.mkdir()
    manuscript.write_text(text, encoding="utf-8")
    result = _dispatch(engine, "pe_validators_discovery", idea_id="candidate")
    assert result["status"] == "ok"
    return [row["code"] for row in result["data"]["findings"]]


@pytest.mark.parametrize(("text", "finding"), [
    ("External confirmation failed. We applied BH correction.", "discovery_attempts_missing"),
    ("We attempted 1 idea. We applied BH correction.", "discovery_confirmation_missing"),
    ("We attempted 1 idea. External confirmation failed.", "discovery_adjustment_missing"),
    ("We attempted 2 ideas. External confirmation failed. We applied BH correction.", "discovery_attempts_mismatch"),
    ("We attempted 1 idea. The finding was confirmed. We applied BH correction.", "discovery_confirmation_mismatch"),
    ("We attempted 1 idea. External confirmation failed. We applied Bonferroni correction.", "discovery_adjustment_mismatch"),
    ("We attempted 1 idea. External confirmation failed. We did not apply BH correction.", "discovery_adjustment_mismatch"),
], ids=["missing-attempts", "missing-confirmation", "missing-adjustment", "wrong-attempts", "wrong-confirmation",
        "wrong-adjustment", "negated-adjustment"])
def test_disclosure_advises_on_omission_and_contradiction(engine, text, finding):
    assert finding in _disclose(engine, text)


def test_toggles_hide_tools_and_stop_recording(engine):
    ctx, _ = engine
    names = {"pe_idea_register", "pe_spec_freeze", "pe_spec_confirm", "pe_ledger_summary", "pe_validators_discovery"}
    assert names <= {row["name"] for row in registry.catalog(ctx.config)}
    disabled = replace(ctx, config=EngineConfig(engine="pi", disabled_tool_groups=("safeguards",)))
    assert not names.intersection(row["name"] for row in registry.catalog(disabled.config))
    assert _freeze((disabled, engine[1]))["error_code"] == "pe_tool_unavailable"
    _method((disabled, engine[1]), digest="a" * 64)
    assert not (ctx.workspace / "results/ideas/ledger.jsonl").exists()
    for name in names:
        config = EngineConfig(engine="pi", disabled_tools=(name,))
        assert names - {name} == names.intersection(row["name"] for row in registry.catalog(config))


def test_guard_accepts_discovery_artifacts_and_aggregate_results(engine):
    assert _dispatch(engine, "pe_idea_register", idea_id="candidate")["guard"] == "passed"
    frozen = _freeze(engine)
    assert frozen["guard"] == "passed"
    _build(engine)
    assert _method(engine, digest=frozen["data"]["sha256"])["guard"] == "passed"
    assert _dispatch(engine, "pe_spec_confirm", idea_id="candidate")["guard"] == "passed"
    assert _dispatch(engine, "pe_ledger_summary")["guard"] == "passed"


def test_guard_keeps_unsupported_inference_out_of_ledger(engine):
    engine[1]["n"] = 4
    result = _method(engine)
    assert result["data"]["primary"] == {"reason": "no_primary_estimate"}
    summary = _dispatch(engine, "pe_ledger_summary")["data"]
    assert summary["attempts_by_number"]["attempt_1"]["q_value"] is None
