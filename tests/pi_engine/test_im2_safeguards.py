"""Synthetic dispatch tests for the discovery lifecycle."""
from dataclasses import replace
import hashlib
import json

import pytest
from statsmodels.stats.multitest import multipletests

from easyicu.pi_engine import registry
from easyicu.pi_engine.contracts import EngineConfig, ToolContext, ToolResult, ToolSpec


@pytest.fixture
def engine(tmp_path, monkeypatch):
    from easyicu.pi_engine.tools_data import BuildTableParams
    from easyicu.pi_engine.tools_methods import RegressionSpec, TableParams

    ctx = ToolContext("session", "run", tmp_path, {"database": "miiv"},
                      EngineConfig(engine="pi"), tmp_path / "guard_log.jsonl")
    state = {"p": 0.003, "n": 40, "method_state": "estimate", "replication": None, "calls": []}

    def build(params, _ctx):
        state["calls"].append(("build", params.model_dump(mode="json")))
        return ToolResult(status="ok", summary="Synthetic table built.")

    def run(params, _ctx):
        state["calls"].append(("method", params.model_dump(mode="json")))
        if state["method_state"] == "failed":
            return ToolResult(status="error", summary="Synthetic fit failed.", error_code="method_failed")
        estimates = [] if state["method_state"] == "null" else [{
            "id": "coefficient", "label": params.model.covariates[0], "measure": "coefficient",
            "estimate": 0.6, "ci_low": 0.2, "ci_high": 1.1, "p_value": state["p"], "n": state["n"],
        }]
        return ToolResult(status="ok", summary="Synthetic fit completed.", data={"estimates": estimates})

    import easyicu.pi_engine.tools_data as data_owner
    import easyicu.pi_engine.tools_methods as methods_owner

    data_tools = tuple(replace(tool, run=build) if tool.name == "pe_data_build_table" else tool
                       for tool in data_owner.TOOLS)
    method = ToolSpec("pe_methods_synthetic", "methods", "Fit a synthetic association.",
                      TableParams[RegressionSpec], run)
    monkeypatch.setattr(data_owner, "TOOLS", data_tools)
    monkeypatch.setattr(methods_owner, "TOOLS", (*methods_owner.TOOLS, method))
    dispatch = registry.dispatch

    def router(name, args, context):
        if name == "pe_replicate_across_dbs" and state["replication"] is not None:
            state["calls"].append(("replication", args))
            return state["replication"]
        return dispatch(name, args, context)

    monkeypatch.setattr(registry, "dispatch", router)
    return ctx, state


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
    return _dispatch(engine, "pe_spec_freeze", **_spec(idea, **options))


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


def test_confirmation_dispatches_frozen_spec(engine):
    digest = _frozen_attempt(engine)
    ctx, state = engine
    state["replication"] = {"status": "ok", "data": {"status": "confirmed"}}
    result = _dispatch(engine, "pe_spec_confirm", idea_id="candidate")
    assert result["data"]["confirmation_status"] == "confirmed"
    wire = next(args for name, args in state["calls"] if name == "replication")
    assert wire["spec_hash"] == digest
    assert wire["spec"] == json.loads((ctx.workspace / "results/specs/candidate.json").read_bytes())
    assert wire["discovery_db"] == "miiv"
    assert wire["confirmation_dbs"] and "miiv" not in wire["confirmation_dbs"]


def test_confirmation_unavailable_is_typed(engine):
    _frozen_attempt(engine)
    assert _dispatch(engine, "pe_spec_confirm", idea_id="candidate")["data"][
        "confirmation_status"] == "replication_unavailable"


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
