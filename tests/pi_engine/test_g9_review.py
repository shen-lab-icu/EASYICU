"""Synthetic regression coverage for record-derived validator inputs."""

import hashlib
import json

import pytest

from easyicu.pi_engine import tools_results, validators_w2b
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import catalog, dispatch
from easyicu.research_agent.literature import CitationRecord
from test_g4bb2_builder_audits import attach_context
from tests.support.pi_plan_locks import freeze_protocol, with_plan_authority

TABLE = "tables/synthetic.parquet"
JOURNAL = "receipts/analysis_calls.json"
RESULTS = "results/result_tables.json"
MANUSCRIPT = "manuscript/manuscript.md"


def write(ctx, path, data):
    file = ctx.workspace / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(data if isinstance(data, str) else json.dumps(data))


@pytest.fixture
def ctx(tmp_path):
    return with_plan_authority(ToolContext(
        "session",
        "run",
        tmp_path,
        {"database": "miiv"},
        EngineConfig(engine="pi"),
        tmp_path / "guard.jsonl",
    ))


def codes(ctx, name, **args):
    result = dispatch(f"pe_validators_{name}", args, ctx)
    assert result["status"] == "ok"
    return [item["code"] for item in result["data"]["findings"]]


def freeze(ctx, protocol):
    return freeze_protocol(ctx, protocol, synthetic_keys={"signal", "endpoint", "score"})


@pytest.fixture
def record_inputs(ctx):
    rules = {
        "icu_stays": "first",
        "age_min_years": 21,
        "age_max_years": 70,
        "los_min_hours": 12,
        "los_max_hours": 96,
        "chronic_dialysis": {"status": "applied", "used": ["marker_flag"]},
        "landmark": {"hours": 6},
    }
    variants = [
        {"id": "alternate", "axis": "outcome_definition", "change": "alternative"},
        {"id": "timing", "axis": "timing", "change": "Different follow-up window"},
    ]
    arguments = {
        "table_path": TABLE,
        "model": {
            "duration": "elapsed",
            "event": "endpoint",
            "covariates": ["signal", "score"],
        },
    }
    protocol = {
        "idea_id": "study",
        "discovery_db": "miiv",
        "population": {},
        "exposure": {"key": "signal"},
        "outcome": {"key": "endpoint"},
        "covariates": [{"key": "score"}],
        "method": {"tool": "pe_methods_cox", "arguments": arguments},
        "sensitivity_variants": variants,
    }
    build = {
        "path": TABLE,
        "definitions": [
            {"key": "population", "population_rules": rules},
            {"key": "signal", "unit_normalization": "exposure_group"},
            {"key": "endpoint"},
            {"key": "alternative"},
            {"key": "score", "is_ordinal": True, "ordinal_levels": [0, 1, 2]},
        ],
        "columns": {},
        "cohort_flow": {"eligible": {"n": "<10"}},
    }
    journal = {"tables": {TABLE: {}}, "builder_definitions": [build], "analyses": []}
    write(ctx, JOURNAL, journal)
    return protocol, journal


@pytest.fixture
def records(ctx, record_inputs):
    protocol, _ = record_inputs
    freeze(ctx, protocol)
    return record_inputs


def test_record_validator_refuses_a_forged_freeze_without_anchor(ctx, record_inputs):
    protocol, _ = record_inputs
    payload = json.dumps(protocol)
    write(ctx, "results/specs/study.json", payload)
    receipt = {
        "event": "freeze",
        "idea_id": "study",
        "sha256": hashlib.sha256(payload.encode()).hexdigest(),
    }
    write(ctx, "receipts/discovery.jsonl", json.dumps(receipt) + "\n")

    result = dispatch("pe_validators_robustness_independence", {"from_records": True}, ctx)

    assert (result["status"], result["error_code"], result["guard"]) == (
        "error", "plan_lock_mismatch", "blocked",
    )


def results(ctx, **kwargs):
    write(
        ctx,
        RESULTS,
        {
            "question": "Does the signal predict the endpoint?",
            "database": "miiv",
            "cohort_flow": [],
            "definitions": [],
            **({"estimates": []} | kwargs),
        },
    )


def test_missing_records_do_not_hide_invalid_script_selector(ctx):
    result = dispatch("pe_validators_aggregations", {"from_records": True}, ctx)
    assert result.get("error_code") == "pe_invalid_arguments"

    write(ctx, "code/check.py", "pass\n")
    assert codes(ctx, "aggregations", from_records=True, script_path="code/check.py") == [
        "validator_input_missing"
    ]


def test_runtime_error_is_not_missing(ctx, records, monkeypatch):
    results(ctx)
    records[1]["builder_definitions"][0]["cohort_flow"]["eligible"]["n"] = 100
    write(ctx, JOURNAL, records[1])
    write(ctx, "code/check.py", "pass\n")

    def broken(*args, **kwargs):
        raise KeyError

    monkeypatch.setattr(
        validators_w2b.method_compatibility,
        "detect_forbidden_pattern_usage",
        broken,
    )
    result = dispatch(
        "pe_validators_method_compatibility",
        {
            "from_records": True,
            "script_path": "code/check.py",
        },
        ctx,
    )
    assert result.get("error_code") == "pe_tool_failed"


def test_unknown_citation_keeps_auditing_known_citations(ctx, monkeypatch):
    known = CitationRecord(key="known", title="A synthetic citation", year="unknown")
    monkeypatch.setattr(tools_results, "_curated_citations", lambda: {"known": known})
    results(ctx, citation_keys=["known", "unknown_key"])
    write(
        ctx,
        MANUSCRIPT,
        "## Methods\n\nThese methods follow prior work [@unknown_key].\n",
    )
    assert set(codes(ctx, "literature_completeness", from_records=True)) == {
        "incomplete_literature_reference",
        "unknown_literature_citation",
    }


def test_projection_works_without_results_question_or_exact_count(
    ctx, records, monkeypatch
):
    write(ctx, "code/check.py", "pass\n")
    captured = []

    def audit(_code, context, _step):
        captured.append(context)
        return []

    monkeypatch.setattr(
        validators_w2b.method_compatibility,
        "detect_forbidden_pattern_usage",
        audit,
    )
    assert (
        codes(
            ctx, "method_compatibility", from_records=True, script_path="code/check.py"
        )
        == []
    )
    (context,) = captured
    assert context.cohort.provenance["recorded_n_stays"] == "<10"
    assert context.primary_exposure == "signal"
    assert context.variable("signal").unit_normalization == "exposure_group"
    assert context.variable("score").is_ordinal
    assert context.variable("score").ordinal_levels == [0, 1, 2]


def test_population_context_projection_preserves_small_cell_suppression(
    ctx, records, monkeypatch
):
    _, journal = records
    (build,) = journal["builder_definitions"]
    variables = {
        row["key"]: {
            "dtype": "unknown",
            "role": "other",
            **{k: v for k, v in row.items() if k != "key"},
        }
        for row in build["definitions"][1:]
    }
    attach_context(ctx, build, variables)
    write(ctx, JOURNAL, journal)
    write(ctx, "code/check.py", "pass\n")
    captured = []

    def audit(_code, context, _step):
        captured.append(context)
        return []

    monkeypatch.setattr(
        validators_w2b.method_compatibility,
        "detect_forbidden_pattern_usage",
        audit,
    )
    assert (
        codes(
            ctx, "method_compatibility", from_records=True, script_path="code/check.py"
        )
        == []
    )
    (context,) = captured
    assert context.cohort.provenance == {"rounded_n": None, "suppressed": True}
    assert context.primary_exposure == "signal"
    assert context.variable("signal").unit_normalization == "exposure_group"
    assert context.variable("score").is_ordinal
    assert context.variable("score").ordinal_levels == [0, 1, 2]


def test_record_calibration_uses_native_metrics(ctx):
    results(ctx, estimates=[dict(id="slope", label="Calibration", measure="calibration_slope", estimate=0.8, method="validation")])
    write(ctx, MANUSCRIPT, "## Results\n\nThe calibration slope was above 1.\n")
    assert codes(ctx, "calibration_direction") == ["calibration_direction_mismatch"]
    assert codes(ctx, "calibration_direction", from_records=True) == ["calibration_direction_mismatch"]


def test_record_independence_checks_declared_outcome(ctx, record_inputs):
    protocol, _ = record_inputs
    protocol["sensitivity_variants"][0]["change"] = "endpoint"
    freeze(ctx, protocol)
    assert set(codes(ctx, "robustness_independence", from_records=True)) == {
        "robustness_variant_repeats_primary", "validator_input_missing",
    }


def test_record_counts_match_latest_survival_call(ctx, records):
    protocol, journal = records
    args = protocol["method"]["arguments"]
    call = dict(
        tool=protocol["method"]["tool"], database="miiv",
        arguments=args | {"model": args["model"] | {"event": "alternative"}},
    )
    covariate = dict(label="score", estimate=1.3, supported=True)
    primary = dict(label="signal", estimate=0.8, supported=True)
    latest = call | {"arguments": None, "effective_arguments": call["arguments"], "estimates": [covariate, primary]}
    journal["analyses"] = [call | {"estimates": [covariate]}, latest]
    write(ctx, JOURNAL, journal)
    write(ctx, MANUSCRIPT, "## Results\n\nWe ran three independent sensitivity analyses.\n")
    expected = {"sensitivity_count_mismatch", "validator_input_missing"}
    assert set(codes(ctx, "sensitivity_counts", from_records=True)) == expected
    write(ctx, MANUSCRIPT, "## Results\n\nWe ran two independent sensitivity analyses.\n")
    assert set(codes(ctx, "sensitivity_counts", from_records=True)) == expected
    journal["analyses"].reverse()
    write(ctx, JOURNAL, journal)
    assert set(codes(ctx, "sensitivity_counts", from_records=True)) == expected


def test_missing_producer_advisories(ctx):
    for names, producer in [
        (("event_semantics", "physiologic_zeros"), "R3 aggregate audit (G4b)"),
        (("replication_claims",), "replay_deviation.json (B3 replay)"),
        (
            ("typed_requirement", "question_requirements"),
            "typed question/requirement record (G2/G7)",
        ),
        (("figure_boundaries",), "figure claim-boundary record (BK-val)"),
        (("target_trial",), "typed population/context record (G4b)"),
        (
            ("sensitivity_counts", "robustness_independence"),
            "sensitivity producer model/call matching (G5)",
        ),
        (("calibration_direction",), "typed estimate-direction record (G5)"),
    ]:
        for name in names:
            result = dispatch(f"pe_validators_{name}", {"from_records": True}, ctx)
            assert result["status"] == "ok"
            (finding,) = result["data"]["findings"]
            assert finding["severity"] == "warning"
            assert finding["code"] == "validator_input_missing"
            assert producer in finding["message"]


@pytest.mark.parametrize("explain", [True, False])
def test_replay_deviation_receipt_controls_disclosure(ctx, monkeypatch, explain):
    import importlib
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "tools/pi_engine"))
    gateway = importlib.import_module("gateway_pi")
    recorded = [{"id": "within", "estimate": 1.0}, {"id": "outside", "estimate": 1.0}]
    replayed = [{"id": "within", "estimate": 1.0}, {"id": "outside", "estimate": 2.0}]
    call = {"tool": "synthetic", "arguments": {}, "estimates": recorded}
    script = ctx.workspace / "replay.py"
    gateway.PiGateway.write_replay(SimpleNamespace(call_log=[call], source={}), script)
    spec = importlib.util.spec_from_file_location("synthetic_replay", script)
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    (ctx.workspace / "results").mkdir(exist_ok=True)
    (ctx.workspace / "results/result_tables.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(replay, "dispatch_recorded", lambda *_: {
        "status": "ok", "data": {"estimates": replayed}
    })
    write(ctx, "manuscript/manuscript.md", "## Methods\n\nWe conducted a replication with EasyICU.\n")
    assert "validator_input_missing" in codes(ctx, "replication_claims", from_records=True)
    with pytest.raises(SystemExit):
        replay.main(ctx.workspace)

    def findings():
        result = dispatch("pe_validators_replication_claims", {"from_records": True}, ctx)
        assert result["status"] == "ok"
        return result["data"]["findings"]

    manuscript = "## Methods\n\nWe conducted a replication with EasyICU."
    if explain:
        manuscript += " We explain deviations."
    write(ctx, "manuscript/manuscript.md", manuscript + "\n")
    actual = findings()
    expected = [("replication_disclosure_issue", "outside: outside_replay_tolerance", "warning")]
    if not explain:
        expected.append(("replication_disclosure_issue", "Showcase manuscript does not explain replication deviations/limitations.", "error"))
    assert [(f["code"], f["message"], f["severity"]) for f in actual] == expected

    replayed[1]["estimate"] = recorded[1]["estimate"]
    replay.main(ctx.workspace)
    assert findings() == []


def test_record_schemas_keep_selectors_and_hide_internal_graphs():
    record_tools = set()
    for tool in catalog(EngineConfig(engine="pi")):
        schema = tool["parameters"]
        if "from_records" not in schema.get("properties", {}):
            continue
        record_tools.add(tool["name"])
        assert len(json.dumps(schema).encode()) <= 2_283, tool["name"]
        if "script_path" in schema["properties"]:
            assert "script_path" in schema["required"]
            assert schema["properties"]["script_path"].get("description")
    assert "pe_validators_aggregations" in record_tools
