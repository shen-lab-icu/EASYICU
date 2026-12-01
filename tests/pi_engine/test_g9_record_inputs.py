import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.pi_engine import receipts, tools_data, tools_results
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.receipts import read_builder_definitions, record_analysis
from easyicu.pi_engine.registry import dispatch
from easyicu.research_agent import icu_rules
from easyicu.research_agent.authority.numeric_claim_identity import NumericClaim
from easyicu.research_agent.bibliographic_metadata import CitationRecord
from easyicu.research_agent.concept_dict_audit import compute_concept_dict_fingerprint
from easyicu.research_agent.literature import LiteratureBundle
from test_g4bb2_builder_audits import attach_context
from tests.support.pi_plan_locks import freeze_protocol, with_plan_authority

SCRIPT = {"script_path": "code/analysis.py"}
TABLE = "tables/synthetic.parquet"
RESULTS = "results/result_tables.json"
JOURNAL = "receipts/analysis_calls.json"
TOOLS = (
    "aggregations",
    "nominal_groups",
    "method_compatibility",
    "method_definitions",
    "physiologic_zeros",
    "event_semantics",
    "target_trial",
    "robustness_independence",
    "calibration_direction",
    "sensitivity_counts",
    "literature_completeness",
    "figure_boundaries",
    "replication_claims",
    "question_requirements",
    "typed_requirement",
    "dictionary_drift",
)


def write(ctx, path, payload):
    destination = ctx.workspace / path
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(payload if isinstance(payload, str) else json.dumps(payload))


def call(ctx, adapter, args):
    result = dispatch(f"pe_validators_{adapter}", args, ctx)
    assert result["status"] == "ok"
    assert result["guard"] == "passed"
    return result["data"]["findings"]


@pytest.fixture
def ctx(tmp_path):
    return ToolContext(
        "session",
        "run",
        tmp_path,
        {"database": "miiv"},
        EngineConfig(engine="pi"),
        tmp_path / "guard.jsonl",
    )


@pytest.fixture
def record_protocol():
    args = {
        "table_path": TABLE,
        "model": {"outcome": "endpoint", "covariates": ["marker"]},
    }
    return {
        "idea_id": "study",
        "discovery_db": "miiv",
        "population": {},
        "outcome": {"key": "endpoint"},
        "exposure": {"key": "marker"},
        "covariates": [],
        "method": {"tool": "pe_methods_logistic", "arguments": args},
        "question": "Does the marker predict the endpoint?",
        "sensitivity_variants": [
            {"id": "alternative", "axis": "outcome_definition", "change": "alternate"}
        ],
    }


@pytest.fixture
def records(ctx, record_protocol):
    args = record_protocol["method"]["arguments"]
    definitions = [
        {"key": "population", "population_rules": {"icu_stays": "all"}},
        {
            "key": "marker",
            "source_concept": "marker",
            "units": "mmol/L",
            "rule_elements": {
                "validity_filter": {
                    "value": "Concentration above 4 mmol/L.",
                    "origin": "producer",
                    "applied": True,
                    "disclosure": "Concentration above 4 mmol/L.",
                }
            },
        },
        {"key": "endpoint", "source_concept": "endpoint"},
        {"key": "alternate", "source_concept": "alternate"},
        {"key": "group", "unit_normalization": "exposure_group"},
    ]
    estimate = {
        "id": "slope",
        "label": "Calibration",
        "measure": "calibration_slope",
        "estimate": 0.8,
        "method": "validation",
    }
    fingerprint = {
        **compute_concept_dict_fingerprint().to_dict(),
        "concept_dict_sha": "0" * 64,
    }
    build = {
        "path": TABLE,
        "definitions": definitions,
        "columns": {
            "marker": {
                "dtype": "float64",
                "is_ordinal": True,
                "allowed_aggregations": ["median_only"],
            },
            "endpoint": {"dtype": "int64"},
        },
        "cohort_flow": {"eligible": {"n": 100}},
        "concept_dict_fingerprint": fingerprint,
    }
    write(
        ctx,
        JOURNAL,
        {
            "tables": {TABLE: {"name": "synthetic"}},
            "builder_definitions": [build],
            "analyses": [
                {
                    "table": {},
                    "tool": "pe_methods_logistic",
                    "arguments": args,
                    "database": "miiv",
                    "estimates": [estimate],
                }
            ],
        },
    )
    write(
        ctx,
        RESULTS,
        {
            "question": "Does the marker predict the endpoint?",
            "database": "miiv",
            "cohort_flow": [{"step": "eligible", "n": 100}],
            "definitions": [
                {"role": "covariate", "key": "marker"},
                {"role": "outcome", "key": "endpoint"},
            ],
            "estimates": [estimate],
        },
    )
    write(
        ctx,
        SCRIPT["script_path"],
        "data['marker'].mean()\nmodel = ols('endpoint ~ group', data=data)\nKMeans().fit(data[['marker']])\n",
    )
    context = {
        "research_question": record_protocol["question"],
        "cohort": {"cohort_name": "synthetic", "database": "miiv", "n_stays": 100},
        "target_outcome": "endpoint",
        "primary_exposure": "marker",
        "variables": [
            {
                "name": "marker",
                "source_concept": "marker",
                "dtype": "float64",
                "is_ordinal": True,
                "role": "ordinal_score",
                "allowed_aggregations": ["median_only"],
                "unit": "mmol/L",
                "description": "Concentration above 4 mmol/L.",
            },
            {
                "name": "endpoint",
                "source_concept": "endpoint",
                "dtype": "int64",
                "role": "outcome",
            },
            {"name": "alternate", "source_concept": "alternate", "dtype": "unknown"},
            {
                "name": "group",
                "dtype": "unknown",
                "unit_normalization": "exposure_group",
            },
        ],
    }
    write(
        ctx,
        "manuscript/manuscript.md",
        "## Methods\n\nThe marker was defined as concentration above 8 mmol/L.\n",
    )
    return context, fingerprint


@pytest.fixture
def population_records(ctx, records):
    context, _ = records
    journal = json.loads((ctx.workspace / JOURNAL).read_text())
    variables = {
        v["name"]: {
            "role": "other",
            **{k: val for k, val in v.items() if k not in {"name", "description"}},
        }
        for v in context["variables"]
    }
    attach_context(ctx, journal["builder_definitions"][0], variables, 100)
    write(ctx, JOURNAL, journal)
    return records


@pytest.mark.parametrize("adapter", TOOLS)
def test_missing_record(ctx, adapter):
    selectors = (
        SCRIPT
        if adapter in {"aggregations", "nominal_groups", "method_compatibility"}
        else {}
    )
    findings = call(ctx, adapter, {"from_records": True, **selectors})
    assert [(item["code"], item["severity"]) for item in findings] == [
        ("validator_input_missing", "warning")
    ]


@pytest.mark.parametrize(
    ("adapter", "selectors"),
    [
        ("aggregations", SCRIPT),
        ("nominal_groups", SCRIPT),
        ("method_compatibility", SCRIPT),
        ("method_definitions", {}),
    ],
)
def test_context_inputs(ctx, records, record_protocol, adapter, selectors):
    ctx = with_plan_authority(ctx)
    freeze_protocol(ctx, record_protocol, synthetic_keys={"marker", "endpoint"})
    context, _ = records
    expected = call(ctx, adapter, {**selectors, "context": context})
    assert {item["code"] for item in expected} == {
        {
            "aggregations": "variable_aggregation_mismatch",
            "nominal_groups": "nominal_group_used_as_linear_term",
            "method_compatibility": "variable_method_mismatch",
            "method_definitions": "recorded_definition_mismatch",
        }[adapter]
    }
    assert call(ctx, adapter, {**selectors, "from_records": True}) == expected


def test_dictionary_drift(ctx, records):
    _, fingerprint = records
    expected = call(
        ctx, "dictionary_drift", {"manifest": {"concept_dict_fingerprint": fingerprint}}
    )
    assert [item["code"] for item in expected] == ["concept_dictionary_drift"]
    assert call(ctx, "dictionary_drift", {"from_records": True}) == expected

    (build,) = read_builder_definitions(ctx)
    build["concept_dict_fingerprint"] = compute_concept_dict_fingerprint().to_dict()
    update_record(ctx, JOURNAL, builder_definitions=[build])
    assert call(ctx, "dictionary_drift", {"from_records": True}) == []


def update_record(ctx, path, **updates):
    record = json.loads((ctx.workspace / path).read_text())
    write(ctx, path, record | updates)


@pytest.mark.parametrize(
    ("kind", "counts", "code"),
    [
        ("binary", (30, 70, 0), None),
        ("binary", (None, 70, 0), "event_partition_incomplete"),
        ("binary", (30, 60, 0), "event_partition_not_closed"),
        ("binary", (30, 70, 1), "event_receipt_contradictory"),
        ("time", (30, 70, 20, 10, 0), None),
        ("time", (None, 70, 20, 10, 0), "conditional_time_partition_incomplete"),
        ("time", (30, 60, 20, 10, 0), "conditional_time_denominator_not_closed"),
        ("time", (30, 70, 20, 0, 0), "conditional_time_eligible_count_not_closed"),
        ("time", (30, 70, 20, 10, 1), "event_absent_with_time"),
        ("missingness", (), None),
        ("temporal", (), "temporal_validity_blocked"),
        ("ordinary", (), None),
    ],
)
def test_event_semantics(ctx, kind, counts, code):
    ctx = replace(ctx, private_dir=ctx.workspace)
    summary = {}
    if counts:
        fields = {
            "binary": "event_present_n event_absent_n invalid_pair_n",
            "time": "eligible_event_n not_applicable_event_absent_n observed_event_time_n "
            "missing_event_time_n contradictory_event_absent_with_time_n",
        }
        audit = dict(zip(fields[kind].split(), counts, strict=True), n_total=100)
        audit["observation_semantics"] = (
            "binary_event_presence" if kind == "binary" else "conditional_event_time"
        )
        summary["observation_semantics_audit"] = {"marker": audit}
    if kind == "missingness":
        summary["interpretation_class"] = "missingness_measurement_audit"
    if kind == "temporal":
        summary["temporal_validity_audit"] = {"status": "blocked"}
    write(ctx, JOURNAL, {"builder_definitions": [{"path": TABLE}]})
    write(ctx, "cohort_flow_synthetic.json", {"n_rows": 100, **summary})
    expected = call(ctx, "event_semantics", {"summary": summary})
    assert [item["code"] for item in expected] == ([code] if code else [])
    result = dispatch("pe_validators_event_semantics", {"from_records": True}, ctx)
    assert result["data"]["review_status"] == ("blocked" if code else "pass")
    assert result["data"]["findings"] == expected


@pytest.mark.parametrize(
    "mode",
    ["warning", "partial", "as_recorded", "frozen", "corrupt", "null", "kdigo_aki"]
    + ["datetime64[ns]", "timedelta64[ns]", "boolean"],
)
def test_native_event_audit(ctx, monkeypatch, mode):
    ctx.source["path"] = str(ctx.workspace)
    ctx = with_plan_authority(ctx) if mode == "frozen" else replace(ctx, private_dir=ctx.workspace)
    stays = list(range(24))
    values = {"remifentanil": [True] * 13 + [False] * 11, "hr": [-1] + [None] * 23}
    demo = SimpleNamespace(database="miiv")
    monkeypatch.setattr(tools_data, "verified_public_demo_raw", lambda _: demo)
    monkeypatch.setattr(tools_data, "_select_stays", lambda *_: (stays, {}))

    def load(col, *_, **_options):
        return pd.DataFrame({"stay_id": stays, col.key: values[col.key]}), None

    monkeypatch.setattr(tools_data, "_load_column", load)
    args = {"name": "study", "concepts": [{"key": key} for key in values]}
    args.update(event_time_status={"hr": "remifentanil"})
    expected = None
    window = dict(start_hours=0, end_hours=24)
    if mode in {"partial", "as_recorded"}:
        los = {"los_icu": pd.Series([2.0] * 23 + [0.5], index=stays)}
        zero = pd.Series(0.0, index=stays)
        monkeypatch.setattr(
            tools_data, "_terminal_series", lambda k, *a, **kw: los.get(k, zero)
        )
        values["vaso_ind"] = [1.0] * 23 + [None]
        concept = dict(key="vaso_ind", window=window, aggregation="max")
        concept["absence"] = mode if mode == "as_recorded" else None
        args.update(concepts=[concept], event_time_status={})
    elif mode == "kdigo_aki":
        args["concepts"][0] = dict(key=mode, window=window, aggregation="max")
        args["event_time_status"]["hr"] = mode
    elif mode in {"datetime64[ns]", "timedelta64[ns]", "boolean"}:
        values["remifentanil"] = [1.0] * 12 + [0.0] * 12
        values["hr"] = pd.Series([None, 1] + [None] * 22).astype(mode)
        expected = "temporal_validity_blocked"
    elif mode != "warning":
        values.update(remifentanil=[0] * 24, hr=[5.0] * 24)
        expected = "event_absent_with_time"
    run = receipts.dispatch_recorded
    values["age"] = [60] * 24
    result = run("pe_data_build_table", args, ctx)
    if mode == "kdigo_aki":
        assert result["summary"].startswith("Bind distinct non-outcome")
        return
    if mode == "frozen":
        spec = dict(idea_id="study", discovery_db="miiv", population={}, covariates=[])
        spec.update(outcome=dict(key="remifentanil"), exposure=dict(key="hr"))
        model = dict(outcome="remifentanil", covariates=["hr"])
        args_model = dict(table_path="tables/study.parquet", model=model)
        spec["method"] = dict(tool="pe_methods_logistic", arguments=args_model)
        assert run("pe_spec_freeze", spec, ctx)["status"] == "ok"
        aux = dict(name="aux", concepts=[dict(key="age")])
        assert run("pe_data_build_table", aux, ctx)["status"] == "ok"
    if mode in {"corrupt", "null"}:
        file = JOURNAL if mode == "null" else "cohort_flow_study.json"
        write(ctx, file, None if mode == "null" else "{bad")
        expected = "validator_input_missing"
    findings = call(ctx, "event_semantics", {"from_records": True})
    if mode == "warning":
        expected = "event_time_before_origin_reported"
        assert len(findings) == 1 and findings[0]["severity"] == "warning"
    assert [item["code"] for item in findings] == ([expected] if expected else [])


def test_population_context_event_semantics(ctx, records):
    ctx = replace(ctx, private_dir=ctx.workspace)
    journal = json.loads((ctx.workspace / JOURNAL).read_text())
    audit = {
        "marker": {
            "observation_semantics": "binary_event_presence",
            "n_total": 100,
            "event_present_n": 30,
            "event_absent_n": 60,
        }
    }
    journal["builder_definitions"][0]["observation_semantics_audit"] = audit
    write(ctx, JOURNAL, journal)
    write(
        ctx,
        "cohort_flow_synthetic.json",
        {"n_rows": 100, "observation_semantics_audit": audit},
    )
    expected = call(
        ctx, "event_semantics", {"summary": {"observation_semantics_audit": audit}}
    )
    assert expected
    result = call(ctx, "event_semantics", {"from_records": True})
    assert result == expected


def test_physiologic_zeros(ctx, records):
    context, _ = records
    journal = json.loads((ctx.workspace / JOURNAL).read_text())
    provenance = {"registered_exact_zero_counts": {"marker": "suppressed"}}
    journal["builder_definitions"][0].update(provenance)
    write(ctx, JOURNAL, journal)
    context["cohort"]["provenance"] = provenance
    expected = call(ctx, "physiologic_zeros", {"context": context})
    assert [item["code"] for item in expected] == ["registered_physiologic_exact_zero"]
    result = call(ctx, "physiologic_zeros", {"from_records": True})
    assert [item["code"] for item in result] == ["validator_input_missing"]
    assert "R3 aggregate audit (G4b)" in result[0]["message"]


def test_population_context_physiologic_zeros(ctx, population_records):
    ctx = replace(ctx, private_dir=ctx.workspace)
    context, _ = population_records
    journal = json.loads((ctx.workspace / JOURNAL).read_text())
    provenance = {"registered_exact_zero_counts": {"marker": "suppressed"}}
    journal["builder_definitions"][0].update(provenance)
    write(ctx, JOURNAL, journal)
    generation = journal["builder_definitions"][0]["population_context"]["generation"]
    write(
        ctx,
        "cohort_flow_synthetic.json",
        {"n_rows": 100, "population_context_generation": generation, **provenance},
    )
    context["cohort"]["provenance"] = provenance
    expected = call(ctx, "physiologic_zeros", {"context": context})
    assert [item["code"] for item in expected] == ["registered_physiologic_exact_zero"]
    result = call(ctx, "physiologic_zeros", {"from_records": True})
    assert result == expected
    write(ctx, "cohort_flow_synthetic.json", "{bad")
    corrupt = call(ctx, "physiologic_zeros", {"from_records": True})
    assert [item["code"] for item in corrupt] == ["validator_input_missing"]
    journal["builder_definitions"].append({"path": TABLE, **provenance})
    write(ctx, JOURNAL, journal)
    stale = call(
        replace(ctx, private_dir=None), "physiologic_zeros", {"from_records": True}
    )
    assert [item["code"] for item in stale] == ["validator_input_missing"]


def test_absent_protocol_is_advisory(ctx, records):
    findings = call(ctx, "event_semantics", {"from_records": True})
    assert [item["code"] for item in findings] == ["validator_input_missing"]


def test_deleted_frozen_protocol_is_advisory(ctx, records, record_protocol):
    ctx = with_plan_authority(ctx)
    frozen = freeze_protocol(
        ctx, record_protocol, synthetic_keys={"marker", "endpoint"}
    )
    (spec,) = frozen["files"]
    anchor = ctx.private_dir / "plan_locks/study.json"
    receipts.write_cohort_flow(
        ctx.workspace,
        "synthetic",
        [],
        {
            "n_rows": 100,
            "observation_semantics_audit": {
                "marker": {"event_time_before_origin_n": 10}
            },
        },
        private_dir=ctx.private_dir,
    )
    args = {"from_records": True}
    assert [item["code"] for item in call(ctx, "event_semantics", args)] == [
        "event_time_before_origin"
    ]

    (ctx.workspace / spec).unlink()
    assert anchor.is_file()
    findings = call(ctx, "event_semantics", args)
    assert [(item["code"], item["severity"]) for item in findings] == [
        ("validator_input_missing", "warning")
    ]


def test_event_findings_are_deduplicated_across_receipt_formats(ctx):
    audit = {
        "rrt": {
            "event_time_before_origin_n": 10,
            "findings": ["event_time_before_origin"],
        }
    }
    args = {"summary": {"observation_semantics_audit": audit}}
    findings = call(ctx, "event_semantics", args)
    assert [item["code"] for item in findings] == ["event_time_before_origin"]
    del audit["rrt"]["findings"]
    assert call(ctx, "event_semantics", args) == findings


def test_literature_completeness(ctx, records, monkeypatch):
    citation = CitationRecord(
        key="example", title="An audit of marker definitions", year="unknown"
    )
    monkeypatch.setattr(
        tools_results, "_curated_citations", lambda: {"example": citation}
    )
    update_record(ctx, RESULTS, citation_keys=["example"])
    write(ctx, "manuscript/manuscript.md", "## Methods\n\nSee [@example].\n")
    bundle = LiteratureBundle(
        research_question=records[0]["research_question"], citations=[citation]
    )
    expected = call(
        ctx, "literature_completeness", {"literature": bundle.model_dump(mode="json")}
    )
    assert expected
    assert call(ctx, "literature_completeness", {"from_records": True}) == expected


def test_figure_boundaries(ctx, records):
    update_record(ctx, RESULTS, figures=["figures/example.svg"])
    (finding,) = call(ctx, "figure_boundaries", {"from_records": True})
    assert finding["code"] == "validator_input_missing"
    assert "BK-val" in finding["message"]


def test_builder_journals_projection_sources(ctx):
    columns = {"marker": {"dtype": "float64", "non_missing": 100}}
    flow = {"eligible": {"n": 100}}
    record_analysis(
        ctx,
        "pe_data_build_table",
        {"name": "synthetic", "concepts": [{"key": "marker"}]},
        {
            "status": "ok",
            "guard": "passed",
            "files": [TABLE],
            "data": {
                "columns": columns,
                "cohort_flow": flow,
                "definitions": [{"key": "marker"}],
            },
        },
    )
    (build,) = read_builder_definitions(ctx)
    assert build["columns"] == columns
    assert build["cohort_flow"] == flow
    assert (
        build["concept_dict_fingerprint"]["concept_dict_sha"]
        == compute_concept_dict_fingerprint().concept_dict_sha
    )
