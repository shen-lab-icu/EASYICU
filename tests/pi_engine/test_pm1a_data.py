from dataclasses import replace
from importlib import import_module
import json
import logging
import re
from threading import Thread
from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.api.concepts import registered_definition_versions as pins
from easyicu.pi_engine.contracts import EngineConfig, ToolContext, ToolResult
from easyicu.table import ICUTable

OTHER = pytest.param("bad", marks=pytest.mark.xfail(raises=AssertionError, strict=True))

@pytest.fixture
def tools_data():
    return import_module("easyicu.pi_engine.tools_data")


@pytest.fixture
def context(tmp_path):
    return ToolContext(
        session_id="test-session",
        run_id="test-run",
        workspace=tmp_path,
        source={"database": "miiv", "path": str(tmp_path / "demo"), "format": "parquet"},
        config=EngineConfig(engine="pi"),
        guard_log=tmp_path / "guard_log.jsonl",
    )


def invoke(module, tool_name, context, **args):
    tool = next(tool for tool in module.TOOLS if tool.name == tool_name)
    return tool.run(tool.params.model_validate(args), context)


@pytest.fixture
def demo_stub(tools_data, monkeypatch):
    stays = list(range(24))
    monkeypatch.setattr(
        tools_data, "verified_public_demo_raw",
        lambda _path: SimpleNamespace(database="miiv"),
    )
    monkeypatch.setattr(
        tools_data, "registered_definition",
        lambda key: SimpleNamespace(family=None, sub_concepts=(), depends_on=()) if key == "synthetic_exposure" else None,
    )

    class SyntheticFilter:
        def __init__(self, **kwargs):
            pass

        def filter(self, **kwargs):
            assert kwargs["age_min"] == 18
            return stays[3:]

        def last_selection_steps(self):
            return ({"criterion": "age", "n_before": 24, "n_remaining": 21, "n_excluded": 3},)

    monkeypatch.setattr(tools_data, "PatientFilter", SyntheticFilter)
    monkeypatch.setattr(
        tools_data, "derive_raw_source_first_icu_stay",
        lambda **kwargs: (
            SimpleNamespace(frame=pd.DataFrame({
                "stay_id": stays,
                "first_icu_stay": [value < 19 for value in stays],
            })),
            {},
        ),
    )

    def extract(key, **kwargs):
        logging.getLogger(__name__).warning("Synthetic loader diagnostic")
        if key == "synthetic_exposure":
            frame = pd.DataFrame({
                "stay_id": [stays[3]] * 4,
                "charttime": [-1.0, 0.0, 0.5, 1.0],
                key: [900.0, 12.0, 18.0, 800.0],
            })
            return {key: ICUTable(frame, id_columns=["stay_id"], index_column="charttime")}
        assert key == "death"
        ids = kwargs["patient_ids"]["stay_id"]
        frame = pd.DataFrame({"stay_id": ids, key: pd.array([False] * len(ids), dtype="boolean")})
        return {key: frame}

    monkeypatch.setattr(tools_data.api, "load_concepts", extract)


def build(module, context, *, name="synthetic_table"):
    return invoke(
        module, "pe_data_build_table", context,
        name=name,
        population={"adult": True, "icu_stays": "first"},
        concepts=[{
            "key": "synthetic_exposure",
            "window": {"start_hours": 0, "end_hours": 1},
            "aggregation": "mean",
        }],
        outcomes=["death"],
    )


def test_sources_and_registered_definitions(tools_data, context):
    sources = invoke(tools_data, "pe_data_sources", context)
    lookup = invoke(tools_data, "pe_concepts_search", context, query="sofa", limit=3)
    definition = invoke(tools_data, "pe_concepts_get", context, key="sofa")
    outcomes = invoke(tools_data, "pe_data_outcomes", context)

    assert sources.data["bound_source"] == {"database": "miiv", "format": "parquet"}
    assert "miiv" in sources.data["available_databases"]
    assert set(lookup.data["concepts"]) >= {"sofa", "sofa2"}
    assert "sofa2" in definition.data["variants"]
    assert "labevents" in definition.data["source_tables"]
    assert definition.data["available"]
    assert outcomes.data["outcomes"]["mort_28d"]["available"]
    assert outcomes.data["outcomes"]["mort_28d"]["time_origin"] == "icu_admission"
    assert outcomes.data["outcomes"]["los_icu"]["units"] == ["days"]
    assert "admissions" in outcomes.data["outcomes"]["death"]["source_tables"]
    assert not outcomes.data["outcomes"]["vent_free_days_28"]["available"]


def test_build_uses_full_source_first_stays_and_half_open_window(tools_data, context, demo_stub):
    result = build(tools_data, context)
    assert result.status == "ok"
    assert result.files == [
        "tables/synthetic_table.parquet",
        "results/cohort_flow_synthetic_table.json",
    ]
    table = pd.read_parquet(context.workspace / result.files[0])
    matches_first_stays = table["stay_id"].tolist() == list(range(3, 19))
    matches_window_mean = table["synthetic_exposure"].dropna().tolist() == [15.0]
    assert matches_first_stays
    assert matches_window_mean
    assert table["death"].dtype.name == "boolean"
    assert set(result.data["cohort_flow"]) == {"source_icu_stays", "age", "first_icu_stay"}


def test_build_reports_rounded_and_suppressed_schema_only(tools_data, context, demo_stub, caplog):
    result = build(tools_data, context)
    assert result.data["n_rows"] == 20
    assert result.data["columns"] == {
        "synthetic_exposure": {"dtype": "float64", "non_missing": "<10"},
        "death": {"dtype": "boolean", "non_missing": 20},
    }
    assert all(
        step["n"] == 20 for step in result.data["cohort_flow"].values()
    )
    assert result.data["cohort_flow"]["first_icu_stay"]["excluded"] == "<10"
    assert "Synthetic loader diagnostic" not in caplog.text


def test_extraction_warning_stays_out_of_logs_and_tool_output(tools_data, context, demo_stub, caplog, monkeypatch):
    from easyicu.pi_engine.registry import dispatch

    warning = "dropping %d X row(s) outside the ICU episode"
    original = tools_data.api.load_concepts

    def warn():
        logging.getLogger("easyicu.concept").warning(warning, 7)

    def extract(key, **kwargs):
        warn()
        worker = Thread(target=warn)
        worker.start()
        worker.join()
        return original(key, **kwargs)

    monkeypatch.setattr(tools_data.api, "load_concepts", extract)
    result = dispatch("pe_data_build_table", {
        "name": "synthetic_table", "population": {"adult": True, "icu_stays": "first"},
        "concepts": [{"key": "synthetic_exposure", "window": {"start_hours": 0, "end_hours": 1},
                      "aggregation": "mean"}],
        "outcomes": ["death"],
    }, context)
    assert result["status"] == "ok"
    surface = json.dumps({key: result[key] for key in ("summary", "data", "files")})
    assert "outside the ICU episode" not in surface
    assert re.search(r"\b7\b", surface) is None
    assert not any(record.msg == warning for record in caplog.records)

    result = dispatch("pe_sandbox_run_python", {
        "code": f"import sys\nprint({warning!r} % 7, file=sys.stderr)",
    }, context)
    assert result["error_code"] == "sandbox_output_rejected"
    assert result["data"] == {"reason": "unsafe_stream"}
    surface = json.dumps({key: result[key] for key in ("summary", "data", "files")})
    assert "outside the ICU episode" not in surface
    assert re.search(r"\b7\b", surface) is None


def test_build_refuses_unverified_source_before_reading_rows(tools_data, context, demo_stub, monkeypatch):
    monkeypatch.setattr(tools_data, "verified_public_demo_raw", lambda _path: None)
    observed = []
    monkeypatch.setattr(tools_data, "PatientFilter", lambda **_kwargs: observed.append("read_attempt"))
    result = build(tools_data, context)
    assert not observed
    assert result.status == "error"
    assert result.files == []


def test_build_refuses_unavailable_producer(tools_data, context, demo_stub, monkeypatch):
    baseline_extract = tools_data.api.load_concepts

    def extract(key, **kwargs):
        outputs = baseline_extract(key, **kwargs)
        kwargs["availability_sink"][key] = SimpleNamespace(
            status="blocked", evaluation_status="not_evaluable"
        )
        return outputs

    monkeypatch.setattr(tools_data.api, "load_concepts", extract)
    result = build(tools_data, context)
    assert result.status == "error"
    assert result.files == []
    assert not (context.workspace / "tables/synthetic_table.parquet").exists()


def test_build_refuses_symlinked_table_directory(tools_data, context, demo_stub):
    elsewhere = context.workspace / "elsewhere"
    elsewhere.mkdir()
    (context.workspace / "tables").symlink_to(elsewhere, target_is_directory=True)
    result = build(tools_data, context)
    assert result.status == "error"
    assert not list(elsewhere.iterdir())


def test_build_name_cannot_escape_workspace(tools_data, context):
    with pytest.raises(ValueError):
        build(tools_data, context, name="../escape")


@pytest.mark.parametrize("database", ["miiv", "eicu"])
def test_every_registered_definition_passes_the_output_guard(tools_data, context, database):
    from easyicu.pi_engine.registry import dispatch

    profile = tools_data.research_capability_profile(database)
    ctx = replace(context, source={**context.source, "database": database})
    blocked = []
    for key in sorted(tools_data.CONCEPT_DICTIONARY):
        result = dispatch("pe_concepts_search", {"query": key, "limit": 1}, ctx)
        if result["guard"] == "blocked":
            blocked.append(key)
    assert blocked == []
    assert tools_data._definition_row(profile, "sofa2")["definition_version"] == "2025-v2"


def test_build_names_the_column_and_owner_reason_for_a_timed_concept_without_window(tools_data, context, demo_stub):
    from easyicu.pi_engine.registry import dispatch

    result = dispatch("pe_data_build_table", {
        "name": "synthetic_table", "population": {"adult": True, "icu_stays": "first"},
        "concepts": [{"key": "synthetic_exposure"}], "outcomes": ["death"],
    }, context)
    assert result["status"] == "error" and result["guard"] == "passed"
    assert result["error_code"] == "pe_column_unavailable"
    data = result["data"]
    assert data["column"] == "synthetic_exposure" and data["reason"] == "A timed concept requires a window and aggregation."
    assert data["accepted_aggregations"] == ["mean", "median", "min", "max"]
    example = data["example"]
    assert example["key"] == "synthetic_exposure" and example["aggregation"] == "mean"
    assert not (context.workspace / "tables/synthetic_table.parquet").exists()
    # The example is itself a valid argument: the next call can use it as given.
    retry = dispatch("pe_data_build_table", {
        "name": "synthetic_table", "population": {"adult": True, "icu_stays": "first"},
        "concepts": [example], "outcomes": ["death"],
    }, context)
    assert retry["status"] == "ok", retry


def test_build_reports_the_column_and_a_masked_cause_of_a_library_failure(tools_data, context, demo_stub, monkeypatch):
    def extract(key, **kwargs):
        raise RuntimeError("synthetic private detail 4242")

    monkeypatch.setattr(tools_data.api, "load_concepts", extract)
    result = build(tools_data, context)
    assert result.status == "error" and result.error_code == "pe_column_unavailable"
    assert result.data["column"] == "synthetic_exposure"
    assert result.data["cause"] == "RuntimeError"
    assert "4242" not in result.model_dump_json()


def test_invalid_arguments_name_fields_without_echoing_values(context):
    from easyicu.pi_engine.registry import dispatch

    result = dispatch("pe_data_build_table", {
        "name": "synthetic_table",
        "concepts": [{"key": "sofa", "window": {"start": "privatevalue", "end": 24}, "aggregation": "max"}],
    }, context)
    assert result["status"] == "error" and result["error_code"] == "pe_invalid_arguments"
    fields = result["data"]["invalid_fields"]
    assert any(f.startswith("concepts[].window.start_hours:") for f in fields)
    assert "concepts[].window: Expected object or null. extra_forbidden" in fields
    assert all(not f.startswith("concepts[].window.start:") for f in fields)
    assert "privatevalue" not in str(result)


def test_build_takes_the_declared_value_column_of_a_multi_column_producer(tools_data, context, demo_stub, monkeypatch):
    baseline_extract = tools_data.api.load_concepts

    def extract(key, **kwargs):
        if key != "synthetic_exposure":
            return baseline_extract(key, **kwargs)
        frame = pd.DataFrame({
            "stay_id": [3] * 4, "charttime": [-1.0, 0.0, 0.5, 1.0],
            "stage": [3.0, 1.0, 2.0, 3.0], "stage_audit": ["a", "b", "c", "d"],
        })
        return {key: ICUTable(frame, id_columns=["stay_id"], index_column="charttime", value_column="stage")}

    monkeypatch.setattr(tools_data.api, "load_concepts", extract)
    result = build(tools_data, context)
    assert result.status == "ok", result.data
    table = pd.read_parquet(context.workspace / result.files[0])
    assert "stage_audit" not in table and "stage" not in table
    assert table["synthetic_exposure"].dropna().tolist() == [1.5]


@pytest.mark.parametrize(("raised", "expected"), [
    (KeyError("Concept 'sep3_sofa1' not present in dictionary"), "KeyError"),
    (RuntimeError("stay 30001234 failed at /home/user/private/run/x.parquet"), "RuntimeError"),
    (ValueError("token 3f2a9c1e5b7d4a6f8e0c rejected; n=17"), "ValueError"),
])
def test_producer_errors_name_a_masked_cause(tools_data, raised, expected):
    try:
        try:
            raise raised
        except Exception as inner:
            raise RuntimeError("Failed to load concepts") from inner
    except RuntimeError as outer:
        assert tools_data._masked_cause(outer) == expected


def test_executable_output_alias_loads_through_its_producer(tools_data, context, demo_stub, monkeypatch):
    baseline_extract = tools_data.api.load_concepts
    requested = []

    def extract(key, **kwargs):
        requested.append(key)
        if key == "sep3_sofa1":
            raise KeyError("Concept 'sep3_sofa1' not present in dictionary")
        if key == "sep3":
            ids = kwargs["patient_ids"]["stay_id"]
            return {key: pd.DataFrame({"stay_id": ids, key: [1] * len(ids)})}
        return baseline_extract(key, **kwargs)

    monkeypatch.setattr(tools_data.api, "load_concepts", extract)
    result = invoke(tools_data, "pe_data_build_table", context, name="alias_table",
                    population={"adult": True, "icu_stays": "first"}, concepts=[{"key": "sep3_sofa1"}],
                    outcomes=["death"])
    assert result.status == "ok", result.data
    assert "sep3_sofa1" not in requested and "sep3" in requested
    table = pd.read_parquet(context.workspace / result.files[0])
    assert "sep3_sofa1" in table and "sep3" not in table


def test_cohort_failure_carries_a_masked_cause(tools_data, context, demo_stub, monkeypatch):
    def fail(*_args, **_kwargs):
        raise RuntimeError("cohort 12345 unreadable at /home/user/private/raw/icustays.csv.gz")

    monkeypatch.setattr(tools_data, "_select_stays", fail)
    result = build(tools_data, context)
    assert result.status == "error" and result.error_code == "pe_table_failed"
    assert result.data == {"error_class": "RuntimeError", "cause": "RuntimeError"}


@pytest.mark.parametrize("source", ["miiv", "miiv_demo", "eicu", "hirid", "ok", OTHER])
def test_concept_pin_discovery_matches_bound_source(context, source):
    from easyicu.concept.interval_nee import KEY as interval_nee
    from easyicu.concept.mimic_ventilation import CHART_VENT_DEFINITION
    from easyicu.pi_engine.registry import dispatch

    status, source = (source, "miiv") if source in {"ok", "bad"} else (None, source)
    context.source["database"] = source
    kdigo = "mimic_code_v3_0_1" if source == "miiv" else None
    nee = interval_nee if source in ("miiv", "miiv_demo") else None
    keys = "kdigo_aki kdigo_creat kdigo_uo kdigo_creatinine_input kdigo_urine_input"
    expected = dict.fromkeys(keys.split(), kdigo)
    sep3 = None if source == "hirid" else "zero_baseline"
    expected.update(sep3=sep3, age="raw_anchor_age" if nee else None, norepi_equiv=nee)
    expected["vent_ind"] = CHART_VENT_DEFINITION if source == "miiv" else None
    expected["acute_rrt_input"] = "crrt_only" if source == "miiv" else None
    for key, variant in expected.items():
        result = dispatch("pe_concepts_get", {"key": key}, context)
        data = result["data"]
        if key == "acute_rrt_input" and source != "miiv":
            assert result["status"] == "ok"
            assert data["available"] is True
        stock_input = key in {"kdigo_creatinine_input", "kdigo_urine_input"}
        if status and stock_input:
            result = dict(status=status, error_code=None, data=data)
            pytest.MonkeyPatch().setitem(data, "definition_versions", pins(key, source))
            data["definition_versions_parameter"] = "ConceptColumn.definition_versions"
        if source == "miiv" and stock_input and result["status"] != "ok":
            # Freeze the U2c egress result for both KDIGO inputs.
            assert (result["status"], result["error_code"], data) == (
                "error",
                "privacy_blocked",
                {},
            )
            continue
        if source == "hirid" and key == "sep3":
            assert data["available"] is False
        versions = data.get("definition_versions", {})
        if source in {"miiv", "miiv_demo"} and key in {"sep3", "kdigo_aki"}:
            added = "mimic_code_v3_0_1" + ("_crrt" if key == "kdigo_aki" else "")
            receipt = versions.pop(added)
            assert receipt["pin"] == {key: added}
            assert "c7e07560" in receipt["reference"]
            assert (
                data["definition_versions_parameter"]
                == "ConceptColumn.definition_versions"
            )
            if not versions:
                assert not variant
                continue
        if key == "kdigo_aki" and source == "miiv":
            assert versions.pop("crrt_only")["pin"] == {"kdigo_aki": "crrt_only"}
        param = data.get("definition_versions_parameter")
        if variant:
            if key == "age":
                assert "c7e07560" in versions[variant].pop("reference")
                assert "age_min and age_max" in versions[variant].pop("description")
            assert versions == {
                variant: {"definition_id": f"{key}@{variant}", "pin": {key: variant}}
            }
            assert param == "ConceptColumn.definition_versions"
        else:
            assert not versions and param is None


def test_registered_concept_handler_includes_versions(tools_data, context):
    result = invoke(tools_data, "pe_concepts_get", context, key="sep3")
    assert result.data["definition_versions"] == pins("sep3", "miiv")


@pytest.mark.parametrize(
    "data",
    [
        None,
        {"key": "sep3"},
        {"database": "miiv"},
        {"key": [], "database": "miiv"},
        {"key": "sep3", "database": None},
        {"key": " ", "database": "miiv"},
    ],
)
def test_concept_handler_rejects_bad_reply(tools_data, context, monkeypatch, data):
    from easyicu.pi_engine.registry import dispatch

    reply = ToolResult.model_construct(status="ok", summary="Synthetic", data=data)
    monkeypatch.setattr(tools_data, "_lookup_concept", lambda *_: reply)
    result = dispatch("pe_concepts_get", {"key": "sep3"}, context)
    assert result["status"] == "error"
    assert result["error_code"] == "pe_invalid_concept_reply"


def test_discovered_sepsis_pin_survives_the_pi_builder(
    tools_data, context, monkeypatch
):
    from easyicu.api.concepts import resolve_definition_versions
    from easyicu.pi_engine.registry import dispatch

    data = dispatch("pe_concepts_get", {"key": "sep3"}, context)["data"]
    pin = data["definition_versions"]["zero_baseline"]["pin"]
    demo_stub.__wrapped__(tools_data, monkeypatch)

    def load(concepts, patient_ids, definition_versions, **kwargs):
        assert resolve_definition_versions(definition_versions, kwargs) == (
            ("sep3", "sep3@zero_baseline"),
        )
        ids = patient_ids["stay_id"]
        return {
            "sep3": pd.DataFrame(
                {"stay_id": ids, "sep3": kwargs["baseline_sofa"] == "zero"}
            )
        }

    monkeypatch.setattr(tools_data.api, "load_concepts", load)
    model = tools_data.ConceptColumn(key="sep3", definition_versions=pin)
    args = {
        "name": "sepsis",
        "population": {"adult": True, "icu_stays": "first"},
        "concepts": [model.model_dump()],
    }
    assert dispatch("pe_data_build_table", args, context)["status"] == "ok"



@pytest.mark.parametrize("source", ["miiv_demo", "eicu", "hirid"])
def test_acute_rrt_discovery_uses_the_same_source_scope(context, source):
    from easyicu.pi_engine.registry import dispatch

    context.source["database"] = source
    key = "acute_rrt_input"
    get = dispatch("pe_concepts_get", {"key": key}, context)
    search = dispatch("pe_concepts_search", {"query": key}, context)
    assert get["status"] == search["status"] == "ok"
    row = search["data"]["concepts"][key]
    assert "definition_version" not in row
    assert row == {field: get["data"][field] for field in row}
