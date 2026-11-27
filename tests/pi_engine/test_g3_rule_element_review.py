from string import ascii_lowercase
from types import SimpleNamespace

import re

import pandas as pd
import pytest
from pydantic import ValidationError

from easyicu.pi_engine import builder_definitions, guard, tools_data
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch
from easyicu.resources import registered_definition


@pytest.fixture
def synthetic_builder(tmp_path, monkeypatch):
    context = ToolContext(
        "synthetic",
        "synthetic",
        tmp_path,
        {"database": "miiv", "path": str(tmp_path)},
        EngineConfig(engine="pi"),
        tmp_path / "guard.jsonl",
    )
    stays = list(ascii_lowercase)
    monkeypatch.setattr(
        tools_data,
        "verified_public_demo_raw",
        lambda *_: SimpleNamespace(database="miiv"),
    )
    monkeypatch.setattr(tools_data, "_select_stays", lambda *_: (stays, {}))
    id_column = tools_data.api.get_id_col_for_database("miiv")

    def load(key, **_):
        value = "aki_stage_reference" if key == "kdigo_aki" else key
        frame = pd.DataFrame({id_column: stays, "synthetic_hour": 1.0, value: 1.0})
        if key == "kdigo_aki":
            for criterion in ("creatinine", "urine", "rrt"):
                frame[f"{criterion}_evidence_status"] = "negative"
        return {
            key: SimpleNamespace(
                data=frame, index_column="synthetic_hour", value_column=value
            )
        }

    monkeypatch.setattr(tools_data.api, "load_concepts", load)
    return context, stays


def build_params(key, declaration=None, **settings):
    concept = {
        "key": key,
        "window": {"start_hours": 0, "end_hours": 2},
        "aggregation": "max",
    }
    if declaration is not None:
        concept["declare"] = declaration
    concept.update(settings.pop("column_settings", {}))
    return {
        "name": "fixture",
        "population": {"exclude_chronic_dialysis": False},
        "concepts": [concept],
        **settings,
    }


def native_build(ctx, params):
    result = tools_data._build_table(
        tools_data.BuildTableParams.model_validate(params), ctx
    )
    assert result.status == "ok"
    return result.data


def test_registered_digest_passes_real_guard(synthetic_builder):
    ctx, _ = synthetic_builder
    key = "crrt_mode_input"
    registered = registered_definition(key)
    assert registered is not None
    assert re.fullmatch(r"[0-9a-fA-F]{40}", registered.definition_version)
    result = dispatch("pe_data_build_table", build_params(key), ctx)
    assert result["status"] == "ok"
    assert result["guard"] in {"passed", "redacted"}
    rule = result["data"]["definitions"][-1]["rule_elements"]["code_list"]
    assert rule["origin"] == "producer"
    assert (
        rule["value"]["definition_id"]
        == f"{key}@sha1-{registered.definition_version[:12]}"
    )


def test_dotted_version_passes_real_guard(synthetic_builder, monkeypatch):
    ctx, _ = synthetic_builder
    monkeypatch.setattr(
        builder_definitions, "_resolve_public_definition_id", lambda *_: None
    )
    definition = registered_definition("crea")
    monkeypatch.setattr(
        builder_definitions,
        "registered_definition",
        lambda _: SimpleNamespace(
            category=definition.category,
            definition_version="1.2",
            unit=None,
            units=None,
        ),
    )
    result = dispatch("pe_data_build_table", build_params("crea"), ctx)
    assert result["status"] == "ok"
    rule = result["data"]["definitions"][-1]["rule_elements"]["code_list"]
    assert rule["value"]["definition_id"] == "crea@v1.2"


def test_declaration_preserves_caution_in_record_and_methods(synthetic_builder):
    ctx, _ = synthetic_builder
    params = build_params(
        "crea", {"censoring": "clip at discharge", "tie_break": "prefer max"}
    )
    built = native_build(ctx, params)
    record = built["definitions"][-1]["rule_elements"]
    assert record["censoring"]["applied"] is False
    assert "Window not clipped at ICU discharge." in record["censoring"]["disclosure"]
    assert record["tie_break"]["applied"] is True
    assert "Applied via typed setting (max)." in record["tie_break"]["disclosure"]
    assert "mean median min max first last sum count any" in record["tie_break"]["disclosure"]
    methods = builder_definitions.render_definitions([built])
    assert "declared, not applied by the builder" in methods
    assert "Window not clipped at ICU discharge." in methods


@pytest.mark.parametrize("empty", [False, True], ids=["populated", "empty"])
def test_applied_requires_explicit_executed_settings(synthetic_builder, empty):
    ctx, stays = synthetic_builder
    if empty:
        stays.clear()
    declaration = {"missingness": "require all criteria", "window": "early window"}
    defaults = native_build(ctx, build_params("kdigo_aki", declaration))["definitions"][
        -1
    ]
    rules = defaults["rule_elements"]
    assert (rules["window"]["applied"], rules["missingness"]["applied"]) == (
        True,
        False,
    )
    global_mode = build_params(
        "kdigo_aki", declaration, missing_components="all_required"
    )
    per_column = build_params(
        "kdigo_aki",
        declaration,
        missing_components="available_criteria",
        column_settings={"missing_components": "all_required"},
    )
    column_only = build_params(
        "kdigo_aki", declaration, column_settings={"missing_components": "all_required"}
    )
    for params in (global_mode, per_column, column_only):
        explicit = native_build(ctx, params)["definitions"][-1]
        assert explicit["rule_elements"]["missingness"]["applied"] is True
        assert explicit["missing_components"]["mode"] == "all_required"
    aggregation = native_build(ctx, build_params("crea", {"tie_break": "prefer max"}))
    assert (
        aggregation["definitions"][-1]["rule_elements"]["tie_break"]["applied"] is True
    )

    if empty:
        stay_level = build_params(
            "kdigo_aki",
            declaration,
            column_settings={
                "window": None,
                "aggregation": None,
                "missing_components": "all_required",
            },
        )
        record = native_build(ctx, stay_level)["definitions"][-1]
        assert record["rule_elements"]["missingness"]["applied"] is False


@pytest.mark.parametrize("key", ["urine", "urine24"])
def test_urine_censoring_records_terminal_default(synthetic_builder, key):
    ctx, _ = synthetic_builder
    record = native_build(ctx, build_params(key))["definitions"][-1]
    rule = record["rule_elements"]["censoring"]
    assert rule["value"]["end"] == "icu_discharge_or_death"
    assert rule["value"]["bounds"] == "half-open"
    assert rule["value"]["missing_bound"] == "use_available_or_scheduled_end"
    assert rule["applied"] is True


@pytest.mark.parametrize(
    ("key", "slot", "value"),
    [
        ("peep", "weighting", "equal_observation_weight"),
        ("hr", "source_precedence", "map_precedence_producer_internal"),
        ("kdigo_aki", "weighting", "unique_static_weight"),
        ("sep3", "tie_break", "first_suspected_infection_only"),
        ("mech_vent", "window", "duration_table_unsupported"),
        ("other_vaso", "source_precedence", "concept_dict_vasopressor_callback"),
        ("urine", "tie_break", "sum"),
        ("los_icu", "censoring", "include"),
        ("total_input_ml", "censoring", "unspecified"),
        ("fluid_balance", "censoring", "unspecified"),
        ("fluid_balance_cumulative", "censoring", "unspecified"),
    ],
)
def test_family_defaults_use_real_dictionary_metadata(key, slot, value, request):
    assert registered_definition(key) is not None
    if key == "urine":
        ctx, _ = request.getfixturevalue("synthetic_builder")
        built = native_build(ctx, build_params(key, column_settings={"aggregation": value}))
        record = built["definitions"][-1]
        assert record["aggregation"] == value
        assert record["rule_elements"][slot]["value"] == value
        methods = builder_definitions.render_definitions([built])
        assert f"{slot}: {value} [" in methods
        return
    kwargs = {"window": {"start_hours": 0, "end_hours": 2}} if key == "peep" else {}
    rule = builder_definitions.definition_record(key, {}, **kwargs)["rule_elements"][slot]
    assert rule["origin"] == "engine_default"
    assert rule["value"] == value


@pytest.mark.parametrize("blank", ["", "   "], ids=["empty-text", "spaces"])
def test_blank_declarations_rejected(blank):
    with pytest.raises(ValidationError) as exc:
        tools_data.ConceptColumn(key="crea", declare={"window": blank})
    assert exc.value.errors(include_input=False)[0]["loc"] == ("declare", "window")


def test_declaration_uses_public_guard_helper():
    assert getattr(guard, "safe_text", None) is not None
    assert tools_data.safe_text is guard.safe_text
    assert guard.safe_text("ordinary rule")
    assert not guard.safe_text("traceback")
    assert not guard.safe_text("a" * 40)


def test_population_has_no_rule_elements(synthetic_builder):
    ctx, _ = synthetic_builder
    built = native_build(ctx, build_params("crea"))
    assert "rule_elements" not in built["definitions"][0]
    assert "rule_elements" in built["definitions"][-1]


@pytest.mark.parametrize("pin", [None, "mimic_code_v3_0_1"])
def test_builder_passes_kdigo_pin(synthetic_builder, monkeypatch, tmp_path, pin):
    from easyicu.api import concepts
    from easyicu.concept import provenance
    from easyicu.scores import kdigo_aki

    ctx, stays = synthetic_builder
    key, pin_key = "kdigo_creat", "_definition_version_pins"
    frame = pd.DataFrame(dict(stay_id=stays, charttime=1.0, aki_stage_creat=1))
    frame[key] = 1
    options, cache_inputs = [], []

    def load(keys, **kwargs):
        assert ("definition_versions" in kwargs) == bool(pin)
        tables = concepts.load_concepts(keys, **kwargs)
        return {key: SimpleNamespace(data=tables[key], index_column="charttime")}

    def compute(**kwargs):
        options.append(kwargs.get("history_definition"))
        return frame.copy()

    loader = SimpleNamespace(database="miiv", data_path=tmp_path)
    loader.load_concepts = lambda **_: {key: frame.copy()}
    monkeypatch.setattr(concepts, "_get_global_loader", lambda **_: loader)
    monkeypatch.setattr(
        provenance,
        "record_resolver_inputs",
        lambda kw, _: cache_inputs.append(pin_key in kw),
    )
    monkeypatch.setattr(tools_data.api, "load_concepts", load)
    monkeypatch.setattr(kdigo_aki, "load_kdigo_aki", compute)
    settings = {"definition_versions": {key: pin}} if pin else {}
    params = build_params(key, column_settings=settings)
    assert dispatch("pe_data_build_table", params, ctx)["status"] == "ok"
    assert options == ([pin] if pin else [])
    assert cache_inputs and all(seen == bool(pin) for seen in cache_inputs)
